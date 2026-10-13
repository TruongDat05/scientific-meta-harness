"""SEARCH orchestration, bounded retries, and explicit stopping decisions."""

from __future__ import annotations

import sys
from pathlib import Path

from . import search_candidates
from .baseline import canonical_baseline_source
from .config import ProtocolConfig, sha256_bytes
from .data_workflow import uses_external_datasets, verify_external_dataset_identity
from .evaluation import evaluate_candidate, evaluation_retry_limit, solver_failure_fallback
from .experience import RunLayout, atomic_write_json, emit_event, read_json, read_pending_source
from .ranking import rank_candidates, ranked_pareto_frontier
from .search_state import (
    SearchState, bound_proposer_identity, checkpoint_search_state, load_checkpoint_config,
    load_search_state, recover_search_state, save_search_state,
)
from .solver import bind_solver_identity
from .validation import failure_feedback, validate_candidate_layout


def run_search(
    layout: RunLayout,
    *,
    config: ProtocolConfig,
    solver,
    backend,
    data_root: Path,
    proposer,
    max_candidates: int | None = None,
    workers: int = 1,
    resume_proposer_infrastructure: bool = False,
    minimum_iterations: int | None = None,
    stop_after_iterations: int | None = None,
) -> SearchState:
    """Run the durable SEARCH state machine.

    ``proposer`` must be callable as ``proposer(state, feedback) -> proposal
    dict | None`` (None stops). The driver recovers durable state, resumes an
    incomplete pending candidate's missing evaluations before asking for another
    candidate, never ranks incomplete work, applies the protocol-configured
    iteration/patience limits, rejects duplicate candidate ids/source, and
    atomically checkpoints after every important boundary.
    """
    if uses_external_datasets(config):
        verify_external_dataset_identity(
            layout, config, search_root=Path(data_root)
        )
    search_payload = read_json(layout.search_records)
    search_records = search_payload["records"]
    labels = read_json(layout.labels_json)
    baseline_source = canonical_baseline_source()
    protocol_min_iterations = int(config.search["min_iterations"])
    max_iterations = int(config.search["max_iterations"])
    patience_limit = int(config.search["patience"])
    patience_start_after = int(config.search.get("patience_start_after", protocol_min_iterations))
    max_invalid_attempts = int(config.candidate["max_attempts"])
    max_proposer_failures = int(config.search.get("max_proposer_infra_failures", 5))
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError("workers must be a positive integer")

    # Check the operator boundary before recovery can reconcile/write pending work.
    stored = load_search_state(layout) or {}
    stop_limit, requested_stop = _resolve_operator_stop(
        layout, config, stored, stop_after_iterations, max_iterations
    )

    bind_solver_identity(layout, solver)
    state = recover_search_state(layout, config, proposer)
    pending_source = (search_candidates.recover_pending_candidate(layout, state)
                      if layout.search_state_json.exists() else None)
    if (state.stop_reason is not None and state.pending is None
            and state.proposer_inflight is None and not resume_proposer_infrastructure
            and minimum_iterations is None
            and (requested_stop is None or state.stop_after_iterations == requested_stop)):
        return state
    if minimum_iterations is not None:
        if (isinstance(minimum_iterations, bool)
                or not isinstance(minimum_iterations, int)
                or not protocol_min_iterations <= minimum_iterations <= max_iterations):
            raise ValueError(
                f"minimum iterations must be between {protocol_min_iterations} and {max_iterations}"
            )
        if minimum_iterations > state.minimum_iterations:
            state.minimum_iterations = minimum_iterations
            checkpoint_search_state(layout, state)
    if stop_limit is not None and state.stop_after_iterations is None:
        state.stop_after_iterations = stop_limit
        if state.completed_iterations < stop_limit and state.stop_reason == "patience":
            state.stop_reason = None
        checkpoint_search_state(layout, state)
    if (state.stop_reason == "operator_stop" and state.completed_iterations == stop_limit
            and state.pending is None and state.proposer_inflight is None):
        return state
    effective_min_iterations = max(protocol_min_iterations, state.minimum_iterations)
    patience_start_after = max(patience_start_after, effective_min_iterations)
    proposer_identity = bound_proposer_identity(proposer, config)
    if resume_proposer_infrastructure:
        if (state.stop_reason != "proposer_infrastructure"
                or state.proposer_inflight is not None
                or state.proposer_infra_failures <
                max_proposer_failures * (state.proposer_infra_resume_grants + 1)):
            raise ValueError("SEARCH is not eligible for proposer infrastructure resume")
        state.proposer_infra_resume_grants += 1
        state.stop_reason = None
        checkpoint_search_state(layout, state)
        emit_event(layout, {
            "event_type": "search.proposer_infrastructure_resumed",
            "failures": state.proposer_infra_failures,
            "resume_grants": state.proposer_infra_resume_grants,
            "public": True,
        })
    proposer_failure_budget = max_proposer_failures * (state.proposer_infra_resume_grants + 1)

    if not state.baseline_evaluated:
        if not _evaluate_baseline(
            layout, state, config, solver, backend, data_root, search_records,
            labels, baseline_source, workers=workers,
        ):
            return state

    search_candidates.reconcile_orphan_pending(layout, state)
    feedback = state.retry_feedback
    if state.proposer_inflight is not None:
        # The process died after dispatch began but before a terminal receipt.
        # Its result is unknowable; never silently send another live proposal.
        state.stop_reason = "proposer_infrastructure"
        _finalize_checkpoint(layout, state)
        return state

    # --- resume any incomplete pending candidate first ----------------------
    if pending_source is not None:
        pending = state.pending
        status = search_candidates.complete_pending_candidate(
            layout, state, config, solver, backend, data_root, search_records,
            labels, baseline_source, pending, candidate_source=pending_source,
            workers=workers,
        )
        if status == "pending":
            return state
        if status == "candidate_invalid":
            feedback = state.retry_feedback
        else:
            feedback = None
            state.retry_feedback = None
        # "candidate_invalid" (pending cleared) or "completed": continue.

    while True:
        completed = state.completed_iterations
        if stop_limit is not None and completed >= stop_limit:
            state.stop_reason = "operator_stop"
            break
        if completed >= max_iterations:
            state.stop_reason = "max_iterations"
            break
        if (stop_limit is None and completed >= patience_start_after
                and state.patience >= patience_limit):
            state.stop_reason = "patience"
            break
        if state.proposer_infra_failures >= proposer_failure_budget:
            state.stop_reason = "proposer_infrastructure"
            break
        if state.invalid_attempts >= max_invalid_attempts:
            state.stop_reason = "proposal_invalid"
            break

        proposal_status, validation = _attempt_proposal(
            layout, state, config, proposer, feedback, backend, search_records,
            proposer_identity,
        )
        if proposal_status == "rejected":
            feedback = state.retry_feedback
            if state.invalid_attempts >= max_invalid_attempts:
                state.stop_reason = "proposal_invalid"
                break
            continue
        if proposal_status == "infrastructure":
            if state.proposer_infra_failures >= proposer_failure_budget:
                state.stop_reason = "proposer_infrastructure"
                break
            sys.stderr.write(
                f"SEARCH proposer infrastructure retry iteration={completed + 1} "
                f"failures={state.proposer_infra_failures}/{proposer_failure_budget}\n"
            )
            continue
        if proposal_status == "stopped":
            if completed < protocol_min_iterations:
                raise RuntimeError(
                    f"proposer stopped after {completed} completed candidate iterations; "
                    f"protocol requires at least {protocol_min_iterations}"
                )
            state.stop_reason = "proposer_stop"
            break

        candidate_id = state.pending["candidate_id"]
        status = search_candidates.complete_pending_candidate(
            layout, state, config, solver, backend, data_root, search_records,
            labels, baseline_source, state.pending,
            candidate_source=read_pending_source(layout, candidate_id),
            validation=validation, workers=workers,
        )
        if status == "pending":
            return state
        if status == "candidate_invalid":
            # The candidate passed layout validation but was rejected during
            # full evaluation (candidate bug). Bound it like any other invalid
            # attempt: give the proposer safe feedback and stop at the retry
            # limit rather than looping forever across distinct candidate ids.
            feedback = state.retry_feedback
            checkpoint_search_state(layout, state)
            if state.invalid_attempts >= max_invalid_attempts:
                state.stop_reason = "proposal_invalid"
                break
            continue

        # A completed candidate resets the durable invalid budget in
        # candidate completion before its pending source is cleared.
        emit_event(layout, {
            "event_type": "search.candidate_finished",
            "candidate_id": candidate_id,
            "completed": state.completed_iterations,
            "public": False,
        })
        if max_candidates is not None and state.completed_iterations >= max_candidates:
            state.stop_reason = "max_candidates_test"
            break
        feedback = None
        state.retry_feedback = None

    _finalize_checkpoint(layout, state)
    return state


def _resolve_operator_stop(layout, config, stored, stop_after_iterations, max_iterations):
    """Reject conflicting or already-exceeded boundaries before recovery writes."""
    saved_stop = stored.get("stop_after_iterations")
    protocol_stop = config.search.get("stop_after_iterations")
    if protocol_stop is not None and stop_after_iterations not in (None, protocol_stop):
        raise ValueError("stop after iterations conflicts with the selected protocol")
    requested_stop = protocol_stop if stop_after_iterations is None else stop_after_iterations
    stop_limit = saved_stop if requested_stop is None else requested_stop
    if stop_limit is not None:
        if saved_stop is not None and (isinstance(saved_stop, bool)
                or not isinstance(saved_stop, int) or not 1 <= saved_stop <= max_iterations):
            raise ValueError("persisted stop after iterations is invalid")
        if (isinstance(stop_limit, bool) or not isinstance(stop_limit, int)
                or not 1 <= stop_limit <= max_iterations):
            raise ValueError(f"stop after iterations must be between 1 and {max_iterations}")
        if saved_stop is not None and stop_limit != saved_stop:
            raise ValueError("stop after iterations conflicts with the persisted operator stop")
        completed = stored.get("completed_iterations", 0)
        if completed > stop_limit or stored.get("iteration", 0) > stop_limit:
            raise ValueError("SEARCH has already exceeded stop after iterations")
        pending = stored.get("pending")
        if pending is not None:
            for iteration in (
                (pending.get("metadata") or {}).get("iteration", completed + 1),
                (pending.get("receipt") or {}).get("iteration", completed + 1),
            ):
                if (isinstance(iteration, bool) or not isinstance(iteration, int)
                        or iteration > stop_limit):
                    raise ValueError("pending SEARCH iteration is outside the operator stop boundary")
        inflight = stored.get("proposer_inflight")
        if inflight is not None and inflight.get("iteration", completed + 1) > stop_limit:
            raise ValueError("proposer_inflight is outside the operator stop boundary")
        if saved_stop is None and (layout.freeze_dir / "manifest.json").exists():
            raise ValueError("cannot add an operator stop after freeze")

    return stop_limit, requested_stop


def _evaluate_baseline(
    layout, state, config, solver, backend, data_root, search_records, labels,
    baseline_source, *, workers: int,
) -> bool:
    """Finish or resume the canonical baseline before allowing proposals."""
    baseline_evaluation_attempts = 0
    max_iterations = int(config.search["max_iterations"])
    while True:
        base_metrics = evaluate_candidate(
            layout, candidate_id="baseline", candidate_source=baseline_source,
            records=search_records, labels=labels, data_root=data_root,
            config=config, solver=solver, backend=backend,
            workers=workers,
            progress_description=(
                f"SEARCH | baseline | iteration 0/{max_iterations}"
            ),
            fallback_solver_failures_to_no=(
                baseline_evaluation_attempts + 1
                >= evaluation_retry_limit(config)
                and solver_failure_fallback(config) == "no"
            ),
        )
        if base_metrics["completed"]:
            break

        checkpoint_search_state(layout, state)
        emit_event(layout, {
            "event_type": "search.baseline_pending",
            "completed_predictions": base_metrics.get("completed_predictions", 0),
            "records_total": base_metrics.get("records_total", len(search_records)),
            "parse_failures": base_metrics.get("parse_failures", 0),
            "infrastructure_failed": base_metrics["infrastructure_failed"],
            "public": False,
        })
        if base_metrics.get("candidate_invalid", 0):
            return False

        retryable = (
            base_metrics.get("parse_failures", 0)
            + base_metrics.get("infrastructure_failed", 0)
        )
        if not retryable:
            return False
        baseline_evaluation_attempts += 1
        retry_limit = evaluation_retry_limit(config)
        if baseline_evaluation_attempts >= retry_limit:
            return False
        sys.stderr.write(
            "SEARCH baseline incomplete; retrying missing predictions "
            f"attempt={baseline_evaluation_attempts + 1}/{retry_limit} "
            f"completed={base_metrics.get('completed_predictions', 0)}/"
            f"{base_metrics.get('records_total', len(search_records))}\n"
        )

    baseline_entry = {
        "candidate_id": "baseline",
        "source_sha256": sha256_bytes(baseline_source),
        "metrics": base_metrics["metrics"],
        "eligible": True,
        "rank": 1,
        "parent_id": None,
    }
    if not layout.candidate_dir("baseline").exists():
        search_candidates.persist_search_candidate(
            layout, candidate_id="baseline", candidate_source=baseline_source,
            metadata={"candidate_id": "baseline", "iteration": 0, "role": "baseline"},
            parent_id=None, validation_result=search_candidates.baseline_validation(),
            evaluation=base_metrics, config=config, baseline_source=baseline_source,
        )
    if not any(entry.get("candidate_id") == "baseline" for entry in state.candidates):
        state.candidates = [baseline_entry] + state.candidates
    state.baseline_evaluated = True
    state.ranking = rank_candidates(state.candidates)
    state.best = state.ranking[0] if state.ranking else None
    checkpoint_search_state(layout, state)
    emit_event(layout, {
        "event_type": "search.baseline_evaluated",
        "records": len(search_records), "public": True,
    })
    return True


def _attempt_proposal(
    layout, state, config, proposer, feedback, backend, search_records,
    proposer_identity,
):
    """Dispatch and validate one proposal, persisting its receipt before return.

    Unknown exceptions retain the dispatch marker. Known rejections charge one
    invalid attempt; known infrastructure failures charge their separate budget.
    This phase never chooses a stop reason or retries the proposer itself.
    """
    from .proposer import (
        ProposerFieldError, ProposerInfrastructureError, ProposerStop, next_proposer_attempt,
    )
    logical_iteration = state.completed_iterations + 1
    proposer_attempt = next_proposer_attempt(layout, logical_iteration)
    state.proposer_inflight = {"iteration": logical_iteration, "attempt": proposer_attempt}
    retry_ordinal = state.invalid_attempts + 1
    max_invalid_attempts = int(config.candidate["max_attempts"])
    emit_event(layout, {
        "event_type": "search.proposal_started",
        "iteration": logical_iteration, "attempt": proposer_attempt,
        "retry": retry_ordinal, "retry_limit": max_invalid_attempts,
        "public": False,
    })
    sys.stderr.write(
        f"SEARCH proposal started iteration={logical_iteration} attempt={proposer_attempt} "
        f"retry={retry_ordinal}/{max_invalid_attempts}\n"
    )
    if state.retry_context is not None:
        sys.stderr.write(
            f"SEARCH proposer retry iteration={logical_iteration} attempt={proposer_attempt} "
            "source=previous_rejected\n"
        )
    checkpoint_search_state(layout, state)
    try:
        proposal = proposer(state, feedback)
    except ProposerStop:
        proposal = None
    except ProposerFieldError:
        search_candidates.reject_proposal(
            layout, state, logical_iteration, proposer_attempt,
            failure_feedback("output_invalid", "proposer_output"),
        )
        return "rejected", None
    except ProposerInfrastructureError as exc:
        state.proposer_infra_failures += 1
        emit_event(layout, {
            "event_type": "search.proposer_infrastructure", "reason": _proposer_failure_reason(exc), "public": False,
        })
        # Persist the charge before a terminal receipt can clear the marker.
        checkpoint_search_state(layout, state)
        search_candidates.record_rejected_receipt(
            layout, logical_iteration, proposer_attempt,
            failure_feedback(_proposer_failure_reason(exc), "proposer"),
        )
        state.proposer_inflight = None
        checkpoint_search_state(layout, state)
        return "infrastructure", None
    if proposal is None:
        state.proposer_inflight = None
        checkpoint_search_state(layout, state)
        return "stopped", None

    candidate_source = proposal["source"]
    candidate_id = proposal.get("candidate_id") or f"cand{logical_iteration:03d}"
    parent_id = proposal.get("parent_id")
    metadata = proposal.get("metadata", {})
    duplicate = search_candidates.duplicate_candidate_feedback(state.candidates, candidate_id, candidate_source)
    if duplicate is not None:
        search_candidates.reject_proposal(layout, state, logical_iteration, proposer_attempt, duplicate)
        return "rejected", None

    validation = validate_candidate_layout(config, backend, candidate_source, search_records)
    if not validation.passed:
        search_candidates.reject_proposal(
            layout, state, logical_iteration, proposer_attempt,
            search_candidates.validation_feedback(validation), source=candidate_source,
        )
        return "rejected", None

    search_candidates.accept_proposal(
        layout, state, config=config, candidate_id=candidate_id,
        candidate_source=candidate_source, parent_id=parent_id, metadata=metadata,
        iteration=logical_iteration, attempt=proposer_attempt,
        proposer_identity=proposer_identity,
    )

    return "accepted", validation


def _proposer_failure_reason(exc: Exception) -> str:
    message = str(exc).lower()
    if "time bound" in message or "timed out" in message:
        return "timeout"
    if "exited" in message:
        return "proposer_exit"
    return "proposer_infrastructure"


def _finalize_checkpoint(layout, state) -> None:
    from .experience import clear_retry_candidate, read_run_status, update_run

    terminal_retry_context = None
    if state.stop_reason in {"proposal_invalid", "proposer_stop", "max_iterations", "patience", "operator_stop"}:
        terminal_retry_context = state.retry_context
        state.retry_context = None
    save_search_state(layout, state.to_dict())
    atomic_write_json(layout.ranking_json, {"ranking": state.ranking})
    state.pareto = ranked_pareto_frontier(state.ranking)
    atomic_write_json(layout.pareto_json, {"pareto": state.pareto})
    emit_event(layout, {
        "event_type": "search.finished", "stop_reason": state.stop_reason,
        "completed_iterations": state.completed_iterations,
        "ranking": [c["candidate_id"] for c in state.ranking], "public": True,
    })
    if state.stop_reason == "proposal_invalid":
        if read_run_status(layout) in {"prepared", "search_running", "search_resumable", "search_blocked"}:
            update_run(layout, status="search_blocked", stop_reason=state.stop_reason,
                       completed_iterations=state.completed_iterations)
        sys.stderr.write(
            f"SEARCH blocked iteration={state.completed_iterations + 1} "
            f"reason=proposal_invalid invalid_attempts={state.invalid_attempts}/"
            f"{load_checkpoint_config(layout).candidate['max_attempts']}\n"
        )
    if terminal_retry_context is not None:
        clear_retry_candidate(layout, terminal_retry_context)
