"""Proposal receipts, rejected/pending sources, and completed SEARCH archives.

Receipt recovery and lifecycle writes stay together so every interrupted attempt
is reconciled once. The driver owns stopping decisions; only completed evaluations
advance the logical iteration and participate in ranking.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from .config import ProtocolConfig, sha256_bytes
from .evaluation import evaluate_candidate, evaluation_retry_limit, solver_failure_fallback
from .experience import RunLayout, atomic_write_json, emit_event, read_json, read_pending_source
from .ranking import improves_quality, rank_candidates
from .search_state import SearchState, bound_proposer_identity, checkpoint_search_state, save_search_state
from .validation import failure_feedback, validate_candidate_layout


def canonical_patch(parent_source: bytes, child_source: bytes) -> str:
    """A stable unified diff between parent and child harness source.

    Used for the `diff_from_parent.patch` proposer-safe artifact. Contains only
    candidate code text, never labels, identities, or private data.
    """
    import difflib

    parent = parent_source.decode("utf-8").splitlines(keepends=True)
    child = child_source.decode("utf-8").splitlines(keepends=True)
    diff = difflib.unified_diff(parent, child, fromfile="parent/harness.py", tofile="harness.py")
    return "".join(diff)


def _parent_source(layout: RunLayout, parent_id: str | None, baseline_source: bytes) -> bytes:
    if parent_id and parent_id != "baseline":
        p = layout.candidate_dir(parent_id) / "harness.py"
        if p.is_file():
            return p.read_bytes()
    return baseline_source


def persist_search_candidate(
    layout: RunLayout,
    *,
    candidate_id: str,
    candidate_source: bytes,
    metadata: dict,
    parent_id: str | None,
    validation_result,
    evaluation: dict,
    config: ProtocolConfig,
    baseline_source: bytes,
) -> None:
    sha = sha256_bytes(candidate_source)
    # The patch is diffed against the CHOSEN parent source (falling back to the
    # baseline only when the parent archive is unavailable), not always baseline.
    parent_source = _parent_source(layout, parent_id, baseline_source)
    diff = canonical_patch(parent_source, candidate_source)
    # Metadata is treated as untrusted proposer-supplied content: identity/audit
    # fields are authoritative here and never overwritten by the proposer.
    meta = dict(metadata or {})
    meta["candidate_id"] = candidate_id
    meta["parent_id"] = parent_id or "baseline"
    meta["source_sha256"] = sha
    meta["protocol_id"] = config.protocol_id
    meta["protocol_hash"] = config.hash
    meta["proposer_instruction_version"] = (config.proposer or {}).get("instruction_version")
    meta["schema_version"] = "candidate_metadata_v1"
    meta.setdefault("iteration", 0)
    meta.setdefault("proposer_attempt", 0)
    meta.setdefault("audit_timestamp", _proposal_timestamp())
    meta.setdefault("proposer_protocol", (config.proposer or {}).get("protocol"))
    meta.setdefault("proposer_identity", bound_proposer_identity(None, config))
    files = {
        "harness.py": candidate_source.decode("utf-8"),
        "metadata.json": json.dumps(meta, indent=2, ensure_ascii=False),
        "source.sha256": sha + "\n",
        "parent.txt": (parent_id or "") + "\n",
        "validation.json": json.dumps(validation_result.to_dict(), indent=2, ensure_ascii=False),
        "metrics.json": json.dumps(evaluation["metrics"], indent=2, ensure_ascii=False),
        "context_stats.json": json.dumps(evaluation["context_stats"], indent=2, ensure_ascii=False),
        "diff_from_parent.patch": diff,
    }
    traces = "\n".join(json.dumps(t, ensure_ascii=False) for t in evaluation["safe_traces"]) + "\n"
    files["proposer_safe_traces.jsonl"] = traces
    from .experience import persist_candidate

    persist_candidate(layout, candidate_id, files)


def _proposal_timestamp() -> str:
    import datetime

    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def accept_proposal(
    layout: RunLayout, state: SearchState, *, config: ProtocolConfig,
    candidate_id: str, candidate_source: bytes, parent_id: str | None,
    metadata: dict, iteration: int, attempt: int, proposer_identity: str | None,
) -> None:
    """Make one accepted receipt and its exact pending source durable.

    Source publication precedes the state checkpoint so evaluation can always
    resume this candidate. Receipt identity supplies authoritative audit fields.
    """
    from .experience import write_pending_candidate

    # Single authoritative receipt for this accepted proposal attempt.
    receipt_path = _record_accepted_receipt(
        layout, iteration, attempt, candidate_source, candidate_id, parent_id
    )

    # Provenance metadata: authoritative (proposer-supplied hypothesis fields
    # are kept but iteration/attempt/timestamp/proposer identity are set here
    # and never trusted from the proposer).
    receipt_attempt = read_json(receipt_path)["attempt"]
    enriched_meta = dict(metadata or {})
    enriched_meta.update({
        "candidate_id": candidate_id,
        "iteration": iteration,
        "proposer_attempt": receipt_attempt,
        "audit_timestamp": _proposal_timestamp(),
        "proposer_protocol": (config.proposer or {}).get("protocol"),
        "proposer_identity": proposer_identity,
    })

    # Persist pending source BEFORE evaluation so a crash resumes it.
    write_pending_candidate(
        layout, candidate_id, candidate_source, metadata=enriched_meta,
        parent_id=parent_id or "baseline",
    )
    state.pending = {
        "candidate_id": candidate_id,
        "source_sha256": sha256_bytes(candidate_source),
        "parent_id": parent_id or "baseline",
        "metadata": enriched_meta,
        "receipt": {
            "path": receipt_path.name,
            "iteration": iteration,
            "attempt": receipt_attempt,
        },
    }
    state.proposer_inflight = None
    checkpoint_search_state(layout, state)
    emit_event(layout, {"event_type": "search.proposal_accepted", "candidate_id": candidate_id})



def recover_pending_candidate(layout: RunLayout, state: SearchState) -> bytes | None:
    """Reconcile dispatch receipts, rejected attempts, and the exact pending source.

    State identity and completed archives must already have passed verification.
    Rejection receipts recover consumed retries; ambiguous dispatch stays blocked.
    """
    from .experience import load_retry_context, read_retry_source

    logical_iteration = state.completed_iterations + 1
    changed = False
    # A retry source is the write-ahead record for a completed proposer attempt.
    # If a crash occurs between that atomic write and the receipt, reconstruct the
    # same rejected attempt instead of dispatching the proposer again.
    if state.proposer_inflight is not None:
        marker = state.proposer_inflight
        if (not isinstance(marker, dict) or marker.get("iteration") != logical_iteration
                or isinstance(marker.get("attempt"), bool)
                or not isinstance(marker.get("attempt"), int)
                or marker["attempt"] < 0):
            raise ValueError("recovery failed: proposer dispatch marker is invalid")
        matching = [
            read_json(path)
            for path in layout.proposer_receipts_dir.glob("*.json")
            if path.name.startswith(f"iter{logical_iteration:02d}_attempt")
        ]
        matching = [
            receipt for receipt in matching
            if receipt.get("iteration") == logical_iteration
            and receipt.get("attempt") == marker["attempt"]
        ]
        if len(matching) > 1:
            raise ValueError("recovery failed: duplicate receipt for proposer dispatch")
        if matching:
            state.proposer_inflight = None
            changed = True
        else:
            retry_context = load_retry_context(
                layout, iteration=logical_iteration, attempt=marker["attempt"]
            )
            if retry_context is not None:
                feedback = retry_context["feedback"]
                record_rejected_receipt(
                    layout,
                    logical_iteration,
                    marker["attempt"],
                    feedback,
                    retry_context=retry_context,
                )
                state.retry_context = retry_context
                state.retry_feedback = feedback
                state.proposer_inflight = None
                changed = True

    invalid_receipts, accepted_receipts = _current_iteration_receipts(
        layout, logical_iteration
    )
    if len(invalid_receipts) < state.invalid_attempts:
        raise ValueError("recovery failed: durable invalid-attempt receipt missing")
    if len(invalid_receipts) > state.invalid_attempts:
        # The receipt is written before the counter checkpoint. If the process
        # dies between those writes, recover the charged attempt from the
        # authoritative durable receipt rather than granting an extra retry.
        state.invalid_attempts = len(invalid_receipts)
        changed = True
    if invalid_receipts and state.pending is None:
        recovered_feedback = _feedback_from_receipt(invalid_receipts[-1])
        if state.retry_feedback != recovered_feedback:
            state.retry_feedback = recovered_feedback
            changed = True
    if state.retry_context is not None:
        retry_source = read_retry_source(layout, state.retry_context)
        if sha256_bytes(retry_source) != state.retry_context.get("source_sha256"):
            raise ValueError("recovery failed: retry source hash mismatch")
        retry_attempt = state.retry_context.get("attempt")
        matching = [
            receipt for receipt in invalid_receipts
            if receipt.get("attempt") == retry_attempt
        ]
        if len(matching) != 1:
            raise ValueError("recovery failed: retry context lacks one rejected receipt")
        extra = matching[0].get("extra") or {}
        if extra.get("retry_source_sha256") != state.retry_context.get("source_sha256"):
            raise ValueError("recovery failed: retry receipt source hash mismatch")
        context_feedback = state.retry_context.get("feedback")
        if state.retry_feedback != context_feedback:
            state.retry_feedback = context_feedback
            changed = True
    pending = state.pending
    if pending is not None:
        cid = pending.get("candidate_id")
        receipt = _pending_receipt(layout, pending)
        bid = receipt.get("bid")
        if not isinstance(bid, dict) or bid.get("candidate_id") != cid:
            raise ValueError(f"recovery failed: accepted receipt does not belong to {cid!r}")
        if receipt.get("ok") is not True:
            extra = receipt.get("extra")
            if (not isinstance(extra, dict)
                    or extra.get("status") != "candidate_invalid"):
                raise ValueError(f"recovery failed: pending receipt for {cid!r} is not accepted")
            retry_context = load_retry_context(
                layout,
                iteration=receipt.get("iteration"),
                attempt=receipt.get("attempt"),
            )
            if retry_context is None or extra.get("retry_source_sha256") != retry_context.get("source_sha256"):
                raise ValueError(f"recovery failed: retry source missing for rejected {cid!r}")
            state.retry_context = retry_context
            state.retry_feedback = retry_context["feedback"]
            if not pending.get("candidate_invalid_accounted"):
                pending["candidate_invalid_accounted"] = True
                state.pending = pending
                changed = True
        elif not pending.get("candidate_invalid_accounted"):
            # A rejection can crash after writing its retry source but before
            # flipping the accepted receipt. The retry manifest is a durable
            # write-ahead record for that exact pending receipt, so complete the
            # rejection rather than evaluating/dispatching it again.
            retry_context = load_retry_context(
                layout,
                iteration=receipt.get("iteration"),
                attempt=receipt.get("attempt"),
            )
            if retry_context is not None:
                if retry_context.get("source_sha256") != pending.get("source_sha256"):
                    raise ValueError(f"recovery failed: retry source mismatch for pending {cid!r}")
                _mark_receipt_candidate_invalid(
                    layout,
                    cid,
                    retry_context["feedback"],
                    receipt=pending.get("receipt"),
                    retry_context=retry_context,
                )
                pending["candidate_invalid_accounted"] = True
                state.pending = pending
                state.retry_context = retry_context
                state.retry_feedback = retry_context["feedback"]
                changed = True
        recorded_sha = pending.get("source_sha256")
        pending_source = read_pending_source(layout, cid)
        if pending_source is None:
            # Pending source gone. If the candidate archive already exists with
            # a completed logical evaluation, the candidate was fully evaluated
            # before the checkpoint that cleared pending became durable: reconcile
            # by completing the pending record (no redispatch). Otherwise fail.
            if any(entry.get("candidate_id") == cid for entry in state.candidates):
                state.pending = None
                save_search_state(layout, state.to_dict())
                return None
            raise ValueError(f"recovery failed: pending candidate source missing for {cid!r}")
        if sha256_bytes(pending_source) != recorded_sha:
            raise ValueError(f"recovery failed: pending candidate source mismatch for {cid!r}")
        if changed:
            save_search_state(layout, state.to_dict())
        return pending_source
    if accepted_receipts:
        raise ValueError(
            "recovery failed: accepted receipt has no matching pending candidate"
        )
    if changed:
        save_search_state(layout, state.to_dict())
    return None


def _current_iteration_receipts(layout: RunLayout, iteration: int) -> tuple[list[dict], list[dict]]:
    """Return invalid and accepted receipts for the unfinished logical iteration."""
    invalid: list[dict] = []
    accepted: list[dict] = []
    for path in sorted(layout.proposer_receipts_dir.glob("*.json")):
        try:
            receipt = read_json(path)
        except (OSError, UnicodeError, ValueError) as exc:
            raise ValueError(f"recovery failed: proposer receipt unreadable: {path.name}") from exc
        if not isinstance(receipt, dict):
            raise ValueError(f"recovery failed: proposer receipt is not an object: {path.name}")
        if receipt.get("iteration") != iteration:
            continue
        if receipt.get("ok") is True:
            accepted.append(receipt)
            continue
        if receipt.get("ok") is not False:
            raise ValueError(f"recovery failed: proposer receipt has invalid status: {path.name}")
        extra = receipt.get("extra") or {}
        if receipt.get("error") == "proposer_infrastructure" or (
            isinstance(extra, dict) and extra.get("stage") == "proposer"
        ):
            continue
        invalid.append(receipt)
    invalid.sort(key=lambda receipt: receipt.get("attempt", -1))
    accepted.sort(key=lambda receipt: receipt.get("attempt", -1))
    return invalid, accepted


def _pending_receipt(layout: RunLayout, pending: dict) -> dict:
    reference = pending.get("receipt")
    if not isinstance(reference, dict):
        raise ValueError("recovery failed: pending candidate lacks an accepted receipt reference")
    name = reference.get("path")
    if not isinstance(name, str) or Path(name).name != name:
        raise ValueError("recovery failed: pending candidate has an invalid receipt reference")
    path = layout.proposer_receipts_dir / name
    if not path.is_file():
        raise ValueError("recovery failed: accepted receipt missing for pending candidate")
    receipt = read_json(path)
    if (not isinstance(receipt, dict)
            or receipt.get("iteration") != reference.get("iteration")
            or receipt.get("attempt") != reference.get("attempt")):
        raise ValueError("recovery failed: pending accepted receipt identity mismatch")
    return receipt


def reconcile_orphan_pending(layout: RunLayout, state: SearchState) -> None:
    """Remove stale pending dirs left over from a completed crash window."""
    if state.pending is None and layout.pending_dir.exists():
        import shutil

        for d in layout.pending_dir.iterdir():
            if d.is_dir():
                shutil.rmtree(d, ignore_errors=True)


def validation_feedback(validation) -> dict:
    report = validation.to_dict().get("static") or {}
    failed = next((s for s in report.get("stages", []) if not s.get("passed")), None)
    stage = failed.get("name") if isinstance(failed, dict) else "validation"
    # The validator's free text can contain candidate source or sample content.
    # Only the finite internal stage name is persisted and returned to the proposer.
    if not isinstance(stage, str) or stage not in {
        "compile", "forbidden_imports", "forbidden_api", "entrypoint",
        "static", "execute", "determinism", "validation",
    }:
        stage = "validation"
    if stage == "execute":
        code = getattr(validation, "execution_code", None)
        case = getattr(validation, "execution_case", None)
        if not isinstance(code, str) and isinstance(failed, dict):
            code = failed.get("code")
        if not isinstance(case, str) and isinstance(failed, dict):
            case = failed.get("case")
        if not isinstance(code, str):
            code = "candidate_execution_failed"
        return failure_feedback("output_invariant", stage, code=code, case=case)
    reason = ("candidate_runtime_invalid" if stage == "determinism" else "validation_static")
    return failure_feedback(reason, stage)


def _feedback_from_receipt(receipt: dict) -> dict:
    extra = receipt.get("extra") or {}
    reason = extra.get("reason")
    stage = extra.get("stage")
    if not isinstance(reason, str) or not isinstance(stage, str):
        # A missing diagnostic remains unknown; do not invent the cause.
        return failure_feedback("unknown", "unknown")
    code = extra.get("code")
    case = extra.get("case")
    return failure_feedback(
        reason,
        stage,
        code=code if isinstance(code, str) else None,
        case=case if isinstance(case, str) else None,
    )


def reject_proposal(
    layout: RunLayout, state: SearchState, iteration: int, attempt: int,
    feedback: dict, *, source: bytes | None = None,
) -> None:
    """Persist one rejection and charge its invalid-attempt budget exactly once.

    A rejected source is a write-ahead record: recovery can finish its receipt
    after a crash without redispatching. Field and duplicate failures retain the
    previous retry source because they did not produce a new validated layout.
    """
    from .experience import clear_retry_candidate, write_retry_candidate

    prior_retry_context = state.retry_context
    retry_context = None
    if source is not None:
        retry_context = write_retry_candidate(
            layout, iteration=iteration, attempt=attempt,
            source_bytes=source, feedback=feedback,
        )
    record_rejected_receipt(layout, iteration, attempt, feedback, retry_context=retry_context)
    state.proposer_inflight = None
    state.retry_feedback = feedback
    if source is not None:
        state.retry_context = retry_context
    state.invalid_attempts += 1
    checkpoint_search_state(layout, state)
    if source is not None and prior_retry_context is not None:
        clear_retry_candidate(layout, prior_retry_context)


def record_rejected_receipt(
    layout: RunLayout, iteration: int, attempt: int, feedback: dict,
    *, retry_context: dict | None = None,
) -> None:
    from .proposer import ProposalResult, write_proposer_receipt

    # Every attempt receives one durable, unique receipt; failures are never
    # silently swallowed.
    reason = feedback.get("reason", "unknown") if isinstance(feedback, dict) else "unknown"
    stage = feedback.get("stage", "unknown") if isinstance(feedback, dict) else "unknown"
    write_proposer_receipt(
        layout, iteration=iteration, attempt=attempt,
        result=ProposalResult(ok=False, error=reason),
        extra={
            "reason": reason,
            "stage": stage,
            "code": feedback.get("code") if isinstance(feedback, dict) else None,
            "case": feedback.get("case") if isinstance(feedback, dict) else None,
            "retry_source_sha256": (
                retry_context.get("source_sha256") if isinstance(retry_context, dict) else None
            ),
        },
    )
    emit_event(layout, {"event_type": "search.proposal_rejected", "iteration": iteration,
                        "attempt": attempt, "reason": reason, "stage": stage,
                        "code": feedback.get("code") if isinstance(feedback, dict) else None,
                        "case": feedback.get("case") if isinstance(feedback, dict) else None,
                        "public": False})
    suffix = "" if not isinstance(feedback, dict) or not feedback.get("code") else (
        f" code={feedback['code']}"
    )
    case = "" if not isinstance(feedback, dict) or not feedback.get("case") else (
        f" case={feedback['case']}"
    )
    sys.stderr.write(
        f"SEARCH proposal rejected iteration={iteration} attempt={attempt} "
        f"reason={reason} stage={stage}{suffix}{case}\n"
    )


def _record_accepted_receipt(layout, iteration, attempt, source_bytes, candidate_id, parent_id):
    from .proposer import Bid, ProposalResult, write_proposer_receipt

    bid = Bid(
        candidate_source=source_bytes, candidate_id=candidate_id, parent_id=parent_id,
        hypothesis="", expected_trade_off="", evidence_refs=[],
    )
    return write_proposer_receipt(
        layout, iteration=iteration,
        attempt=attempt,
        result=ProposalResult(ok=True, bid=bid),
    )


def _mark_receipt_candidate_invalid(
    layout, candidate_id: str, feedback: dict, *, receipt: dict,
    retry_context: dict | None = None,
) -> None:
    """Update the single accepted receipt for ``candidate_id`` to invalid status.

    Every logical proposer attempt has exactly one durable receipt. A candidate
    that passes layout validation but is later rejected as candidate-invalid at
    evaluation time updates that same receipt (same path, atomic overwrite) to
    reflect the correct status rather than creating a duplicate one. The accepted
    receipt is authoritative: a missing or mismatched receipt is an integrity
    failure, never an excuse to create or overwrite an unrelated receipt.
    """
    if not isinstance(feedback, dict):
        feedback = failure_feedback(
            "candidate_runtime_invalid",
            "evaluation",
            code="candidate_execution_failed",
        )

    # Both lifecycle callers have the exact pending receipt reference. Never
    # search for a different receipt merely because an identity check failed.
    if not isinstance(receipt, dict):
        raise ValueError("pending candidate has no valid accepted receipt reference")
    name = receipt.get("path")
    if not isinstance(name, str) or Path(name).name != name:
        raise ValueError("pending candidate has no valid accepted receipt reference")
    target = layout.proposer_receipts_dir / name
    if not target.is_file():
        raise ValueError(f"accepted receipt missing for candidate {candidate_id!r}")
    rec = read_json(target)
    if (rec.get("iteration") != receipt.get("iteration") or
            rec.get("attempt") != receipt.get("attempt")):
        raise ValueError(f"accepted receipt identity mismatch for candidate {candidate_id!r}")

    bid = rec.get("bid") if isinstance(rec, dict) else None
    if not isinstance(bid, dict) or bid.get("candidate_id") != candidate_id:
        raise ValueError(f"accepted receipt does not belong to candidate {candidate_id!r}")
    updated = dict(rec)
    updated["ok"] = False
    updated["error"] = "candidate_invalid"
    updated["extra"] = {
        **dict(rec.get("extra") or {}),
        "status": "candidate_invalid",
        "reason": feedback.get("reason"),
        "stage": feedback.get("stage"),
        "code": feedback.get("code"),
        "case": feedback.get("case"),
        "retry_source_sha256": (
            retry_context.get("source_sha256") if isinstance(retry_context, dict) else None
        ),
    }
    atomic_write_json(target, updated)


def duplicate_candidate_feedback(candidates, candidate_id, source_bytes) -> dict | None:
    sha = sha256_bytes(source_bytes)
    for c in candidates:
        if c.get("candidate_id") == candidate_id:
            return failure_feedback("candidate_duplicate", "candidate_id")
        if c.get("source_sha256") == sha:
            return failure_feedback("candidate_duplicate", "source_hash")
    return None


def _evaluate_pending_candidate(
    layout, state, config, solver, backend, data_root, search_records, labels,
    baseline_source, pending, *, candidate_source=None,
    validation=None, workers: int = 1,
    fallback_solver_failures_to_no: bool = False,
):
    """Evaluate (resuming any missing logical work) and finalize one candidate.

    Evaluate the current candidate's full membership, only dispatching logical
    evaluations not already completed in the ledger. Persist artifacts and
    update ranking/patience only when every record has a parsed prediction or
    the configured terminal ``no`` fallback; otherwise it remains resumable.
    """
    from .experience import clear_pending_candidate, write_retry_candidate

    candidate_id = pending["candidate_id"]
    if candidate_source is None:
        candidate_source = read_pending_source(layout, candidate_id)
    if candidate_source is None:
        raise ValueError(f"cannot resume candidate {candidate_id!r}: source unavailable")

    # A crash can occur after charging an evaluation-time rejection but before
    # its pending directory is removed.  Do not charge it twice on recovery.
    if pending.get("candidate_invalid_accounted"):
        state.pending = None
        checkpoint_search_state(layout, state)
        clear_pending_candidate(layout, candidate_id)
        return "candidate_invalid"

    # Persist a generic attempt count for diagnostics. It is deliberately not a
    # terminal budget: a still-incomplete iteration must remain resumable.
    pending["evaluation_attempts"] = int(pending.get("evaluation_attempts", 0)) + 1
    state.pending = pending
    checkpoint_search_state(layout, state)

    eval_res = evaluate_candidate(
        layout, candidate_id=candidate_id, candidate_source=candidate_source,
        records=search_records, labels=labels, data_root=data_root,
        config=config, solver=solver, backend=backend,
        workers=workers,
        progress_description=(
            f"SEARCH | {candidate_id} | iteration "
            f"{pending.get('metadata', {}).get('iteration', state.completed_iterations + 1)}"
            f"/{int(config.search['max_iterations'])}"
        ),
        fallback_solver_failures_to_no=fallback_solver_failures_to_no,
    )
    if validation is None:
        validation = validate_candidate_layout(config, backend, candidate_source, search_records)

    if eval_res.get("candidate_invalid", 0):
        # The candidate violated an invariant at evaluation time (candidate bug,
        # not infra). Reject it rather than keeping it pending forever: never
        # archive/rank it, update its receipt to invalid status, clear its pending
        # record, and return the status so the driver bounds invalid retries.
        feedback = eval_res.get("candidate_feedback")
        if not isinstance(feedback, dict):
            feedback = failure_feedback(
                "candidate_runtime_invalid",
                "evaluation",
                code="candidate_execution_failed",
            )
        prior_retry_context = state.retry_context
        receipt_ref = pending.get("receipt") or {}
        retry_context = write_retry_candidate(
            layout,
            iteration=receipt_ref.get("iteration"),
            attempt=receipt_ref.get("attempt"),
            source_bytes=candidate_source,
            feedback=feedback,
        )
        emit_event(layout, {
            "event_type": "search.candidate_rejected",
            "candidate_id": candidate_id,
            "reason": feedback["reason"],
            "stage": feedback["stage"],
            "code": feedback.get("code"),
            "case": feedback.get("case"),
            "public": False,
        })
        _mark_receipt_candidate_invalid(
            layout, candidate_id, feedback,
            receipt=pending.get("receipt"),
            retry_context=retry_context,
        )
        # Record the charge while retaining pending so recovery can distinguish
        # this crash window from an unprocessed candidate rejection.
        pending["candidate_invalid_accounted"] = True
        state.invalid_attempts += 1
        state.retry_feedback = feedback
        state.retry_context = retry_context
        state.pending = pending
        checkpoint_search_state(layout, state)
        state.pending = None
        checkpoint_search_state(layout, state)
        clear_pending_candidate(layout, candidate_id)
        if prior_retry_context is not None:
            from .experience import clear_retry_candidate

            clear_retry_candidate(layout, prior_retry_context)
        return "candidate_invalid"

    if not eval_res["completed"]:
        # Never compute/persist metrics, archive, or rank incomplete work. Keep
        # the exact completed-prediction count so operators can distinguish
        # progress from a stalled retry without exposing predictions.
        pending["completed_predictions"] = int(eval_res.get("completed_predictions", 0))
        pending["records_total"] = int(eval_res.get("records_total", len(search_records)))
        pending["parse_failures_last_attempt"] = int(eval_res.get("parse_failures", 0))
        pending["infrastructure_failures_last_attempt"] = int(
            eval_res.get("infrastructure_failed", 0)
        )
        state.pending = pending
        checkpoint_search_state(layout, state)
        return "pending"

    # Fully complete: persist artifacts, then record/rank.
    if not isinstance(eval_res.get("metrics"), dict):
        raise ValueError("completed candidate is missing final metrics")
    entry = {
        "candidate_id": candidate_id,
        "source_sha256": pending.get("source_sha256") or sha256_bytes(candidate_source),
        "metrics": eval_res["metrics"],
        "eligible": True,
        "parent_id": pending.get("parent_id"),
        "iteration": state.completed_iterations + 1,
    }
    if not layout.candidate_dir(candidate_id).exists():
        persist_search_candidate(
            layout, candidate_id=candidate_id, candidate_source=candidate_source,
            metadata=pending.get("metadata") or {"candidate_id": candidate_id},
            parent_id=pending.get("parent_id") or "baseline", validation_result=validation,
            evaluation=eval_res, config=config, baseline_source=baseline_source,
        )

    prior_retry_context = None
    if not any(entry.get("candidate_id") == candidate_id for entry in state.candidates):
        state.candidates.append(entry)
        state.completed_iterations += 1
        state.iteration = state.completed_iterations
        state.invalid_attempts = 0
        state.retry_feedback = None
        prior_retry_context = state.retry_context
        state.retry_context = None
        state.ranking = rank_candidates(state.candidates)
        if improves_quality(state.best, entry):
            state.patience = 0
            state.best = entry
        else:
            state.patience += 1

    # Make the pending-cleared checkpoint durable BEFORE removing the pending
    # directory, repairing the crash window where the directory is deleted before
    # the updated state checkpoint is durable. A crash between the two leaves an
    # orphan pending dir that recovery reconciles as completed.
    state.pending = None
    checkpoint_search_state(layout, state)
    clear_pending_candidate(layout, candidate_id)
    if prior_retry_context is not None:
        from .experience import clear_retry_candidate

        clear_retry_candidate(layout, prior_retry_context)
    return "completed"


def complete_pending_candidate(
    layout, state, config, solver, backend, data_root, search_records, labels,
    baseline_source, pending, *, candidate_source=None, validation=None,
    workers: int = 1,
):
    """Automatically retry missing predictions within one invocation's bound.

    Parser-valid predictions remain checkpointed. Solver failures stay missing,
    so only those records are dispatched again. On the final attempt, a
    configured fallback can complete those records as ``no``; sandbox failures
    remain pending.
    """
    retry_limit = evaluation_retry_limit(config)
    for invocation_attempt in range(1, retry_limit + 1):
        status = _evaluate_pending_candidate(
            layout, state, config, solver, backend, data_root, search_records,
            labels, baseline_source, pending, candidate_source=candidate_source,
            validation=validation, workers=workers,
            fallback_solver_failures_to_no=(
                invocation_attempt == retry_limit
                and solver_failure_fallback(config) == "no"
            ),
        )
        if status != "pending":
            return status

        pending = state.pending
        if invocation_attempt >= retry_limit:
            return "pending"
        emit_event(layout, {
            "event_type": "search.candidate_evaluation_retry",
            "candidate_id": pending.get("candidate_id"),
            "attempt": invocation_attempt + 1,
            "attempt_limit": retry_limit,
            "completed_predictions": pending.get("completed_predictions"),
            "records_total": pending.get("records_total"),
            "parse_failures": pending.get("parse_failures_last_attempt"),
            "infrastructure_failed": pending.get("infrastructure_failures_last_attempt"),
            "public": False,
        })
        sys.stderr.write(
            "SEARCH candidate incomplete; retrying missing predictions "
            f"candidate={pending.get('candidate_id')} "
            f"attempt={invocation_attempt + 1}/{retry_limit} "
            f"completed={pending.get('completed_predictions')}/"
            f"{pending.get('records_total')}\n"
        )

    return "pending"


def baseline_validation():
    """Archive the canonical baseline after its validated full evaluation."""
    from .sandbox import CandidateValidationResult, ValidationReport

    report = ValidationReport()
    report.add("static", True)
    report.add("execute", True)
    report.add("determinism", True)
    return CandidateValidationResult(report=report)
