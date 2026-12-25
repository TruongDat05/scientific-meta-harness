"""Shared SEARCH/FINAL candidate evaluation and bounded worker scheduling.

Workers reconstruct requests and return compact outcomes. The calling thread
alone publishes prediction-free checkpoints and ledger entries. Retry limits are
shared, while each stage decides when to retry and permit terminal fallback.
"""

from __future__ import annotations

import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue

from tqdm import tqdm

from . import evaluation_state
from .config import ProtocolConfig, canonical_sha256, sha256_bytes
from .data import resolve_image_bytes, stored_record_to_candidate_input
from .evaluation_state import SEARCH_SCOPE
from .experience import RunLayout, read_json, validate_artifact_id
from .metrics import add_metric_record, classify_structural, evaluate_aggregate, opaque_trace_id, parse_answer
from .sandbox import run_candidate_single
from .solver import bind_solver_identity, build_request
from .validation import failure_feedback


def _classify_execution_failure(result) -> str:
    """Classify a sandbox execution failure as candidate-invalid or infrastructure.

    A genuine environment failure (timeout or launch failure) stays resumable.
    Candidate input/output size violations and input-specific
    runtime/protocol failure that is caused by the candidate code (nonzero exit in
    the sandbox, invalid output, or an output invariant violation) is a candidate
    bug and must be classified candidate-invalid so it is bounded and rejected
    rather than kept pending forever.
    """
    if result.timed_out:
        return "infrastructure"
    error = str(result.error or "")
    low = error.lower()
    if "timed out" in low:
        return "infrastructure"
    if "launch failed" in low or "could not be started" in low:
        return "infrastructure"
    if "size bound" in low or "exceeded size" in low or "input exceeded" in low:
        # output/input bound tripped by the candidate's own behavior
        return "candidate_invalid"
    if result.ok or result.output is not None:
        return "infrastructure"
    return "candidate_invalid"


def _evaluate_record(
    position: int,
    record: dict,
    saved: dict | None,
    *,
    candidate_id: str,
    candidate_path: Path,
    config: ProtocolConfig,
    backend,
    solver,
    data_root: Path,
    labels: dict,
    seed_key: bytes,
    fallback_solver_failures_to_no: bool,
    retry_fallback_assignments: bool,
) -> dict:
    """Reconstruct, verify, and evaluate one record without writing artifacts.

    Return only the sizes, safe diagnostics, and in-memory metric contribution
    needed by the checkpoint owner. Raw requests and answers leave worker memory
    when this function returns.
    """
    recovering = bool(retry_fallback_assignments and saved is not None
                      and saved["completion_status"] == "completed_as_no_after_retries")
    ci = stored_record_to_candidate_input(record)
    sample_id = record["sample_id"]
    result = run_candidate_single(backend, ci, candidate_path, config)
    if not result.ok or result.output is None:
        if saved is not None:
            raise ValueError(
                "completed evaluation request cannot be reconstructed; "
                "refusing incompatible resume"
            )
        category = _classify_execution_failure(result)
        feedback = None
        if category == "candidate_invalid":
            code = result.error_code or "candidate_execution_failed"
            case = result.error_case or (
                f"{ci.claim_type}_{'single' if ci.is_single_evidence else 'dual'}"
            )
            feedback = failure_feedback(
                "output_invariant" if result.error_code else "candidate_runtime_invalid",
                "evaluation", code=code, case=case,
            )
        return {
            "position": position, "kind": category, "feedback": feedback,
            "request_hash": ("invalid-" if category == "candidate_invalid" else "infra-") + str(position),
            "context_chars": 0, "request_bytes": 0,
            "trace": {
                "opaque_trace_id": opaque_trace_id(
                    seed_key, f"{candidate_id}:{sample_id}"
                ),
                "category": category,
            },
        }

    image_bytes = tuple(resolve_image_bytes(data_root, image) for image in record["images"])
    built = build_request(
        result.output.user_text, image_bytes, config,
        message_plan=result.output.message_plan, captions=ci.captions,
        candidate_input=ci, context_text=result.output.context_text,
    )
    request_hash = built.request_hash
    trace = {
        "opaque_trace_id": opaque_trace_id(
            seed_key, f"{candidate_id}:{sample_id}"
        ),
        **classify_structural(result.output, ci, parser_failed=False),
    }
    if saved is not None:
        if (
            saved["request_hash"] != request_hash
            or saved["context_chars"] != len(result.output.context_text)
            or saved["request_bytes"] != built.serialized_bytes_len
            or saved["safe_trace"] != trace
        ):
            raise ValueError(
                "completed evaluation request disagrees with durable progress"
            )
        if not recovering:
            return {
                "position": position, "kind": "saved",
                "context_chars": saved["context_chars"],
                "request_bytes": saved["request_bytes"], "trace": trace,
            }

    response = solver.complete(
        built.messages, payload=built.serialized, request_hash=built.request_hash
    )
    if response is None:
        raise ValueError("missing solver response for an incomplete record")
    prediction = None if not response.ok else parse_answer(response.text)["prediction"]
    if recovering and prediction is None:
        return {"position": position, "kind": "fallback_retry_failed", "request_hash": request_hash,
                "context_chars": saved["context_chars"], "request_bytes": saved["request_bytes"],
                "trace": saved["safe_trace"]}
    used_fallback_no = prediction is None and fallback_solver_failures_to_no
    if used_fallback_no:
        prediction = "no"
    metric_record = {
        "label": labels[sample_id]["label"],
        "claim_type": labels[sample_id]["claim_type"],
        "prediction": prediction,
        "context_chars": len(result.output.context_text),
        "request_bytes": built.serialized_bytes_len,
    }
    trace["parser_failure"] = int(prediction is None)
    if prediction is not None:
        kind = "completed"
    elif response.ok:
        kind = "parse_failed"
    else:
        kind = "infrastructure"
    return {
        "position": position, "kind": kind, "request_hash": request_hash,
        "context_chars": metric_record["context_chars"],
        "request_bytes": metric_record["request_bytes"], "trace": trace,
        "metric_record": metric_record,
        "replaces_fallback": recovering,
        "completion_status": "completed_as_no_after_retries" if used_fallback_no else "prediction",
        "ledger_status": (
            "completed_after_fallback_retry" if recovering else
            "completed_as_no_after_retries" if used_fallback_no else kind
        ),
    }


def evaluate_candidate(
    layout: RunLayout,
    *,
    candidate_id: str,
    candidate_source: bytes,
    records: list[dict],
    labels: dict,
    data_root: Path,
    config: ProtocolConfig,
    solver,
    backend,
    scope: str = SEARCH_SCOPE,
    force_recompute: bool = False,
    progress_description: str | None = None,
    workers: int = 1,
    fallback_solver_failures_to_no: bool = False,
    retry_fallback_assignments: bool = False,
    stop_event: threading.Event | None = None,
) -> dict:
    """Evaluate one candidate over the full ordered membership.

    A durable completion normally means a parser-valid prediction. Parse
    failures remain absent from the checkpoint and are therefore the only
    records dispatched on retry. When ``fallback_solver_failures_to_no`` is
    set, an invalid model output or failed solver response is durably scored as
    ``no`` instead. Metrics and context statistics are returned only after
    every record is complete.
    """
    validate_artifact_id(candidate_id, kind="candidate_id")
    if retry_fallback_assignments and not scope.startswith("FINAL:"):
        raise ValueError("terminal fallback recovery is permitted only for a FINAL target")
    if force_recompute and scope == SEARCH_SCOPE and layout.search_state_json.exists():
        raise ValueError("cannot recompute a durable SEARCH checkpoint")
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError("workers must be a positive integer")
    bind_solver_identity(layout, solver)
    candidate_source_sha256 = sha256_bytes(candidate_source)
    progress_path, progress, completed = evaluation_state.load_evaluation_progress(
        layout, candidate_id, config, scope, candidate_source_sha256,
        len(records), force_recompute=force_recompute,
    )
    infrastructure_failed = 0
    parse_failures = 0
    candidate_invalid = 0
    candidate_feedback = None
    candidate_feedback_position = None
    fallback_retry_attempted = 0
    fallback_retry_recovered = 0
    context_chars: list[int | None] = [None] * len(records)
    request_bytes: list[int | None] = [None] * len(records)
    safe_traces: list[dict | None] = [None] * len(records)
    # The split hash is private to the trusted run filesystem and makes trace
    # identifiers opaque without embedding a public, reusable HMAC key.
    split_sha256 = read_json(layout.identities_json).get("split_sha256")
    if not isinstance(split_sha256, str) or len(split_sha256) != 64:
        raise ValueError("run identities contain an invalid split_sha256")
    seed_key = bytes.fromhex(split_sha256)
    with tempfile.TemporaryDirectory(prefix="mh-eval-src-") as directory:
        candidate_path = Path(directory) / config.candidate["source_file"]
        candidate_path.write_bytes(candidate_source)
        started_at = time.monotonic()
        processed_this_invocation = 0
        initial_completed = len(completed)
        non_tty = not sys.stderr.isatty()
        # Operator progress goes to stderr; JSON stdout and checkpoints stay clean.
        progress_bar = tqdm(
            desc=progress_description or f"{scope} | candidate {candidate_id}",
            total=len(records), initial=len(completed), unit="sample",
            dynamic_ncols=True, file=sys.stderr, disable=non_tty,
        )
        stop_event = stop_event or threading.Event()
        last_reported_bucket = initial_completed * 10 // max(1, len(records))
        if non_tty:
            sys.stderr.write(
                f"{scope} evaluation candidate={candidate_id} processed={initial_completed}/{len(records)} completed={initial_completed} resume_offset={initial_completed}\n"
            )

        def advance_progress() -> None:
            nonlocal processed_this_invocation, last_reported_bucket
            processed_this_invocation += 1
            progress_bar.update(1)
            seconds_per_sample = (time.monotonic() - started_at) / processed_this_invocation
            progress_bar.set_postfix_str(f"sample={seconds_per_sample:.2f}s", refresh=False)
            if non_tty:
                done = initial_completed + processed_this_invocation
                bucket = done * 10 // max(1, len(records))
                if bucket > last_reported_bucket or done == len(records):
                    last_reported_bucket = bucket
                    elapsed = int(time.monotonic() - started_at)
                    remaining = int(seconds_per_sample * max(0, len(records) - done))
                    sys.stderr.write(
                        f"{scope} evaluation candidate={candidate_id} processed={done}/{len(records)} completed={len(completed)} elapsed={elapsed}s eta={remaining}s\n"
                    )

        def checkpoint_outcome(outcome: dict) -> None:
            nonlocal infrastructure_failed, parse_failures, candidate_invalid
            nonlocal candidate_feedback, candidate_feedback_position
            nonlocal fallback_retry_attempted, fallback_retry_recovered
            position = outcome["position"]
            context_chars[position] = outcome["context_chars"]
            request_bytes[position] = outcome["request_bytes"]
            safe_traces[position] = outcome["trace"]
            kind = outcome["kind"]
            if kind == "saved":
                return
            if kind == "fallback_retry_failed":
                fallback_retry_attempted += 1
            elif kind in ("candidate_invalid", "infrastructure") and "metric_record" not in outcome:
                if kind == "candidate_invalid":
                    candidate_invalid += 1
                    if (
                        outcome["feedback"] is not None
                        and (
                            candidate_feedback_position is None
                            or position < candidate_feedback_position
                        )
                    ):
                        candidate_feedback = outcome["feedback"]
                        candidate_feedback_position = position
                else:
                    infrastructure_failed += 1
            elif kind == "completed":
                if outcome["replaces_fallback"]:
                    saved = completed[position]
                    record = records[position]
                    add_metric_record(progress["aggregate"], {
                        **labels[record["sample_id"]], "prediction": "no",
                        "context_chars": saved["context_chars"],
                    }, config, weight=-1)
                    progress["completed"] = [entry for entry in progress["completed"] if entry["position"] != position]
                    fallback_retry_attempted += 1
                    fallback_retry_recovered += 1
                add_metric_record(progress["aggregate"], outcome["metric_record"], config)
                entry = {
                    "position": position,
                    "request_hash": outcome["request_hash"],
                    "context_chars": outcome["context_chars"],
                    "request_bytes": outcome["request_bytes"],
                    "safe_trace": outcome["trace"],
                    "completion_status": outcome["completion_status"],
                }
                progress["completed"].append(entry)
                completed[position] = entry
                evaluation_state.write_evaluation_progress(progress_path, progress)
            else:
                if kind == "parse_failed":
                    parse_failures += 1
                else:
                    infrastructure_failed += 1
            status = outcome.get("ledger_status", kind)
            if status == "infrastructure":
                status = "infrastructure_failed"
            # A completion is checkpointed before its ledger entry. Recovery trusts
            # the atomic checkpoint if a crash interrupts these two writes.
            evaluation_state.record_evaluation_ledger_entry(
                layout, candidate_id=candidate_id, request_hash=outcome["request_hash"],
                scope=scope, config=config, candidate_source_sha256=candidate_source_sha256,
                status=status,
            )
            advance_progress()

        executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="mh-eval")
        completion_queue = Queue()
        scheduler_lock = threading.Lock()
        scheduler = {"next": 0, "scheduled": 0, "processed": 0, "halted": False}

        def schedule_next() -> bool:
            with scheduler_lock:
                if (
                    scheduler["halted"] or stop_event.is_set()
                    or scheduler["next"] >= len(records)
                ):
                    return False
                position = scheduler["next"]
                scheduler["next"] += 1
                scheduler["scheduled"] += 1
            future = executor.submit(
                _evaluate_record, position, records[position], completed.get(position),
                candidate_id=candidate_id, candidate_path=candidate_path, config=config,
                backend=backend, solver=solver, data_root=data_root, labels=labels,
                seed_key=seed_key, fallback_solver_failures_to_no=fallback_solver_failures_to_no,
                retry_fallback_assignments=retry_fallback_assignments,
            )

            def completed_future(done):
                if workers > 1 and done.exception() is None:
                    schedule_next()
                completion_queue.put(done)

            future.add_done_callback(completed_future)
            return True

        try:
            try:
                for _ in range(min(workers, len(records))):
                    schedule_next()
                while True:
                    with scheduler_lock:
                        if scheduler["processed"] == scheduler["scheduled"]:
                            break
                    future = completion_queue.get()
                    outcome = future.result()
                    checkpoint_outcome(outcome)
                    with scheduler_lock:
                        scheduler["processed"] += 1
                    # Preserve checkpoint-before-dispatch for the one-worker path.
                    if workers == 1:
                        schedule_next()
            except BaseException:
                with scheduler_lock:
                    scheduler["halted"] = True
                raise
            finally:
                with scheduler_lock:
                    scheduler["halted"] = True
                executor.shutdown(wait=True)

            completed_predictions = len(completed)
            fully_complete = (
                completed_predictions == len(records)
                and candidate_invalid == 0
            )
            metrics = None
            context_stats = None
            fallback_assignments = sum(entry["completion_status"] == "completed_as_no_after_retries"
                                       for entry in completed.values())
            if fully_complete:
                metrics = evaluate_aggregate(
                    progress["aggregate"],
                    context_chars=[value for value in context_chars if value is not None],
                    request_bytes=[value for value in request_bytes if value is not None],
                )
                metrics["scope"] = scope
                metrics["candidate_id"] = candidate_id
                metrics["completed"] = True
                metrics["infrastructure_failed"] = 0
                metrics["candidate_invalid"] = 0
                metrics["records_total"] = len(records)
                metrics["completed_as_no_after_retries"] = fallback_assignments
                metrics["model_predictions"] = completed_predictions - fallback_assignments
                metrics["model_parse_coverage"] = metrics["model_predictions"] / len(records) if records else 0.0
                context_stats = metrics["context_stats"]
            return {
                "metrics": metrics,
                "context_stats": context_stats,
                "safe_traces": [trace for trace in safe_traces if trace is not None],
                "infrastructure_failed": infrastructure_failed,
                "parse_failures": parse_failures,
                "candidate_invalid": candidate_invalid,
                "candidate_feedback": candidate_feedback,
                "completed_predictions": completed_predictions,
                "records_total": len(records),
                "completed": fully_complete,
                "completed_as_no_after_retries": fallback_assignments,
                "model_predictions": completed_predictions - fallback_assignments,
                "fallback_retry_attempted": fallback_retry_attempted,
                "fallback_retry_recovered": fallback_retry_recovered,
                "checkpoint_sha256": canonical_sha256(progress),
            }
        finally:
            progress_bar.close()


def evaluation_retry_limit(config: ProtocolConfig) -> int:
    """Return the bounded retry count for one SEARCH invocation."""
    value = config.search.get(
        "max_evaluation_attempts_per_invocation",
        config.candidate["max_attempts"],
    )
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(
            "search.max_evaluation_attempts_per_invocation must be a positive integer"
        )
    return value


def solver_failure_fallback(config: ProtocolConfig) -> str | None:
    """Return the terminal SEARCH action for exhausted solver failures."""
    value = config.search.get("solver_failure_after_retries")
    if value not in (None, "no"):
        raise ValueError("search.solver_failure_after_retries must be 'no' when set")
    return value
