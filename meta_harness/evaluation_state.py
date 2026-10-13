"""Evaluation identity, validated progress checkpoints, and private ledger.

Only the evaluation owner calls the writing functions. Record workers return
in-memory outcomes and cannot publish checkpoints or ledger entries.
"""

from __future__ import annotations

import threading
from pathlib import Path

from .config import ProtocolConfig, canonical_sha256
from .experience import RunLayout, append_jsonl, atomic_write_json, read_json
from .metrics import new_metric_aggregate, validate_metric_aggregate

SEARCH_SCOPE = "SEARCH"
FINAL_SCOPE = "FINAL"
_EVALUATION_PROGRESS_SCHEMA = "evaluation_progress_v3"
_EVALUATION_LEDGER_LOCK = threading.Lock()
_COMPLETED_TRACE_KEYS = {
    "opaque_trace_id", "requested_sections", "selected_sections",
    "original_context_chars", "selected_context_chars", "omission",
    "duplication", "truncation", "parser_failure",
}


def evaluation_identity(
    layout: RunLayout,
    config: ProtocolConfig,
    scope: str,
    candidate_source_sha256: str,
) -> str:
    """Identity of the frozen evaluation contract for compatible-resume checks.

    Covers protocol/config hash, exact prepared split, candidate source, parser,
    and scope so that
    a completed logical evaluation is only ever reused when every frozen identity
    matches (BUILD_SPEC endnote 8 / plan 2.8). Scope separation guarantees a SEARCH
    completion can never satisfy a FINAL cache slot or vice versa.
    """
    identities = read_json(layout.identities_json)
    split_sha256 = identities.get("split_sha256")
    if not isinstance(split_sha256, str) or not split_sha256:
        raise ValueError("run identities missing split_sha256; refusing cache reuse")
    return canonical_sha256(
        {
            "protocol_hash": config.hash,
            "implementation_sha256": identities.get("implementation_sha256"),
            "parser_version": config.parser["version"],
            "split_schema": config.split["split_schema_version"],
            "split_sha256": split_sha256,
            "solver_identity": canonical_sha256(config.solver),
            "backend_identity": read_json(layout.config_dir / "backend.json"),
            "proposer_identity": canonical_sha256(config.proposer) if config.proposer else None,
            "candidate_source_sha256": candidate_source_sha256,
            "scope": scope,
        }
    )


def _validate_evaluation_progress(progress: dict, expected: dict) -> None:
    if not isinstance(progress, dict) or set(progress) != {
        "schema_version", "config_identity", "candidate_id",
        "candidate_source_sha256", "scope", "records_total", "completed",
        "aggregate",
    }:
        raise ValueError("evaluation progress has an invalid schema")
    for key, value in expected.items():
        if progress.get(key) != value:
            raise ValueError(f"evaluation progress {key} is incompatible")
    completed = progress["completed"]
    if not isinstance(completed, list):
        raise ValueError("evaluation progress completed entries must be a list")
    seen_positions: set[int] = set()
    for entry in completed:
        if not isinstance(entry, dict) or set(entry) != {
            "position", "request_hash", "context_chars", "request_bytes",
            "safe_trace", "completion_status",
        }:
            raise ValueError("evaluation progress contains an invalid completion")
        if entry["completion_status"] not in {"prediction", "completed_as_no_after_retries"}:
            raise ValueError("evaluation progress completion status is invalid")
        position = entry["position"]
        if (
            isinstance(position, bool)
            or not isinstance(position, int)
            or position < 0
            or position >= progress["records_total"]
            or position in seen_positions
        ):
            raise ValueError("evaluation progress completion position is invalid")
        seen_positions.add(position)
        request_hash = entry["request_hash"]
        if (
            not isinstance(request_hash, str)
            or len(request_hash) != 64
            or any(ch not in "0123456789abcdef" for ch in request_hash)
        ):
            raise ValueError("evaluation progress request hash is invalid")
        for key in ("context_chars", "request_bytes"):
            value = entry[key]
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"evaluation progress {key} is invalid")
        trace = entry["safe_trace"]
        if (
            not isinstance(trace, dict)
            or set(trace) != _COMPLETED_TRACE_KEYS
            or not isinstance(trace["opaque_trace_id"], str)
            or any(
                isinstance(trace[key], bool)
                or not isinstance(trace[key], int)
                or trace[key] < 0
                for key in _COMPLETED_TRACE_KEYS - {"opaque_trace_id"}
            )
            or trace["parser_failure"] != 0
        ):
            raise ValueError("evaluation progress safe trace is invalid")
    validate_metric_aggregate(progress["aggregate"])
    if progress["aggregate"]["records_total"] != len(completed):
        raise ValueError("evaluation progress aggregate does not match completions")


def load_evaluation_progress(
    layout: RunLayout,
    candidate_id: str,
    config: ProtocolConfig,
    scope: str,
    candidate_source_sha256: str,
    records_total: int,
    *,
    force_recompute: bool,
) -> tuple[Path, dict, dict[int, dict]]:
    """Load a compatible prediction-free aggregate checkpoint."""
    ident = evaluation_identity(layout, config, scope, candidate_source_sha256)
    path = layout.evaluation_progress_dir / f"{candidate_id}-{ident}.json"
    expected = {
        "schema_version": _EVALUATION_PROGRESS_SCHEMA,
        "config_identity": ident,
        "candidate_id": candidate_id,
        "candidate_source_sha256": candidate_source_sha256,
        "scope": scope,
        "records_total": records_total,
    }
    if force_recompute or not path.exists():
        progress = {**expected, "completed": [], "aggregate": new_metric_aggregate()}
        if force_recompute and path.exists():
            atomic_write_json(path, progress)
    else:
        try:
            progress = read_json(path)
        except (OSError, UnicodeError, ValueError) as exc:
            raise ValueError(f"evaluation progress is unreadable: {exc}") from exc
    _validate_evaluation_progress(progress, expected)
    by_position = {entry["position"]: entry for entry in progress["completed"]}
    return path, progress, by_position


def write_evaluation_progress(path: Path, progress: dict) -> None:
    progress["completed"] = sorted(
        progress["completed"], key=lambda entry: entry["position"]
    )
    expected = {
        key: progress[key]
        for key in (
            "schema_version", "config_identity", "candidate_id",
            "candidate_source_sha256", "scope", "records_total",
        )
    }
    _validate_evaluation_progress(progress, expected)
    atomic_write_json(path, progress)


def record_evaluation_ledger_entry(
    layout: RunLayout,
    *,
    candidate_id: str,
    request_hash: str,
    scope: str,
    config: ProtocolConfig,
    candidate_source_sha256: str,
    status: str = "completed",
) -> None:
    """Append a minimal durable private ledger entry.

    The private evaluation ledger records only the opaque request/cache identity
    and completion status required for safe resume (BUILD_SPEC endnote 8 / plan
    2.5). It never stores sample identities, raw provider responses, or record
    predictions. Resume uses a separate atomic aggregate checkpoint which also
    contains no record prediction.
    """
    with _EVALUATION_LEDGER_LOCK:
        append_jsonl(
            layout.evaluation_ledger,
            {
                "schema_version": "evaluation_v1",
                "scope": scope,
                "config_identity": evaluation_identity(
                    layout, config, scope, candidate_source_sha256
                ),
                "candidate_source_sha256": candidate_source_sha256,
                "candidate_id": candidate_id,
                "request_hash": request_hash,
                "status": status,
            },
        )
