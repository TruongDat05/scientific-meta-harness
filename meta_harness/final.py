"""Immutable winner freeze and separately authorized paired FINAL evaluation.

The baseline is frozen separately from the selected top K eligible SEARCH candidates.
Freeze happens without reading or materializing FINAL. FINAL requires a separate
explicit authorization and never mutates SEARCH state.
"""

from __future__ import annotations

import shutil
import os
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path

from .config import LiveAuthorization, ProtocolConfig, ProtocolError, canonical_sha256, sha256_bytes
from .data_workflow import final_target_specs, verify_external_dataset_identity
from .experience import RunLayout, atomic_write_json, read_json, read_run_status, update_run, validate_artifact_id
from .evaluation import (
    evaluate_candidate,
    evaluation_retry_limit,
    solver_failure_fallback,
)
from .evaluation_state import FINAL_SCOPE, load_evaluation_progress
from .ranking import rank_candidates
from .solver import bind_solver_identity

VALID_TERMINAL_REASONS = ("max_iterations", "patience", "operator_stop")


def _baseline_meta(layout: RunLayout, search_state: dict | None = None) -> dict:
    """Return the baseline identity from the immutable SEARCH archive."""
    source = layout.candidate_dir("baseline") / "harness.py"
    source_hash_file = layout.candidate_dir("baseline") / "source.sha256"
    if not source.is_file() or not source_hash_file.is_file():
        raise ProtocolError("cannot freeze: archived SEARCH baseline is missing")
    source_sha256 = sha256_bytes(source.read_bytes())
    if source_hash_file.read_text(encoding="utf-8").strip() != source_sha256:
        raise ProtocolError("cannot freeze: archived SEARCH baseline hash file mismatch")
    try:
        prepared_sha256 = read_json(layout.identities_json)["canonical_baseline_sha256"]
    except (OSError, UnicodeError, ValueError, KeyError, TypeError) as exc:
        raise ProtocolError("cannot freeze: prepared baseline identity is missing") from exc
    if source_sha256 != prepared_sha256:
        raise ProtocolError("cannot freeze: archived baseline disagrees with prepared identity")
    if search_state is not None:
        baseline_entries = [
            entry for entry in search_state.get("candidates", [])
            if entry.get("candidate_id") == "baseline"
        ]
        if (search_state.get("baseline_evaluated") is not True
                or len(baseline_entries) != 1
                or baseline_entries[0].get("eligible") is not True
                or baseline_entries[0].get("source_sha256") != source_sha256):
            raise ProtocolError(
                "cannot freeze: archived baseline is not the completed SEARCH baseline"
            )
    return {
        "candidate_id": "baseline",
        "source_sha256": source_sha256,
        "rank": None,
        "role": "baseline",
    }


def freeze_winners(
    layout: RunLayout, config: ProtocolConfig, *, top_k: int | None = None,
) -> dict:
    """Freeze the top K eligible SEARCH candidates plus baseline, immutably.

    The authoritative path derives winners from the integrity-sealed terminal
    SEARCH checkpoint (search-state.json plus verified candidate archives), so
    freeze never trusts a caller-supplied ordering. All prepared identities are
    verified before writing; no FINAL evaluation is dispatched here.
    """
    if top_k is None:
        top_k = int(config.final["frozen_count"])
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ProtocolError("top k must be a positive integer")
    verify_external_dataset_identity(layout, config)
    search_state, problems = terminal_search_state(layout, config)
    if search_state is None or problems:
        raise ProtocolError(f"cannot freeze from sealed SEARCH state: {problems}")
    # terminal_search_state has verified the archive and canonical order. Work
    # from copies so assigning ranks cannot mutate the sealed SEARCH snapshot.
    ranking = rank_candidates([dict(entry) for entry in search_state["candidates"]])
    non_baseline = [
        c
        for c in ranking
        if c["candidate_id"] != "baseline" and c.get("eligible") is True
    ]
    top = non_baseline[:top_k]
    if len(top) < top_k:
        raise ProtocolError(
            f"cannot freeze: only {len(top)} eligible SEARCH candidates, "
            f"need {top_k}"
        )
    if (layout.freeze_dir / "manifest.json").exists():
        raise ProtocolError("freeze already exists; refusing to overwrite")
    if list(layout.final_dir.glob("*/results.json")):
        raise ProtocolError("FINAL already materialized; refusing to re-freeze")

    if layout.freeze_dir.exists() and any(layout.freeze_dir.iterdir()):
        raise ProtocolError("partial freeze exists; refusing to overwrite")

    freeze_entries = []
    for c in top:
        try:
            cid = validate_artifact_id(c["candidate_id"], kind="candidate_id")
        except (KeyError, ValueError) as exc:
            raise ProtocolError(f"cannot freeze invalid candidate identity: {exc}") from exc
        src = layout.candidate_dir(cid) / "harness.py"
        if not src.is_file():
            raise ProtocolError(f"cannot freeze {cid}: candidate source missing")
        actual_source_sha256 = sha256_bytes(src.read_bytes())
        if actual_source_sha256 != c["source_sha256"]:
            raise ProtocolError(f"cannot freeze {cid}: SEARCH source hash mismatch")
        entry = {
            "candidate_id": cid,
            "rank": c.get("rank"),
            "source_sha256": c["source_sha256"],
            "search_metrics": {
                "macro_f1": c["metrics"]["macro_f1"],
                "accuracy": c["metrics"]["accuracy"],
            },
        }
        freeze_entries.append(entry)

    baseline = _baseline_meta(layout, search_state)

    manifest = {
        "schema_version": "freeze_v1",
        "protocol_id": config.protocol_id,
        "protocol_hash": config.hash,
        "implementation_sha256": read_json(layout.identities_json)["implementation_sha256"],
        "split_sha256": read_json(layout.identities_json)["split_sha256"],
        "backend_sha256": read_json(layout.config_dir / "backend.json")["backend_sha256"],
        "search_state_digest": _search_state_digest(layout),
        "freeze_manifest_sha256": None,
        "baseline": baseline,
        "frozen": freeze_entries,
        "top_k": top_k,
        "search_stop": {
            "stop_reason": search_state.get("stop_reason"),
            "stop_after_iterations": search_state.get("stop_after_iterations"),
            "completed_iterations": search_state.get("completed_iterations"),
        },
        "note": "frozen before any FINAL materialization; immutable and fail-closed if modified",
    }
    manifest["freeze_manifest_sha256"] = _freeze_manifest_digest(manifest)
    with tempfile.TemporaryDirectory(prefix=".freeze-", dir=layout.root) as directory:
        staged = Path(directory) / "freeze"
        for entry in [baseline, *freeze_entries]:
            cid = entry["candidate_id"]
            (staged / cid).mkdir(parents=True)
            shutil.copy2(layout.candidate_dir(cid) / "harness.py", staged / cid / "harness.py")
        atomic_write_json(staged / "manifest.json", manifest)
        os.replace(staged, layout.freeze_dir)
    if read_run_status(layout).startswith("search_") or read_run_status(layout) == "prepared":
        update_run(layout, status="frozen")
    return manifest


def verify_freeze(layout: RunLayout, config: ProtocolConfig) -> list[str]:
    """Return integrity problems (empty if the freeze is valid and immutable)."""
    problems = []
    manifest_path = layout.freeze_dir / "manifest.json"
    if not manifest_path.exists():
        return ["freeze manifest missing"]
    try:
        manifest = read_json(manifest_path)
    except Exception as exc:  # noqa: BLE001
        return [f"freeze manifest unreadable: {exc}"]
    if manifest.get("schema_version") != "freeze_v1":
        problems.append("freeze schema mismatch")
    if manifest.get("protocol_id") != config.protocol_id:
        problems.append("freeze protocol id mismatch")
    if manifest.get("protocol_hash") != config.hash:
        problems.append("freeze protocol hash mismatch")
    identities = read_json(layout.identities_json)
    for key in ("implementation_sha256", "split_sha256"):
        if manifest.get(key) != identities.get(key):
            problems.append(f"freeze {key} mismatch")
    backend_path = layout.config_dir / "backend.json"
    if (not backend_path.exists() or manifest.get("backend_sha256") !=
            read_json(backend_path).get("backend_sha256")):
        problems.append("freeze backend identity mismatch")
    if manifest.get("freeze_manifest_sha256") != _freeze_manifest_digest(manifest):
        problems.append("freeze manifest hash mismatch")
    # The freeze must bind the exact SEARCH state snapshot: if any SEARCH
    # artifact (state, ranking, pareto, or any candidate file) changed after the
    # freeze was written, resume/verify fails closed.
    stored_digest = manifest.get("search_state_digest")
    if not isinstance(stored_digest, str) or len(stored_digest) != 64:
        problems.append("freeze missing SEARCH state digest binding")
    elif _search_state_digest(layout) != stored_digest:
        problems.append("SEARCH state/artifacts changed since freeze")
    top_k = manifest.get("top_k", int(config.final["frozen_count"]))
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        problems.append("invalid freeze top k")
    frozen = manifest.get("frozen")
    if not isinstance(frozen, list) or len(frozen) != top_k:
        problems.append("unexpected frozen candidate count")
        frozen = frozen if isinstance(frozen, list) else []
    if manifest.get("search_stop") is not None:
        from .search_state import load_search_state

        try:
            stored = load_search_state(layout) or {}
            expected_stop = {key: stored.get(key) for key in (
                "stop_reason", "stop_after_iterations", "completed_iterations"
            )}
            if manifest["search_stop"] != expected_stop:
                problems.append("freeze SEARCH stop decision mismatch")
        except (OSError, UnicodeError, ValueError, TypeError) as exc:
            problems.append(f"freeze SEARCH checkpoint invalid: {exc}")
    ids = [
        entry.get("candidate_id")
        for entry in frozen
        if isinstance(entry, dict) and isinstance(entry.get("candidate_id"), str)
    ]
    if len(ids) != len(frozen) or len(ids) != len(set(ids)) or "baseline" in ids:
        problems.append("duplicate or invalid frozen candidate ids")
    baseline_manifest = manifest.get("baseline")
    expected = baseline_manifest.get("source_sha256") if isinstance(baseline_manifest, dict) else None
    if not isinstance(expected, str) or len(expected) != 64:
        problems.append("freeze baseline identity missing")
        expected = None
    baseline_path = layout.freeze_dir / "baseline" / "harness.py"
    archived_path = layout.candidate_dir("baseline") / "harness.py"
    try:
        prepared_expected = read_json(layout.identities_json).get("canonical_baseline_sha256")
    except (OSError, UnicodeError, ValueError, TypeError):
        prepared_expected = None
    if (not baseline_path.is_file()
            or not archived_path.is_file()
            or expected is None
            or sha256_bytes(baseline_path.read_bytes()) != expected
            or sha256_bytes(archived_path.read_bytes()) != expected
            or prepared_expected != expected):
        problems.append("baseline source mismatch")
    for entry in frozen:
        if not isinstance(entry, dict):
            problems.append("invalid frozen candidate entry")
            continue
        try:
            cid = validate_artifact_id(entry.get("candidate_id"), kind="candidate_id")
            src_path = layout.freeze_dir / cid / "harness.py"
            if not src_path.is_file() or sha256_bytes(src_path.read_bytes()) != entry.get("source_sha256"):
                problems.append(f"frozen candidate {cid} source mismatch")
        except (TypeError, ValueError) as exc:
            problems.append(str(exc))
    return problems


def _freeze_manifest_digest(manifest: dict) -> str:
    sealed = dict(manifest)
    sealed["freeze_manifest_sha256"] = None
    return canonical_sha256(sealed)


# ---------------------------------------------------------------------------
# Integrity-sealed SEARCH checkpoint -> eligible winners
# ---------------------------------------------------------------------------
def terminal_search_state(layout: RunLayout, config: ProtocolConfig | None = None) -> tuple[dict | None, list[str]]:
    """Return (state, problems) for the sealed SEARCH checkpoint.

    A terminal, integrity-valid state has a durable search-state.json whose every
    recorded candidate archive is present and unmodified, whose stop reason is a
    terminal reason (``max_iterations``, ``patience`` or ``operator_stop``), and whose
    completed-iteration count and sealed ranking/history are consistent with the
    frozen protocol. ``None``, ``proposal_invalid``, ``proposer_infrastructure``,
    ``max_candidates_test``, and ``proposer_stop`` never authorize FINAL.
    """
    from .experience import list_candidate_ids, verify_candidate_integrity
    from .search_state import load_search_state

    stored = load_search_state(layout)
    if stored is None:
        return None, ["search-state.json missing (SEARCH not started/completed)"]
    if stored.get("pending") is not None or stored.get("proposer_inflight") is not None:
        return stored, ["SEARCH still has pending or proposer_inflight work"]
    candidates = stored.get("candidates", [])
    if not isinstance(candidates, list) or any(not isinstance(entry, dict) for entry in candidates):
        return stored, ["SEARCH candidates must be a list of objects"]
    archived_ids = set(list_candidate_ids(layout))
    for entry in candidates:
        cid = entry.get("candidate_id")
        if not isinstance(cid, str) or cid not in archived_ids:
            return stored, [f"candidate {cid!r} artifacts missing"]
        problems = verify_candidate_integrity(layout, cid)
        if problems:
            return stored, list(problems)
        artifact_problem = _candidate_state_artifact_problem(layout, entry)
        if artifact_problem:
            return stored, [artifact_problem]
    reason = stored.get("stop_reason")
    if reason not in VALID_TERMINAL_REASONS:
        return stored, [
            f"SEARCH stop_reason {reason!r} does not authorize FINAL "
            f"(only {VALID_TERMINAL_REASONS})"
        ]
    if reason == "operator_stop":
        stop_limit = stored.get("stop_after_iterations")
        if (isinstance(stop_limit, bool) or not isinstance(stop_limit, int)
                or stop_limit < 1 or stored.get("completed_iterations") != stop_limit):
            return stored, ["SEARCH operator_stop does not match the persisted iteration boundary"]
    if config is not None:
        completed = stored.get("completed_iterations")
        min_iter = 1 if reason == "operator_stop" else int(config.search["min_iterations"])
        max_iter = int(config.search["max_iterations"])
        if (isinstance(completed, bool) or not isinstance(completed, int)
                or completed < min_iter or completed > max_iter):
            return stored, [
                f"SEARCH completed_iterations {completed!r} out of protocol "
                f"bounds [{min_iter}, {max_iter}]"
            ]
        if stored.get("iteration") != completed:
            return stored, ["SEARCH iteration disagrees with completed logical iterations"]
        # Recompute the frozen total order from recorded candidate metrics.
        # A sealed but reversed ranking must never choose the frozen winners.
        ranking = stored.get("ranking")
        if not isinstance(ranking, list) or any(not isinstance(e, dict) for e in ranking):
            return stored, ["SEARCH ranking must be a list of objects"]
        candidate_ids = [e.get("candidate_id") for e in candidates]
        if any(not isinstance(cid, str) for cid in candidate_ids):
            return stored, ["SEARCH candidates contain invalid ids"]
        if len(candidate_ids) != len(set(candidate_ids)):
            return stored, ["SEARCH candidates contain duplicate ids"]
        try:
            canonical = rank_candidates([dict(e) for e in candidates])
            expected = [(e["candidate_id"], e["rank"]) for e in canonical]
            recorded = [(e.get("candidate_id"), e.get("rank")) for e in ranking]
        except (KeyError, TypeError, ValueError) as exc:
            return stored, [f"SEARCH ranking cannot be recomputed: {exc}"]
        if recorded != expected:
            return stored, ["SEARCH ranking disagrees with canonical order"]
        for ranked, candidate in zip(ranking, canonical):
            original = next(e for e in candidates if e["candidate_id"] == candidate["candidate_id"])
            if "rank" in original and original["rank"] != candidate["rank"]:
                return stored, [f"SEARCH candidate {candidate['candidate_id']} rank disagrees with canonical order"]
            for key, value in ranked.items():
                if key != "rank" and candidate.get(key) != value:
                    return stored, [f"SEARCH ranking entry for {candidate['candidate_id']} disagrees with state"]
        if layout.ranking_json.exists():
            try:
                published = read_json(layout.ranking_json)["ranking"]
                if not isinstance(published, list) or any(not isinstance(e, dict) for e in published):
                    return stored, ["SEARCH ranking.json must contain a list of objects"]
                published_order = [(e.get("candidate_id"), e.get("rank")) for e in published]
            except (OSError, UnicodeError, ValueError, KeyError, TypeError, AttributeError):
                return stored, ["SEARCH ranking.json unreadable"]
            if published_order != expected:
                return stored, ["SEARCH ranking.json disagrees with canonical order"]
            for published_entry, candidate in zip(published, canonical):
                if any(candidate.get(key) != value for key, value in published_entry.items() if key != "rank"):
                    return stored, [f"SEARCH ranking.json entry for {candidate['candidate_id']} disagrees with state"]
        # Recompute the completed-iteration count from the recorded candidates
        # rather than trusting the stored scalar alone.
        eligible_count = sum(
            1 for e in candidates
            if e.get("candidate_id") != "baseline" and e.get("eligible") is True
        )
        if eligible_count != completed:
            return stored, [
                f"SEARCH completed_iterations {completed!r} does not match the "
                f"{eligible_count} eligible recorded candidates"
            ]
    return stored, []


def _candidate_state_artifact_problem(layout: RunLayout, entry: dict) -> str | None:
    """Check fields that make an archived candidate rankable against SEARCH state."""
    cid = entry["candidate_id"]
    cdir = layout.candidate_dir(cid)
    try:
        source_hash = sha256_bytes((cdir / "harness.py").read_bytes())
        metadata = read_json(cdir / "metadata.json")
        metrics = read_json(cdir / "metrics.json")
        context_stats = read_json(cdir / "context_stats.json")
        parent = (cdir / "parent.txt").read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError, ValueError) as exc:
        return f"candidate {cid} artifact unreadable: {exc}"
    if source_hash != entry.get("source_sha256"):
        return f"candidate {cid} source hash disagrees with SEARCH state"
    if not all(isinstance(x, dict) for x in (metadata, metrics, context_stats)):
        return f"candidate {cid} artifact is not a JSON object"
    if metadata.get("candidate_id") != cid:
        return f"candidate {cid} metadata disagrees with SEARCH state"
    for key, expected in (
        ("source_sha256", source_hash),
        ("parent_id", entry.get("parent_id") or "baseline"),
        ("iteration", entry.get("iteration")),
    ):
        if key in metadata and expected is not None and metadata[key] != expected:
            return f"candidate {cid} metadata {key} disagrees with SEARCH state"
    if cid != "baseline" and parent != (entry.get("parent_id") or "baseline"):
        return f"candidate {cid} parent artifact disagrees with SEARCH state"
    state_metrics = entry.get("metrics")
    if not isinstance(state_metrics, dict) or metrics != state_metrics:
        return f"candidate {cid} metrics.json disagrees with SEARCH state"
    if metrics.get("completed") is not entry.get("eligible"):
        return f"candidate {cid} metrics completion disagrees with SEARCH state"
    if metrics.get("context_stats") != context_stats:
        return f"candidate {cid} context_stats.json disagrees with metrics.json"
    return None


def _search_state_digest(layout: RunLayout) -> str:
    """Hash of the SEARCH state/ranking/pareto and every candidate artifact.

    Covers the sealed search-state checkpoint, ranking and Pareto projections,
    and every regular candidate artifact file (source, metadata, source hash,
    parent, validation, metrics, context stats, traces, diff) so tampering with
    any SEARCH artifact after freeze is detected on resume/verify.
    """
    from .experience import REGULAR_CANDIDATE_FILES, list_candidate_ids

    parts: list[bytes] = []
    for rel in ("search-state.json", "ranking.json", "pareto.json"):
        p = layout.private_dir / rel if rel == "search-state.json" else layout.experience_dir / rel
        if p.exists():
            parts.append(rel.encode("utf-8"))
            parts.append(p.read_bytes())
    cids = ["baseline"] + [c for c in list_candidate_ids(layout) if c != "baseline"]
    for cid in cids:
        cdir = layout.candidate_dir(cid)
        for name in REGULAR_CANDIDATE_FILES:
            p = cdir / name
            if p.exists():
                parts.append(f"{cid}:{name}".encode("utf-8"))
                parts.append(p.read_bytes())
    return canonical_sha256({"blobs": [b.hex() for b in parts]})


def run_final(
    layout: RunLayout,
    config: ProtocolConfig,
    solver,
    backend,
    auth: LiveAuthorization,
    data_root: Path,
    workers: int = 1,
    target: str | None = None,
    retry_fallback_candidates: set[str] | None = None,
) -> dict:
    """Run paired FINAL evaluation with separate explicit authorization."""
    auth.require_final()
    bind_solver_identity(layout, solver)
    problems = verify_freeze(layout, config)
    if problems:
        raise ProtocolError(f"freeze integrity failed: {problems}")

    verify_external_dataset_identity(layout, config, final_root=Path(data_root))
    targets = final_target_specs(config)
    if target is None:
        raise ProtocolError("FINAL requires an explicit --target")
    try:
        target = validate_artifact_id(target, kind="final_target")
    except ValueError as exc:
        raise ProtocolError(str(exc)) from exc
    if target not in targets:
        raise ProtocolError(f"unknown FINAL target: {target!r}")
    final_records_path = layout.final_target_records(target)
    evaluation_layout = layout.for_final_target(target)
    results_dir = layout.final_target_results_dir(target)
    if retry_fallback_candidates is not None:
        previous = results_dir / "results.json"
        if not previous.is_file() or read_json(previous).get("all_completed") is not True:
            raise ProtocolError("fallback recovery requires a completed FINAL target")
    scope = f"{FINAL_SCOPE}:{target}"
    expected_records = int(targets[target]["record_count"])

    final_payload = read_json(final_records_path)
    if target is not None and final_payload.get("target") != target:
        raise ProtocolError(f"FINAL records do not belong to target {target!r}")
    final_records = final_payload["records"]
    if expected_records is not None and len(final_records) != expected_records:
        raise ProtocolError(
            f"FINAL target {target!r} has {len(final_records)} records; expected {expected_records}"
        )
    labels = {r["sample_id"]: {"label": r["label"], "claim_type": r["claim_type"]} for r in final_records}

    manifest = read_json(layout.freeze_dir / "manifest.json")
    harnesses = [manifest["baseline"]["candidate_id"]] + [
        e["candidate_id"] for e in manifest["frozen"]
    ]
    frozen_count = manifest.get("top_k", int(config.final["frozen_count"]))
    if len(harnesses) != 1 + frozen_count:
        raise ProtocolError("unexpected final harness count")
    if retry_fallback_candidates is not None and not retry_fallback_candidates <= set(harnesses):
        raise ProtocolError("fallback recovery candidate is not in the immutable freeze")

    # Snapshot SEARCH state; FINAL never mutates it.
    digest_before = _search_state_digest(layout)
    expected = len(harnesses) * len(final_records)
    results = {
        "schema_version": "final_target_v1",
        "protocol_id": config.protocol_id,
        "protocol_hash": config.hash,
        "implementation_sha256": read_json(layout.identities_json)["implementation_sha256"],
        "split_sha256": read_json(layout.identities_json)["split_sha256"],
        "backend_sha256": read_json(layout.config_dir / "backend.json")["backend_sha256"],
        "freeze_manifest_sha256": manifest["freeze_manifest_sha256"],
        "target": target,
        "records_total": len(final_records),
        "expected_logical_evaluations": expected,
        "harnesses": [],
    }
    fallback_to_no = solver_failure_fallback(config) == "no"
    retry_limit = evaluation_retry_limit(config) if fallback_to_no else 1
    stop_event = threading.Event()

    def evaluate_harness(cid: str, ordinal: int) -> dict:
        src = (layout.freeze_dir / cid / "harness.py").read_bytes()
        result = None
        recovering = retry_fallback_candidates is not None and cid in retry_fallback_candidates
        attempted = recovered = 0
        for attempt in range(1, retry_limit + 1):
            if stop_event.is_set():
                break
            result = evaluate_candidate(
                evaluation_layout, candidate_id=f"final_{cid}", candidate_source=src,
                records=final_records, labels=labels, data_root=data_root,
                config=config, solver=solver, backend=backend, scope=scope,
                progress_description=(
                    f"{scope} | harness {ordinal}/{len(harnesses)} "
                    f"| {cid}"
                ),
                workers=workers,
                fallback_solver_failures_to_no=(fallback_to_no and attempt == retry_limit),
                stop_event=stop_event,
                retry_fallback_assignments=recovering,
            )
            attempted += result["fallback_retry_attempted"]
            recovered += result["fallback_retry_recovered"]
            if (stop_event.is_set() or result["candidate_invalid"]
                    or result["completed"] and (not recovering or result["completed_as_no_after_retries"] == 0)):
                break
        metrics = (result["metrics"] or {}) if result is not None else {}
        return {
            **metrics,
            "candidate_id": cid,
            "macro_f1": metrics.get("macro_f1"),
            "accuracy": metrics.get("accuracy"),
            "completed": bool(result and result["completed"]),
            "completed_as_no_after_retries": result["completed_as_no_after_retries"] if result else 0,
            "model_predictions": result["model_predictions"] if result else 0,
            "fallback_retry_attempted": attempted,
            "fallback_retry_recovered": recovered,
            "checkpoint_sha256": result["checkpoint_sha256"] if result else None,
        }

    executor = ThreadPoolExecutor(
        max_workers=len(harnesses), thread_name_prefix="mh-final"
    )
    try:
        futures = [
            executor.submit(evaluate_harness, cid, ordinal)
            for ordinal, cid in enumerate(harnesses, start=1)
        ]
        pending = set(futures)
        while pending:
            _, pending = wait(pending, timeout=0.05)
        results["harnesses"] = [future.result() for future in futures]
    except KeyboardInterrupt:
        stop_event.set()
        raise
    finally:
        executor.shutdown(wait=True)
    results["logical_evaluations"] = 0
    for h in results["harnesses"]:
        if h["completed"]:
            results["logical_evaluations"] += len(final_records)
    results["all_completed"] = bool(
        len(results["harnesses"]) == len(harnesses)
        and all(h["completed"] for h in results["harnesses"])
    )
    if retry_fallback_candidates is not None:
        results["fallback_recovery"] = {
            "selected_candidates": sorted(retry_fallback_candidates),
            "request_attempts": sum(h["fallback_retry_attempted"] for h in results["harnesses"]),
            "recovered": sum(h["fallback_retry_recovered"] for h in results["harnesses"]),
            "remaining": sum(h["completed_as_no_after_retries"] for h in results["harnesses"]
                             if h["candidate_id"] in retry_fallback_candidates),
        }
    results["final_manifest_sha256"] = canonical_sha256(results)

    # Verify SEARCH state is byte-identical before and after FINAL.
    digest_after = _search_state_digest(layout)
    if digest_after != digest_before:
        raise ProtocolError("SEARCH state mutated during FINAL; refusing to record results")

    results_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(results_dir / "results.json", results)
    return results


def summarize_run(layout: RunLayout, config: ProtocolConfig) -> dict:
    """Read-only report; pooled metrics use counts and sizes, never metric means."""
    from .metrics import evaluate_aggregate, new_metric_aggregate

    identities = read_json(layout.identities_json)
    report = {
        "protocol_id": config.protocol_id, "protocol_hash": config.hash,
        "model": config.solver["model"],
        "implementation_sha256": identities["implementation_sha256"],
        "split_sha256": identities["split_sha256"],
        "search": read_json(layout.ranking_json).get("ranking", []) if layout.ranking_json.exists() else [],
        "final_targets": {}, "combined_final": [],
    }
    if not (layout.freeze_dir / "manifest.json").exists():
        return report
    problems = verify_freeze(layout, config)
    if problems:
        raise ProtocolError(f"freeze integrity failed: {problems}")
    manifest = read_json(layout.freeze_dir / "manifest.json")
    report["freeze_manifest_sha256"] = manifest["freeze_manifest_sha256"]
    report["backend_sha256"] = manifest["backend_sha256"]
    pooled = {}

    def merge(target, source):
        for key, value in source.items():
            if isinstance(value, dict):
                merge(target.setdefault(key, {}), value)
            else:
                target[key] = target.get(key, 0) + value

    for target in final_target_specs(config):
        path = layout.final_target_results_dir(target) / "results.json"
        if not path.exists():
            continue
        result = read_json(path)
        digest = result.pop("final_manifest_sha256", None)
        if canonical_sha256(result) != digest or result.get("protocol_hash") != config.hash:
            raise ProtocolError("FINAL summary identity mismatch")
        for key, expected in {
            "target": target,
            "records_total": int(final_target_specs(config)[target]["record_count"]),
            **{key: manifest[key] for key in (
                "implementation_sha256", "split_sha256", "backend_sha256", "freeze_manifest_sha256"
            )},
        }.items():
            if result.get(key) != expected:
                raise ProtocolError(f"FINAL summary {target!r} {key} mismatch")
        expected_ids = [manifest["baseline"]["candidate_id"]] + [h["candidate_id"] for h in manifest["frozen"]]
        if [h["candidate_id"] for h in result["harnesses"]] != expected_ids:
            raise ProtocolError(f"FINAL summary {target!r} harnesses mismatch")
        result["final_manifest_sha256"] = digest
        report["final_targets"][target] = result
        for row in result["harnesses"]:
            cid = row["candidate_id"]
            source = (layout.freeze_dir / cid / "harness.py").read_bytes()
            _, progress, _ = load_evaluation_progress(
                layout.for_final_target(target), "final_" + cid, config,
                f"{FINAL_SCOPE}:{target}", sha256_bytes(source), result["records_total"],
                force_recompute=False,
            )
            completed = len(progress["completed"]) == result["records_total"]
            if row.get("checkpoint_sha256") != canonical_sha256(progress) or row["completed"] != completed:
                raise ProtocolError(
                    f"inconsistent FINAL artifacts for target {target!r}, harness {cid!r}: "
                    "results.json does not match the current checkpoint; resume the same FINAL "
                    "or retry-fallback command to publish a consistent snapshot"
                )
            if not completed:
                continue
            current_metrics = evaluate_aggregate(
                progress["aggregate"],
                context_chars=[entry["context_chars"] for entry in progress["completed"]],
                request_bytes=[entry["request_bytes"] for entry in progress["completed"]],
            )
            fallbacks = sum(entry["completion_status"] == "completed_as_no_after_retries"
                            for entry in progress["completed"])
            current_metrics.update(completed_as_no_after_retries=fallbacks,
                                   model_predictions=result["records_total"] - fallbacks)
            if any(row.get(key) != value for key, value in current_metrics.items()):
                raise ProtocolError(f"inconsistent FINAL metrics for target {target!r}, harness {cid!r}")
            item = pooled.setdefault(cid, {"aggregate": new_metric_aggregate(), "context": [],
                                           "bytes": [], "fallbacks": 0, "targets": []})
            merge(item["aggregate"], progress["aggregate"])
            item["context"].extend(entry["context_chars"] for entry in progress["completed"])
            item["bytes"].extend(entry["request_bytes"] for entry in progress["completed"])
            item["fallbacks"] += sum(entry["completion_status"] == "completed_as_no_after_retries"
                                    for entry in progress["completed"])
            item["targets"].append(target)
    for cid, item in sorted(pooled.items()):
        metrics = evaluate_aggregate(item["aggregate"], context_chars=item["context"], request_bytes=item["bytes"])
        report["combined_final"].append({
            "candidate_id": cid, "targets": item["targets"], **metrics,
            "completed_as_no_after_retries": item["fallbacks"],
            "model_predictions": metrics["records_total"] - item["fallbacks"],
        })
    return report
