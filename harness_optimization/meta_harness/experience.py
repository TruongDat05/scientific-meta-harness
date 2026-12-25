"""Experience store: atomic persistence, structured events, and run queries.

File-based (no database). Important operations emit schema-versioned JSON
events; candidate artifacts are persisted atomically; the run can be queried by
a thin read-only layer without recursing into private records.
"""

from __future__ import annotations

import fcntl
import json
import os
import re
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

from .config import canonical_sha256, sha256_bytes, sha256_text

# Run lifecycle/status values. A run moves through these monotonically; stages
# are distinct and separately authorized. "resumable" means an infrastructure
# interruption left a recoverable checkpoint; "integrity_failed" is terminal.
STATUS_PREPARED = "prepared"
STATUS_SEARCH_RUNNING = "search_running"
STATUS_SEARCH_RESUMABLE = "search_resumable"
STATUS_SEARCH_BLOCKED = "search_blocked"
STATUS_SEARCH_COMPLETE = "search_complete"
STATUS_SEARCH_FAILED = "search_failed"
STATUS_FROZEN = "frozen"
STATUS_FINAL_RUNNING = "final_running"
STATUS_FINAL_RESUMABLE = "final_resumable"
STATUS_FINAL_COMPLETE = "final_complete"
STATUS_FINAL_FAILED = "final_failed"
STATUS_INTEGRITY_FAILED = "integrity_failed"


_ARTIFACT_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")


def validate_artifact_id(value: str, *, kind: str) -> str:
    """Reject path-like identifiers before they reach trusted artifact paths."""
    if not isinstance(value, str) or value in {".", ".."} or not _ARTIFACT_ID_RE.fullmatch(value):
        raise ValueError(
            f"invalid {kind} {value!r}; expected a basename containing only "
            "letters, digits, '.', '_' or '-'"
        )
    return value


def atomic_write_json(path: Path, data: Any) -> Path:
    return atomic_write_text(path, json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def atomic_write_text(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".tmp-", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return path


def append_jsonl(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(data, ensure_ascii=False) + "\n"
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(line)
        fh.flush()
        os.fsync(fh.fileno())


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


class RunLayout:
    """Logical paths inside a run directory."""

    def __init__(self, runs_root: Path, protocol_id: str, run_id: str):
        validate_artifact_id(protocol_id, kind="protocol_id")
        validate_artifact_id(run_id, kind="run_id")
        self.root = runs_root / protocol_id / run_id
        self.config_dir = self.root / "config"
        self.private_dir = self.root / "private"
        self.search_dir = self.root / "search"
        self.experience_dir = self.root / "experience"
        self.candidates_dir = self.experience_dir / "candidates"
        self.proposer_receipts_dir = self.root / "proposer-receipts"
        self.freeze_dir = self.root / "freeze"
        self.final_dir = self.root / "final"

        self.run_json = self.root / "run.json"
        self.protocol_json = self.config_dir / "protocol.json"
        self.identities_json = self.config_dir / "identities.json"
        self.provenance_json = self.config_dir / "source-provenance.json"

        self.split_manifest = self.private_dir / "split_manifest.json"
        self.labels_json = self.private_dir / "labels.json"
        self.evaluation_ledger = self.private_dir / "evaluation-ledger.jsonl"
        self.evaluation_progress_dir = self.private_dir / "evaluation-progress"
        self.events = self.private_dir / "events.jsonl"
        self.search_state_json = self.private_dir / "search-state.json"
        self.lock_dir = self.root / "locks"
        self.pending_dir = self.private_dir / "pending"
        self.retry_candidates_dir = self.private_dir / "retry-candidates"

        self.search_safe_manifest = self.search_dir / "search_safe_manifest.json"
        self.search_records = self.search_dir / "search_records.json"

        self.index_jsonl = self.experience_dir / "index.jsonl"
        self.ranking_json = self.experience_dir / "ranking.json"
        self.pareto_json = self.experience_dir / "pareto.json"

    def candidate_dir(self, candidate_id: str) -> Path:
        return self.candidates_dir / validate_artifact_id(
            candidate_id, kind="candidate_id"
        )

    def final_target_private_dir(self, target: str) -> Path:
        return self.private_dir / "final-targets" / validate_artifact_id(
            target, kind="final_target"
        )

    def final_target_records(self, target: str) -> Path:
        return self.final_target_private_dir(target) / "records.json"

    def final_target_progress_dir(self, target: str) -> Path:
        return self.final_target_private_dir(target) / "evaluation-progress"

    def final_target_ledger(self, target: str) -> Path:
        return self.final_target_private_dir(target) / "evaluation-ledger.jsonl"

    def final_target_results_dir(self, target: str) -> Path:
        return self.final_dir / validate_artifact_id(target, kind="final_target")

    def for_final_target(self, target: str):
        """Return a shallow path view with target-local FINAL checkpoints."""
        import copy

        scoped = copy.copy(self)
        scoped.evaluation_progress_dir = self.final_target_progress_dir(target)
        scoped.evaluation_ledger = self.final_target_ledger(target)
        return scoped

    def ensure_dirs(self) -> None:
        for d in (
            self.config_dir,
            self.private_dir,
            self.search_dir,
            self.candidates_dir,
            self.proposer_receipts_dir,
            self.freeze_dir,
            self.final_dir,
            self.lock_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)


def load_run(runs_root: Path, protocol_id: str, run_id: str) -> RunLayout:
    layout = RunLayout(runs_root, protocol_id, run_id)
    if not layout.root.exists():
        raise FileNotFoundError(f"run not found: {layout.root}")
    return layout


def emit_event(layout: RunLayout, event: dict) -> None:
    """Append one schema-versioned event and mirror it into the safe index."""
    record = {
        "schema_version": "event_v1",
        "ts": time.time(),
        "event_id": uuid.uuid4().hex,
        "run_id": layout.root.name,
        **event,
    }
    append_jsonl(layout.events, record)
    if event.get("public", False):
        append_jsonl(layout.index_jsonl, {k: v for k, v in record.items() if k != "public"})


# ---------------------------------------------------------------------------
# Run lifecycle / run.json transitions
# ---------------------------------------------------------------------------
def read_run(layout: RunLayout) -> dict:
    if not layout.run_json.exists():
        raise FileNotFoundError(f"run.json missing: {layout.root}")
    try:
        return read_json(layout.run_json)
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"run.json is corrupt: {exc}") from exc


def read_run_status(layout: RunLayout) -> str:
    return str(read_run(layout).get("status", "unknown"))


def update_run(layout: RunLayout, *, status: str | None = None, **fields) -> dict:
    """Atomically update run.json, preserving the trusted identity fields."""
    run = read_run(layout)
    if status is not None:
        run["status"] = status
    run.update(fields)
    run["updated_ts"] = time.time()
    atomic_write_json(layout.run_json, run)
    return run


def write_run_initial(
    layout: RunLayout,
    run_id: str,
    config,
    data_root: Path,
    *,
    data_roots: dict[str, str] | None = None,
    final_targets: tuple[str, ...] = (),
) -> dict:
    layout.ensure_dirs()
    run = {
        "schema_version": "run_v1",
        "run_id": run_id,
        "protocol_id": config.protocol_id,
        "protocol_hash": config.hash,
        "data_root": str(Path(data_root).resolve()),
        "status": STATUS_PREPARED,
        "created_ts": time.time(),
        "updated_ts": time.time(),
    }
    if data_roots is not None:
        run["data_roots"] = dict(data_roots)
    if final_targets:
        run["final_targets"] = {
            target: {"status": "pending", "logical_evaluations": 0}
            for target in final_targets
        }
    atomic_write_json(layout.run_json, run)
    return run


# ---------------------------------------------------------------------------
# Exclusive per-run/per-stage ownership lock (single-writer MVP).
# ---------------------------------------------------------------------------
class LockConflict(Exception):
    """Raised when another process currently owns the run stage."""


def _lock_path(layout: RunLayout, stage: str) -> Path:
    stage = validate_artifact_id(stage, kind="lock_stage")
    return layout.lock_dir / f"{stage}.lock"


def is_stage_locked(layout: RunLayout, stage: str) -> str | None:
    """Probe kernel ownership; PID metadata is only diagnostic."""
    path = _lock_path(layout, stage)
    try:
        fd = os.open(path, os.O_RDWR)
    except FileNotFoundError:
        return None
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            try:
                return str(read_json(path).get("holder", "unknown"))
            except (OSError, ValueError, AttributeError):
                return "unknown"
        return None
    finally:
        os.close(fd)


class RunLock:
    """One-stage exclusive ownership using flock on a persistent inode.

    The kernel releases ownership on close/process exit, even before diagnostic
    metadata is written. Never unlink lock files: replacement would let another
    process lock a different inode while the original owner is still running.
    """

    def __init__(self, layout: RunLayout, stage: str, holder: str | None = None):
        self.layout = layout
        self.stage = stage
        self.holder = holder or f"pid{os.getpid()}@{__import__('socket').gethostname()}"
        self.path = _lock_path(layout, stage)
        self._fd: int | None = None

    def acquire(self, timeout_seconds: float = 0.0) -> None:
        if self._fd is not None:
            raise RuntimeError("lock is already acquired")
        self.layout.lock_dir.mkdir(parents=True, exist_ok=True)
        deadline = time.monotonic() + max(0.0, timeout_seconds)
        fd = os.open(self.path, os.O_CREAT | os.O_RDWR, 0o600)
        try:
            while True:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        current = is_stage_locked(self.layout, self.stage)
                        raise LockConflict(f"stage {self.stage!r} is locked by {current}")
                    time.sleep(0.05)
            # Keep the descriptor open for the entire ownership interval.
            with os.fdopen(os.dup(fd), "w", encoding="utf-8") as fh:
                fh.seek(0)
                fh.truncate()
                json.dump(
                    {"stage": self.stage, "holder": self.holder, "pid": os.getpid(),
                     "acquired_ts": time.time()},
                    fh,
                )
                fh.flush()
                os.fsync(fh.fileno())
        except BaseException:
            os.close(fd)
            raise
        self._fd = fd

    def release(self) -> None:
        if self._fd is not None:
            try:
                os.close(self._fd)
            finally:
                self._fd = None

    def __enter__(self) -> "RunLock":
        self.acquire()
        return self

    def __exit__(self, *exc) -> None:
        self.release()


# ---------------------------------------------------------------------------
# Pending candidate source (crash-window reconciliation with the search state).
# ---------------------------------------------------------------------------
PENDING_FILES = ("harness.py", "source.sha256", "metadata.json", "parent.txt")


def write_pending_candidate(
    layout: RunLayout,
    candidate_id: str,
    source_bytes: bytes,
    *,
    metadata: dict,
    parent_id: str | None,
) -> Path:
    """Atomically persist the pending candidate source before evaluation.

    Written before any evaluation so that on infrastructure interruption the
    current candidate's missing evaluations can be resumed by re-running it.
    """
    validate_artifact_id(candidate_id, kind="candidate_id")
    dst = layout.pending_dir / candidate_id
    layout.pending_dir.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        # reconcile: only a same-source rewrite is allowed (idempotent resume)
        existing = _read_pending_source_verified(layout, candidate_id)
        if existing == source_bytes:
            return dst
        raise ValueError(f"pending candidate source conflict for {candidate_id}")
    staging = Path(tempfile.mkdtemp(prefix=f".pending-{candidate_id}-", dir=layout.pending_dir))
    try:
        (staging / "harness.py").write_bytes(source_bytes)
        atomic_write_text(staging / "source.sha256", sha256_bytes(source_bytes) + "\n")
        atomic_write_json(staging / "metadata.json", metadata)
        atomic_write_text(staging / "parent.txt", (parent_id or "") + "\n")
        os.replace(staging, dst)
    finally:
        if staging.exists():
            import shutil

            shutil.rmtree(staging)
    return dst


def read_pending_source(layout: RunLayout, candidate_id: str) -> bytes | None:
    """Return the verified pending candidate source bytes, or None."""
    validate_artifact_id(candidate_id, kind="candidate_id")
    src = _read_pending_source_verified(layout, candidate_id)
    return src


def _read_pending_source_verified(layout: RunLayout, candidate_id: str) -> bytes | None:
    d = layout.pending_dir / candidate_id
    harness = d / "harness.py"
    sha_file = d / "source.sha256"
    if not harness.is_file() or not sha_file.is_file():
        return None
    payload = harness.read_bytes()
    recorded = sha_file.read_text().strip()
    if recorded != sha256_bytes(payload) or len(recorded) != 64:
        raise ValueError(f"pending candidate source hash mismatch for {candidate_id}")
    return payload


def clear_pending_candidate(layout: RunLayout, candidate_id: str) -> None:
    validate_artifact_id(candidate_id, kind="candidate_id")
    import shutil

    d = layout.pending_dir / candidate_id
    if d.exists():
        shutil.rmtree(d)


# ---------------------------------------------------------------------------
# Rejected candidate source (private retry-only persistence).
# ---------------------------------------------------------------------------
_RETRY_MANIFEST = "retry.json"
_RETRY_FILES = {"harness.py", "source.sha256", _RETRY_MANIFEST}


def _retry_name(iteration: int, attempt: int) -> str:
    if isinstance(iteration, bool) or not isinstance(iteration, int) or iteration < 1:
        raise ValueError("retry iteration must be a positive integer")
    if isinstance(attempt, bool) or not isinstance(attempt, int) or attempt < 0:
        raise ValueError("retry attempt must be a non-negative integer")
    return f"iter{iteration:02d}_attempt{attempt:02d}"


def _safe_retry_feedback(feedback: dict) -> dict:
    if not isinstance(feedback, dict):
        raise ValueError("retry feedback must be an object")
    out = {}
    for key in ("reason", "stage", "code", "case"):
        value = feedback.get(key)
        if value is not None:
            if not isinstance(value, str) or not re.fullmatch(r"[a-z0-9_]{1,80}", value):
                raise ValueError(f"retry feedback {key} is invalid")
            out[key] = value
    if "reason" not in out or "stage" not in out:
        raise ValueError("retry feedback lacks reason or stage")
    return out


def write_retry_candidate(
    layout: RunLayout,
    *,
    iteration: int,
    attempt: int,
    source_bytes: bytes,
    feedback: dict,
) -> dict:
    """Atomically retain one rejected source and return its private context.

    The source is deliberately outside proposer-visible experience and all
    receipt/event paths. Repeating the same write is idempotent; a conflicting
    rewrite fails closed.
    """
    name = _retry_name(iteration, attempt)
    safe_feedback = _safe_retry_feedback(feedback)
    source_sha256 = sha256_bytes(source_bytes)
    context = {
        "iteration": iteration,
        "attempt": attempt,
        "source_sha256": source_sha256,
        "source_ref": f"retry-candidates/{name}/harness.py",
        "feedback": safe_feedback,
    }
    root = layout.retry_candidates_dir
    dst = root / name
    if dst.exists():
        existing = read_retry_source(layout, context)
        if existing == source_bytes:
            return context
        raise ValueError(f"retry candidate source conflict for {name}")
    root.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".retry-{name}-", dir=root))
    try:
        (staging / "harness.py").write_bytes(source_bytes)
        atomic_write_text(staging / "source.sha256", source_sha256 + "\n")
        atomic_write_json(staging / _RETRY_MANIFEST, context)
        os.replace(staging, dst)
    finally:
        if staging.exists():
            import shutil

            shutil.rmtree(staging)
    return context


def read_retry_source(layout: RunLayout, context: dict) -> bytes:
    """Read one retry source only after manifest and hash binding verification."""
    if not isinstance(context, dict):
        raise ValueError("retry context must be an object")
    name = _retry_name(context.get("iteration"), context.get("attempt"))
    expected_ref = f"retry-candidates/{name}/harness.py"
    expected_sha = context.get("source_sha256")
    if (context.get("source_ref") != expected_ref or not isinstance(expected_sha, str)
            or not re.fullmatch(r"[0-9a-f]{64}", expected_sha)):
        raise ValueError("retry context source binding is invalid")
    expected_feedback = _safe_retry_feedback(context.get("feedback"))
    directory = layout.retry_candidates_dir / name
    if not directory.is_dir() or {p.name for p in directory.iterdir()} != _RETRY_FILES:
        raise ValueError(f"retry candidate artifacts missing or invalid for {name}")
    source = (directory / "harness.py").read_bytes()
    if (directory / "source.sha256").read_text(encoding="utf-8").strip() != expected_sha:
        raise ValueError(f"retry candidate source hash mismatch for {name}")
    if sha256_bytes(source) != expected_sha:
        raise ValueError(f"retry candidate source hash mismatch for {name}")
    manifest = read_json(directory / _RETRY_MANIFEST)
    if manifest != {**context, "feedback": expected_feedback}:
        raise ValueError(f"retry candidate manifest mismatch for {name}")
    return source


def load_retry_context(layout: RunLayout, *, iteration: int, attempt: int) -> dict | None:
    """Return a verified retry manifest for recovery, or ``None`` if absent."""
    name = _retry_name(iteration, attempt)
    manifest_path = layout.retry_candidates_dir / name / _RETRY_MANIFEST
    if not manifest_path.is_file():
        return None
    context = read_json(manifest_path)
    read_retry_source(layout, context)
    return context


def clear_retry_candidate(layout: RunLayout, context: dict) -> None:
    """Remove a verified retry source only after its state transition is durable."""
    read_retry_source(layout, context)
    import shutil

    name = _retry_name(context["iteration"], context["attempt"])
    shutil.rmtree(layout.retry_candidates_dir / name)


# ---------------------------------------------------------------------------
# Candidate artifact persistence
# ---------------------------------------------------------------------------
REGULAR_CANDIDATE_FILES = (
    "harness.py",
    "metadata.json",
    "source.sha256",
    "parent.txt",
    "validation.json",
    "metrics.json",
    "context_stats.json",
    "proposer_safe_traces.jsonl",
    "diff_from_parent.patch",
)


def persist_candidate(layout: RunLayout, candidate_id: str, files: dict[str, str]) -> None:
    """Atomically persist exactly the regular candidate artifact set.

    files maps a filename (from REGULAR_CANDIDATE_FILES) to its text content.
    """
    supplied = set(files)
    expected = set(REGULAR_CANDIDATE_FILES)
    if supplied != expected:
        missing = sorted(expected - supplied)
        extra = sorted(supplied - expected)
        raise ValueError(f"candidate artifact set mismatch: missing={missing}, extra={extra}")
    cdir = layout.candidate_dir(candidate_id)
    if cdir.exists():
        raise FileExistsError(f"candidate artifact already exists: {candidate_id}")
    layout.candidates_dir.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".candidate-{candidate_id}-", dir=layout.candidates_dir)
    )
    try:
        for name in REGULAR_CANDIDATE_FILES:
            atomic_write_text(staging / name, files[name])
        os.replace(staging, cdir)
    finally:
        if staging.exists():
            import shutil

            shutil.rmtree(staging)
    emit_event(
        layout,
        {
            "event_type": "candidate.persisted",
            "candidate_id": candidate_id,
            "public": True,
            "details": {"files": sorted(files)},
        },
    )


def candidate_artifact_paths(layout: RunLayout, candidate_id: str) -> dict[str, Path]:
    cdir = layout.candidate_dir(candidate_id)
    return {name: cdir / name for name in REGULAR_CANDIDATE_FILES}


def verify_candidate_integrity(layout: RunLayout, candidate_id: str) -> list[str]:
    """Return a list of integrity problems (empty if all artifacts valid)."""
    problems = []
    paths = candidate_artifact_paths(layout, candidate_id)
    for name, path in paths.items():
        if not path.exists():
            problems.append(f"missing {name}")
        elif path.stat().st_size == 0 and name not in (
            "parent.txt",
            "diff_from_parent.patch",
            "proposer_safe_traces.jsonl",
        ):
            problems.append(f"empty {name}")
    sha_path = paths["source.sha256"]
    src_path = paths["harness.py"]
    if sha_path.exists() and src_path.exists():
        expected = sha_path.read_text().strip()
        actual = sha256_text(src_path.read_text(encoding="utf-8"))
        if expected != actual:
            problems.append("source.sha256 mismatch")
    # Metadata/metrics must parse and agree with the trusted directory identity.
    meta_path = paths["metadata.json"]
    if meta_path.exists():
        try:
            meta = read_json(meta_path)
        except Exception as exc:  # noqa: BLE001
            problems.append(f"metadata.json unreadable: {exc}")
        else:
            if not isinstance(meta, dict):
                problems.append("metadata.json must be a JSON object")
            elif meta.get("candidate_id") not in (None, candidate_id):
                problems.append("metadata candidate_id disagrees with directory")
    met_path = paths["metrics.json"]
    if met_path.exists():
        try:
            m = read_json(met_path)
        except Exception as exc:  # noqa: BLE001
            problems.append(f"metrics.json unreadable: {exc}")
        else:
            if not isinstance(m, dict):
                problems.append("metrics.json must be a JSON object")
            elif m.get("candidate_id") not in (None, candidate_id):
                problems.append("metrics candidate_id disagrees with directory")
            if isinstance(m, dict) and "macro_f1" not in m:
                problems.append("metrics.json missing macro_f1")
            if isinstance(m, dict) and "macro_f1" in m and (
                isinstance(m["macro_f1"], bool)
                or not isinstance(m["macro_f1"], (int, float))
            ):
                problems.append("metrics.json macro_f1 must be numeric")
            if isinstance(m, dict) and "context_stats" in m and not isinstance(m["context_stats"], dict):
                problems.append("metrics.json context_stats must be a JSON object")
    # validation.json must parse and not claim failure for a persisted candidate.
    val_path = paths["validation.json"]
    if val_path.exists():
        try:
            v = read_json(val_path)
        except Exception as exc:  # noqa: BLE001
            problems.append(f"validation.json unreadable: {exc}")
        else:
            if not isinstance(v, dict):
                problems.append("validation.json must be a JSON object")
            elif v.get("passed") is not True:
                problems.append("validation.json does not pass for a persisted candidate")
    # context_stats.json must parse.
    cs_path = paths["context_stats.json"]
    if cs_path.exists():
        try:
            stats = read_json(cs_path)
        except Exception as exc:  # noqa: BLE001
            problems.append(f"context_stats.json unreadable: {exc}")
        else:
            if not isinstance(stats, dict):
                problems.append("context_stats.json must be a JSON object")
    # each safe trace line must parse.
    tr_path = paths["proposer_safe_traces.jsonl"]
    if tr_path.exists() and tr_path.stat().st_size > 0:
        try:
            for line in tr_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    if not isinstance(json.loads(line), dict):
                        problems.append("proposer_safe_traces.jsonl line must be a JSON object")
        except Exception as exc:  # noqa: BLE001
            problems.append(f"proposer_safe_traces.jsonl unreadable: {exc}")
    return problems


def list_candidate_ids(layout: RunLayout) -> list[str]:
    if not layout.candidates_dir.exists():
        return []
    return sorted(p.name for p in layout.candidates_dir.iterdir() if p.is_dir())


# ---------------------------------------------------------------------------
# Run query (read-only, for the CLI)
# ---------------------------------------------------------------------------
def query_run(layout: RunLayout, *, filters: dict | None = None) -> list[dict]:
    """Describe candidates in a run with integrity checks.

    Does not read private/ or search/ records. Filters may include:
    status, min_score, max_score, claim_type, error, candidate_id.
    """
    filters = filters or {}
    trusted_fields = {
        "candidate_id", "integrity", "valid", "status", "score", "accuracy",
        "mean_context_chars", "claim_type",
    }

    def read_object(path: Path) -> dict | None:
        try:
            value = read_json(path)
        except (OSError, UnicodeError, ValueError):
            return None
        return value if isinstance(value, dict) else None

    rows = []
    for candidate_id in list_candidate_ids(layout):
        row = {
            "candidate_id": candidate_id,
            "integrity": verify_candidate_integrity(layout, candidate_id),
        }
        mpath = layout.candidate_dir(candidate_id) / "metadata.json"
        vpath = layout.candidate_dir(candidate_id) / "validation.json"
        metpath = layout.candidate_dir(candidate_id) / "metrics.json"
        if mpath.exists():
            meta = read_object(mpath)
            if meta is not None:
                row.update({key: value for key, value in meta.items() if key not in trusted_fields})
        if vpath.exists():
            v = read_object(vpath)
            if v is not None:
                row["valid"] = v.get("passed")
                row["status"] = "invalid" if not v.get("passed") else "validated"
        if metpath.exists():
            m = read_object(metpath)
            if m is not None:
                row["score"] = m.get("macro_f1")
                row["accuracy"] = m.get("accuracy")
                stats = m.get("context_stats")
                methods = m.get("by_method")
                row["mean_context_chars"] = stats.get("mean") if isinstance(stats, dict) else None
                row["claim_type"] = list(methods) if isinstance(methods, dict) else []
                if row.get("valid"):
                    row["status"] = "completed" if m.get("completed") is True else "incomplete"
        rows.append(row)

    if "candidate_id" in filters:
        cid = filters["candidate_id"]
        rows = [r for r in rows if r["candidate_id"] == cid]
    if "status" in filters:
        rows = [r for r in rows if r.get("status") == filters["status"]]
    if "min_score" in filters:
        rows = [r for r in rows if isinstance(r.get("score"), (int, float))
                and not isinstance(r["score"], bool) and r["score"] >= filters["min_score"]]
    if "max_score" in filters:
        rows = [r for r in rows if isinstance(r.get("score"), (int, float))
                and not isinstance(r["score"], bool) and r["score"] <= filters["max_score"]]
    if "claim_type" in filters:
        rows = [r for r in rows if filters["claim_type"] in (r.get("claim_type") or [])]
    if "error" in filters:
        rows = [r for r in rows if r.get("error") == filters["error"]]
    return rows
