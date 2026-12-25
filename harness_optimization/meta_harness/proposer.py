"""Generic external proposer boundary: workspace, attempts, receipts.

The proposer is a coding agent that edits one constrained executable harness
candidate from safe accumulated experience. This module builds the read-only
experience view and the bounded writable candidate workspace, persists a receipt
for every attempt, classifies invalid vs infrastructure failures, and limits
invalid proposals to three attempts.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path

from .config import ProtocolConfig, canonical_sha256, sha256_bytes
from .experience import RunLayout, atomic_write_json

SCHEMA_PATH = Path(__file__).resolve().parent / "proposal_schema.json"
INSTRUCTIONS_PATH = Path(__file__).resolve().parent / "proposer_instructions.md"


class Bid:
    """One proposer submission for a proposal step."""

    def __init__(
        self,
        *,
        candidate_source: bytes,
        candidate_id: str,
        parent_id: str | None,
        hypothesis: str,
        expected_trade_off: str,
        evidence_refs: list[str],
    ):
        self.candidate_source = candidate_source
        self.candidate_id = candidate_id
        self.parent_id = parent_id
        self.hypothesis = hypothesis
        self.expected_trade_off = expected_trade_off
        self.evidence_refs = list(evidence_refs)

    def to_dict(self) -> dict:
        return {
            "candidate_id": self.candidate_id,
            "parent_id": self.parent_id,
            "hypothesis": self.hypothesis,
            "expected_trade_off": self.expected_trade_off,
            "evidence_refs": self.evidence_refs,
        }


class ProposalResult:
    def __init__(self, *, ok: bool, bid: Bid | None = None, error: str | None = None):
        self.ok = ok
        self.bid = bid
        self.error = error

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "bid": self.bid.to_dict() if self.bid else None,
            "error": self.error,
        }


def build_experience_view(layout: RunLayout, view_root: Path) -> Path:
    """Create a read-only proposer experience view of SEARCH-safe artifacts.

    Only candidate source, metrics, validation, traces, parent diffs, ranking,
    and pareto are exposed. Private/, search/, freeze/, and final/ are excluded.
    """
    view_root = Path(view_root)
    if view_root.exists():
        shutil.rmtree(view_root)
    view_root.mkdir(parents=True, exist_ok=True)
    src = layout.experience_dir
    for entry in ("candidates", "ranking.json", "pareto.json", "index.jsonl"):
        p = src / entry
        if p.exists():
            if p.is_dir():
                shutil.copytree(p, view_root / entry)
            else:
                shutil.copy2(p, view_root / entry)
    return view_root


def _prepare_candidate_harness(
    layout: RunLayout,
    candidate_dir: Path,
    source_file: str,
    retry_context: dict | None,
) -> Path:
    """Create the sole writable harness, optionally from verified retry source."""
    harness = candidate_dir / source_file
    if retry_context is None:
        harness.write_text("", encoding="utf-8")
        return harness
    from .experience import read_retry_source

    harness.write_bytes(read_retry_source(layout, retry_context))
    return harness


def next_proposer_attempt(layout: RunLayout, iteration: int) -> int:
    """Return a durable, unique attempt ordinal for a proposal iteration.

    Scans existing receipts so attempts never collide across a crashed/resumed
    SEARCH run, guaranteeing each attempt gets its own durable, unique receipt.
    """
    layout.proposer_receipts_dir.mkdir(parents=True, exist_ok=True)
    highest = -1
    prefix = f"iter{int(iteration):02d}_attempt"
    for p in layout.proposer_receipts_dir.iterdir():
        if p.suffix == ".json" and p.name.startswith(prefix):
            rest = p.name[len(prefix):].split(".")[0]
            core = rest.split("_")[0]
            if core.isdigit() and int(core) > highest:
                highest = int(core)
    return highest + 1


def write_proposer_receipt(
    layout: RunLayout,
    *,
    iteration: int,
    attempt: int,
    result: ProposalResult,
    extra: dict | None = None,
) -> Path:
    """Persist one durable receipt. Failures propagate (never silently dropped)."""
    receipt = {
        "schema_version": "proposal_receipt_v1",
        "iteration": iteration,
        "attempt": attempt,
        "ok": result.ok,
        "error": result.error,
        "bid": result.bid.to_dict() if result.bid else None,
        "extra": extra or {},
    }
    base = f"iter{int(iteration):02d}_attempt{int(attempt)}"
    path = layout.proposer_receipts_dir / f"{base}.json"
    if path.exists():
        path = layout.proposer_receipts_dir / f"{base}_{uuid.uuid4().hex[:8]}.json"
    atomic_write_json(path, receipt)
    return path


def _sanitize_feedback(feedback: dict, config: ProtocolConfig) -> dict:
    """Return only safe (non-sensitive) validator feedback to the proposer.

    Stage names/pass flags are kept; free-text ``error``/``detail`` fields are
    redacted of credential- and raw-payload-like patterns before exposure.
    """
    stages = feedback.get("stages", [])
    return {
        "passed": feedback.get("passed"),
        "reason": feedback.get("reason"),
        "stage": feedback.get("stage"),
        "code": feedback.get("code"),
        "case": feedback.get("case"),
        "error": _redact_feedback(str(feedback.get("error"))) if feedback.get("error") is not None else None,
        "stages": [
            {
                "name": s.get("name"),
                "passed": s.get("passed"),
                "code": s.get("code"),
                "case": s.get("case"),
            }
            for s in stages
        ],
    }


def _redact_feedback(text: str) -> str:
    _SECRET = re.compile(
        r"(?i)(sk[-_][A-Za-z0-9_\-]{4,}|Bearer\s+[A-Za-z0-9_\-\.]{8,}|"
        r"(?:api[ _-]?key|authorization|token|secret)\s*[=:]\s*(?:Bearer\s+)?[^;\s]{4,}|"
        r"data:image/[a-z]+;base64,[A-Za-z0-9+/=]{16,})"
    )
    return _SECRET.sub("[REDACTED]", str(text))


# ---------------------------------------------------------------------------
# Proposer errors and validation.
# ---------------------------------------------------------------------------
class ProposerStop(Exception):
    """Raised when the external proposer signals no more proposals."""


class ProposerInfrastructureError(Exception):
    """A proposer process/timeout/IO failure, distinct from an invalid candidate."""


class ProposerFieldError(Exception):
    """A structurally invalid proposer submission (no durable infra failure)."""


def _validate_proposal_fields(parsed: dict) -> None:
    """Classify untrusted metadata errors before artifact/path operations."""
    from .experience import validate_artifact_id

    required = {"candidate_id", "parent_id", "hypothesis", "expected_trade_off", "evidence_refs", "source"}
    if not isinstance(parsed, dict) or set(parsed) != required:
        raise ProposerFieldError("proposal must contain exactly the six proposal fields")

    refs = parsed.get("evidence_refs")
    if not isinstance(refs, list) or len(refs) > 100 or any(not isinstance(ref, str) for ref in refs):
        raise ProposerFieldError("evidence_refs must be a list of strings")
    for field in ("hypothesis", "expected_trade_off"):
        if not isinstance(parsed.get(field), str) or not parsed[field].strip() or len(parsed[field]) > 4000:
            raise ProposerFieldError(f"proposal missing {field}")
    try:
        validate_artifact_id(parsed.get("candidate_id"), kind="candidate_id")
        if parsed["candidate_id"] == "baseline":
            raise ValueError("reserved candidate id")
        if parsed.get("parent_id") is not None:
            validate_artifact_id(parsed["parent_id"], kind="parent_id")
        for ref in refs:
            validate_artifact_id(ref, kind="evidence_ref")
    except ValueError as exc:
        raise ProposerFieldError("proposal contains an invalid artifact id") from exc




# ---------------------------------------------------------------------------
# External command proposer (separate from candidate isolation).
# ---------------------------------------------------------------------------
class CommandProposer:
    """An operator-trusted external command, independent of candidate sandboxing.

    Stdin is one proposer_input_v1 JSON object; cwd is an ephemeral workspace.
    Stdout must be one schema-valid proposal; stderr is bounded and discarded.
    Authentication uses only explicitly allowed environment names. Behavioral
    settings and additional source/prompt dependencies must be declared.
    """

    def __init__(self, layout: RunLayout, *, argv: list[str], config: ProtocolConfig,
                 files=(), configuration: dict | None = None,
                 environment_names=(), env: dict | None = None):
        if not argv or any(not isinstance(part, str) or not part for part in argv):
            raise ValueError("proposer command must be a non-empty argv")
        self.layout, self.config = layout, config
        self.argv = list(argv)
        executable = shutil.which(argv[0])
        if executable is None:
            raise ValueError("proposer executable is unavailable")
        self.argv[0] = str(Path(executable).resolve())
        for index, part in enumerate(self.argv[1:], 1):
            if Path(part).is_file():
                self.argv[index] = str(Path(part).resolve())
        self.files = [Path(path).resolve() for path in files]
        if any(not path.is_file() for path in self.files):
            raise ValueError("declared proposer dependency is not a file")
        self.configuration = json.loads(json.dumps(configuration or {}))
        if not isinstance(self.configuration, dict):
            raise ValueError("proposer configuration must be a JSON object")
        self.environment_names = sorted(set(environment_names))
        if any(not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) for name in self.environment_names):
            raise ValueError("invalid proposer environment name")
        self.env = os.environ if env is None else env
        self.timeout_seconds = int(config.proposer.get("timeout_seconds", 300))
        self.max_output_bytes = int(config.proposer.get("max_output_bytes", 1000000))
        if self.timeout_seconds < 1 or self.max_output_bytes < 1:
            raise ValueError("proposer resource bounds must be positive")
        self.proposer_identity = self._identity()

    def _identity(self) -> str:
        paths = [Path(part) for part in self.argv if Path(part).is_file()] + self.files
        return canonical_sha256({
            "argv": self.argv,
            "source_files": {str(path): sha256_bytes(path.read_bytes()) for path in paths},
            "schema": sha256_bytes(SCHEMA_PATH.read_bytes()),
            "instructions": sha256_bytes(INSTRUCTIONS_PATH.read_bytes()),
            "configuration": self.configuration,
            "environment_names": self.environment_names,
            "protocol": self.config.proposer,
            "max_source_bytes": self.config.candidate["max_source_bytes"],
        })

    def __call__(self, state, feedback: dict | None = None) -> dict:
        if self._identity() != self.proposer_identity:
            raise ProposerInfrastructureError("proposer implementation changed after identity binding")
        with tempfile.TemporaryDirectory(prefix="mh-proposer-") as directory:
            root = Path(directory)
            view = build_experience_view(self.layout, root / "experience")
            for path in sorted(view.rglob("*"), reverse=True):
                path.chmod(0o555 if path.is_dir() else 0o444)
            view.chmod(0o555)
            candidate = root / "candidate"
            candidate.mkdir()
            source = _prepare_candidate_harness(
                self.layout, candidate, self.config.candidate["source_file"],
                getattr(state, "retry_context", None),
            )
            inflight = getattr(state, "proposer_inflight", None) or {}
            request = {
                "schema_version": "proposer_input_v1",
                "iteration": state.completed_iterations + 1,
                "attempt": inflight.get("attempt", 0),
                "experience_view": "experience",
                "candidate_workspace": "candidate",
                "source_file": "candidate/" + self.config.candidate["source_file"],
                "feedback": _sanitize_feedback(feedback, self.config) if feedback else None,
                "configuration": self.configuration,
                "protocol": self.config.to_dict(),
                "instructions": INSTRUCTIONS_PATH.read_text(encoding="utf-8"),
                "output_schema": json.loads(SCHEMA_PATH.read_text(encoding="utf-8")),
            }
            input_path = atomic_write_json(root / "input.json", request)
            environment = {"PATH": self.env.get("PATH", os.defpath), "LANG": "C.UTF-8",
                           "PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1"}
            environment.update({name: self.env[name] for name in self.environment_names if name in self.env})
            parsed = self._invoke(root, input_path, environment)
            if parsed == {"stop": True}:
                raise ProposerStop()
            _validate_proposal_fields(parsed)
            if parsed["source"] != request["source_file"] or source.is_symlink():
                raise ProposerFieldError("source must be the regular configured workspace file")
            if not source.is_file() or source.stat().st_size > int(self.config.candidate["max_source_bytes"]):
                raise ProposerFieldError("candidate source is missing or exceeds its size bound")
            candidate_source = source.read_bytes()
            if not candidate_source.strip():
                raise ProposerFieldError("candidate source is empty")
            visible_ids = {path.name for path in (view / "candidates").iterdir() if path.is_dir()}
            refs = parsed["evidence_refs"] + ([parsed["parent_id"]] if parsed["parent_id"] else [])
            if any(ref not in visible_ids for ref in refs):
                raise ProposerFieldError("proposal reference is outside the supplied experience")
            return {"source": candidate_source, "candidate_id": parsed["candidate_id"],
                    "parent_id": parsed["parent_id"],
                    "metadata": {key: parsed[key] for key in (
                        "hypothesis", "expected_trade_off", "evidence_refs"
                    )}}

    def _invoke(self, root: Path, input_path: Path, environment: dict) -> dict:
        from .sandbox import SandboxConfig, _communicate_bounded, _kill_process_group

        process = None
        try:
            with input_path.open("rb") as input_stream:
                try:
                    process = subprocess.Popen(self.argv, cwd=root, env=environment,
                                               stdin=input_stream, stdout=subprocess.PIPE,
                                               stderr=subprocess.PIPE, start_new_session=True)
                except OSError as exc:
                    raise ProposerInfrastructureError("proposer could not be started") from exc
                output, _, timed_out, size_exceeded = _communicate_bounded(
                    process, SandboxConfig(wall_limit_seconds=self.timeout_seconds,
                                           max_output_bytes=self.max_output_bytes)
                )
                if timed_out:
                    raise ProposerInfrastructureError("proposer exceeded its time bound")
                if size_exceeded:
                    raise ProposerFieldError("proposer exceeded its output bound")
                if process.wait() != 0:
                    raise ProposerInfrastructureError("proposer exited unsuccessfully")
                try:
                    parsed = json.loads(output)
                except (ValueError, UnicodeError) as exc:
                    raise ProposerFieldError("proposer stdout must be one JSON object") from exc
                if not isinstance(parsed, dict):
                    raise ProposerFieldError("proposer stdout must be one JSON object")
                return parsed
        finally:
            if process is not None:
                _kill_process_group(process)
                process.wait()
                process.stdout.close()
                process.stderr.close()
