"""Resolve a prepared run without changing its bound scientific identity."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .config import DEFAULT_PROTOCOL, ProtocolConfig, load_protocol
from .data_workflow import verify_external_dataset_identity
from .experience import RunLayout, read_run


class ResolverError(Exception):
    """Raised when CLI values conflict with a prepared run."""


@dataclass(frozen=True)
class ResolvedRun:
    repo_root: Path
    run_id: str
    runs_root: Path
    protocol_id: str
    data_root: Path | None
    config: ProtocolConfig
    bound_protocol_hash: str | None = None
    bound_data_root: Path | None = None

    @property
    def layout(self) -> RunLayout:
        return RunLayout(self.runs_root, self.protocol_id, self.run_id)


class RunResolver:
    def __init__(self, repo_root: Path, *, env: dict | None = None):
        self.repo_root = Path(repo_root).resolve()

    def resolve(
        self,
        *,
        run_id: str,
        model: str,
        runs: str | None = None,
        protocol: str | None = None,
    ) -> ResolvedRun:
        protocol_config = load_protocol(protocol or DEFAULT_PROTOCOL, model=model)
        runs_root = Path(runs or "runs")
        if not runs_root.is_absolute():
            runs_root = self.repo_root / runs_root
        runs_root = runs_root.resolve()
        layout = RunLayout(runs_root, protocol_config.protocol_id, run_id)

        bound_hash = None
        bound_root = None
        if layout.root.exists() and layout.run_json.exists():
            run = read_run(layout)
            bound_hash = run.get("protocol_hash")
            if bound_hash != protocol_config.hash:
                raise ResolverError(
                    f"run {run_id!r} is bound to a different protocol or model identity"
                )
            if run.get("data_root"):
                bound_root = Path(run["data_root"]).resolve()
            try:
                verify_external_dataset_identity(layout, protocol_config, search_root=bound_root)
            except Exception as exc:
                raise ResolverError("prepared run integrity check failed: " + str(exc)) from exc

        return ResolvedRun(
            repo_root=self.repo_root,
            run_id=run_id,
            runs_root=runs_root,
            protocol_id=protocol_config.protocol_id,
            data_root=bound_root,
            config=protocol_config,
            bound_protocol_hash=bound_hash,
            bound_data_root=bound_root,
        )
