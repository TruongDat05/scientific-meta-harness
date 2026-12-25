"""Shared operator composition for live SEARCH and FINAL stages.

This is the authoritative package-level composition seam. The
`python -m meta_harness` CLI resolves arguments and calls exactly one of these
functions; no stage logic is duplicated elsewhere. Each stage:

- performs its own explicit authorization (SEARCH and FINAL are separate);
- passes the relevant secure-sandbox / proposer / solver preflight,
- acquires its own exclusive per-run stage lock,
- persists an honest terminal or resumable run.json state on every exit path,
- returns a stable, sanitized exit code and never prints or forwards credentials.

The live functions never accept injected ``backend``/``solver/proposer`` objects:
they always construct production (secure) dependencies, so a ``secure=False``
backend or an arbitrary in-process proposer can never enter an authorized path.
"""

from __future__ import annotations

from pathlib import Path

from .baseline import verify_canonical_baseline_identity
from .config import LiveAuthorization, ProtocolError
from .data_workflow import (
    final_target_specs,
    verify_external_dataset_identity,
)
from .experience import (
    LockConflict,
    RunLock,
    read_json,
    update_run,
    read_run_status,
    STATUS_FROZEN,
    STATUS_SEARCH_COMPLETE,
    STATUS_SEARCH_RUNNING,
    STATUS_SEARCH_RESUMABLE,
    STATUS_SEARCH_BLOCKED,
    STATUS_SEARCH_FAILED,
    STATUS_FINAL_COMPLETE,
    STATUS_FINAL_RUNNING,
    STATUS_FINAL_RESUMABLE,
    STATUS_FINAL_FAILED,
)
from .resolver import ResolvedRun
from .sandbox import BubblewrapBackend, SandboxConfig, SandboxUnavailable, resolve_backend


class ExitCode:
    ok = 0
    error = 1
    unauthorized = 2
    locked = 3
    integrity = 4
    missing_prereq = 5
    sandbox_blocked = 6


def _ensure_secure_backend() -> BubblewrapBackend:
    """Resolve and preflight a production sandbox before stage work.

    ProcessBackend is test-only and can never be selected for a live stage.
    """
    try:
        backend = resolve_backend(SandboxConfig(), allow_test_backend=False)
    except SandboxUnavailable as exc:
        raise SandboxBlocked(f"secure sandbox unavailable on this host: {exc}") from exc
    secure_ok, reason = BubblewrapBackend.available()
    if not secure_ok:
        raise SandboxBlocked(f"secure sandbox does not pass preflight: {reason}")
    return backend


def _ensure_run(resolved: ResolvedRun):
    """Verify and return an already prepared run's layout.

    A directory that exists without a valid ``run.json`` (partial/interrupted
    preparation) is explicitly rejected rather than silently reused.
    """
    layout = resolved.layout
    if layout.root.exists() and layout.run_json.exists():
        try:
            identities = read_json(layout.identities_json)
            verify_canonical_baseline_identity(identities)
            verify_external_dataset_identity(
                layout, resolved.config, search_root=resolved.data_root
            )
        except Exception as exc:  # noqa: BLE001
            raise IntegrityFailure(f"prepared run identity is not valid: {exc}") from exc
        return layout
    if not layout.root.exists():
        raise MissingPrerequisite("run is not prepared; run the prepare command first")
    raise IntegrityFailure(
        f"run directory exists without a valid run.json (partial preparation): {layout.root}"
    )


class OperatorError(Exception):
    EXIT = ExitCode.error


class Unauthorized(OperatorError):
    EXIT = ExitCode.unauthorized


class Locked(OperatorError):
    EXIT = ExitCode.locked


class IntegrityFailure(OperatorError):
    EXIT = ExitCode.integrity


class MissingPrerequisite(OperatorError):
    EXIT = ExitCode.missing_prereq


class SandboxBlocked(OperatorError):
    EXIT = ExitCode.sandbox_blocked


# ---------------------------------------------------------------------------
# SEARCH
# ---------------------------------------------------------------------------
def start_or_resume_search(
    resolved: ResolvedRun, auth: LiveAuthorization, *, workers: int = 1,
    env: dict | None = None, proposer_argv: list[str],
    proposer_files=(), proposer_configuration: dict | None = None,
    proposer_environment=(),
    resume_proposer_infrastructure: bool = False,
    minimum_iterations: int | None = None,
    stop_after_iterations: int | None = None,
) -> dict:
    """Run authorized SEARCH with production dependencies and an exclusive lock."""
    from .search import run_search

    try:
        auth.require_search()
    except ProtocolError as exc:
        raise Unauthorized(str(exc)) from exc
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise OperatorError("--workers must be a positive integer")

    backend = _ensure_secure_backend()
    proposer = _build_command_proposer(
        resolved, proposer_argv, files=proposer_files,
        configuration=proposer_configuration, environment_names=proposer_environment, env=env,
    )
    from .solver import RemoteSolverClient

    solver = RemoteSolverClient.create(resolved.config, auth, env=env, transport=None)
    layout = _ensure_run(resolved)

    try:
        with RunLock(layout, "search"):
            if resume_proposer_infrastructure:
                from .search_state import load_search_state

                stored = load_search_state(layout)
                limit = int(resolved.config.search.get("max_proposer_infra_failures", 5))
                if (read_run_status(layout) != STATUS_SEARCH_BLOCKED
                        or not stored
                        or stored.get("stop_reason") != "proposer_infrastructure"
                        or stored.get("proposer_inflight") is not None
                        or stored.get("proposer_infra_failures", 0) <
                        limit * (stored.get("proposer_infra_resume_grants", 0) + 1)):
                    raise OperatorError("SEARCH is not eligible for proposer infrastructure resume")
            # A later SEARCH invocation must never downgrade a terminal/frozen/
            # final lifecycle state. If already terminal-inert, still run the
            # (idempotent) resume but preserve the authoritative status.
            inherits_terminal = (read_run_status(layout) in _SEARCH_INERT_TERMINAL
                                 and not resume_proposer_infrastructure
                                 and not (stop_after_iterations is not None
                                          and read_run_status(layout) == STATUS_SEARCH_COMPLETE))
            if not inherits_terminal:
                update_run(layout, status=STATUS_SEARCH_RUNNING)
            try:
                state = run_search(
                    layout, config=resolved.config, solver=solver, backend=backend,
                    data_root=resolved.data_root, proposer=proposer, workers=workers,
                    resume_proposer_infrastructure=resume_proposer_infrastructure,
                    minimum_iterations=minimum_iterations,
                    stop_after_iterations=stop_after_iterations,
                )
            except BaseException as exc:  # checkpoints also survive interruption
                if not inherits_terminal:
                    _mark_search_failure(layout, exc)
                raise
            if not inherits_terminal:
                if state.stop_reason in ("max_iterations", "patience", "operator_stop"):
                    update_run(layout, status=STATUS_SEARCH_COMPLETE, stop_reason=state.stop_reason,
                               completed_iterations=state.completed_iterations)
                elif state.stop_reason in ("proposal_invalid", "proposer_infrastructure", "candidate_infrastructure"):
                    update_run(layout, status=STATUS_SEARCH_BLOCKED, stop_reason=state.stop_reason,
                               completed_iterations=state.completed_iterations)
                else:
                    update_run(layout, status=STATUS_SEARCH_RESUMABLE, stop_reason=state.stop_reason,
                               completed_iterations=state.completed_iterations)
            return _search_report(state, workers=workers)
    except LockConflict as exc:
        raise Locked(str(exc)) from exc


def _mark_search_failure(layout, exc) -> None:
    from .proposer import ProposerInfrastructureError

    if isinstance(exc, (ProposerInfrastructureError,)) or _is_infra_error(exc):
        update_run(layout, status=STATUS_SEARCH_RESUMABLE, error_category=_safe_category(type(exc).__name__))
    elif isinstance(exc, ValueError):
        update_run(layout, status=STATUS_SEARCH_FAILED, error_category="integrity/state")
    else:
        update_run(layout, status=STATUS_SEARCH_RESUMABLE, error_category=_safe_category(type(exc).__name__))


def _is_infra_error(exc) -> bool:
    name = type(exc).__name__
    return "Infra" in name or "Timeout" in name or "SolverFailure" in name


_SEARCH_INERT_TERMINAL = frozenset(
    {STATUS_SEARCH_COMPLETE, STATUS_SEARCH_BLOCKED, STATUS_SEARCH_FAILED, STATUS_FROZEN,
     STATUS_FINAL_RUNNING, STATUS_FINAL_RESUMABLE, STATUS_FINAL_COMPLETE, STATUS_FINAL_FAILED}
)


def _search_report(state, *, workers: int) -> dict:
    return {
        "stage": "search",
        "outcome": ("blocked_invalid_proposal" if state.stop_reason == "proposal_invalid" else
                    "blocked_infrastructure" if state.stop_reason in
                    {"proposer_infrastructure", "candidate_infrastructure"} else
                    "complete" if state.stop_reason in {"max_iterations", "patience", "operator_stop"} else
                    "resumable"),
        "workers": workers,
        "stop_reason": state.stop_reason,
        "completed_iterations": state.completed_iterations,
        "best_candidate": (state.best or {}).get("candidate_id"),
        "ranking": [c["candidate_id"] for c in (state.ranking or [])],
    }


def _build_command_proposer(resolved: ResolvedRun, argv: list[str] | None,
                            *, files=(), configuration=None, environment_names=(), env=None):
    """Compose the generic external proposer; candidates keep strict isolation."""
    from .proposer import CommandProposer

    if not argv:
        raise MissingPrerequisite(
            "live SEARCH requires --proposer-command"
        )
    return CommandProposer(resolved.layout, argv=argv, config=resolved.config,
                           files=files, configuration=configuration,
                           environment_names=environment_names, env=env)


# ---------------------------------------------------------------------------
# FINAL
# ---------------------------------------------------------------------------
def start_or_resume_final(
    resolved: ResolvedRun, auth: LiveAuthorization, *, workers: int = 1,
    env: dict | None = None, target: str | None = None,
    retry_fallback_candidates: set[str] | None = None,
) -> dict:
    """Run authorized FINAL with production dependencies and an exclusive lock."""
    from .final import freeze_winners, run_final, verify_freeze, terminal_search_state
    from .solver import RemoteSolverClient

    try:
        auth.require_final()
    except ProtocolError as exc:
        raise Unauthorized(str(exc)) from exc

    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise OperatorError("--workers must be a positive integer")
    if target not in final_target_specs(resolved.config):
        raise OperatorError("FINAL requires a configured --target")

    backend = _ensure_secure_backend()
    layout = _ensure_run(resolved)

    # Require a terminal, integrity-valid SEARCH state.
    stored, problems = terminal_search_state(layout, resolved.config)
    if stored is None or problems:
        raise MissingPrerequisite(f"SEARCH is not terminal/integrity-valid: {problems}")
    try:
        with RunLock(layout, "final"):
            _update_final_target(layout, target, STATUS_FINAL_RUNNING)
            try:
                # Freeze is create-once/immutable; on resume verify and reuse an
                # identical existing freeze, and fail closed on conflict/corruption.
                manifest_path = layout.freeze_dir / "manifest.json"
                if manifest_path.exists():
                    problems = verify_freeze(layout, resolved.config)
                    if problems:
                        raise IntegrityFailure(f"existing freeze is corrupted/conflicting: {problems}")
                else:
                    if retry_fallback_candidates is not None:
                        raise MissingPrerequisite("fallback recovery requires an existing immutable freeze")
                    freeze_winners(layout, resolved.config)
                results = run_final(
                    layout, resolved.config,
                    RemoteSolverClient.create(resolved.config, auth, env=env, transport=None),
                    backend, auth,
                    _final_data_root(layout),
                    workers=workers, target=target,
                    retry_fallback_candidates=retry_fallback_candidates,
                )
            except BaseException:  # preserve a resumable status on Ctrl+C too
                _update_final_target(layout, target, STATUS_FINAL_RESUMABLE)
                raise
            if results.get("all_completed"):
                _update_final_target(
                    layout, target, STATUS_FINAL_COMPLETE,
                    logical_evaluations=results.get("logical_evaluations"),
                )
            else:
                _update_final_target(
                    layout, target, STATUS_FINAL_RESUMABLE,
                    logical_evaluations=results.get("logical_evaluations"),
                )
            return {
                "stage": "final",
                "target": target,
                "harnesses": len(results["harnesses"]),
                "logical_evaluations": results["logical_evaluations"],
                "records_total": results["records_total"],
                "all_completed": results.get("all_completed"),
                "workers": workers,
                "fallback_recovery": results.get("fallback_recovery"),
            }
    except LockConflict as exc:
        raise Locked(str(exc)) from exc
    except IntegrityFailure:
        _update_final_target(layout, target, STATUS_FINAL_FAILED)
        raise


def _final_data_root(layout) -> Path:
    run = read_json(layout.run_json)
    roots = run.get("data_roots")
    if not isinstance(roots, dict) or not isinstance(roots.get("final"), str):
        raise IntegrityFailure("FINAL data root is missing")
    return Path(roots["final"]).resolve()


def _update_final_target(
    layout, target: str, status: str, *, logical_evaluations: int | None = None,
) -> None:
    run = read_json(layout.run_json)
    targets = run.get("final_targets")
    if not isinstance(targets, dict) or target not in targets:
        raise IntegrityFailure(f"FINAL target state is missing: {target!r}")
    row = dict(targets[target])
    row["status"] = status
    if logical_evaluations is not None:
        row["logical_evaluations"] = logical_evaluations
    targets = dict(targets)
    targets[target] = row
    statuses = [
        value.get("status")
        for value in targets.values() if isinstance(value, dict)
    ]
    overall_status = (
        STATUS_FINAL_COMPLETE if statuses and all(
            value == STATUS_FINAL_COMPLETE for value in statuses
        )
        else STATUS_FINAL_RUNNING if STATUS_FINAL_RUNNING in statuses
        else STATUS_FINAL_FAILED if STATUS_FINAL_FAILED in statuses
        else STATUS_FINAL_RESUMABLE
    )
    update_run(
        layout,
        status=overall_status,
        final_targets=targets,
        logical_evaluations=sum(
            int(value.get("logical_evaluations", 0))
            for value in targets.values() if isinstance(value, dict)
        ),
    )


def _safe_category(msg: str) -> str:
    return " ".join(str(msg).split())[:120]
