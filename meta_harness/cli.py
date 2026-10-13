"""Unified offline and live command line interface."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
from pathlib import Path

from .config import DEFAULT_PROTOCOL, LiveAuthorization, ProtocolError, load_protocol
from .experience import RunLayout, RunLock, load_run, query_run
from .resolver import RunResolver, ResolverError
from .sandbox import BubblewrapBackend


def _fatal(message: str, code: int = 1) -> int:
    print(f"error: {message}", file=sys.stderr)
    return code


def _protocol(args):
    return load_protocol(args.protocol, model=args.model)


def _load_layout(args):
    resolved = RunResolver(Path.cwd()).resolve(
        run_id=args.run_id, runs=args.runs, protocol=args.protocol, model=args.model
    )
    return load_run(resolved.runs_root, resolved.protocol_id, resolved.run_id), resolved.config


def cmd_prepare(args) -> int:
    from .data_workflow import prepare_external_run

    protocol = _protocol(args)
    layout = RunLayout(Path(args.runs), protocol.protocol_id, args.run_id)
    if layout.root.exists():
        return _fatal(f"run already exists: {layout.root}")
    try:
        split = prepare_external_run(
            Path(args.search_data), Path(args.final_data), protocol, layout, args.run_id
        )
    except Exception as exc:  # noqa: BLE001
        return _fatal(f"prepare failed: {exc}")
    print(json.dumps({
        "status": "prepared",
        "run_id": args.run_id,
        "model": protocol.solver["model"],
        "search": split["SEARCH"]["sample_count"],
        "final": {
            name: pool["sample_count"]
            for name, pool in split["FINAL_TARGETS"].items()
        },
        "split_sha256": split["split_sha256"],
        "protocol_hash": protocol.hash,
    }, indent=2))
    return 0


def cmd_audit_data(args) -> int:
    from .data_workflow import audit_sources

    try:
        report = audit_sources(
            Path(args.search_data), Path(args.final_data), _protocol(args)
        )
    except Exception as exc:  # noqa: BLE001
        return _fatal(f"audit-data failed: {exc}")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["ready"] else 1


def cmd_preflight(args) -> int:
    protocol = _protocol(args)
    available, reason = BubblewrapBackend.available()
    print(json.dumps({
        "status": "ok" if available else "blocked",
        "protocol": protocol.protocol_id,
        "protocol_hash": protocol.hash,
        "model": protocol.solver["model"],
        "sandbox_backend": "bubblewrap" if available else None,
        "sandbox_secure": available,
        "sandbox_reason": reason,
    }, indent=2))
    return 0 if available else 1


def _dispatch_stage(stage: str, args) -> int:
    from . import stage_runs

    env = dict(os.environ)
    if getattr(args, f"live_{stage}", False):
        env[f"META_HARNESS_AUTH_{stage.upper()}"] = "1"
    try:
        resolved = RunResolver(Path(__file__).resolve().parent.parent, env=env).resolve(
            run_id=args.run_id,
            runs=args.runs,
            protocol=args.protocol,
            model=args.model,
        )
        auth = LiveAuthorization(env)
        if stage == "search":
            result = stage_runs.start_or_resume_search(
                resolved,
                auth,
                workers=args.workers,
                env=env,
                proposer_argv=shlex.split(args.proposer_command),
                proposer_files=args.proposer_file,
                proposer_configuration=(json.loads(Path(args.proposer_config).read_text(encoding="utf-8"))
                                        if args.proposer_config else None),
                proposer_environment=args.proposer_env,
                resume_proposer_infrastructure=args.resume_proposer_infrastructure,
                minimum_iterations=args.minimum_iterations,
                stop_after_iterations=args.stop_after_iterations,
            )
        elif stage == "final":
            result = stage_runs.start_or_resume_final(
                resolved,
                auth,
                workers=args.workers,
                env=env,
                target=args.target,
                retry_fallback_candidates=(set(args.candidate) if args.command == "retry-fallback" else None),
            )
        else:  # pragma: no cover
            return _fatal(f"unknown stage {stage!r}")
    except ResolverError as exc:
        return _fatal(str(exc))
    except Exception as exc:  # noqa: BLE001
        return _fatal(f"{stage}: {exc}", _stage_exit_code(exc))
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 1 if result.get("outcome", "").startswith("blocked") else 0


def _stage_exit_code(exc: BaseException) -> int:
    from . import stage_runs

    for exception, code in (
        (stage_runs.Unauthorized, stage_runs.ExitCode.unauthorized),
        (stage_runs.Locked, stage_runs.ExitCode.locked),
        (stage_runs.IntegrityFailure, stage_runs.ExitCode.integrity),
        (stage_runs.MissingPrerequisite, stage_runs.ExitCode.missing_prereq),
        (stage_runs.SandboxBlocked, stage_runs.ExitCode.sandbox_blocked),
    ):
        if isinstance(exc, exception):
            return code
    return stage_runs.ExitCode.error


def cmd_search(args) -> int:
    return _dispatch_stage("search", args)


def cmd_final(args) -> int:
    return _dispatch_stage("final", args)


def cmd_status(args) -> int:
    try:
        layout, _ = _load_layout(args)
    except (FileNotFoundError, ProtocolError, ResolverError) as exc:
        return _fatal(str(exc))
    run = json.loads(layout.run_json.read_text(encoding="utf-8"))
    rows = query_run(layout, filters={})
    print(json.dumps({
        "run_id": run.get("run_id"),
        "status": run.get("status"),
        "final_targets": run.get("final_targets"),
        "candidate_count": len(rows),
        "candidates": [
            {"candidate_id": row["candidate_id"], "status": row.get("status"), "score": row.get("score")}
            for row in rows
        ],
    }, indent=2))
    return 0


def cmd_freeze(args) -> int:
    from .final import freeze_winners

    try:
        layout, protocol = _load_layout(args)
        with RunLock(layout, "search"), RunLock(layout, "final"):
            manifest = freeze_winners(layout, protocol, top_k=args.top_k)
    except Exception as exc:
        return _fatal(str(exc))
    print(json.dumps(manifest, indent=2))
    return 0


def cmd_summarize(args) -> int:
    from .final import summarize_run

    try:
        layout, protocol = _load_layout(args)
        report = summarize_run(layout, protocol)
    except Exception as exc:
        return _fatal(str(exc))
    print(json.dumps(report, indent=2))
    return 0


def cmd_runs(args) -> int:
    protocol = _protocol(args)
    root = Path(args.runs) / protocol.protocol_id
    if args.runs_action == "list":
        run_ids = sorted(path.name for path in root.iterdir() if path.is_dir()) if root.exists() else []
        print(json.dumps({"runs": run_ids}, indent=2))
        return 0
    if not args.run_id:
        return _fatal(f"runs {args.runs_action} requires --run-id")
    try:
        layout = load_run(Path(args.runs), protocol.protocol_id, args.run_id)
    except FileNotFoundError as exc:
        return _fatal(str(exc))
    filters = {
        key: value for key, value in {
            "status": args.status,
            "min_score": args.min_score,
            "max_score": args.max_score,
            "claim_type": args.task,
            "candidate_id": args.candidate_id,
        }.items() if value is not None
    }
    print(json.dumps({"results": query_run(layout, filters=filters)}, indent=2))
    return 0


def _common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--runs", default="runs", help="run artifact root")
    parser.add_argument("--protocol", default=DEFAULT_PROTOCOL)
    parser.add_argument("--model", required=True, help="exact runtime model identifier")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m meta_harness")
    sub = parser.add_subparsers(dest="command", required=True)

    command = sub.add_parser("prepare")
    _common(command)
    command.add_argument("--search-data", required=True)
    command.add_argument("--final-data", required=True)
    command.add_argument("--run-id", required=True)
    command.set_defaults(func=cmd_prepare)

    command = sub.add_parser("audit-data")
    _common(command)
    command.add_argument("--search-data", required=True)
    command.add_argument("--final-data", required=True)
    command.set_defaults(func=cmd_audit_data)

    command = sub.add_parser("preflight")
    _common(command)
    command.set_defaults(func=cmd_preflight)

    command = sub.add_parser("search")
    _common(command)
    command.add_argument("--run-id", required=True)
    command.add_argument("--proposer-command", required=True)
    command.add_argument("--proposer-file", action="append", default=[], help="additional source/prompt dependency")
    command.add_argument("--proposer-config", help="non-secret behavioral configuration JSON file")
    command.add_argument("--proposer-env", action="append", default=[], help="explicit proposer authentication environment name")
    command.add_argument("--workers", type=int, default=1, metavar="N")
    command.add_argument("--minimum-iterations", type=int)
    command.add_argument("--stop-after-iterations", type=int)
    command.add_argument("--resume-proposer-infrastructure", action="store_true")
    command.add_argument("--live-search", action="store_true")
    command.set_defaults(func=cmd_search)

    command = sub.add_parser("freeze")
    _common(command)
    command.add_argument("--run-id", required=True)
    command.add_argument("--top-k", type=int, metavar="K")
    command.set_defaults(func=cmd_freeze)

    command = sub.add_parser("final")
    _common(command)
    command.add_argument("--run-id", required=True)
    command.add_argument("--target", required=True)
    command.add_argument("--workers", type=int, default=1, metavar="N")
    command.add_argument("--live-final", action="store_true")
    command.set_defaults(func=cmd_final)

    command = sub.add_parser("retry-fallback", help="recover only terminal fallback assignments in one FINAL target")
    _common(command)
    command.add_argument("--run-id", required=True)
    command.add_argument("--target", required=True)
    command.add_argument("--candidate", action="append", required=True)
    command.add_argument("--workers", type=int, default=1)
    command.add_argument("--live-final", action="store_true")
    command.set_defaults(func=cmd_final)

    for name, func in (("status", cmd_status), ("summarize", cmd_summarize)):
        command = sub.add_parser(name)
        _common(command)
        command.add_argument("--run-id", required=True)
        command.set_defaults(func=func)

    command = sub.add_parser("runs")
    _common(command)
    command.add_argument("runs_action", choices=("list", "show", "query"))
    command.add_argument("--run-id")
    command.add_argument("--status")
    command.add_argument("--min-score", type=float)
    command.add_argument("--max-score", type=float)
    command.add_argument("--task")
    command.add_argument("--candidate-id")
    command.set_defaults(func=cmd_runs)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except ProtocolError as exc:
        return _fatal(str(exc))
