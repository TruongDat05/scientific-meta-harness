from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path


REPO = Path(__file__).resolve().parent.parent


def run_cli(arguments):
    env = dict(os.environ)
    env.pop("META_HARNESS_AUTH_SEARCH", None)
    env.pop("META_HARNESS_AUTH_FINAL", None)
    return subprocess.run(
        [sys.executable, "-m", "meta_harness", *arguments],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
    )


def test_cli_prepare_status_and_offline_preflight(tmp_path, dataset_bundle):
    runs = tmp_path / "runs"
    common = ["--protocol", "test", "--model", "example-model", "--runs", str(runs)]
    prepared = run_cli([
        "prepare", *common,
        "--search-data", str(dataset_bundle.search.root),
        "--final-data", str(dataset_bundle.final.root),
        "--run-id", "cli-run",
    ])
    assert prepared.returncode == 0, prepared.stderr
    assert json.loads(prepared.stdout)["final"] == {"test": 4, "validation": 4}

    status = run_cli(["status", *common, "--run-id", "cli-run"])
    assert status.returncode == 0
    assert json.loads(status.stdout)["status"] == "prepared"

    preflight = run_cli(["preflight", *common])
    report = json.loads(preflight.stdout)
    assert report["model"] == "example-model"
    assert report["sandbox_secure"] is (preflight.returncode == 0)


def test_live_stages_fail_closed_without_stage_authorization(tmp_path):
    common = [
        "--protocol", "test", "--model", "example-model",
        "--runs", str(tmp_path / "runs"), "--run-id", "missing",
    ]
    search = run_cli([
        "search", *common, "--proposer-command", "python proposer.py"
    ])
    final = run_cli(["final", *common, "--target", "test"])
    assert search.returncode != 0 and "authorization" in search.stderr
    assert final.returncode != 0 and "authorization" in final.stderr


def test_cli_requires_explicit_model_identity():
    result = run_cli(["preflight"])
    assert result.returncode != 0
    assert "--model" in result.stderr


def test_operator_stages_compose_the_command_proposer_and_target_lifecycle_offline(prepared_run, monkeypatch):
    from meta_harness import stage_runs
    from meta_harness.config import LiveAuthorization
    from meta_harness.experience import is_stage_locked, read_json
    from meta_harness.resolver import RunResolver
    from meta_harness.sandbox import ProcessBackend, SandboxConfig
    from meta_harness.solver import FakeSolver, RemoteSolverClient, SolverResponse

    layout, config, _, _ = prepared_run
    untouched_validation = read_json(layout.run_json)["final_targets"]["validation"]
    resolved = RunResolver(REPO).resolve(
        run_id=layout.root.name, runs=str(layout.root.parents[1]),
        protocol=config.protocol_id, model=config.solver["model"],
    )
    # Only this offline test substitutes production dependencies. The real
    # command proposer still executes through its bounded subprocess contract.
    solver = FakeSolver(lambda _: SolverResponse("Answer: yes", True))
    monkeypatch.setattr(RemoteSolverClient, "create", lambda *args, **kwargs: solver)
    monkeypatch.setattr(stage_runs, "_ensure_secure_backend", lambda: ProcessBackend(SandboxConfig()))
    auth = LiveAuthorization({"META_HARNESS_AUTH_SEARCH": "1", "META_HARNESS_AUTH_FINAL": "1"})
    search = stage_runs.start_or_resume_search(
        resolved, auth, stop_after_iterations=1,
        proposer_argv=[sys.executable, str(REPO / "scripts/reference_proposer.py")],
    )
    assert search["outcome"] == "complete" and search["stop_reason"] == "operator_stop"
    assert read_json(layout.run_json)["status"] == "search_complete"
    assert is_stage_locked(layout, "search") is None
    final = stage_runs.start_or_resume_final(resolved, auth, target="test")
    assert final["all_completed"] and final["logical_evaluations"] == 8
    targets = read_json(layout.run_json)["final_targets"]
    assert targets["test"]["status"] == "final_complete"
    assert targets["validation"] == untouched_validation
    assert is_stage_locked(layout, "final") is None
