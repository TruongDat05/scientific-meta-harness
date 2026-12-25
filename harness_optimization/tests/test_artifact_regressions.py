"""Offline reproductions for ownership, backend identity, and report snapshots."""

from __future__ import annotations

import json
import multiprocessing
import os
from pathlib import Path

import pytest

from meta_harness.config import LiveAuthorization, ProtocolError
from meta_harness.experience import LockConflict, RunLayout, RunLock, is_stage_locked, read_json
from meta_harness.final import freeze_winners, run_final, summarize_run
from meta_harness.sandbox import ProcessBackend, SandboxConfig
from meta_harness.evaluation import evaluate_candidate
from meta_harness.search import run_search
from meta_harness.solver import DefaultHttpTransport, FakeSolver, RemoteSolverClient, SolverResponse


BASELINE = Path(__file__).resolve().parent.parent / "candidates/baseline/harness.py"
AUTH = LiveAuthorization({"META_HARNESS_AUTH_SEARCH": "1", "META_HARNESS_AUTH_FINAL": "1"})


def _paused_lock_owner(root, ready, finish):
    # Pause at the real create-before-PID-write window in a separate process.
    import meta_harness.experience as experience

    original_dump = experience.json.dump

    def paused_dump(*args, **kwargs):
        ready.set()
        if not finish.wait(10):
            raise RuntimeError("lock test timed out")
        return original_dump(*args, **kwargs)

    experience.json.dump = paused_dump
    with RunLock(RunLayout(Path(root), "test", "lock-run"), "search"):
        pass


def test_lock_excludes_another_process_before_pid_is_written(tmp_path):
    context = multiprocessing.get_context("spawn")
    ready, finish = context.Event(), context.Event()
    owner = context.Process(target=_paused_lock_owner, args=(str(tmp_path), ready, finish))
    owner.start()
    contender = RunLock(RunLayout(tmp_path, "test", "lock-run"), "search")
    try:
        assert ready.wait(10)
        assert is_stage_locked(contender.layout, "search") is not None
        with pytest.raises(LockConflict):
            contender.acquire()
    finally:
        contender.release()
        finish.set()
        owner.join(10)
    assert owner.exitcode == 0
    assert is_stage_locked(contender.layout, "search") is None


def test_release_cannot_remove_a_replacement_owners_lock(tmp_path):
    layout = RunLayout(tmp_path, "test", "lock-run")
    first, second = RunLock(layout, "final"), RunLock(layout, "final")
    first.acquire()
    try:
        # Simulate an external/legacy tool replacing the pathname while held.
        first.path.unlink()
        second.acquire()
        published = second.path.read_bytes()
        first.release()
        assert second.path.read_bytes() == published
        assert is_stage_locked(layout, "final") is not None
    finally:
        first.release()
        second.release()


def test_lock_metadata_is_not_ownership_and_release_keeps_the_inode(tmp_path):
    layout = RunLayout(tmp_path, "test", "lock-run")
    layout.ensure_dirs()
    lock = RunLock(layout, "search")
    lock.path.write_text(json.dumps({"pid": os.getpid(), "holder": "stale"}))
    assert is_stage_locked(layout, "search") is None
    with lock:
        inode = lock.path.stat().st_ino
        assert is_stage_locked(layout, "search") == lock.holder
    assert lock.path.stat().st_ino == inode


def _exit_while_holding_lock(root):
    lock = RunLock(RunLayout(Path(root), "test", "lock-run"), "search")
    lock.acquire()
    os._exit(0)


def test_owner_process_exit_releases_the_lock_without_unlinking(tmp_path):
    owner = multiprocessing.get_context("spawn").Process(
        target=_exit_while_holding_lock, args=(str(tmp_path),)
    )
    owner.start()
    owner.join(10)
    assert owner.exitcode == 0
    lock = RunLock(RunLayout(tmp_path, "test", "lock-run"), "search")
    inode = lock.path.stat().st_ino
    with lock:
        assert lock.path.stat().st_ino == inode


def _remote(config, calls, *, endpoint="https://one.example.invalid/v1", key="first-key", deployment="v1"):
    def post(*args, **kwargs):
        calls.append(1)
        return type("Response", (), {"status_code": 200, "content":
                    b'{"choices":[{"message":{"content":"Answer: yes"}}]}'})()

    return RemoteSolverClient.create(
        config, AUTH,
        env={"API_URL": endpoint, "API_KEY": key, "API_BACKEND_ID": deployment},
        transport=DefaultHttpTransport(config, post=post, sleep=lambda _: None),
    )


def _evaluate(prepared, solver, *, scope="SEARCH"):
    layout, config, bundle, _ = prepared
    return evaluate_candidate(
        layout, candidate_id="backend-case", candidate_source=BASELINE.read_bytes(),
        records=read_json(layout.search_records)["records"],
        labels=read_json(layout.labels_json), data_root=bundle.search.root,
        config=config, solver=solver, backend=ProcessBackend(SandboxConfig()), scope=scope,
    )


def _snapshot(layout):
    return {str(path.relative_to(layout.root)): path.read_bytes()
            for path in layout.root.rglob("*") if path.is_file() and "locks" not in path.parts}


@pytest.mark.parametrize("scope", ["SEARCH", "FINAL:test"])
@pytest.mark.parametrize("change", [{"endpoint": "https://two.example.invalid/v1"}, {"deployment": "v2"}])
def test_resume_rejects_backend_change_before_dispatch(prepared_run, scope, change):
    layout, config, _, _ = prepared_run
    calls = []
    assert _evaluate(prepared_run, _remote(config, calls), scope=scope)["completed"]
    before = _snapshot(layout)
    count = len(calls)
    with pytest.raises(ProtocolError, match="backend.*identity"):
        _evaluate(prepared_run, _remote(config, calls, **change), scope=scope)
    assert len(calls) == count
    assert _snapshot(layout) == before


def test_key_rotation_and_equivalent_endpoint_can_resume(prepared_run):
    layout, config, _, _ = prepared_run
    calls = []
    assert _evaluate(prepared_run, _remote(config, calls))["completed"]
    count = len(calls)
    resumed = _remote(config, calls, endpoint="https://ONE.example.invalid:443/v1/chat/completions/", key="rotated-key")
    assert _evaluate(prepared_run, resumed)["completed"]
    assert len(calls) == count
    identity = (layout.config_dir / "backend.json").read_text()
    assert all(value not in identity for value in ("first-key", "rotated-key", "one.example.invalid"))


def test_unbound_existing_progress_is_not_assigned_a_backend(prepared_run):
    layout, config, _, _ = prepared_run
    calls = []
    _evaluate(prepared_run, _remote(config, calls))
    (layout.config_dir / "backend.json").unlink(missing_ok=True)
    before = _snapshot(layout)
    with pytest.raises(ProtocolError, match="backend.*missing"):
        _evaluate(prepared_run, _remote(config, calls))
    assert _snapshot(layout) == before


@pytest.mark.parametrize("endpoint", [
    "https://user:private-password@example.invalid/v1",
    "https://example.invalid/v1?token=private-token",
    "https://example.invalid/v1#private-fragment",
])
def test_credential_bearing_urls_fail_without_exposing_the_url(test_config, endpoint):
    calls = []
    with pytest.raises(ProtocolError) as error:
        _remote(test_config, calls, endpoint=endpoint)
    assert "API_URL" in str(error.value)
    assert "private-" not in str(error.value)
    assert not calls


def _terminal_search(prepared, solver):
    layout, config, bundle, _ = prepared

    def proposer(state, feedback):
        iteration = state.completed_iterations + 1
        return {"source": BASELINE.read_bytes() + f"\n# variant {iteration}\n".encode(),
                "candidate_id": f"variant{iteration}", "parent_id": "baseline",
                "metadata": {"hypothesis": "Neutral variant", "expected_trade_off": "None",
                             "evidence_refs": ["baseline"]}}

    return run_search(
        layout, config=config, solver=solver, backend=ProcessBackend(SandboxConfig()),
        data_root=bundle.search.root, proposer=proposer,
    )


def test_terminal_search_and_final_reject_backend_changes(prepared_run):
    layout, config, bundle, _ = prepared_run
    calls = []
    solver = _remote(config, calls)
    _terminal_search(prepared_run, solver)
    freeze_winners(layout, config)
    backend = ProcessBackend(SandboxConfig())
    run_final(layout, config, solver, backend, AUTH, bundle.final.root, target="test")
    before = _snapshot(layout)
    changed = _remote(config, calls, endpoint="https://two.example.invalid/v1")
    with pytest.raises(ProtocolError, match="backend.*identity"):
        _terminal_search(prepared_run, changed)
    for target in ("test", "validation"):
        with pytest.raises(ProtocolError, match="backend.*identity"):
            run_final(layout, config, changed, backend, AUTH, bundle.final.root, target=target)
    assert _snapshot(layout) == before


@pytest.fixture
def completed_final(prepared_run):
    layout, config, bundle, _ = prepared_run
    _terminal_search(prepared_run, FakeSolver(lambda _: SolverResponse("Answer: yes", True)))
    freeze_winners(layout, config)
    backend = ProcessBackend(SandboxConfig())
    for target in ("test", "validation"):
        solver = FakeSolver(lambda _: SolverResponse("", False))
        result = run_final(layout, config, solver, backend, AUTH, bundle.final.root, target=target)
        assert result["all_completed"]
        assert all(row["completed_as_no_after_retries"] == 4 for row in result["harnesses"])
    return prepared_run, backend


@pytest.mark.parametrize("answer", ["yes", "no"])
def test_summary_rejects_stale_results_after_interrupted_fallback_recovery(completed_final, answer):
    prepared, backend = completed_final
    layout, config, bundle, _ = prepared
    published = (layout.final_target_results_dir("test") / "results.json").read_bytes()
    untouched = (list(layout.final_target_private_dir("validation").rglob("*"))
                 + list(layout.final_target_progress_dir("test").glob("final_variant*.json"))
                 + list(layout.freeze_dir.rglob("*"))
                 + [layout.final_target_results_dir("validation") / "results.json", layout.search_state_json])
    preserved = {path: path.read_bytes() for path in untouched if path.is_file()}
    calls = []

    def interrupt(_):
        calls.append(1)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return SolverResponse(f"Answer: {answer}", True)

    with pytest.raises(KeyboardInterrupt):
        run_final(layout, config, FakeSolver(interrupt), backend, AUTH, bundle.final.root,
                  target="test", retry_fallback_candidates={"baseline"})
    assert (layout.final_target_results_dir("test") / "results.json").read_bytes() == published
    assert all(path.read_bytes() == content for path, content in preserved.items())
    before = _snapshot(layout)
    with pytest.raises(ProtocolError, match="inconsistent.*test.*baseline"):
        summarize_run(layout, config)
    assert _snapshot(layout) == before

    # The same recovery command resumes and publishes matching target metrics.
    run_final(layout, config, FakeSolver(lambda _: SolverResponse(f"Answer: {answer}", True)),
              backend, AUTH, bundle.final.root, target="test", retry_fallback_candidates={"baseline"})
    report = summarize_run(layout, config)
    baseline = next(row for row in report["combined_final"] if row["candidate_id"] == "baseline")
    assert baseline["records_total"] == 8
    assert baseline["completed_as_no_after_retries"] == 4
    assert baseline["model_predictions"] == 4
    assert report["final_targets"]["test"]["harnesses"][0]["completed_as_no_after_retries"] == 0
    assert report["final_targets"]["validation"]["harnesses"][0]["completed_as_no_after_retries"] == 4
    assert all(path.read_bytes() == content for path, content in preserved.items())


def test_summary_pools_counts_and_reports_the_same_target_snapshots(completed_final):
    prepared, _ = completed_final
    layout, config, _, _ = prepared
    before = _snapshot(layout)
    report = summarize_run(layout, config)
    for row in report["combined_final"]:
        targets = [next(h for h in result["harnesses"] if h["candidate_id"] == row["candidate_id"])
                   for result in report["final_targets"].values()]
        assert row["records_total"] == sum(h["records_total"] for h in targets)
        assert row["confusion"] == {key: sum(h["confusion"][key] for h in targets)
                                    for key in row["confusion"]}
        assert row["completed_as_no_after_retries"] == sum(h["completed_as_no_after_retries"] for h in targets)
    assert _snapshot(layout) == before
