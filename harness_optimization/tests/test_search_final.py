from __future__ import annotations

from pathlib import Path

import pytest

from meta_harness.config import LiveAuthorization, ProtocolError
from meta_harness.experience import atomic_write_json, read_json
from meta_harness.final import freeze_winners, run_final, verify_freeze
from meta_harness.ranking import improves_quality, rank_candidates, ranked_pareto_frontier
from meta_harness.sandbox import ProcessBackend, SandboxConfig
from meta_harness.evaluation import evaluate_candidate
from meta_harness.evaluation_state import SEARCH_SCOPE
from meta_harness.search import run_search
from meta_harness.search_state import recover_search_state
from meta_harness.search_candidates import recover_pending_candidate
from meta_harness.solver import FakeSolver, SolverResponse


REPO = Path(__file__).resolve().parent.parent


def _yes_solver(counter=None):
    def respond(_text):
        if counter is not None:
            counter["calls"] += 1
        return SolverResponse("Reasoning.\nAnswer: yes", True)

    return FakeSolver(respond)


def test_search_freeze_final_and_terminal_resume(prepared_run, monkeypatch):
    layout, config, bundle, _ = prepared_run
    backend = ProcessBackend(SandboxConfig())
    calls = {"calls": 0}
    solver = _yes_solver(calls)
    baseline = (REPO / "candidates/baseline/harness.py").read_bytes()
    proposed = {"count": 0}

    def proposer(state, feedback):
        proposed["count"] += 1
        return {
            "source": baseline + f"\n# neutral variant {proposed['count']}\n".encode(),
            "candidate_id": f"variant{proposed['count']}",
            "parent_id": "baseline",
            "metadata": {
                "hypothesis": "A neutral source variant preserves behavior.",
                "expected_trade_off": "None for the offline fixture.",
                "evidence_refs": ["baseline"],
            },
        }

    state = run_search(
        layout,
        config=config,
        solver=solver,
        backend=backend,
        data_root=bundle.search.root,
        proposer=proposer,
    )
    assert state.completed_iterations >= config.search["min_iterations"]
    assert state.stop_reason in {"patience", "max_iterations"}
    before_resume = calls["calls"]

    def should_not_run(*args):
        raise AssertionError("terminal SEARCH redispatched the proposer")

    resumed = run_search(
        layout,
        config=config,
        solver=solver,
        backend=backend,
        data_root=bundle.search.root,
        proposer=should_not_run,
    )
    assert resumed.completed_iterations == state.completed_iterations
    assert calls["calls"] == before_resume

    manifest = freeze_winners(layout, config)
    assert len(manifest["frozen"]) == 1
    assert verify_freeze(layout, config) == []
    frozen_bytes = (layout.freeze_dir / "manifest.json").read_bytes()
    with pytest.raises(ProtocolError, match="freeze already exists"):
        freeze_winners(layout, config)
    assert (layout.freeze_dir / "manifest.json").read_bytes() == frozen_bytes

    auth = LiveAuthorization({"META_HARNESS_AUTH_FINAL": "1"})
    test_result = run_final(
        layout, config, solver, backend, auth, bundle.final.root, target="test"
    )
    validation_result = run_final(
        layout, config, solver, backend, auth, bundle.final.root, target="validation"
    )
    assert test_result["all_completed"] and validation_result["all_completed"]
    assert test_result["logical_evaluations"] == 8
    assert read_json(layout.final_target_results_dir("test") / "results.json")["target"] == "test"

    import meta_harness.data_workflow as data_workflow

    before = {path: path.read_bytes() for path in layout.root.rglob("*")
              if path.is_file() and "locks" not in path.parts}
    monkeypatch.setattr(data_workflow, "implementation_sha256", lambda: "changed-implementation")
    before_calls = calls["calls"]
    with pytest.raises(data_workflow.DataError, match="implementation source identity mismatch"):
        run_final(layout, config, solver, backend, auth, bundle.final.root, target="test")
    assert calls["calls"] == before_calls
    assert all(path.read_bytes() == content for path, content in before.items())


def test_record_checkpoints_resume_without_redispatch(prepared_run):
    layout, config, bundle, _ = prepared_run
    records = read_json(layout.search_records)["records"]
    labels = read_json(layout.labels_json)
    source = (REPO / "candidates/baseline/harness.py").read_bytes()
    backend = ProcessBackend(SandboxConfig())
    calls = {"calls": 0}

    def interrupt(_text):
        calls["calls"] += 1
        if calls["calls"] == 3:
            raise KeyboardInterrupt
        return SolverResponse("Answer: yes", True)

    with pytest.raises(KeyboardInterrupt):
        evaluate_candidate(
            layout,
            candidate_id="resume-case",
            candidate_source=source,
            records=records,
            labels=labels,
            data_root=bundle.search.root,
            config=config,
            solver=FakeSolver(interrupt),
            backend=backend,
            scope=SEARCH_SCOPE,
        )
    progress_files = list(layout.evaluation_progress_dir.glob("*.json"))
    assert len(progress_files) == 1
    completed_before = len(read_json(progress_files[0])["completed"])
    resumed_calls = {"calls": 0}
    result = evaluate_candidate(
        layout,
        candidate_id="resume-case",
        candidate_source=source,
        records=records,
        labels=labels,
        data_root=bundle.search.root,
        config=config,
        solver=_yes_solver(resumed_calls),
        backend=backend,
        scope=SEARCH_SCOPE,
    )
    assert result["completed"]
    assert resumed_calls["calls"] == len(records) - completed_before


def _rankable(candidate_id, f1=0.8, accuracy=0.8, mean=20, p95=40, source="b"):
    return {
        "candidate_id": candidate_id, "source_sha256": source * 64, "eligible": True,
        "metrics": {"macro_f1": f1, "accuracy": accuracy,
                    "context_stats": {"mean": mean, "p95": p95}},
    }


def test_ranking_preserves_every_tie_break_and_excludes_incomplete_candidates():
    candidates = [
        _rankable("f1", f1=0.9, accuracy=0.1, mean=1000),
        _rankable("accuracy", accuracy=0.9, mean=1000),
        _rankable("mean", mean=10, p95=999),
        _rankable("p95", p95=30),
        _rankable("source", source="a"),
        _rankable("a"), _rankable("b"),
        {**_rankable("ineligible", f1=1), "eligible": False},
        {**_rankable("incomplete", f1=1), "metrics": None},
    ]
    ordered = rank_candidates(list(reversed(candidates)))
    assert [row["candidate_id"] for row in ordered] == ["f1", "accuracy", "mean", "p95", "source", "a", "b"]
    assert [row["rank"] for row in ordered] == list(range(1, 8))


def test_pareto_tradeoffs_and_patience_quality_are_separate():
    candidates = [
        _rankable("quality", f1=0.9, mean=100, p95=100),
        _rankable("short", mean=10, p95=10),
        _rankable("equal", mean=10, p95=10),
        _rankable("dominated", f1=0.7, mean=200, p95=200),
    ]
    frontier = ranked_pareto_frontier(candidates)
    assert [row["candidate_id"] for row in frontier] == ["quality", "equal", "short"]
    # Context gains affect rank/Pareto, but never reset quality-based patience.
    assert not improves_quality(_rankable("best"), _rankable("shorter", mean=1, p95=1))
    assert improves_quality(_rankable("best"), _rankable("accurate", accuracy=0.9))
    assert improves_quality(_rankable("best"), _rankable("higher_f1", f1=0.9, accuracy=0.1))


def _neutral_proposal(iteration=1):
    return {
        "source": (REPO / "candidates/baseline/harness.py").read_bytes() + f"\n# variant {iteration}\n".encode(),
        "candidate_id": f"variant{iteration}", "parent_id": "baseline",
        "metadata": {"hypothesis": "Neutral variant", "expected_trade_off": "None",
                     "evidence_refs": ["baseline"]},
    }


def test_search_and_final_share_bounded_solver_fallback_policy(prepared_run):
    layout, config, bundle, _ = prepared_run
    calls = []

    def unavailable(_):
        calls.append(1)
        return SolverResponse("", False)

    solver = FakeSolver(unavailable)
    backend = ProcessBackend(SandboxConfig())
    state = run_search(
        layout, config=config, solver=solver, backend=backend, data_root=bundle.search.root,
        proposer=lambda state, feedback: _neutral_proposal(), stop_after_iterations=1,
    )
    assert state.stop_reason == "operator_stop" and state.completed_iterations == 1
    assert state.pending is None and state.proposer_inflight is None
    retry_limit = config.search["max_evaluation_attempts_per_invocation"]
    assert len(calls) == 2 * 4 * retry_limit
    assert all(row["metrics"]["completed_as_no_after_retries"] == 4 for row in state.ranking)
    freeze_winners(layout, config)
    auth = LiveAuthorization({"META_HARNESS_AUTH_FINAL": "1"})
    result = run_final(layout, config, solver, backend, auth, bundle.final.root, target="test")
    assert result["all_completed"] and len(calls) == 4 * 4 * retry_limit
    assert all(row["completed_as_no_after_retries"] == 4 and row["model_predictions"] == 0
               for row in result["harnesses"])
    before_resume = len(calls)
    run_final(layout, config, solver, backend, auth, bundle.final.root, target="test")
    assert len(calls) == before_resume


def test_freeze_rejects_reordered_published_ranking(prepared_run):
    layout, config, bundle, _ = prepared_run
    run_search(
        layout, config=config, solver=_yes_solver(), backend=ProcessBackend(SandboxConfig()),
        data_root=bundle.search.root, proposer=lambda state, feedback: _neutral_proposal(),
        stop_after_iterations=1,
    )
    ranking = read_json(layout.ranking_json)
    ranking["ranking"].reverse()
    atomic_write_json(layout.ranking_json, ranking)
    with pytest.raises(ProtocolError, match="ranking.json disagrees with canonical order"):
        freeze_winners(layout, config)
    assert not (layout.freeze_dir / "manifest.json").exists()


@pytest.mark.parametrize("receipt_written", [False, True])
def test_rejected_proposal_crash_recovers_one_charged_attempt(prepared_run, monkeypatch, receipt_written):
    import meta_harness.search_candidates as search_candidates

    layout, config, bundle, _ = prepared_run
    calls = []

    def invalid_proposer(state, feedback):
        calls.append(1)
        return {**_neutral_proposal(), "source": b"def broken("}

    original_receipt = search_candidates.record_rejected_receipt

    def crash_at_receipt(*args, **kwargs):
        if receipt_written:
            original_receipt(*args, **kwargs)
        raise KeyboardInterrupt

    monkeypatch.setattr(search_candidates, "record_rejected_receipt", crash_at_receipt)
    with pytest.raises(KeyboardInterrupt):
        run_search(
            layout, config=config, solver=_yes_solver(), backend=ProcessBackend(SandboxConfig()),
            data_root=bundle.search.root, proposer=invalid_proposer,
        )
    monkeypatch.setattr(search_candidates, "record_rejected_receipt", original_receipt)
    state = recover_search_state(layout, config, invalid_proposer)
    pending_source = recover_pending_candidate(layout, state)
    assert state.invalid_attempts == 1 and state.proposer_inflight is None
    assert state.completed_iterations == 0 and pending_source is None
    if not receipt_written:
        assert state.retry_context is not None
    recovered = recover_search_state(layout, config, invalid_proposer)
    recover_pending_candidate(layout, recovered)
    assert recovered.invalid_attempts == 1 and calls == [1]
    receipts = list(layout.proposer_receipts_dir.glob("*.json"))
    assert len(receipts) == 1 and read_json(receipts[0])["ok"] is False


def test_unknown_proposer_dispatch_is_not_repeated_on_resume(prepared_run):
    layout, config, bundle, _ = prepared_run
    calls = []

    def interrupted_proposer(state, feedback):
        calls.append(1)
        raise KeyboardInterrupt

    arguments = {
        "config": config, "solver": _yes_solver(), "backend": ProcessBackend(SandboxConfig()),
        "data_root": bundle.search.root, "proposer": interrupted_proposer,
    }
    with pytest.raises(KeyboardInterrupt):
        run_search(layout, **arguments)
    resumed = run_search(layout, **arguments)
    assert resumed.stop_reason == "proposer_infrastructure" and calls == [1]


@pytest.mark.parametrize("phase", ["baseline", "candidate"])
def test_search_resumes_interrupted_evaluation_before_proposing_again(prepared_run, phase):
    from meta_harness.search_state import load_search_state

    layout, config, bundle, _ = prepared_run
    solver_calls = []
    proposer_calls = []
    interrupt_at = 2 if phase == "baseline" else 6

    def interrupted_solver(_):
        solver_calls.append(1)
        if len(solver_calls) == interrupt_at:
            raise KeyboardInterrupt
        return SolverResponse("Answer: yes", True)

    def proposer(state, feedback):
        proposer_calls.append(1)
        return _neutral_proposal()

    arguments = {
        "config": config, "backend": ProcessBackend(SandboxConfig()),
        "data_root": bundle.search.root, "proposer": proposer,
        "stop_after_iterations": 1,
    }
    with pytest.raises(KeyboardInterrupt):
        run_search(layout, solver=FakeSolver(interrupted_solver), **arguments)

    interrupted = load_search_state(layout)
    assert interrupted["baseline_evaluated"] == (phase == "candidate")
    assert (interrupted["pending"] is not None) == (phase == "candidate")
    assert len(proposer_calls) == (phase == "candidate")

    def resumed_solver(_):
        solver_calls.append(1)
        return SolverResponse("Answer: yes", True)

    state = run_search(layout, solver=FakeSolver(resumed_solver), **arguments)
    assert state.stop_reason == "operator_stop" and state.completed_iterations == 1
    assert state.pending is None and len(proposer_calls) == 1
    # Eight records complete across the two harnesses. Only the interrupted
    # request is retried; completed baseline/candidate records are reused.
    assert len(solver_calls) == 9
    assert len(list(layout.proposer_receipts_dir.glob("*.json"))) == 1


def test_proposer_infrastructure_budget_is_durable_and_separate_from_invalid_attempts(prepared_run):
    from meta_harness.proposer import ProposerInfrastructureError
    from meta_harness.search_state import load_search_state

    layout, config, bundle, _ = prepared_run
    limit = int(config.search.get("max_proposer_infra_failures", 5))
    calls = []

    def proposer(state, feedback):
        calls.append(1)
        if len(calls) <= limit:
            raise ProposerInfrastructureError("proposer timed out")
        return _neutral_proposal()

    arguments = {
        "config": config, "solver": _yes_solver(), "backend": ProcessBackend(SandboxConfig()),
        "data_root": bundle.search.root, "proposer": proposer,
        "stop_after_iterations": 1,
    }
    state = run_search(layout, **arguments)
    assert state.stop_reason == "proposer_infrastructure"
    assert state.proposer_infra_failures == limit and state.invalid_attempts == 0
    assert state.completed_iterations == 0 and state.proposer_inflight is None
    assert load_search_state(layout)["proposer_infra_failures"] == limit
    assert len(calls) == limit
    assert run_search(layout, **arguments).stop_reason == "proposer_infrastructure"
    assert len(calls) == limit

    resumed = run_search(layout, resume_proposer_infrastructure=True, **arguments)
    assert resumed.stop_reason == "operator_stop" and resumed.completed_iterations == 1
    assert resumed.proposer_infra_resume_grants == 1
    assert resumed.proposer_infra_failures == limit and resumed.invalid_attempts == 0
    receipts = [read_json(path) for path in sorted(layout.proposer_receipts_dir.glob("*.json"))]
    assert len(receipts) == limit + 1
    assert all(not receipt["ok"] and receipt["extra"]["stage"] == "proposer"
               for receipt in receipts[:-1])
    assert receipts[-1]["ok"] and receipts[-1]["attempt"] == limit
