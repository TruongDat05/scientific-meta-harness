import json
import threading
from pathlib import Path

import pytest

from meta_harness.config import load_protocol
from meta_harness.evaluation import evaluate_candidate
from meta_harness.metrics import (
    evaluate_results,
    opaque_trace_id,
    parse_answer,
)
from meta_harness.experience import read_json
from meta_harness.sandbox import ExecutionResult, ProcessBackend, SandboxConfig
from meta_harness.solver import FakeSolver, SolverResponse


def test_parse_answer_strict():
    assert parse_answer("... Answer: yes")["prediction"] == "yes"
    assert parse_answer("... Answer: no")["prediction"] == "no"
    assert parse_answer("... Answer: maybe")["prediction"] is None
    assert parse_answer("the final answer is: Answer: yes")["prediction"] == "yes"
    assert parse_answer("no answer marker")["prediction"] is None


def test_parse_answer_last_terminal_wins():
    r = parse_answer("Answer: no ... Therefore the final answer is: Answer: yes")
    assert r["prediction"] == "yes"


def test_parse_answer_rejects_non_terminal_marker():
    r = parse_answer("Answer: yes but maybe no")
    assert r["prediction"] is None
    assert r["parse_reason"] == "Answer: marker is not terminal"


def _rec(label, prediction, claim_type="direct", ctx=500, req=1200):
    return {
        "label": label,
        "prediction": prediction,
        "claim_type": claim_type,
        "context_chars": ctx,
        "request_bytes": req,
    }


def test_perfect_metrics():
    cfg = load_protocol(model="example-model")
    records = [_rec(True, "yes"), _rec(False, "no")] * 3
    m = evaluate_results(records, cfg)
    assert m["accuracy"] == 1.0
    assert m["macro_f1"] == 1.0
    assert m["parse_coverage"] == 1.0
    assert m["parse_failures"] == 0


def test_parse_failures_penalize_both_metrics():
    cfg = load_protocol(model="example-model")
    records = [
        _rec(True, "yes"),
        _rec(False, "no"),
        _rec(True, None),  # parse failure on gold-yes -> FN
        _rec(False, None),  # parse failure on gold-no -> FP
    ]
    m = evaluate_results(records, cfg)
    assert m["accuracy"] == 0.5
    assert m["parse_failures"] == 2
    assert m["parse_coverage"] == 0.5
    # parse failures mapped to wrong class -> they subtract from both precision/recall
    assert m["macro_f1"] < 1.0
    assert m["confusion"]["tp"] == 1 and m["confusion"]["tn"] == 1
    assert m["confusion"]["fp"] == 1 and m["confusion"]["fn"] == 1


def test_context_stats_and_buckets():
    cfg = load_protocol(model="example-model")
    records = [
        _rec(True, "yes", ctx=500, req=1000),
        _rec(False, "no", ctx=5000, req=2000),
        _rec(True, "yes", ctx=15000, req=3000),
        _rec(False, "no", ctx=60000, req=4000),
    ]
    m = evaluate_results(records, cfg)
    cs = m["context_stats"]
    assert cs["mean"] == 5000 + (500 + 5000 + 15000 + 60000) / 4 - 5000  # mean
    assert m["request_bytes"]["mean"] == 2500
    assert set(m["by_context_bucket"].keys()) == {"small", "medium", "xlarge"}
    assert m["request_bytes"]["mean"] >= 0


def test_method_metrics():
    cfg = load_protocol(model="example-model")
    records = [
        _rec(True, "yes", claim_type="direct"),
        _rec(False, "yes", claim_type="direct"),
        _rec(True, "no", claim_type="parallel"),
    ]
    m = evaluate_results(records, cfg)
    assert set(m["by_method"].keys()) == {"direct", "parallel"}
    assert m["by_method"]["direct"]["count"] == 2


def test_opaque_trace_id_non_reversible():
    a = opaque_trace_id(b"seed", "digest1")
    b = opaque_trace_id(b"seed", "digest1")
    c = opaque_trace_id(b"seed", "digest2")
    assert a == b
    assert a != c
    assert a.startswith("trace:")


@pytest.fixture
def evaluation_case(prepared_run):
    layout, config, bundle, _ = prepared_run
    return {
        "layout": layout,
        "candidate_id": "checkpoint-case",
        "candidate_source": (Path(__file__).resolve().parent.parent / "candidates/baseline/harness.py").read_bytes(),
        "records": read_json(layout.search_records)["records"],
        "labels": read_json(layout.labels_json),
        "data_root": bundle.search.root,
        "config": config,
        "backend": ProcessBackend(SandboxConfig()),
    }


@pytest.mark.parametrize("scope", ["SEARCH", "FINAL:test"])
def test_retry_preserves_valid_answers_and_distinguishes_terminal_fallbacks(evaluation_case, scope):
    responses = iter([
        SolverResponse("Answer: yes", True),
        SolverResponse("Answer: maybe", True),
        SolverResponse("", False),
        SolverResponse("Answer: no", True),
    ])
    first = evaluate_candidate(
        **evaluation_case, scope=scope, solver=FakeSolver(lambda _: next(responses))
    )
    assert first["metrics"] is None and not first["completed"]
    assert first["completed_predictions"] == 2
    assert first["parse_failures"] == first["infrastructure_failed"] == 1
    layout = evaluation_case["layout"]
    path, = layout.evaluation_progress_dir.glob("*.json")
    saved = read_json(path)["completed"]
    calls = []

    def fail_again(_):
        calls.append(1)
        return SolverResponse("unparseable", True)

    completed = evaluate_candidate(
        **evaluation_case, scope=scope, solver=FakeSolver(fail_again),
        fallback_solver_failures_to_no=True,
    )
    assert len(calls) == 2
    assert completed["completed"]
    assert completed["model_predictions"] == completed["completed_as_no_after_retries"] == 2
    assert completed["metrics"]["model_parse_coverage"] == 0.5
    progress = read_json(path)
    assert all(entry in progress["completed"] for entry in saved)
    assert [entry["position"] for entry in progress["completed"]] == [0, 1, 2, 3]
    statuses = [json.loads(line)["status"] for line in layout.evaluation_ledger.read_text().splitlines()]
    assert statuses == ["completed", "parse_failed", "infrastructure_failed", "completed",
                        "completed_as_no_after_retries", "completed_as_no_after_retries"]

    def check_private_schema(value):
        if isinstance(value, dict):
            assert not {"sample_id", "label", "prediction", "claim", "messages", "response"} & value.keys()
            for item in value.values():
                check_private_schema(item)
        elif isinstance(value, list):
            for item in value:
                check_private_schema(item)

    check_private_schema(progress)
    for record in evaluation_case["records"]:
        assert record["sample_id"] not in path.read_text()
        assert record["claim"] not in path.read_text()


def test_completed_request_must_reconstruct_before_cache_reuse(evaluation_case):
    evaluate_candidate(**evaluation_case, solver=FakeSolver(lambda _: SolverResponse("Answer: yes", True)))
    layout = evaluation_case["layout"]
    path, = layout.evaluation_progress_dir.glob("*.json")
    checkpoint, ledger = path.read_bytes(), layout.evaluation_ledger.read_bytes()
    changed = list(evaluation_case["records"])
    changed[0] = {**changed[0], "claim": changed[0]["claim"] + " Altered claim."}

    def must_not_dispatch(_):
        raise AssertionError("incompatible saved request reached the solver")

    with pytest.raises(ValueError, match="disagrees with durable progress"):
        evaluate_candidate(**{**evaluation_case, "records": changed}, solver=FakeSolver(must_not_dispatch))
    assert path.read_bytes() == checkpoint
    assert layout.evaluation_ledger.read_bytes() == ledger


@pytest.mark.parametrize("corruption", ["duplicate_position", "aggregate_count"])
def test_corrupt_checkpoints_fail_before_dispatch(evaluation_case, corruption):
    evaluate_candidate(**evaluation_case, solver=FakeSolver(lambda _: SolverResponse("Answer: yes", True)))
    layout = evaluation_case["layout"]
    path, = layout.evaluation_progress_dir.glob("*.json")
    progress = read_json(path)
    if corruption == "duplicate_position":
        progress["completed"][1]["position"] = progress["completed"][0]["position"]
    else:
        progress["aggregate"]["records_total"] += 1
    path.write_text(json.dumps(progress))
    corrupt_bytes = path.read_bytes()

    def must_not_dispatch(_):
        raise AssertionError("corrupt checkpoint reached the solver")

    with pytest.raises(ValueError, match="evaluation (progress|aggregate)"):
        evaluate_candidate(**evaluation_case, solver=FakeSolver(must_not_dispatch))
    assert path.read_bytes() == corrupt_bytes


@pytest.mark.parametrize("workers", [1, 2])
def test_worker_refill_and_checkpoint_order(evaluation_case, monkeypatch, workers):
    import meta_harness.evaluation_state as evaluation_state

    third_dispatched = threading.Event()
    counter_lock = threading.Lock()
    calls = 0
    original_write = evaluation_state.write_evaluation_progress

    def respond(_):
        nonlocal calls
        with counter_lock:
            calls += 1
            ordinal = calls
        if workers == 1 and ordinal > 1:
            path, = evaluation_case["layout"].evaluation_progress_dir.glob("*.json")
            assert len(read_json(path)["completed"]) == ordinal - 1
        if ordinal == 3:
            third_dispatched.set()
        return SolverResponse("Answer: yes", True)

    def write_checkpoint(path, progress):
        if workers > 1 and len(progress["completed"]) == 1:
            # A finished worker refills while the checkpoint owner is blocked.
            assert third_dispatched.wait(5), "refill waited for checkpoint consumption"
        original_write(path, progress)

    monkeypatch.setattr(evaluation_state, "write_evaluation_progress", write_checkpoint)
    result = evaluate_candidate(**evaluation_case, solver=FakeSolver(respond), workers=workers)
    assert result["completed"] and calls == len(evaluation_case["records"])


def test_cooperative_stop_keeps_completed_work_resumable(evaluation_case):
    stop = threading.Event()

    def stop_after_first(_):
        stop.set()
        return SolverResponse("Answer: yes", True)

    interrupted = evaluate_candidate(
        **evaluation_case, solver=FakeSolver(stop_after_first), stop_event=stop
    )
    assert interrupted["completed_predictions"] == 1
    assert not interrupted["completed"] and interrupted["metrics"] is None
    calls = []

    def respond(_):
        calls.append(1)
        return SolverResponse("Answer: yes", True)

    assert evaluate_candidate(**evaluation_case, solver=FakeSolver(respond))["completed"]
    assert len(calls) == len(evaluation_case["records"]) - 1


@pytest.mark.parametrize("timed_out", [False, True])
def test_sandbox_failures_never_become_solver_fallbacks(evaluation_case, monkeypatch, timed_out):
    import meta_harness.evaluation as evaluation

    monkeypatch.setattr(evaluation, "run_candidate_single", lambda *args: ExecutionResult(
        ok=False, timed_out=timed_out,
        error="candidate timed out" if timed_out else "candidate output exceeded size bound",
    ))

    def must_not_dispatch(_):
        raise AssertionError("sandbox failure reached the solver")

    result = evaluate_candidate(
        **evaluation_case, solver=FakeSolver(must_not_dispatch), fallback_solver_failures_to_no=True
    )
    assert not result["completed"] and result["metrics"] is None
    assert result["completed_as_no_after_retries"] == 0
    assert result["infrastructure_failed" if timed_out else "candidate_invalid"] == len(evaluation_case["records"])
    assert not list(evaluation_case["layout"].evaluation_progress_dir.glob("*.json"))
