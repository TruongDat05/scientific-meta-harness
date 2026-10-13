from __future__ import annotations

import json

import pytest

from meta_harness.config import load_protocol
from meta_harness.data import DataError
from meta_harness.data_workflow import audit_sources, verify_external_dataset_identity
from meta_harness.experience import read_json
from meta_harness.final import freeze_winners
from meta_harness.resolver import ResolverError, RunResolver
from meta_harness.sandbox import ProcessBackend, SandboxConfig
from meta_harness.search import run_search
from meta_harness.solver import FakeSolver


def test_source_audit_and_preparation_bind_every_identity(prepared_run):
    layout, config, bundle, split = prepared_run
    report = audit_sources(bundle.search.root, bundle.final.root, config)
    assert report["ready"]
    assert all(not row["sample_count"] and not row["paper_count"] for row in report["overlaps"])
    assert split["split_sha256"] == read_json(layout.identities_json)["split_sha256"]
    assert read_json(layout.protocol_json)["solver"]["model"] == "example-model"
    verify_external_dataset_identity(
        layout, config, search_root=bundle.search.root, final_root=bundle.final.root
    )


def test_prepared_source_tampering_fails_closed(prepared_run):
    layout, config, bundle, _ = prepared_run
    path = bundle.search.root / "synthesis_dataset.json"
    records = json.loads(path.read_text(encoding="utf-8"))
    records[0]["claim"] += " changed"
    path.write_text(json.dumps(records), encoding="utf-8")
    with pytest.raises(DataError, match="identity mismatch"):
        verify_external_dataset_identity(layout, config, search_root=bundle.search.root)


def test_runtime_model_changes_protocol_identity():
    first = load_protocol(model="example-model")
    second = load_protocol(model="second-example-model")
    assert first.hash != second.hash
    assert first.identity_dict()["solver"]["model"] == "example-model"
    first_solver = first.solver
    second_solver = second.solver
    first_solver.pop("model")
    second_solver.pop("model")
    assert first_solver == second_solver
    assert first.parser == second.parser
    assert first.search == second.search


@pytest.mark.parametrize("entrypoint", ["resolver", "search", "freeze"])
def test_implementation_change_rejects_old_runs_without_rewriting_identity(prepared_run, monkeypatch, entrypoint):
    import meta_harness.data_workflow as data_workflow

    layout, config, bundle, _ = prepared_run
    before = {path: path.read_bytes() for path in layout.root.rglob("*") if path.is_file()}
    original_hash = read_json(layout.identities_json)["implementation_sha256"]
    monkeypatch.setattr(data_workflow, "implementation_sha256", lambda: "changed-implementation")

    def must_not_dispatch(*args):
        raise AssertionError("incompatible run reached a live boundary")

    with pytest.raises((DataError, ResolverError), match="implementation source identity mismatch"):
        if entrypoint == "resolver":
            RunResolver(layout.root).resolve(
                run_id=layout.root.name, model=config.solver["model"],
                runs=str(layout.root.parents[1]), protocol=config.protocol_id,
            )
        elif entrypoint == "search":
            run_search(
                layout, config=config, solver=FakeSolver(must_not_dispatch),
                backend=ProcessBackend(SandboxConfig()), data_root=bundle.search.root,
                proposer=must_not_dispatch,
            )
        else:
            freeze_winners(layout, config)
    assert all(path.read_bytes() == content for path, content in before.items())
    assert read_json(layout.identities_json)["implementation_sha256"] == original_hash
