"""Shared offline fixtures."""

from __future__ import annotations

import json
import socket
import shutil
from types import SimpleNamespace

import pytest

from meta_harness.config import load_protocol
from meta_harness.data_workflow import prepare_external_run
from meta_harness.experience import RunLayout
from tests.fixtures.meta_harness.synthetic import build_synthetic_dataset


@pytest.fixture(autouse=True)
def block_network(monkeypatch):
    """Fail any accidental in-process HTTP/socket dispatch before it occurs."""
    def denied(*args, **kwargs):
        raise AssertionError("network access is forbidden in offline tests")

    monkeypatch.setattr(socket.socket, "connect", denied)
    monkeypatch.setattr(socket, "create_connection", denied)
    import requests
    import urllib.request
    monkeypatch.setattr(requests.sessions.Session, "request", denied)
    monkeypatch.setattr(urllib.request, "urlopen", denied)


@pytest.fixture
def protocol():
    return load_protocol(model="example-model")


@pytest.fixture
def test_config():
    return load_protocol("test", model="example-model")


@pytest.fixture
def dataset_bundle(tmp_path):
    search = build_synthetic_dataset(
        tmp_path / "search", n_papers=2, target_samples=4, seed=1, paper_prefix="S"
    )
    search.record_path.replace(search.root / "synthesis_dataset.json")

    final = build_synthetic_dataset(
        tmp_path / "final", n_papers=2, target_samples=4, seed=2, paper_prefix="T"
    )
    validation = build_synthetic_dataset(
        tmp_path / "validation", n_papers=2, target_samples=4, seed=3, paper_prefix="V"
    )
    shutil.copytree(validation.root / "papers", final.root / "papers", dirs_exist_ok=True)
    shutil.copytree(validation.root / "images", final.root / "images", dirs_exist_ok=True)
    (final.root / "valset.json").write_text(
        json.dumps(validation.records), encoding="utf-8"
    )
    return SimpleNamespace(search=search, final=final)


@pytest.fixture
def prepared_run(tmp_path, test_config, dataset_bundle):
    layout = RunLayout(tmp_path / "runs", test_config.protocol_id, "offline-run")
    split = prepare_external_run(
        dataset_bundle.search.root,
        dataset_bundle.final.root,
        test_config,
        layout,
        "offline-run",
    )
    return layout, test_config, dataset_bundle, split
