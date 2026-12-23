from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from meta_harness.data_generation import PipelineConfig, prepare_project
from meta_harness.data_generation import sysclaim_pipeline as pipeline


PACKAGE = Path(__file__).resolve().parents[1] / "meta_harness" / "data_generation"
TOY_PAPER = PACKAGE / "examples" / "toy_paper"


def test_source_manifest_binds_integrated_modules():
    manifest = json.loads((PACKAGE / "SOURCE_MANIFEST.json").read_text(encoding="utf-8"))
    assert hashlib.sha256(
        (PACKAGE / manifest["source_manifest"]).read_bytes()
    ).hexdigest() == manifest["source_manifest_sha256"]
    upstream = json.loads((PACKAGE / manifest["source_manifest"]).read_text(encoding="utf-8"))
    upstream_hashes = {
        row["file"]: row["sha256"]
        for row in upstream["original_modules"] + upstream["integration_modules"]
    }
    internal_modules = "|".join(Path(row["source"]).stem for row in manifest["modules"])
    for module in manifest["modules"]:
        path = PACKAGE / module["destination"]
        assert path.is_file()
        assert hashlib.sha256(path.read_bytes()).hexdigest() == module["integrated_sha256"]
        assert upstream_hashes[module["source"]] == module["source_sha256"]
        original = re.sub(
            rf"(?m)^([ \t]*)from \.({internal_modules}) import ",
            r"\1from \2 import ", path.read_text(encoding="utf-8"),
        )
        assert hashlib.sha256(original.encode("utf-8")).hexdigest() == module["source_sha256"]


def test_prepare_project_isolated_copy_preserves_source(tmp_path):
    source_hashes = {
        path.relative_to(TOY_PAPER): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in TOY_PAPER.rglob("*")
        if path.is_file()
    }

    copied = prepare_project(TOY_PAPER, tmp_path / "run")

    assert copied == (tmp_path / "run" / "project").resolve()
    assert {
        path.relative_to(copied): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in copied.rglob("*")
        if path.is_file()
    } == source_hashes
    assert {
        path.relative_to(TOY_PAPER): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in TOY_PAPER.rglob("*")
        if path.is_file()
    } == source_hashes


def test_data_generation_module_help_is_independent_from_meta_harness_cli():
    result = subprocess.run(
        [sys.executable, "-m", "meta_harness.data_generation", "--help"],
        cwd=PACKAGE.parents[1],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0
    assert "scripted_demo" in result.stdout
    assert "--output" in result.stdout


def test_pipeline_config_keeps_source_defaults():
    config = PipelineConfig()

    assert config.main_file is None
    assert config.engine == "pdflatex"
    assert config.sampling == {
        "n_bundles": 4,
        "seed": 42,
        "check_image_paths": True,
    }


def test_existing_output_is_preserved(tmp_path):
    output = tmp_path / "run"
    output.mkdir()
    sentinel = output / "keep.txt"
    sentinel.write_text("keep", encoding="utf-8")
    with pytest.raises(FileExistsError):
        prepare_project(TOY_PAPER, output)
    assert sentinel.read_text(encoding="utf-8") == "keep"


def test_overlapping_project_is_rejected(tmp_path):
    paper = tmp_path / "paper"
    paper.mkdir()
    for output in (paper, paper / "nested", tmp_path):
        with pytest.raises(ValueError, match="separate"):
            prepare_project(paper, output)


def test_missing_live_configuration_fails_before_output(tmp_path, monkeypatch):
    for role in ("TEXT", "VISION"):
        for key in ("ENDPOINT", "MODEL", "TOKEN"):
            monkeypatch.delenv(f"SYSCLAIM_{role}_{key}", raising=False)
    output = tmp_path / "run"
    with pytest.raises(ValueError, match="SYSCLAIM_TEXT_ENDPOINT"):
        pipeline.run_pipeline(TOY_PAPER, output)
    assert not output.exists()


def test_runner_retains_shortfalls_and_filters_failed_claims(tmp_path, monkeypatch):
    """Rejected parents must never reach refutation; failed negatives cannot form pairs."""
    parents = [
        {"claim_id": "accepted", "label": "entailed", "validation": {"passed": True}},
        {"claim_id": "failed", "label": "entailed", "validation": {"passed": False}},
        {"claim_id": "wrong-label", "label": "refuted", "validation": {"passed": True}},
    ]
    monkeypatch.setattr(pipeline, "flatten_latex_paper", lambda *a, **kw: (TOY_PAPER / "main.tex", {}))
    monkeypatch.setattr(pipeline, "extract_latex_figures_and_tables", lambda *a, **kw: [])
    monkeypatch.setattr(pipeline, "sample_evidence_bundles", lambda *a, **kw: ([{"bundle_id": "bundle"}], {}))
    monkeypatch.setattr(pipeline, "extract_factual_inventory", lambda *a, **kw: {})
    monkeypatch.setattr(pipeline, "generate_entailed_claims", lambda *a, **kw: {"claims": parents})
    calls = []

    def refute(bundle, inventory, parent, **kwargs):
        calls.append(parent["claim_id"])
        return {"claims": [
            {"claim_id": "negative-pass", "validation": {"passed": True}},
            {"claim_id": "negative-fail", "validation": {"passed": False}},
        ], "shortfall": 1}

    monkeypatch.setattr(pipeline, "generate_refuted_claims", refute)
    result = pipeline.run_pipeline(
        TOY_PAPER, tmp_path / "run", text_client=object(), vision_client=object(),
        config=PipelineConfig(engine="tectonic"),
    )
    assert calls == ["accepted"]
    assert len(result["claim_pairs"]) == 1
    assert result["claim_pairs"][0]["refuted"]["claim_id"] == "negative-pass"
    assert result["refuted_results"][0]["shortfall"] == 1
    assert (tmp_path / "run" / "pipeline_result.json").is_file()
