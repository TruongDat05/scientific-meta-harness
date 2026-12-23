"""Real TeX rendering with the upstream scripted transport; no model inference."""

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


REPO = Path(__file__).resolve().parents[1]
PAPER = REPO / "meta_harness/data_generation/examples/toy_paper"


def test_scripted_cli_renders_and_validates_all_four_reasoning_types(tmp_path):
    engine = "pdflatex" if shutil.which("pdflatex") else "tectonic"
    if not shutil.which(engine):
        pytest.skip("requires pdfLaTeX or Tectonic with the article and preview packages")
    before = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in PAPER.rglob("*.tex")}
    output = tmp_path / "run"
    completed = subprocess.run(
        [sys.executable, "-m", "meta_harness.data_generation", str(PAPER),
         "--output", str(output), "--mode", "scripted_demo", "--engine", engine],
        cwd=REPO, capture_output=True, text=True, timeout=180,
    )
    assert completed.returncode == 0, completed.stderr
    result = json.loads((output / "pipeline_result.json").read_text(encoding="utf-8"))
    assert result["actual_model_inference"] is False
    assert result["summary"] == {
        "visuals": 3, "bundles": 1, "entailed_claims": 4,
        "refuted_claims": 4, "validated_pairs": 4,
    }
    assert {p["entailed"]["reasoning_type"] for p in result["claim_pairs"]} == {
        "direct", "parallel", "sequential", "analytical",
    }
    for pair in result["claim_pairs"]:
        parent, negative = pair["entailed"], pair["refuted"]
        assert parent["validation"]["passed"] is True
        assert negative["validation"]["passed"] is True
        assert negative["parent_claim_id"] == parent["claim_id"]
        assert negative["refutation_reasoning_type"] == parent["reasoning_type"]
        assert negative["validation"]["text_only_ablation"]["verdict"] == "insufficient"
        assert all(x["verdict"] == "insufficient" for x in negative["validation"]["source_ablations"])
        assert pair["validation_basis"] == "scripted_fixture"
    from PIL import Image, ImageChops

    for visual in result["visuals"]:
        with Image.open(visual["image_path"]) as image:
            assert min(image.size) > 20
            assert ImageChops.difference(image.convert("RGB"), Image.new("RGB", image.size, "white")).getbbox()
    assert {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in before} == before
