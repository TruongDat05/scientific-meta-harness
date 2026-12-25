from __future__ import annotations

import copy
import json

import pytest

from sysclaim import entailed_claim_generator as generator


@pytest.fixture
def evidence(monkeypatch):
    monkeypatch.setattr(generator, "_image_bytes", lambda path: (b"original image", "image/png"))
    plan = {
        "source_ids": ["V1", "T1", "T2"],
        "text_fact_ids": ["F1", "F2"],
        "reasoning_type": "parallel",
        "fact_snapshots": [
            {"fact_id": "FV", "source_id": "V1", "modality": "visual", "locator": "row A"},
            {"fact_id": "F1", "source_id": "T1", "modality": "text", "quote": "alpha"},
            {"fact_id": "F2", "source_id": "T2", "modality": "text", "quote": "beta"},
        ],
    }
    visuals = {"V1": {"image_path": "unused.png", "caption_source_id": "C1", "printed_label": "1"}}
    texts = {
        "T1": {"source_type": "paragraph", "text": "alpha " * 150},
        "T2": {"source_type": "paragraph", "text": "beta " * 150},
        "C1": {"source_type": "caption", "text": "The original visual caption."},
    }
    return plan, visuals, texts


def packet(evidence, **options):
    plan, visuals, texts = evidence
    return generator._evidence_packet(
        plan, "The proposed claim.", visuals, texts,
        max_chars_per_source=800, max_total_text_chars=600, **options)


def verify(evidence):
    plan, visuals, texts = evidence
    return generator._verify_claim(
        plan, "The proposed claim.", object(), visual_map=visuals, text_map=texts,
        run_source_ablations=True, max_chars_per_source=800, max_total_text_chars=600,
        verifier_max_output_tokens=256, ablation_max_output_tokens=256)


def test_unsupported_fragments_reject_full_verdict_before_ablations(evidence, monkeypatch):
    calls = []

    def respond(client, **kwargs):
        calls.append(kwargs["stage"])
        return {
            "entailment": "yes", "visual_needed": "yes",
            "reasoning_type_valid": "yes", "conflict": "no",
            "unsupported_fragments": ["The causal conclusion is unsupported."],
        }

    monkeypatch.setattr(generator, "_json_call_limited", respond)
    result = verify(evidence)

    assert result["passed"] is False
    assert result["early_stop"] == "full_evidence"
    assert result["full_evidence"]["unsupported_fragments"]
    assert result["source_ablations"] == []
    assert result["text_only_ablation"]["status"] == "not_run"
    assert calls == ["full_verifier"]


@pytest.mark.parametrize("removed", ["T1", "T2", "C1"])
def test_direct_omission_preserves_surviving_excerpts(evidence, removed):
    full, full_images = packet(evidence)
    reduced, reduced_images = packet(evidence, omit_source_id=removed)

    assert reduced["text_sources"] == [s for s in full["text_sources"] if s["source_id"] != removed]
    assert reduced["image_manifest"] == full["image_manifest"]
    assert reduced_images == full_images
    assert reduced["removed_source_id"] == removed
    assert any(s["truncated"] for s in full["text_sources"])


def test_visual_and_text_only_omissions_keep_captions_and_original_packet(evidence):
    full, images = packet(evidence)
    original = copy.deepcopy(full)
    visual_removed, visual_images = generator._reduce_evidence_packet(full, images, omit_source_id="V1")
    text_only, no_images = generator._reduce_evidence_packet(full, images, omit_all_images=True)

    assert visual_removed["text_sources"] == text_only["text_sources"] == full["text_sources"]
    assert any(s["source_id"] == "C1" for s in text_only["text_sources"])
    assert visual_removed["image_manifest"] == text_only["image_manifest"] == []
    assert visual_images == no_images == []
    assert packet(evidence, omit_source_id="V1") == (visual_removed, visual_images)
    assert packet(evidence, omit_all_images=True) == (text_only, no_images)
    text_only["text_sources"][0]["text"] = "changed copy"
    assert full == original


@pytest.mark.parametrize("diagnostics", [{}, {"unsupported_fragments": []}])
def test_verification_uses_one_frozen_packet_and_reuses_equal_ablations(evidence, monkeypatch, diagnostics):
    calls = []
    loads = []
    monkeypatch.setattr(generator, "_image_bytes", lambda path: (loads.append(path) or b"original image", "image/png"))

    def respond(client, **kwargs):
        calls.append((kwargs["stage"], json.loads(kwargs["user"]), list(kwargs["images"])))
        if kwargs["stage"] == "full_verifier":
            return {"entailment": "yes", "visual_needed": "yes",
                    "reasoning_type_valid": "yes", "conflict": "no", **diagnostics}
        return {"status": "insufficient"}

    monkeypatch.setattr(generator, "_json_call_limited", respond)
    result = verify(evidence)

    assert result["passed"] is True
    assert loads == ["unused.png"]
    assert result["ablation_requests_reused"] == 1
    assert result["source_ablations"][0]["reused_from"] == "text_only_ablation"
    assert [stage for stage, _, _ in calls] == [
        "full_verifier", "text_only_ablation", "source_ablation", "source_ablation"]
    full = calls[0][1]
    assert calls[1][1]["text_sources"] == full["text_sources"]
    assert calls[1][1]["image_manifest"] == []
    assert calls[1][2] == []
    for _, reduced, remaining_images in calls[2:]:
        assert reduced["text_sources"] == [
            s for s in full["text_sources"] if s["source_id"] != reduced["removed_source_id"]]
        assert reduced["image_manifest"] == full["image_manifest"]
        assert remaining_images == calls[0][2]
