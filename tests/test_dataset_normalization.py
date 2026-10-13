import pytest

from meta_harness.dataset_normalization import (
    NormalizationError,
    normalize_records,
    normalize_sections,
)


def _sections():
    return [
        {"section_id": "5", "parent_section_id": None, "section_name": "Experiments", "text": ""},
        {"section_id": "5.1", "parent_section_id": "5", "section_name": "Datasets and Evaluations", "text": "IEMOCAP and MELD datasets."},
        {"section_id": "5.1", "parent_section_id": "5", "section_name": "5.10 Hyperparameter Analysis", "text": "Dimension size analysis."},
        {"section_id": "5.1", "parent_section_id": "5", "section_name": "5.11 Error Analysis", "text": "Angry utterances are confused with Excited utterances."},
    ]


def test_normalize_sections_uses_heading_and_preserves_structure():
    normalized, report = normalize_sections("P", _sections())
    assert [section["section_id"] for section in normalized] == ["5", "5.1", "5.10", "5.11"]
    assert normalized[1]["parent_section_id"] == "5"
    assert normalized[2]["parent_section_id"] == "5"
    assert len(report["changed_sections"]) == 2
    assert normalized[0]["text"] == ""


def test_normalize_records_resolves_ambiguous_reference_from_claim_context():
    paper_sections = _sections()
    section_maps = {
        "P": [
            {
                "source_index": index,
                "source_section_id": source["section_id"],
                "canonical_section_id": normalized["section_id"],
                "section": normalized,
            }
            for index, (source, normalized) in enumerate(zip(paper_sections, normalize_sections("P", paper_sections)[0]))
        ]
    }
    records, changes = normalize_records(
        [{
            "paperid": "P",
            "request_id": 474,
            "section": ["5.1"],
            "claim": "The model confuses Angry utterances with Excited utterances.",
            "origin_statement": "Error analysis reports confusion between Angry and Excited.",
        }],
        section_maps,
    )
    assert records[0]["section"] == ["5.11"]
    assert changes[0]["canonical_section_id"] == "5.11"
    assert changes[0]["resolution"] == "claim_section_alignment"


def test_normalize_records_fails_on_a_tie():
    sections = [
        {"section_id": "2", "parent_section_id": None, "section_name": "A", "text": "same token"},
        {"section_id": "2", "parent_section_id": None, "section_name": "B", "text": "same token"},
    ]
    normalized, _ = normalize_sections("P", sections)
    section_maps = {
        "P": [
            {"source_index": i, "source_section_id": "2", "canonical_section_id": s["section_id"], "section": s}
            for i, s in enumerate(normalized)
        ]
    }
    with pytest.raises(NormalizationError, match="ambiguous section"):
        normalize_records(
            [{"paperid": "P", "request_id": 1, "section": ["2"], "claim": "same token", "origin_statement": "same token"}],
            section_maps,
        )


def test_normalize_ambiguous_reference_requires_unique_evidence_anchor():
    sections = [
        {"section_id": "7.1.x", "section_name": "Results", "text": "Results appear in Table 7."},
        {"section_id": "7.1.x~2", "section_name": "Examples", "text": "Examples appear in Figure 8."},
    ]
    maps = {"P": [{"source_index": i, "source_section_id": "7.1.x",
                   "canonical_section_id": s["section_id"], "section": s}
                  for i, s in enumerate(sections)]}
    record = {"paperid": "P", "request_id": 832, "section": ["7.1.x"],
              "claim": "Internet news increased.", "type": "chart", "item": "8"}
    normalized, changes = normalize_records([record], maps)
    assert normalized[0]["section"] == ["7.1.x~2"]
    assert changes[0]["resolution"] == "evidence_section_reference"
    sections[0]["text"] = "Results also appear in Figure 8."
    with pytest.raises(NormalizationError, match="ambiguous section"):
        normalize_records([record], maps)


def test_normalize_dataset_includes_validation_and_its_provenance(tmp_path):
    import hashlib
    import json
    from meta_harness.dataset_normalization import normalize_dataset
    from tests.fixtures.meta_harness.synthetic import build_synthetic_dataset

    source = build_synthetic_dataset(tmp_path / "source", n_papers=2, target_samples=4)
    validation = source.records[:2]
    source.record_path.write_text(json.dumps(source.records[2:]))
    paper_path = source.paper_path(validation[0]["paperid"])
    paper = json.loads(paper_path.read_text())
    paper["sections"].append({"section_id": "empty", "parent_section_id": None,
                              "section_name": "", "text": ""})
    paper_path.write_text(json.dumps(paper))
    source_paper = paper_path.read_bytes()
    original = json.dumps(validation).encode()
    (source.root / "valset.json").write_bytes(original)
    output = tmp_path / "normalized"
    manifest = normalize_dataset(source.root, output)
    assert json.loads((output / "valset.json").read_text()) == validation
    assert (output / "valset.source.json").read_bytes() == original
    assert manifest["source"]["valset_sha256"] == hashlib.sha256(original).hexdigest()
    assert manifest["output"]["validation_record_count"] == 2
    assert manifest["changed_validation_records"] == []
    normalized_paper = json.loads((output / "papers" / paper_path.name).read_text())
    assert normalized_paper["sections"] == paper["sections"][:-1]
    assert (output / "source-papers" / paper_path.name).read_bytes() == source_paper
    assert manifest["changed_papers"][0]["removed_empty_sections"] == paper["sections"][-1:]
    validation[0]["section"].append("empty")
    (source.root / "valset.json").write_text(json.dumps(validation))
    with pytest.raises(NormalizationError, match="requested empty section"):
        normalize_dataset(source.root, tmp_path / "invalid")
