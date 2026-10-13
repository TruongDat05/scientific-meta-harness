"""Deterministic, paper-preserving normalization for the local SciVer release.

The downloaded release contains parser artifacts: repeated section identifiers,
unnumbered subsection placeholders, and a small number of empty structural
parents. This module never changes section text, captions, labels, or images. It
only assigns unique runtime section IDs from paper headings where possible,
otherwise using stable occurrence suffixes, and records every mapping in a
manifest. Ambiguous record references are resolved by deterministic lexical
alignment and fail closed when no unique winner exists.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path


class NormalizationError(ValueError):
    """Raised when source data cannot be normalized without guessing."""


_ARABIC_HEADING = re.compile(r"^\s*(\d+(?:\.\d+)+)(?:\s|\.)")
_ROMAN_HEADING = re.compile(r"^\s*([IVXLCDM]+)\.(\d+(?:\.\d+)*)(?:\s|\.)", re.I)
_TOKEN = re.compile(r"[a-z0-9]{3,}")
_STOPWORDS = frozenset(
    "a about above after again all also an and are as at be because been before "
    "being between both but by can could did do does doing down during each for "
    "from further had has have having he her here hers herself him himself his "
    "how i if in into is it its itself just me more most my myself no nor not of "
    "on once only or other our ours ourselves out over own same she should so some "
    "such than that the their theirs them themselves then there these they this "
    "those through to too under until up very was we were what when where which "
    "while who whom why will with would you your yours yourself yourselves"
    .split()
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _roman_value(value: str) -> int | None:
    values = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}
    total = 0
    previous = 0
    for char in value.upper()[::-1]:
        current = values.get(char)
        if current is None:
            return None
        if current < previous:
            total -= current
        else:
            total += current
            previous = current
    return total


def heading_section_id(section_name: object) -> str | None:
    """Return an explicit numeric section ID encoded in a paper heading."""
    if not isinstance(section_name, str):
        return None
    match = _ARABIC_HEADING.match(section_name)
    if match:
        return match.group(1)
    match = _ROMAN_HEADING.match(section_name)
    if match:
        roman = _roman_value(match.group(1))
        if roman is not None:
            return f"{roman}.{match.group(2)}"
    return None


def _unique_suffix(base: str, occurrence: int, used: set[str]) -> str:
    candidate = f"{base}~{occurrence}"
    serial = occurrence
    while candidate in used:
        serial += 1
        candidate = f"{base}~{serial}"
    return candidate


def normalize_sections(paper_id: str, sections: list[dict]) -> tuple[list[dict], dict]:
    """Canonicalize section IDs while preserving order and section content."""
    if not isinstance(sections, list) or not sections:
        raise NormalizationError(f"paper {paper_id!r} has no sections list")

    source_ids = []
    for index, section in enumerate(sections):
        if not isinstance(section, dict):
            raise NormalizationError(f"paper {paper_id!r} section[{index}] is not an object")
        source_id = section.get("section_id")
        if not isinstance(source_id, str) or not source_id.strip():
            raise NormalizationError(f"paper {paper_id!r} section[{index}] has invalid section_id")
        source_ids.append(source_id)

    counts = Counter(source_ids)
    occurrence = defaultdict(int)
    used: set[str] = set()
    assignments: list[dict] = []
    normalized: list[dict] = []

    for index, source in enumerate(sections):
        source_id = source_ids[index]
        occurrence[source_id] += 1
        ordinal = occurrence[source_id]
        heading_id = heading_section_id(source.get("section_name"))

        if counts[source_id] == 1:
            canonical_id = source_id
            reason = "source_id_unique"
        elif ordinal == 1:
            canonical_id = source_id
            reason = "source_id_first_occurrence"
        elif heading_id and heading_id not in used:
            canonical_id = heading_id
            reason = "explicit_heading_id"
        else:
            canonical_id = _unique_suffix(source_id, ordinal, used)
            reason = "stable_occurrence_suffix"

        if canonical_id in used:
            raise NormalizationError(
                f"paper {paper_id!r} normalization produced duplicate canonical ID {canonical_id!r}"
            )
        used.add(canonical_id)
        assignments.append(
            {
                "source_index": index,
                "source_section_id": source_id,
                "canonical_section_id": canonical_id,
                "heading_section_id": heading_id,
                "reason": reason,
            }
        )

    first_by_source: dict[str, str] = {}
    for assignment in assignments:
        first_by_source.setdefault(
            assignment["source_section_id"], assignment["canonical_section_id"]
        )
    assignment_by_index = {a["source_index"]: a for a in assignments}

    for index, source in enumerate(sections):
        item = dict(source)
        assignment = assignment_by_index[index]
        item["section_id"] = assignment["canonical_section_id"]
        raw_parent = source.get("parent_section_id")
        canonical_parent = None
        if raw_parent is not None:
            if not isinstance(raw_parent, str) or not raw_parent.strip():
                raise NormalizationError(
                    f"paper {paper_id!r} section[{index}] has invalid parent_section_id"
                )
            heading_id = assignment["heading_section_id"]
            heading_parent = heading_id.rsplit(".", 1)[0] if heading_id and "." in heading_id else None
            if heading_parent in used:
                canonical_parent = heading_parent
            elif raw_parent in first_by_source:
                canonical_parent = first_by_source[raw_parent]
            else:
                raise NormalizationError(
                    f"paper {paper_id!r} section[{index}] parent {raw_parent!r} is not present"
                )
        item["parent_section_id"] = canonical_parent
        normalized.append(item)

    changed = [
        assignment
        for assignment in assignments
        if assignment["source_section_id"] != assignment["canonical_section_id"]
    ]
    return normalized, {
        "paper_id": paper_id,
        "source_section_count": len(sections),
        "canonical_section_count": len(normalized),
        "changed_sections": changed,
    }


def _tokens(value: object) -> set[str]:
    if not isinstance(value, str):
        return set()
    return {
        token
        for token in _TOKEN.findall(value.lower())
        if token not in _STOPWORDS
    }


def _alignment_score(record: dict, section: dict) -> int:
    claim_tokens = _tokens(record.get("claim"))
    claim_tokens |= _tokens(record.get("origin_statement"))
    section_tokens = _tokens(section.get("section_name")) | _tokens(section.get("text"))
    return len(claim_tokens & section_tokens)


def _evidence_reference_score(record: dict, section: dict) -> int:
    """Count explicit references to the record's annotated figures/tables."""
    text = section.get("section_name", "") + "\n" + section.get("text", "")
    evidence = ((record.get("type"), record.get("item")),
                (record.get("item1_type"), record.get("item1")),
                (record.get("item2_type"), record.get("item2")))
    return sum(
        bool(re.search(r"\b" + (r"(?:Figure|Fig\.?)" if kind == "chart" else "Table")
                       + r"\s*" + re.escape(item) + r"\b", text, re.I))
        for kind, item in evidence if kind in {"chart", "table"} and isinstance(item, str)
    )


def normalize_records(
    records: list[dict],
    section_maps: dict[str, list[dict]],
) -> tuple[list[dict], list[dict]]:
    """Rewrite ambiguous source references using an auditable unique match."""
    output = []
    changes = []
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise NormalizationError(f"record[{index}] is not an object")
        paper_id = record.get("paperid")
        refs = record.get("section")
        if not isinstance(paper_id, str) or not isinstance(refs, list):
            raise NormalizationError(f"record[{index}] has invalid paperid/section")
        updated = dict(record)
        resolved_refs = []
        for ref in refs:
            resolution = "unique_source"
            candidates = [
                item for item in section_maps.get(paper_id, [])
                if item["source_section_id"] == ref
            ]
            if not candidates:
                raise NormalizationError(
                    f"record[{index}] requests section {ref!r} absent from paper {paper_id!r}"
                )
            if len(candidates) == 1:
                chosen = candidates[0]
                score_rows = []
            else:
                resolution = "claim_section_alignment"
                paper_sections = section_maps[paper_id]
                score_rows = []
                for candidate in candidates:
                    section = paper_sections[candidate["source_index"]]["section"]
                    score_rows.append(
                        {
                            "canonical_section_id": candidate["canonical_section_id"],
                            "source_index": candidate["source_index"],
                            "score": _alignment_score(record, section),
                        }
                    )
                ranked = sorted(score_rows, key=lambda row: (-row["score"], row["source_index"]))
                if ranked[0]["score"] <= 0 or (
                    len(ranked) > 1 and ranked[0]["score"] == ranked[1]["score"]
                ):
                    for row in score_rows:
                        row["evidence_reference_score"] = _evidence_reference_score(
                            record, paper_sections[row["source_index"]]["section"]
                        )
                    ranked = sorted(score_rows, key=lambda row: -row["evidence_reference_score"])
                    if (ranked[0]["evidence_reference_score"] <= 0
                            or ranked[0]["evidence_reference_score"] == ranked[1]["evidence_reference_score"]):
                        request_id = record.get("request_id", index)
                        raise NormalizationError(
                            f"record {request_id!r} has ambiguous section {ref!r} in paper "
                            f"{paper_id!r}; manual mapping is required"
                        )
                    resolution = "evidence_section_reference"
                chosen = next(
                    item for item in candidates
                    if item["canonical_section_id"] == ranked[0]["canonical_section_id"]
                )
            resolved_refs.append(chosen["canonical_section_id"])
            if chosen["canonical_section_id"] != ref:
                changes.append(
                    {
                        "record_index": index,
                        "request_id": record.get("request_id"),
                        "paper_id": paper_id,
                        "source_section_id": ref,
                        "canonical_section_id": chosen["canonical_section_id"],
                        "resolution": resolution,
                        "scores": score_rows,
                    }
                )
        updated["section"] = resolved_refs
        output.append(updated)
    return output, changes


def _assert_materialized_images(images_root: Path) -> int:
    count = 0
    for path in images_root.rglob("*"):
        if not path.is_file():
            continue
        count += 1
        with path.open("rb") as fh:
            prefix = fh.read(80)
        if prefix.startswith(b"version https://git-lfs.github.com/spec/v1"):
            raise NormalizationError(f"image is still a Git LFS pointer: {path}")
    if count == 0:
        raise NormalizationError(f"no materialized images found under {images_root}")
    return count


def _copy_tree(source: Path, destination: Path) -> None:
    shutil.copytree(source, destination, copy_function=shutil.copy2)


def _build_dataset(source: Path, output: Path) -> dict:
    testset_path = source / "testset.json"
    papers_root = source / "papers"
    images_root = source / "images"
    if not testset_path.is_file() or not papers_root.is_dir() or not images_root.is_dir():
        raise NormalizationError("source must contain testset.json, papers/, and images/")

    records = json.loads(testset_path.read_text(encoding="utf-8"))
    if not isinstance(records, list):
        raise NormalizationError("testset.json root must be a list")
    valset_path = source / "valset.json"
    validation_records = json.loads(valset_path.read_text(encoding="utf-8")) if valset_path.is_file() else []
    if not isinstance(validation_records, list):
        raise NormalizationError("valset.json root must be a list")
    validation_papers = {record["paperid"] for record in validation_records}
    image_count = _assert_materialized_images(images_root)

    output.mkdir(parents=True)
    normalized_papers = output / "papers"
    normalized_papers.mkdir()
    section_maps: dict[str, list[dict]] = {}
    paper_changes = []
    source_paper_count = 0

    for source_paper in sorted(papers_root.glob("*.json")):
        paper_id = source_paper.stem
        source_paper_count += 1
        paper = json.loads(source_paper.read_text(encoding="utf-8"))
        normalized_sections, report = normalize_sections(paper_id, paper.get("sections"))
        section_maps[paper_id] = [
            {**assignment, "section": normalized_sections[assignment["source_index"]]}
            for assignment in _section_assignments(paper_id, paper.get("sections"), normalized_sections)
        ]
        normalized_paper = dict(paper)
        normalized_paper["sections"] = normalized_sections
        if paper_id in validation_papers:
            parents = {s.get("parent_section_id") for s in normalized_sections}
            empty = [s for s in normalized_sections if not s.get("section_name", "").strip()
                     and not s.get("text", "").strip() and s["section_id"] not in parents]
            requested = {ref for r in records + validation_records if r["paperid"] == paper_id
                         for ref in r["section"]}
            if any(s["section_id"] in requested for s in empty):
                raise NormalizationError(f"paper {paper_id!r} has a requested empty section")
            if empty:
                normalized_paper["sections"] = [s for s in normalized_sections if s not in empty]
                report["canonical_section_count"] = len(normalized_paper["sections"])
                report["removed_empty_sections"] = empty
                (output / "source-papers").mkdir(exist_ok=True)
                shutil.copy2(source_paper, output / "source-papers" / source_paper.name)
        changed = normalized_paper["sections"] != paper.get("sections")
        destination = normalized_papers / source_paper.name
        if changed:
            destination.write_text(
                json.dumps(normalized_paper, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            paper_changes.append(
                {
                    **report,
                    "source_sha256": sha256_file(source_paper),
                    "canonical_sha256": sha256_file(destination),
                }
            )
        else:
            shutil.copy2(source_paper, destination)

    normalized_records, record_changes = normalize_records(records, section_maps)
    normalized_testset = output / "testset.json"
    if normalized_records != records:
        normalized_testset.write_text(
            json.dumps(normalized_records, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    else:
        shutil.copy2(testset_path, normalized_testset)

    if valset_path.is_file():
        normalized_validation, validation_changes = normalize_records(validation_records, section_maps)
        normalized_valset = output / "valset.json"
        if normalized_validation != validation_records:
            normalized_valset.write_text(
                json.dumps(normalized_validation, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
        else:
            shutil.copy2(valset_path, normalized_valset)
        shutil.copy2(valset_path, output / "valset.source.json")

    _copy_tree(images_root, output / "images")
    for filename in ("README.md", ".gitattributes"):
        source_file = source / filename
        if source_file.is_file():
            shutil.copy2(source_file, output / filename)

    manifest = {
        "schema_version": "sciver_paper_normalization_v1",
        "source": {
            "testset_sha256": sha256_file(testset_path),
            "paper_count": source_paper_count,
            "record_count": len(records),
            "materialized_image_count": image_count,
        },
        "output": {
            "testset_sha256": sha256_file(normalized_testset),
            "paper_count": source_paper_count,
            "record_count": len(normalized_records),
            "materialized_image_count": image_count,
        },
        "protocol": {
            "id": "sciver_paper_normalization_v1",
            "text_and_evidence_policy": "paper text, captions, labels, and image bytes are preserved",
            "empty_section_policy": "retain empty structural parents; reject unowned empty sections",
            "duplicate_section_policy": "heading-derived ID, otherwise stable occurrence suffix",
            "ambiguous_record_policy": "claim/text alignment with fail-closed ties",
        },
        "changed_papers": paper_changes,
        "changed_records": record_changes,
    }
    if valset_path.is_file():
        manifest["source"].update(valset_sha256=sha256_file(valset_path),
                                  validation_record_count=len(validation_records))
        manifest["output"].update(valset_sha256=sha256_file(normalized_valset),
                                  validation_record_count=len(normalized_validation))
        manifest["changed_validation_records"] = validation_changes
        manifest["protocol"]["unreferenced_empty_section_policy"] = (
            "remove unreferenced empty leaf placeholders from validation papers; retain originals in source-papers/"
        )
    (output / "normalization-manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def _section_assignments(paper_id: str, source_sections: list[dict], normalized_sections: list[dict]) -> list[dict]:
    """Reconstruct the compact mapping needed by record resolution."""
    source_ids = [section.get("section_id") for section in source_sections]
    counts = Counter(source_ids)
    occurrence = defaultdict(int)
    assignments = []
    for index, (source, normalized) in enumerate(zip(source_sections, normalized_sections)):
        source_id = source["section_id"]
        occurrence[source_id] += 1
        assignments.append(
            {
                "source_index": index,
                "source_section_id": source_id,
                "canonical_section_id": normalized["section_id"],
                "heading_section_id": heading_section_id(source.get("section_name")),
                "reason": "source_id_unique" if counts[source_id] == 1 else "normalized",
            }
        )
    return assignments


def normalize_dataset(source_root: str | Path, output_root: str | Path) -> dict:
    """Build a self-contained normalized dataset without overwriting either root."""
    source = Path(source_root).resolve()
    output = Path(output_root).resolve()
    if output.exists():
        raise NormalizationError(f"output already exists; refusing to overwrite: {output}")
    partial = output.with_name(f"{output.name}.partial-{os.getpid()}")
    if partial.exists():
        raise NormalizationError(f"partial output already exists: {partial}")
    _build_dataset(source, partial)
    os.replace(partial, output)
    return json.loads((output / "normalization-manifest.json").read_text(encoding="utf-8"))
