"""SciVer record validation, safe asset resolution, and candidate inputs."""

from __future__ import annotations

import json
import unicodedata
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from .config import ProtocolConfig, canonical_sha256, sha256_bytes
from .contracts import CandidateInput, EvidenceDescriptor, PaperSection, derivate_claim_type

SUPPORTED_CLAIM_TYPES = ("direct", "analytical", "parallel", "sequential")


class DataError(Exception):
    """Raised for invalid source data or malformed records."""


def derive_paper_identity(
    paper_bytes: bytes,
    version: str = "sciver_paper_reference_v1",
) -> str:
    if version == "sciver_paper_reference_v1":
        return f"paper_sha256:{sha256_bytes(paper_bytes)}"
    if version == "sciver_paper_title_or_content_v1":
        try:
            paper = json.loads(paper_bytes.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise DataError("paper identity source is not valid JSON") from exc
        title = paper.get("title") if isinstance(paper, dict) else None
        normalized = (
            " ".join(unicodedata.normalize("NFKC", title).split()).casefold()
            if isinstance(title, str) else ""
        )
        # Some released files contain extraction placeholders rather than a
        # paper title.  Treating those as a shared source creates false overlap;
        # fall back to exact content because no unambiguous cross-serialization
        # mapping is available.
        if normalized and normalized not in {
            "none", "null", "untitled", "introduction", "1 introduction",
        }:
            return f"paper_title_sha256:{sha256_bytes(normalized.encode('utf-8'))}"
        return f"paper_sha256:{sha256_bytes(paper_bytes)}"
    raise DataError(f"unsupported paper identity version {version!r}")


def validate_safe_basename(value, kind: str) -> str:
    """Reject path separators/traversal/control chars in a data identity."""
    if (not isinstance(value, str) or not value or value in {".", ".."}
            or "/" in value or "\\" in value or "\x00" in value):
        raise DataError(f"invalid {kind} {value!r}")
    return value


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


@dataclass(frozen=True)
class EvidenceRef:
    item_type: str
    item: str
    caption: str
    width: int
    height: int


@dataclass(frozen=True)
class ValidatedSciVerRecord:
    sample_id: str
    paper_identity: str
    paper_id: str
    claim_type: str
    claim: str
    requested_section_ids: tuple[str, ...]
    section_list: tuple[PaperSection, ...]
    captions: tuple[str, ...]
    label: bool
    evidence: tuple[EvidenceRef, ...]


def resolve_paper_bytes(data_root: Path, paper_id: str) -> bytes:
    validate_safe_basename(paper_id, "paperid")
    root = (Path(data_root).resolve() / "papers").resolve()
    path = (root / f"{paper_id}.json").resolve()
    if not _is_within(path, root) or not path.is_file():
        raise DataError(f"paper file not found for paperid {paper_id!r}")
    return path.read_bytes()


def validate_paper_path(data_root: Path, paper_id: str, paper_path) -> None:
    if not isinstance(paper_path, str) or not paper_path.strip():
        raise DataError(f"record for paperid {paper_id!r}: invalid paper_path")
    path = PurePosixPath(paper_path)
    if path.is_absolute() or ".." in path.parts or "\\" in paper_path or "\x00" in paper_path:
        raise DataError(f"record for paperid {paper_id!r}: unsafe paper_path")
    if path.name != f"{paper_id}.json":
        raise DataError(f"record for paperid {paper_id!r}: paper_path identity mismatch")
    root = (Path(data_root).resolve() / "papers").resolve()
    if not _is_within((root / path.name).resolve(), root):
        raise DataError(f"record for paperid {paper_id!r}: paper_path escapes data root")


def image_relative_path(image_path: str, ctx: str) -> str:
    if not isinstance(image_path, str) or not image_path.strip():
        raise DataError(f"{ctx}: image_path must be non-empty text")
    if "\\" in image_path or "\x00" in image_path:
        raise DataError(f"{ctx}: image_path is not a safe relative path")
    path = PurePosixPath(image_path)
    if path.is_absolute() or ".." in path.parts:
        raise DataError(f"{ctx}: image_path is not a safe relative path")
    parts = tuple(part for part in path.parts if part not in ("", "."))
    if "images" in parts:
        parts = parts[parts.index("images") + 1:]
    if not parts:
        raise DataError(f"{ctx}: image_path has no filename")
    for part in parts:
        validate_safe_basename(part, "image path component")
    return PurePosixPath(*parts).as_posix()


def resolve_image(data_root: Path, image_path: str, ctx: str) -> Path:
    relative = image_relative_path(image_path, ctx)
    root = (Path(data_root).resolve() / "images").resolve()
    path = (root / relative).resolve()
    if not _is_within(path, root):
        raise DataError(f"{ctx}: image_path escapes data root")
    if not path.is_file():
        raise DataError(f"{ctx}: image file not found: {path}")
    return path


def _image_dimensions(path: Path, ctx: str) -> tuple[int, int]:
    try:
        from PIL import Image

        with Image.open(path) as image:
            width, height = image.size
    except Exception as exc:  # noqa: BLE001
        raise DataError(f"{ctx}: image dimensions are unreadable") from exc
    if width <= 0 or height <= 0:
        raise DataError(f"{ctx}: image dimensions must be positive")
    return int(width), int(height)


def read_paper_json(paper_bytes: bytes, paper_id: str) -> dict:
    try:
        paper = json.loads(paper_bytes.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise DataError(f"paper {paper_id!r} is not valid JSON") from exc
    if not isinstance(paper, dict):
        raise DataError(f"paper {paper_id!r} root is not an object")
    return paper


def paper_caption(paper: dict, item_type: str, item: str, paper_id: str) -> str:
    if item_type == "chart":
        entry = paper.get("image_paths", {}).get(item)
        caption = entry.get("caption") if isinstance(entry, dict) else None
    elif item_type == "table":
        entry = paper.get("tables", {}).get(item)
        caption = entry.get("capture") if isinstance(entry, dict) else None
    else:
        raise DataError(f"paper {paper_id!r} has unsupported evidence type {item_type!r}")
    if not isinstance(caption, str) or not caption.strip():
        raise DataError(f"paper {paper_id!r} has no {item_type} {item!r}")
    return caption


def validate_records(records, data_root: Path, config: ProtocolConfig) -> list[ValidatedSciVerRecord]:
    """Validate source records without guessing missing fields or references."""
    validated = []
    seen = set()
    for index, raw in enumerate(records):
        ctx = f"record[{index}]"
        if not isinstance(raw, dict):
            raise DataError(f"{ctx}: not a JSON object")
        paper_id = raw.get("paperid")
        if not isinstance(paper_id, str) or not paper_id:
            raise DataError(f"{ctx}: paperid must be non-empty text")
        validate_paper_path(data_root, paper_id, raw.get("paper_path"))
        paper_bytes = resolve_paper_bytes(data_root, paper_id)
        paper = read_paper_json(paper_bytes, paper_id)
        claim_type = raw.get("claim_type")
        if claim_type not in config.claim_types:
            raise DataError(f"{ctx}: unsupported claim_type {claim_type!r}")
        claim = raw.get("claim")
        if not isinstance(claim, str) or not claim.strip():
            raise DataError(f"{ctx}: claim must be non-empty text")
        section_refs = raw.get("section")
        if not isinstance(section_refs, list) or not section_refs or any(
            not isinstance(value, str) or not value for value in section_refs
        ):
            raise DataError(f"{ctx}: section must be a non-empty string list")

        sections = paper.get("sections")
        if not isinstance(sections, list) or not sections:
            raise DataError(f"{ctx}: paper has no sections")
        section_ids = set()
        paper_sections = []
        for section in sections:
            if not isinstance(section, dict):
                raise DataError(f"{ctx}: invalid section entry")
            section_id = section.get("section_id")
            text = section.get("text")
            name = section.get("section_name", "")
            parent = section.get("parent_section_id")
            if (
                not isinstance(section_id, str) or not section_id
                or section_id in section_ids
                or not isinstance(text, str)
                or not isinstance(name, str)
                or (parent is not None and not isinstance(parent, str))
            ):
                raise DataError(f"{ctx}: invalid or duplicate section")
            section_ids.add(section_id)
            paper_sections.append(PaperSection(section_id, parent, name, text))
        if not set(section_refs) <= section_ids:
            raise DataError(f"{ctx}: requested section is absent from paper")
        if any(section.parent_section_id not in section_ids for section in paper_sections if section.parent_section_id):
            raise DataError(f"{ctx}: missing parent section")

        def evidence(type_key: str, item_key: str, path_key: str) -> EvidenceRef:
            item_type, item, image_path = raw.get(type_key), raw.get(item_key), raw.get(path_key)
            if not isinstance(item_type, str) or not isinstance(item, str):
                raise DataError(f"{ctx}: invalid evidence identity")
            image = resolve_image(data_root, image_path, f"{ctx}:{item_key}")
            width, height = _image_dimensions(image, f"{ctx}:{item_key}")
            return EvidenceRef(
                item_type, item, paper_caption(paper, item_type, item, paper_id), width, height
            )

        if claim_type in ("direct", "analytical"):
            evidence_items = (evidence("type", "item", "image_path"),)
        else:
            evidence_items = (
                evidence("item1_type", "item1", "item1_path"),
                evidence("item2_type", "item2", "item2_path"),
            )
        label = raw.get("label")
        if not isinstance(label, bool):
            raise DataError(f"{ctx}: label must be boolean")
        paper_identity = derive_paper_identity(paper_bytes, config.split["paper_identity_version"])
        sample_payload = {
            "identity_version": config.split["sample_identity_version"],
            "paper_identity": paper_identity,
            "request_id": raw.get("request_id"),
            "claim_type": claim_type,
            "claim": claim,
            "section": section_refs,
            "evidence": [{"type": item.item_type, "item": item.item} for item in evidence_items],
        }
        sample_id = f"{config.split['sample_identity_version']}:{canonical_sha256(sample_payload)}"
        if sample_id in seen:
            raise DataError(f"{ctx}: duplicate sample identity")
        seen.add(sample_id)
        validated.append(ValidatedSciVerRecord(
            sample_id, paper_identity, paper_id, claim_type, claim,
            tuple(section_refs), tuple(paper_sections),
            tuple(item.caption for item in evidence_items), label, evidence_items,
        ))
    return validated


def stored_record_to_candidate_input(record: dict) -> CandidateInput:
    evidence = tuple(
        EvidenceDescriptor(
            kind=item["item_type"],
            caption=caption,
            width=item["width"],
            height=item["height"],
        )
        for item, caption in zip(record.get("evidence", []), record["captions"])
        if "width" in item and "height" in item
    )
    return CandidateInput(
        claim_type=derivate_claim_type(record["claim_type"]),
        claim=record["claim"],
        requested_section_ids=tuple(record["requested_section_ids"]),
        paper_sections=tuple(
            PaperSection(
                section_id=sec["section_id"],
                parent_section_id=sec.get("parent_section_id"),
                section_name=sec["section_name"],
                text=sec["text"],
            )
            for sec in record["paper_sections"]
        ),
        captions=tuple(record["captions"]),
        evidence=evidence,
    )


def resolve_image_bytes(data_root: Path, image_path: str) -> bytes:
    relative = image_relative_path(image_path, "stored image")
    images_root = (Path(data_root) / "images").resolve()
    path = (images_root / relative).resolve()
    if not _is_within(path, images_root):
        raise DataError(f"image path escapes the data root: {image_path!r}")
    if not path.is_file():
        raise DataError(f"image file not found for evaluation: {path}")
    return path.read_bytes()
