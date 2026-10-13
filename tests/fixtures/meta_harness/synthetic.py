"""Deterministic synthetic SciVer dataset generator for offline tests.

Produces records, papers, and tiny images matching the released SciVer schema
so tests are fully offline, reproducible, and independent of any external data.
"""

from __future__ import annotations

import io
import json
import random
import struct
import zlib
from pathlib import Path

CLAIM_TYPES = ["direct", "analytical", "parallel", "sequential"]


def _tiny_png(seed: int) -> bytes:
    """A small deterministic PNG (a few bytes) generated without PIL."""
    rng = random.Random(seed)
    w = h = 8
    raw = b""
    for _ in range(h):
        raw += b"\x00"
        for _ in range(w):
            raw += bytes((rng.randint(0, 255), rng.randint(0, 255), rng.randint(0, 255)))
    def chunk(tag, data):
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )


def _section_text(prefix: str) -> str:
    return (
        f"Section {prefix} body text about the arXiv paper. It contains "
        "additional scientific detail that may or may not support a claim."
    )


def make_paper(
    paper_index: int, n_sections: int = 12, *, prefix: str = "P"
) -> tuple[str, dict]:
    paper_id = f"{prefix}{paper_index:04d}v1"
    sections = []
    num_tops = n_sections // 3 + 1
    for k in range(n_sections):
        top = f"{k // 3 + 1}"
        if k % 3 == 0:
            sections.append(
                {
                    "section_id": top,
                    "parent_section_id": None,
                    "section_name": f"Section {top}",
                    "text": _section_text(top),
                }
            )
        else:
            sub = f"{k // 3 + 1}.{k % 3}"
            sections.append(
                {
                    "section_id": sub,
                    "parent_section_id": top,
                    "section_name": f"Section {sub}",
                    "text": _section_text(sub),
                }
            )
    image_paths = {}
    tables = {}
    for idx in range(1, 4):
        image_paths[str(idx)] = {
            "figure_path": f"{paper_id}_figure_{idx}.png",
            "caption": f"Figure {idx} caption for paper {paper_id}.",
            "url": "http://example.invalid/x.png",
        }
        tables[str(idx)] = {
            "table_html": f"<table><caption>Table {idx}</caption></table>",
            "capture": f"Table {idx} capture text for paper {paper_id}.",
        }
    paper = {
        "title": f"Title of paper {paper_id}",
        "abstract": f"Abstract of paper {paper_id}.",
        "sections": sections,
        "appendix": [],
        "tables": tables,
        "image_paths": image_paths,
        "validation": {},
        "references": [],
        "url": f"https://arxiv.org/abs/{paper_id}",
        "Chart": {},
        "extract_figure_info": {},
        "extract_table_info": {},
        "image_result": {},
        "table_result": {},
    }
    return paper_id, paper


def make_record(
    paper_id: str,
    claim_type: str,
    request_id: int,
    rng: random.Random,
) -> dict:
    claim = f"Claim for {paper_id} request {request_id}."
    section = [f"{rng.randint(1, 4)}.{rng.randint(1, 2)}"]
    if claim_type in ("direct", "analytical"):
        typ = rng.choice(["chart", "table"])
        item = f"{rng.randint(1, 3)}"
        image_path = f"./SciVer/images/{paper_id}-{typ.title()}{item}-1.png"
        rec = {
            "paperid": paper_id,
            "paper_path": f"./SciVer/papers/{paper_id}.json",
            "claim_type": claim_type,
            "type": typ,
            "item": item,
            "section": section,
            "image_path": image_path,
            "request_id": request_id,
            "origin_statement": f"Original statement {request_id}.",
            "perturbed_statement": f"Perturbed statement {request_id}.",
            "perturbed_explanation": f"Perturbation explanation {request_id}.",
            "claim": claim,
            "label": rng.choice([True, False]),
        }
    else:
        t1 = rng.choice(["chart", "table"])
        t2 = rng.choice(["chart", "table"])
        i1 = f"{rng.randint(1, 3)}"
        i2 = f"{rng.randint(1, 3)}"
        rec = {
            "paperid": paper_id,
            "paper_path": f"./SciVer/papers/{paper_id}.json",
            "claim_type": claim_type,
            "item1_type": t1,
            "item1": i1,
            "item2_type": t2,
            "item2": i2,
            "item1_path": f"./SciVer/images/{paper_id}_figure_{i1}.png",
            "item2_path": f"./SciVer/images/{paper_id}_figure_{i2}.png",
            "section": section,
            "request_id": request_id,
            "origin_statement": f"Original statement {request_id}.",
            "perturbed_statement": f"Perturbed statement {request_id}.",
            "perturbed_explanation": f"Perturbation explanation {request_id}.",
            "claim": claim,
            "label": rng.choice([True, False]),
        }
    return rec


class SyntheticDataset:
    """A materialized synthetic SciVer dataset on disk + in memory."""

    def __init__(self, root: Path, records: list[dict], papers: dict[str, dict]):
        self.root = root
        self.records = records
        self.papers = papers

    @property
    def record_path(self) -> Path:
        return self.root / "testset.json"

    def load_records(self) -> list[dict]:
        return json.loads(self.record_path.read_text(encoding="utf-8"))

    def paper_path(self, paper_id: str) -> Path:
        return self.root / "papers" / f"{paper_id}.json"

    def image_paths(self, paper_id: str) -> dict[str, Path]:
        out = {}
        png = _tiny_png(hash(paper_id) & 0xFFFF)
        for idx in range(1, 4):
            out[str(idx)] = self.root / "images" / f"{paper_id}_figure_{idx}.png"
            out[str(idx)].write_bytes(png)
        return out


def build_synthetic_dataset(
    root: Path,
    *,
    n_papers: int,
    target_samples: int,
    seed: int = 1234,
    paper_prefix: str = "P",
) -> SyntheticDataset:
    """Build a deterministic synthetic dataset with ~target_samples records."""
    rng = random.Random(seed)
    papers_dir = root / "papers"
    images_dir = root / "images"
    papers_dir.mkdir(parents=True, exist_ok=True)
    images_dir.mkdir(parents=True, exist_ok=True)

    papers: dict[str, dict] = {}
    request_counter = 0
    records: list[dict] = []
    for p_idx in range(1, n_papers + 1):
        paper_id, paper = make_paper(p_idx, prefix=paper_prefix)
        papers[paper_id] = paper
        image_paths = {}
        for idx in range(1, 4):
            png_path = images_dir / f"{paper_id}_figure_{idx}.png"
            png_path.write_bytes(_tiny_png(p_idx * 100 + idx))
            image_paths[str(idx)] = png_path
        # write paper with relative figure paths resolved to absolute on disk
        record_items = max(1, target_samples // n_papers)
        for _ in range(record_items):
            claim_type = CLAIM_TYPES[request_counter % len(CLAIM_TYPES)]
            rec = make_record(paper_id, claim_type, request_counter + 1, rng)
            records.append(rec)
            request_counter += 1

    for p_idx, paper_id in enumerate(papers, start=1):
        (papers_dir / f"{paper_id}.json").write_text(
            json.dumps(papers[paper_id]), encoding="utf-8"
        )

    # Write a PNG for every image basename referenced by any record so that
    # image existence validation passes for both figure and table conventions.
    import os as _os

    basenames = set()
    for rec in records:
        for key in ("image_path", "item1_path", "item2_path"):
            if key in rec:
                basenames.add(_os.path.basename(rec[key]))
        for idx in range(1, 4):
            basenames.add(f"{paper_id}_figure_{idx}.png")
    for i, b in enumerate(sorted(basenames)):
        (images_dir / b).write_bytes(_tiny_png(5000 + i))

    (root / "testset.json").write_text(json.dumps(records), encoding="utf-8")
    return SyntheticDataset(root, records, papers)
