#!/usr/bin/env python
"""Deterministic proposer demonstrating the public JSON contract.

This context-length sweep demonstrates composition; it is not the coding agent
used in historical experiments. It uses no credentials or external services.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def main() -> int:
    request = json.load(sys.stdin)
    if request.get("schema_version") != "proposer_input_v1":
        return 1
    iteration = int(request["iteration"])
    source = (Path(request["experience_view"]) / "candidates/baseline/harness.py").read_text(encoding="utf-8")
    source = source.replace(
        "selected = _select_sections(value.paper_sections, top_sections)",
        f"selected = _select_sections(value.paper_sections, top_sections)[:{iteration}]",
    )
    source += f"\n# Reference section-count sweep, iteration {iteration}.\n"
    Path(request["source_file"]).write_text(source, encoding="utf-8")
    print(json.dumps({
        "candidate_id": f"section_sweep_{iteration:02d}",
        "parent_id": "baseline",
        "hypothesis": f"Retaining at most {iteration} source sections may reduce context cost.",
        "expected_trade_off": "Shorter context can omit useful evidence.",
        "evidence_refs": ["baseline"],
        "source": request["source_file"],
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
