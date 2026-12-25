#!/usr/bin/env python3
"""Verify the reorganized source snapshot offline, without the supplied bundle."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path


REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "harness_optimization"))

from meta_harness.config import implementation_sha256  # noqa: E402


def main() -> int:
    manifest = json.loads((REPO / "RELEASE_MANIFEST.json").read_text(encoding="utf-8"))
    failures = []
    for entry in manifest["files"]:
        path = REPO / entry["path"]
        if not path.is_file():
            failures.append(f"missing: {entry['path']}")
        elif hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
            failures.append(f"changed: {entry['path']}")
    expected_sources = {entry["path"] for entry in manifest["files"] if entry["path"].endswith(".py")}
    source_roots = (
        "generation_pipeline/sysclaim", "generation_pipeline/tests",
        "harness_optimization/meta_harness", "harness_optimization/tests",
        "harness_optimization/scripts", "harness_optimization/candidates",
    )
    actual_sources = {str(path.relative_to(REPO))
                      for source_root in source_roots
                      for path in (REPO / source_root).rglob("*.py")}
    for path in sorted(actual_sources - expected_sources):
        failures.append(f"unrecorded Python source: {path}")
    implementation = implementation_sha256()
    if implementation != manifest["harness_implementation_sha256"]:
        failures.append("harness implementation identity changed")
    print(json.dumps({
        "verified": not failures,
        "files_checked": len(manifest["files"]),
        "harness_implementation_sha256": implementation,
        "failures": failures,
    }, indent=2))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
