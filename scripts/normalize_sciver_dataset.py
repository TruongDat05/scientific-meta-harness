#!/usr/bin/env python
"""Create the paper-preserving normalized SciVer dataset."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from meta_harness.dataset_normalization import normalize_dataset


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    manifest = normalize_dataset(args.source, args.output)
    print(json.dumps({
        "status": "normalized",
        "output": str(args.output.resolve()),
        "source_testset_sha256": manifest["source"]["testset_sha256"],
        "output_testset_sha256": manifest["output"]["testset_sha256"],
        "changed_papers": len(manifest["changed_papers"]),
        "changed_records": len(manifest["changed_records"]),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
