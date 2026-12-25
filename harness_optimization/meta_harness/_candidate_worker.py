"""Sandbox candidate worker subprocess.

This script runs INSIDE the OS sandbox (or the isolated process test backend).
It imports the untrusted candidate source, calls its fixed `build_text_input`
entrypoint, and writes the serialized CandidateOutput to stdout. It depends only
on the Python standard library and the read-only meta_harness.contracts module.

argv:
  1. path to a serialized CandidateInput JSON file
  2. path to the candidate source file (harness.py)
  3. writable temporary directory (unused here beyond cwd)
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys

_WORKER_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_WORKER_DIR))


def _load_candidate(source_path: str):
    spec = importlib.util.spec_from_file_location("harness", source_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot create a module spec for candidate source")
    module = importlib.util.module_from_spec(spec)
    sys.modules["harness"] = module
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    return module


def main() -> None:
    input_path, source_path, _writable = sys.argv[1], sys.argv[2], sys.argv[3]

    from meta_harness.contracts import (
        deserialize_input,
        serialize_output,
    )

    with open(input_path, "r", encoding="utf-8") as fh:
        input_data = json.load(fh)
    value = deserialize_input(input_data)

    module = _load_candidate(source_path)
    if not hasattr(module, "build_text_input"):
        raise RuntimeError("candidate does not define build_text_input")

    output = module.build_text_input(value)
    if output is None:
        raise RuntimeError("candidate returned None")

    serialized = serialize_output(output)
    json.dump(serialized, sys.stdout, ensure_ascii=False)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
