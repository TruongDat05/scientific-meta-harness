"""Canonical baseline source identity for prepared runs.

Preparation binds the repository's canonical baseline bytes. SEARCH evaluates
and archives those same bytes; later freeze operations consume only that
immutable candidate archive.
"""

from __future__ import annotations

from pathlib import Path

from .config import sha256_bytes


def canonical_baseline_path() -> Path:
    return Path(__file__).resolve().parent.parent / "candidates" / "baseline" / "harness.py"


def canonical_baseline_source() -> bytes:
    return canonical_baseline_path().read_bytes()


def canonical_baseline_sha256() -> str:
    return sha256_bytes(canonical_baseline_source())


def verify_canonical_baseline_identity(stored: dict) -> None:
    """Fail closed if a prepared run is not bound to the current baseline."""
    expected = stored.get("canonical_baseline_sha256")
    if not isinstance(expected, str) or len(expected) != 64:
        raise ValueError("prepared run identity is missing canonical_baseline_sha256")
    if expected != canonical_baseline_sha256():
        raise ValueError("prepared run canonical baseline identity mismatch")
