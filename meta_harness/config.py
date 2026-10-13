"""Versioned protocol configuration, canonical hashing, and live gates.

This module owns loading the frozen protocol JSON and deriving identity hashes.
It is part of the trusted control plane. It never connects to a network and
never reads API credentials; live authorization is a separate explicit gate.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from .contracts import ClaimType

PROTOCOL_DIR = Path(__file__).resolve().parent / "protocols"
DEFAULT_PROTOCOL = "experiment1"


def canonical_json_bytes(value, *, sort_keys: bool = True) -> bytes:
    """Serialize value to canonical UTF-8 JSON bytes (deterministic)."""
    return json.dumps(
        value,
        sort_keys=sort_keys,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).encode("utf-8")


def canonical_sha256(value) -> str:
    """SHA-256 hex digest of the canonical JSON serialization of value."""
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class ProtocolError(Exception):
    """Raised for frozen-protocol violations or live-authorization misuse."""


class ProtocolConfig:
    """Immutable view of a frozen protocol."""

    def __init__(self, data: dict):
        data = json.loads(json.dumps(data))
        solver = data["solver"]
        if not isinstance(solver.get("model"), str) or not solver["model"].strip():
            raise ProtocolError("an explicit runtime model identity is required")
        if solver.get("prompt_policy", "original") not in {"original", "answer_only_v1"}:
            raise ProtocolError("unsupported solver.prompt_policy")
        constraint = solver.get("response_constraint")
        if constraint is not None:
            if (not isinstance(constraint, dict) or set(constraint) != {"type", "pattern"}
                    or constraint["type"] != "regex"
                    or not isinstance(constraint["pattern"], str) or not constraint["pattern"]):
                raise ProtocolError("response_constraint must specify a non-empty regex pattern")
            try:
                __import__("re").compile(constraint["pattern"])
            except __import__("re").error as exc:
                raise ProtocolError("response_constraint pattern is invalid") from exc
        self._data = data
        self.protocol_id = data["protocol_id"]
        self.schema_version = data["schema_version"]
        self._hash = canonical_sha256(data)

    @property
    def hash(self) -> str:
        return self._hash

    @property
    def provenance(self) -> dict:
        return dict(self._data["provenance"])

    @property
    def candidate(self) -> dict:
        return dict(self._data["candidate"])

    @property
    def limits(self) -> dict:
        return dict(self._data["limits"])

    @property
    def solver(self) -> dict:
        return dict(self._data["solver"])

    @property
    def parser(self) -> dict:
        return dict(self._data["parser"])

    @property
    def split(self) -> dict:
        return dict(self._data["split"])

    @property
    def search(self) -> dict:
        return dict(self._data["search"])

    @property
    def ranking(self) -> dict:
        return dict(self._data["ranking"])

    @property
    def final(self) -> dict:
        return dict(self._data["final"])

    @property
    def proposer(self) -> dict:
        return dict(self._data.get("proposer", {}))

    @property
    def claim_types(self) -> tuple[ClaimType, ...]:
        return tuple(self._data["claim_types"])

    @property
    def candidate_target(self) -> tuple[str, str]:
        c = self.candidate
        return c["source_file"], c["entry_symbol"]

    def to_dict(self) -> dict:
        return json.loads(json.dumps(self._data))

    def identity_dict(self) -> dict:
        """Stable identity dictionary used in cache/resume identities."""
        return {
            "protocol_id": self.protocol_id,
            "schema_version": self.schema_version,
            "protocol_sha256": self.hash,
            "solver": self.solver,
            "parser": self.parser,
            "split": self.split,
            "ranking": self.ranking,
            "search": self.search,
        }


def load_protocol(
    protocol_id: str = DEFAULT_PROTOCOL, *, model: str | None = None
) -> ProtocolConfig:
    """Load the shared protocol and bind an explicit runtime model identity."""
    path = Path(protocol_id) if protocol_id.endswith(".json") else PROTOCOL_DIR / f"{protocol_id}.json"
    if not path.exists():
        raise ProtocolError(f"unknown protocol: {protocol_id} (no {path.name})")
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    if model is not None:
        model = model.strip()
        if not model:
            raise ProtocolError("model identity must be a non-empty string")
        data["solver"]["model"] = model
    if not isinstance(data["solver"].get("model"), str) or not data["solver"]["model"]:
        raise ProtocolError("an explicit runtime model identity is required")
    return ProtocolConfig(data)


def implementation_sha256() -> str:
    """Bind the trusted implementation and public proposer contract by content."""
    package = Path(__file__).resolve().parent
    paths = sorted(package.glob("*.py"))
    paths.extend(package / name for name in ("proposal_schema.json", "proposer_instructions.md"))
    return canonical_sha256({
        "files": {path.name: sha256_bytes(path.read_bytes()) for path in paths}
    })


class LiveAuthorization:
    """Explicit, separate gates for SEARCH and FINAL live operations."""

    def __init__(self, env: dict | None = None):
        env = env if env is not None else os.environ
        self._search = env.get("META_HARNESS_AUTH_SEARCH", "").strip() == "1"
        self._final = env.get("META_HARNESS_AUTH_FINAL", "").strip() == "1"

    @property
    def search(self) -> bool:
        return self._search

    @property
    def final(self) -> bool:
        return self._final

    def require_search(self) -> None:
        if not self._search:
            raise ProtocolError(
                "live SEARCH requires separate explicit authorization "
                "(META_HARNESS_AUTH_SEARCH=1); it does not authorize FINAL"
            )

    def require_final(self) -> None:
        if not self._final:
            raise ProtocolError(
                "live FINAL requires separate explicit authorization "
                "(META_HARNESS_AUTH_FINAL=1)"
            )

    def to_dict(self) -> dict:
        return {
            "search": bool(self._search),
            "final": bool(self._final),
        }
