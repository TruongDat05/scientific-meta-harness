"""Model-agnostic SciVer SEARCH and evaluation harness."""

from .config import (
    DEFAULT_PROTOCOL,
    ProtocolConfig,
    ProtocolError,
    canonical_sha256,
    load_protocol,
    sha256_bytes,
    sha256_text,
)

__all__ = [
    "DEFAULT_PROTOCOL",
    "ProtocolConfig",
    "ProtocolError",
    "canonical_sha256",
    "load_protocol",
    "sha256_bytes",
    "sha256_text",
]

__version__ = "0.1.0"
