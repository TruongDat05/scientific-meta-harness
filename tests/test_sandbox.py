from __future__ import annotations

import json
import os

import pytest

from meta_harness.sandbox import BubblewrapBackend, SandboxConfig, SandboxUnavailable, resolve_backend


def test_secure_sandbox_preflight_is_truthful():
    available, reason = BubblewrapBackend.available()
    assert isinstance(available, bool)
    assert reason


def test_candidate_boundary_isolated_from_host_and_credentials(tmp_path, monkeypatch):
    from meta_harness.contracts import serialize_input
    from tests.test_candidate_interface import _input

    command = BubblewrapBackend._probe_command()
    assert "--unshare-all" in command and "--clearenv" in command
    assert "--share-net" not in command
    if not BubblewrapBackend.available()[0]:
        with pytest.raises(SandboxUnavailable):
            resolve_backend(SandboxConfig(), allow_test_backend=False)
        return
    sentinel = tmp_path / "host-only.txt"
    sentinel.write_text("synthetic sentinel", encoding="utf-8")
    monkeypatch.setenv("PRIVATE_SENTINEL", "synthetic")
    # Bypass static checks deliberately: containment must come from the OS.
    source = tmp_path / "harness.py"
    source.write_text(
        "import os, resource\n"
        "from meta_harness.contracts import CandidateOutput, MessagePlan\n"
        "def build_text_input(value):\n"
        f"    assert not os.path.exists({str(sentinel)!r})\n"
        "    assert 'PRIVATE_SENTINEL' not in os.environ and 'API_KEY' not in os.environ\n"
        "    assert resource.getrlimit(resource.RLIMIT_NPROC) == (32, 32)\n"
        "    return CandidateOutput('isolated', '', (), (), MessagePlan())\n",
        encoding="utf-8",
    )
    backend = BubblewrapBackend(SandboxConfig())
    result = backend.run(serialize_input(_input()), source, backend.cfg)
    assert result.ok and result.output.user_text == "isolated"
