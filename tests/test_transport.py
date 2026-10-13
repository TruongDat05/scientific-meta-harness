from __future__ import annotations

import json

import pytest

from meta_harness.config import LiveAuthorization, ProtocolError
from meta_harness.solver import DefaultHttpTransport, RemoteSolverClient, build_request


class Response:
    def __init__(self, body: bytes, status: int = 200):
        self.content = body
        self.status_code = status


def test_transport_requires_authorization_and_explicit_endpoint(test_config):
    with pytest.raises(ProtocolError):
        RemoteSolverClient.create(test_config, LiveAuthorization({}), env={})
    with pytest.raises(ProtocolError, match="API_URL"):
        RemoteSolverClient.create(
            test_config,
            LiveAuthorization({"META_HARNESS_AUTH_SEARCH": "1"}),
            env={"META_HARNESS_AUTH_SEARCH": "1"},
        )


def test_request_is_byte_identical_and_model_bound(test_config):
    captured = {}

    def post(url, headers=None, data=None, timeout=None):
        captured.update(url=url, headers=headers, data=data, timeout=timeout)
        return Response(b'{"choices":[{"message":{"content":"Answer: yes"}}]}')

    env = {
        "META_HARNESS_AUTH_SEARCH": "1",
        "API_URL": "https://api.example.invalid/v1",
        "API_KEY": "test-key",
    }
    transport = DefaultHttpTransport(test_config, post=post, sleep=lambda _: None)
    client = RemoteSolverClient.create(
        test_config, LiveAuthorization(env), env=env, transport=transport
    )
    built = build_request("prompt", (), test_config)
    response = client.complete(
        built.messages, payload=built.serialized, request_hash=built.request_hash
    )
    payload = json.loads(captured["data"])
    assert response.ok
    assert captured["data"] == built.serialized
    assert captured["url"] == "https://api.example.invalid/v1/chat/completions"
    assert payload["model"] == "example-model"
    with pytest.raises(ProtocolError, match="request hash"):
        client.complete(built.messages, payload=built.serialized, request_hash="0" * 64)


def test_transient_failures_retry_but_malformed_responses_do_not(test_config):
    calls = {"count": 0}

    def transient(*args, **kwargs):
        calls["count"] += 1
        if calls["count"] == 1:
            raise ConnectionError("offline fixture")
        return Response(b'{"choices":[{"message":{"content":"Answer: no"}}]}')

    transport = DefaultHttpTransport(test_config, post=transient, sleep=lambda _: None)
    assert transport.dispatch("https://api.example.invalid/v1", None, b"{}").ok
    assert calls["count"] == 2

    calls["count"] = 0
    malformed = DefaultHttpTransport(
        test_config,
        post=lambda *args, **kwargs: calls.update(count=calls["count"] + 1) or Response(b"not-json"),
        sleep=lambda _: None,
    )
    assert not malformed.dispatch("https://api.example.invalid/v1", None, b"{}").ok
    assert calls["count"] == 1
