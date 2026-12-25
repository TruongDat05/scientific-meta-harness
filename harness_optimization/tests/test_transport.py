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


@pytest.mark.parametrize("protocol_id", ["experiment1", "experiment2"])
def test_publication_request_controls_remain_fixed(protocol_id):
    from meta_harness.config import load_protocol
    from meta_harness.contracts import CandidateInput, PaperSection

    config = load_protocol(protocol_id, model="fixed-verifier")
    section = PaperSection("1", None, "Results", "Candidate-selected paper context.")
    value = CandidateInput(
        claim_type="direct", claim="The reported result holds.",
        requested_section_ids=("1",), paper_sections=(section,),
        captions=("The reported result.",),
    )
    context = section.context_block()
    user_text = (f"Claim: {value.claim}\nContext: {context}"
                 f"Caption: {value.single_caption}\n\nAnswer: $ANSWER yes no\n")
    request = build_request(user_text, (), config, candidate_input=value, context_text=context)
    payload = json.loads(request.serialized)
    expected = {
        "model": "fixed-verifier", "temperature": 0, "top_p": 1,
        "seed": 42, "n": 1, "stream": False, "max_tokens": 8192,
    }
    assert {key: payload[key] for key in expected} == expected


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


@pytest.mark.parametrize("choice", [
    *[{"finish_reason": reason, "message": {"content": "Answer: yes"}}
      for reason in ("length", "max_tokens", "content_filter", "tool_calls", "function_call", "unknown")],
    {"finish_reason": "stop", "message": {"content": "Answer: yes", "refusal": "Declined."}},
    {"message": {"content": [
        {"type": "text", "text": "Answer: yes"},
        {"type": "refusal", "refusal": "Declined."},
    ]}},
    {"message": {"content": [{"type": "refusal", "text": "Answer: yes"}]}},
    {"message": None},
    {"message": "Answer: yes"},
    {"message": [{"content": "Answer: yes"}]},
    {"message": {"content": ["Answer: yes"]}},
    {"message": {"content": [{"type": "text", "text": 123}]}},
    {"message": {"content": {"text": "Answer: yes"}}},
])
def test_unfinished_refused_or_malformed_answers_fail_without_http_retry(test_config, choice):
    calls = []
    sleeps = []

    def post(*args, **kwargs):
        calls.append(1)
        return Response(json.dumps({"choices": [choice]}).encode())

    transport = DefaultHttpTransport(test_config, post=post, sleep=sleeps.append)
    response = transport.dispatch("https://api.example.invalid/v1", None, b"{}")

    assert response.ok is False
    assert response.text == ""
    assert response.error == "transport:malformed_response"
    assert calls == [1]
    assert sleeps == []


@pytest.mark.parametrize("finish", [{}, {"finish_reason": None}, {"finish_reason": "stop"}])
@pytest.mark.parametrize("content", ["Answer: yes", [{"type": "text", "text": "Answer: yes"}]])
def test_completed_answers_and_missing_finish_metadata_remain_compatible(test_config, finish, content):
    calls = []

    def post(*args, **kwargs):
        calls.append(1)
        return Response(json.dumps({"choices": [{**finish, "message": {"content": content}}]}).encode())

    transport = DefaultHttpTransport(test_config, post=post, sleep=lambda _: None)
    response = transport.dispatch("https://api.example.invalid/v1", None, b"{}")

    assert response.ok is True
    assert response.text == "Answer: yes"
    assert calls == [1]
