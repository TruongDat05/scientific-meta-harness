"""Trusted solver boundary: request construction, image attachment, and client.

Part of the trusted control plane. Candidate code produces only text; this
module attaches evidence images in frozen order, serializes/hashes the exact
request, and dispatches through an injected solver client. The live client is
constructed lazily and only behind an explicit live authorization gate.
"""

from __future__ import annotations

import base64
import json
import re
from dataclasses import dataclass
from urllib.parse import urlsplit

from .config import (
    LiveAuthorization,
    ProtocolConfig,
    ProtocolError,
    canonical_sha256,
    sha256_bytes,
)
from .contracts import CandidateInput, MessagePlan


@dataclass
class SolverResponse:
    text: str
    ok: bool
    error: str | None = None


class SolverClient:
    """Injected transport with a credential-free backend SHA-256 for resume."""

    backend_identity: str

    def complete(self, messages: list, **kwargs) -> SolverResponse:  # pragma: no cover
        raise NotImplementedError


def bind_solver_identity(layout, solver) -> None:
    """Bind once before evaluation/recovery; never guess a historical backend."""
    from .experience import RunLock, atomic_write_json, read_json

    identity = getattr(solver, "backend_identity", None)
    if not isinstance(identity, str) or not re.fullmatch(r"[0-9a-f]{64}", identity):
        raise ProtocolError("solver backend identity is missing or invalid")
    expected = {"schema_version": "backend_identity_v1", "backend_sha256": identity}
    path = layout.config_dir / "backend.json"
    lock = RunLock(layout, "backend")
    lock.acquire(timeout_seconds=5)
    try:
        if path.exists():
            if read_json(path) != expected:
                raise ProtocolError("solver backend/deployment identity mismatch; prepare a new run")
        else:
            if (layout.search_state_json.exists()
                    or any(layout.private_dir.glob("evaluation-progress/*.json"))
                    or any(layout.private_dir.glob("final-targets/*/evaluation-progress/*.json"))
                    or (layout.freeze_dir / "manifest.json").exists()
                    or any(layout.final_dir.glob("*/results.json"))):
                raise ProtocolError("solver backend identity missing for existing work; prepare a new run")
            atomic_write_json(path, expected)
    finally:
        lock.release()


def _image_media_type(image_bytes: bytes) -> str:
    """Return the media type encoded by a supported image byte signature."""
    if image_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if image_bytes.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if image_bytes.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if image_bytes.startswith(b"RIFF") and image_bytes[8:12] == b"WEBP":
        return "image/webp"
    raise ProtocolError("unsupported image byte signature; refusing to mislabel evidence")


def _image_to_input(image_bytes: bytes):
    """Serialize image bytes for the compatible chat-completions contract.

    Encoding is deterministic (base64 of raw bytes) so the serialized request
    and its hash are stable across resume. Order is exactly the frozen evidence
    order supplied by the caller.
    """
    b64 = base64.b64encode(image_bytes).decode("ascii")
    media_type = _image_media_type(image_bytes)
    return {"type": "image_url", "image_url": {"url": f"data:{media_type};base64,{b64}"}}


@dataclass(frozen=True)
class BuiltRequest:
    messages: object
    text: str
    serialized: bytes = b""
    request_hash: str = ""

    @property
    def serialized_bytes_len(self) -> int:
        return len(self.serialized)

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "serialized": self.serialized.decode("utf-8"),
            "request_hash": self.request_hash,
            "serialized_bytes": self.serialized_bytes_len,
        }


def _answer_only_text(user_text: str, value: CandidateInput, context_text: str) -> str:
    """Versioned instruction rewrite, preserving the opaque scientific slots."""
    from .validation import _outside_context, _validate_caption_slots

    _, after_context = _outside_context(value, user_text, context_text)
    _validate_caption_slots(value, after_context)
    if value.is_single_evidence:
        captions = f"Caption: {value.single_caption}"
    else:
        first, second = value.tuple_captions
        captions = f"item1 Caption: {first}\nitem2 Caption: {second}"
    match = re.search(rf"(?m)^{re.escape(captions)}", after_context)
    boundary = len(user_text) - len(after_context) + match.end()
    instructions = user_text[boundary:]
    rewrites = {
        "Start by explaining your reasoning process clearly, focusing on identifying potential contradictions, lack of support, or misleading interpretations.":
            "Check for potential contradictions, lack of support, or misleading interpretations.",
        "Start by explaining your reasoning process step by step—describe what you observe in the image and caption, what background knowledge you use, and how you test whether each key part of the claim is supported.":
            "Check what the image and caption show, apply relevant background knowledge, and test whether each key part of the claim is supported.",
        "Begin by explaining your reasoning step by step, focusing on identifying potential errors or unsupported assumptions.":
            "Check for potential errors or unsupported assumptions.",
        "Conclude your analysis by stating: 'Therefore, the final answer is: Answer: $ANSWER' (without quotes), where $ANSWER is your final answer. Think step by step before answering.": "",
        "Conclude by stating your judgment using the format: 'Therefore, the final answer is: Answer: $ANSWER' (without quotes), where $ANSWER is your final answer.": "",
        ("\nMANDATORY OUTPUT FORMAT:\n"
         "After completing your reasoning, the final non-empty line must be exactly one\n"
         "of the following two lowercase lines:\nAnswer: yes\nAnswer: no\n"
         "Do not use quotes, Markdown, additional punctuation, or any text after that\nfinal line."): "",
    }
    for old, new in rewrites.items():
        instructions = instructions.replace(old, new)
    return user_text[:boundary] + instructions.rstrip() + (
        "\n\nThink through the evidence step by step internally before answering. "
        "Keep that analysis internal. Return exactly one line: Answer: yes or Answer: no. "
        "Do not write explanations, reasoning, Markdown, quotes, punctuation, "
        "or any additional text."
    )


def build_request(
    user_text: str,
    image_bytes_list: tuple[bytes, ...],
    config: ProtocolConfig,
    *,
    message_plan: MessagePlan | None = None,
    captions: tuple[str, ...] = (),
    candidate_input: CandidateInput | None = None,
    context_text: str | None = None,
) -> BuiltRequest:
    """Materialize a candidate's closed layout and hash the exact request.

    Image bytes and their frozen order remain trusted inputs. Candidate code can
    select only a named layout; it cannot construct provider payload objects.
    """
    if config.solver.get("prompt_policy", "original") == "answer_only_v1":
        if not isinstance(candidate_input, CandidateInput) or not isinstance(context_text, str):
            raise ProtocolError("answer-only policy requires trusted candidate input and context")
        user_text = _answer_only_text(user_text, candidate_input, context_text)
    images = [_image_to_input(b) for b in image_bytes_list]
    plan = message_plan if message_plan is not None else MessagePlan()
    if not isinstance(plan, MessagePlan):
        raise ProtocolError("message plan must be a trusted contract value")
    allowed = config.candidate.get("message_layouts", ["images_then_text"])
    if plan.layout not in allowed:
        raise ProtocolError(f"unsupported message layout: {plan.layout!r}")

    text_part = {"type": "text", "text": user_text}
    if plan.layout == "images_then_text":
        content = [*images, text_part]
    elif plan.layout == "text_then_images":
        content = [text_part, *images]
    elif plan.layout == "interleaved":
        # SciVer has at most two evidence items. Keep their order and place the
        # sole candidate text block between them (or after the sole image).
        content = [images[0], text_part, *images[1:]] if images else [text_part]
    else:  # caption_before_each_image
        if len(captions) != len(images):
            raise ProtocolError("caption layout requires one trusted caption per image")
        content = []
        for caption, image in zip(captions, images):
            if not isinstance(caption, str):
                raise ProtocolError("caption layout received a non-text caption")
            content.extend(({"type": "text", "text": caption}, image))
        content.append(text_part)
    messages = [{"role": "user", "content": content}]
    payload = {
        "messages": messages,
        "model": config.solver["model"],
        "temperature": config.solver["temperature"],
        "top_p": config.solver["top_p"],
        "seed": config.solver["seed"],
        "n": config.solver["n"],
        "stream": config.solver["stream"],
        "max_tokens": config.solver["max_tokens"],
    }
    constraint = config.solver.get("response_constraint")
    if constraint is not None:
        payload["guided_regex"] = constraint["pattern"]
    serialized = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    request_hash = sha256_bytes(serialized)
    return BuiltRequest(
        messages=messages,
        text=user_text,
        serialized=serialized,
        request_hash=request_hash,
    )


class RemoteSolverClient(SolverClient):
    """Live solver client. Constructed only behind explicit live authorization.

    The transport is provider-neutral, sends byte-identical frozen request
    payloads, bounds connection/read time and response size, retries only
    classified transient failures with capped backoff, and never persists or
    logs credentials, authorization headers, request bodies, image base64, or
    raw response text.
    """

    def __init__(self, config: ProtocolConfig, auth: LiveAuthorization, env=None, transport=None):
        self._config = config
        self._auth = auth
        self._transport = transport
        self._env = env if env is not None else None
        self._closed_by_gate = True
        self._url = None
        self._key = None

    @classmethod
    def create(cls, config: ProtocolConfig, auth: LiveAuthorization, env=None, transport=None) -> "RemoteSolverClient":
        client = cls(config, auth, env, transport=transport)
        client._ensure_authorized()
        return client

    def _ensure_authorized(self) -> None:
        import os

        env = self._env if self._env is not None else os.environ
        if not self._auth.search and not self._auth.final:
            raise ProtocolError(
                "live solver client requires explicit live authorization "
                "(SEARCH or FINAL)"
            )
        if not env.get(self._config.solver["api_url_env"]):
            raise ProtocolError(
                f"{self._config.solver['api_url_env']} is not set; cannot construct live client"
            )
        self._url = env[self._config.solver["api_url_env"]]
        self._key = env.get(self._config.solver["api_key_env"])
        # Only a digest of a credential-free endpoint/deployment enters artifacts.
        # URL credentials and arbitrary query strings cannot safely be classified.
        try:
            endpoint = urlsplit(self.chat_completions_url(self._url))
            port = endpoint.port
            if port is None:
                port = 443 if endpoint.scheme == "https" else 80
            if (endpoint.scheme not in {"http", "https"} or not endpoint.hostname
                    or endpoint.username is not None or endpoint.password is not None
                    or endpoint.query or endpoint.fragment):
                raise ValueError
        except ValueError:
            raise ProtocolError(
                "API_URL must be an HTTP(S) endpoint without userinfo, query, or fragment; "
                "supply credentials through API_KEY"
            ) from None
        self.backend_identity = canonical_sha256({
            "transport": "chat_completions_v1",
            "endpoint": [endpoint.scheme, endpoint.hostname, port, endpoint.path],
            "deployment": env.get("API_BACKEND_ID", ""),
        })
        self._closed_by_gate = False

    # -- endpoint construction (provider-neutral) -----------------------------
    @staticmethod
    def chat_completions_url(api_url: str) -> str:
        """Join the generic chat-completions path without inserting /v1."""
        base = api_url.strip().rstrip("/")
        if base.endswith("/chat/completions"):
            return base
        return base + "/chat/completions"

    def complete(self, messages: list, *, payload: bytes | None = None, request_hash: str | None = None, **kwargs) -> SolverResponse:
        if self._closed_by_gate:
            raise ProtocolError("live client not authorized")
        if payload is None or request_hash is None:
            raise ProtocolError("live requests require a serialized payload and request hash")
        if sha256_bytes(payload) != request_hash:
            raise ProtocolError("serialized payload does not match its request hash")

        transport = self._transport or DefaultHttpTransport(self._config)
        return transport.dispatch(self._url, self._key, payload)


class SolverFailure(Exception):
    """A sanitized, classified transport failure (no payload or response text)."""

    CATEGORY = "infrastructure"

    def __init__(self, category: str, retryable: bool = False, http_status: int | None = None):
        super().__init__(f"solver transport failure ({category})")
        self.category = category
        self.retryable = retryable
        self.http_status = http_status


class DefaultHttpTransport:
    """Provider-neutral compatible HTTP POST with bounds and transient-only retry.

    ``post`` and ``sleep`` are injectable so offline tests mock the request
    boundary without any real network.
    """

    def __init__(self, config: ProtocolConfig, *, post=None, sleep=None, monotonic=None):
        self._config = config
        self._post = post
        self._sleep = sleep if sleep is not None else __import__("time").sleep
        self._monotonic = monotonic if monotonic is not None else __import__("time").monotonic

    def _solver_settings(self) -> dict:
        s = self._config.solver
        return {
            "max_attempts": int(s.get("transport_max_attempts", 4)),
            "initial_backoff": float(s.get("transport_initial_backoff", 1.0)),
            "max_backoff": float(s.get("transport_max_backoff", 30.0)),
            "connect_timeout": float(s.get("transport_connect_timeout", 15.0)),
            "read_timeout": float(s.get("transport_read_timeout", 120.0)),
            "max_response_bytes": int(s.get("transport_max_response_bytes", 4_000_000)),
        }

    def dispatch(self, url: str, key: str | None, payload: bytes) -> SolverResponse:
        now = self._monotonic
        settings = self._solver_settings()
        max_attempts = settings["max_attempts"]
        attempt = 0
        last_category = "infrastructure"

        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if key:
            headers["Authorization"] = f"Bearer {key}"

        endpoint = RemoteSolverClient.chat_completions_url(url)

        while True:
            attempt += 1
            try:
                response = self._do_post(endpoint, headers, payload, settings)
                status = getattr(response, "status_code", None)
                if status is not None and (status < 200 or status >= 300):
                    raise transfer_http_status(status)
                content = self._read_bounded(response, settings["max_response_bytes"])
                text = self._extract_text(content)
                if text is None:
                    raise SolverFailure("malformed_response", retryable=False)
                return SolverResponse(text=text, ok=True)
            except SolverFailure as failure:
                last_category = failure.category
                retryable = failure.retryable
            except Exception as exc:  # noqa: BLE001
                last_category, retryable = classify_transport_exception(exc)

            if not retryable or attempt >= max_attempts:
                return _raise_failure(last_category, attempt)

            self._sleep(_capped_backoff(settings, attempt))

    def _do_post(self, endpoint, headers, payload, settings):
        import requests

        if self._post is not None:
            return self._post(endpoint, headers=headers, data=payload, timeout=(settings["connect_timeout"], settings["read_timeout"]))
        return requests.post(
            endpoint, headers=headers, data=payload,
            timeout=(settings["connect_timeout"], settings["read_timeout"]),
            stream=True,
        )

    def _read_bounded(self, response, max_bytes: int) -> bytes:
        """Read a response incrementally with a hard byte cap.

        The body is consumed in bounded chunks (never buffered without a limit),
        and the response is closed immediately when the cap is exceeded, so an
        arbitrarily large response cannot exhaust parent memory. Falls back to a
        pre-buffered ``.content`` only when the injected test transport provides
        no ``iter_content``.
        """
        if hasattr(response, "iter_content"):
            chunks = []
            total = 0
            try:
                for chunk in response.iter_content(chunk_size=65536):
                    if not chunk:
                        continue
                    total += len(chunk)
                    if total > max_bytes:
                        self._close(response)
                        raise SolverFailure("malformed_response", retryable=False)
                    chunks.append(chunk)
            finally:
                self._close(response)
            return b"".join(chunks)
        content = getattr(response, "content", b"") or b""
        if len(content) > max_bytes:
            raise SolverFailure("malformed_response", retryable=False)
        return content

    @staticmethod
    def _close(response) -> None:
        try:
            if callable(getattr(response, "close", None)):
                response.close()
        except Exception:  # noqa: BLE001
            pass

    def _extract_text(self, content_bytes: bytes):
        import json

        try:
            data = json.loads(content_bytes)
        except Exception:  # noqa: BLE001
            return None
        if not isinstance(data, dict):
            return None
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            return None
        first = choices[0]
        if not isinstance(first, dict) or first.get("finish_reason") not in (None, "stop"):
            return None
        message = first.get("message")
        if not isinstance(message, dict) or message.get("refusal"):
            return None
        content = message.get("content")
        if isinstance(content, list):
            if any(not isinstance(part, dict) or part.get("type") != "text"
                   or not isinstance(part.get("text"), str) for part in content):
                return None
            content = "".join(part["text"] for part in content)
        if not isinstance(content, str) or not content:
            return None
        return content


def transfer_http_status(status: int) -> SolverFailure:
    if status == 429:
        return SolverFailure("rate_limit", retryable=True, http_status=status)
    if status == 408:
        return SolverFailure("timeout", retryable=True, http_status=status)
    if 500 <= status <= 599:
        return SolverFailure("infrastructure", retryable=True, http_status=status)
    return SolverFailure("provider", retryable=False, http_status=status)


def classify_transport_exception(exc: BaseException) -> tuple[str, bool]:
    """Safe, deterministic classification of an unknown error boundary failure."""
    name = type(exc).__name__
    if "Timeout" in name:
        return "timeout", True
    if "Connection" in name:
        return "connection", True
    if "HTTPError" in name:
        return "provider", False
    if "JSON" in name or "Malformed" in name:
        return "malformed_response", False
    return "infrastructure", False


def _capped_backoff(settings: dict, attempt: int) -> float:
    initial = float(settings["initial_backoff"])
    maximum = float(settings["max_backoff"])
    if initial <= 0 or maximum <= 0:
        return 0.0
    if initial >= maximum:
        return maximum
    factor = 2 ** (attempt - 1)
    return min(initial * factor, maximum)


def _raise_failure(category: str, attempt: int) -> SolverResponse:
    # A sanitized non-ok response; the caller records an infrastructure failure
    # with no request/response content and no credentials.
    return SolverResponse(text="", ok=False, error=f"transport:{category}")


class FakeSolver(SolverClient):
    """Deterministic fake solver for offline evaluation and tests."""

    backend_identity = canonical_sha256({"transport": "offline_fake_v1"})

    def __init__(self, responder):
        self.responder = responder

    def complete(self, messages: list, **kwargs) -> SolverResponse:
        text = messages[-1]["content"][-1]["text"] if isinstance(messages[-1], dict) else ""
        return self.responder(text)
