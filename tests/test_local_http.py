"""LocalHttpBackend (Ollama/vLLM) request-body shape.

Ollama's own `/api/chat` output-length cap lives at `options.num_predict`. Left unset,
Ollama silently applies its own internal default (128 tokens) — much lower than every
other backend in this codebase (2048, see openai_compat.py's `max_tokens` default and
its "ALWAYS cap output so cost is bounded" comment). Without `options.num_predict`,
long-running roles (e.g. BUILDER) get truncated at Ollama's tiny default with no
indication why, and the codebase's documented output-cap convention doesn't hold for
this one backend. This test locks in that the ollama-mode body always sets
`options.num_predict`, honoring `req.max_tokens` when the caller sets it.
"""
from __future__ import annotations

import httpx

from evolver.backends.base import AgentRequest, Role
from evolver.backends.local_http import LocalHttpBackend


def _ok_ollama_response() -> httpx.Response:
    return httpx.Response(
        200,
        json={"message": {"content": "hi"}, "prompt_eval_count": 3, "eval_count": 2},
        request=httpx.Request("POST", "http://x/api/chat"),
    )


def test_ollama_request_body_sets_options_num_predict(monkeypatch):
    """The ollama-mode body includes options.num_predict as a positive int."""
    captured = {}

    def mock_post(url, json=None, **kwargs):
        captured["url"] = url
        captured["json"] = json
        return _ok_ollama_response()

    monkeypatch.setattr(httpx, "post", mock_post)

    backend = LocalHttpBackend(base_url="http://localhost:11434", model="qwen2.5-coder:7b",
                                mode="ollama", name="local")
    req = AgentRequest(prompt="hello", role=Role.PROPOSER)
    result = backend.run(req)

    assert result.ok
    body = captured["json"]
    assert "options" in body, "ollama-mode body must set an options dict (num_predict cap)"
    assert isinstance(body["options"], dict)
    num_predict = body["options"].get("num_predict")
    assert isinstance(num_predict, int) and num_predict > 0


def test_ollama_request_body_honors_explicit_max_tokens(monkeypatch):
    """req.max_tokens, when set, overrides whatever default num_predict the backend chose."""
    captured = {}

    def mock_post(url, json=None, **kwargs):
        captured["json"] = json
        return _ok_ollama_response()

    monkeypatch.setattr(httpx, "post", mock_post)

    backend = LocalHttpBackend(base_url="http://localhost:11434", model="qwen2.5-coder:7b",
                                mode="ollama", name="local")
    req = AgentRequest(prompt="hello", role=Role.PROPOSER, max_tokens=777)
    result = backend.run(req)

    assert result.ok
    assert captured["json"]["options"]["num_predict"] == 777


def test_ollama_request_body_num_predict_is_populated_not_empty(monkeypatch):
    """The `options` dict must carry a real, positive num_predict — not e.g. `options: {}`.

    Guards against a fix that adds the `options` key but forgets to populate it (which
    would satisfy a naive "options in body" check while still leaving Ollama's own 128-token
    default in effect).
    """
    captured = {}

    def mock_post(url, json=None, **kwargs):
        captured["json"] = json
        return _ok_ollama_response()

    monkeypatch.setattr(httpx, "post", mock_post)

    backend = LocalHttpBackend(base_url="http://localhost:11434", model="qwen2.5-coder:7b",
                                mode="ollama", name="local")
    req = AgentRequest(prompt="hello", role=Role.PROPOSER)
    backend.run(req)

    options = captured["json"].get("options") or {}
    assert options.get("num_predict", 0) > 0


def test_local_http_is_available_probes_http_once(monkeypatch):
    """is_available() used to make a blocking httpx.get on EVERY call, and choose_backend()
    calls is_available() on every dispatch. CachedAvailabilityMixin now TTL-caches the
    result; this locks in that the real probe (httpx.get) only fires once across repeated
    is_available() calls within the TTL window."""
    calls = []

    def mock_get(url, **kwargs):
        calls.append(url)
        return httpx.Response(200, request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx, "get", mock_get)

    backend = LocalHttpBackend(base_url="http://localhost:11434", model="qwen2.5-coder:7b",
                                mode="ollama", name="local")
    first = backend.is_available()
    second = backend.is_available()

    assert first is True
    assert second is True
    assert len(calls) == 1, f"expected httpx.get to be called once, was called {len(calls)} times"
