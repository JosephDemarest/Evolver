"""AnthropicBackend cooldown behavior (mirrors OpenAICompatBackend's already-verified mechanism).

A 429/5xx from the Messages API must park the backend for cooldown_s so the swarm reroutes
to a healthy backend instead of hammering a rate-limited one; a 4xx config error (bad key)
must NOT be cooled -- it should surface immediately."""
from __future__ import annotations

from evolver.backends.anthropic_api import AnthropicBackend
from evolver.backends.base import AgentRequest, Role


class _Resp:
    def __init__(self, status_code: int, text: str = ""):
        self.status_code = status_code
        self.text = text

    def json(self):
        return {}


def test_anthropic_is_available_false_during_cooldown(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    b = AnthropicBackend("claude_api", {})
    assert b.is_available() is True  # sanity: available before any failure
    b._record_status(429)
    assert b.is_available() is False


def test_anthropic_run_429_triggers_cooldown(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")

    def fake_post(url, body, headers, timeout, max_retries):
        return _Resp(429, "rate limited")

    monkeypatch.setattr("evolver.backends.anthropic_api.post_json", fake_post)
    b = AnthropicBackend("claude_api", {})
    result = b.run(AgentRequest(prompt="hi", role=Role.PROPOSER))
    assert result.ok is False
    assert b._cooling_down() is True


def test_anthropic_run_401_does_not_trigger_cooldown(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "bad-key")

    def fake_post(url, body, headers, timeout, max_retries):
        return _Resp(401, "invalid x-api-key")

    monkeypatch.setattr("evolver.backends.anthropic_api.post_json", fake_post)
    b = AnthropicBackend("claude_api", {})
    result = b.run(AgentRequest(prompt="hi", role=Role.PROPOSER))
    assert result.ok is False
    assert b._cooling_down() is False
