"""Shared 429/5xx cooldown for HTTP-based backends.

A rate limit (429) or a busy server (5xx) means "this backend is not healthy right now" --
parking it for `cooldown_s` lets `is_available()` go False so choose_backend() reroutes the
swarm to a healthy backend (esp. the rate-limit-free local Ollama) instead of hammering a
backend that's already struggling. It self-heals: once the window elapses, the backend is
eligible again with no manual reset. 4xx config errors (400/401/403 -- bad request / bad key /
forbidden) are deliberately NOT cooled: those won't resolve themselves by waiting, so they
should surface immediately rather than silently parking a mis-configured backend.

Extracted from OpenAICompatBackend (its original, still-behavior-identical home) so every
HTTP-backed adapter -- Anthropic today, more later -- shares one implementation instead of
copy-pasting the same three lines per backend.
"""
from __future__ import annotations

import time


class CooldownMixin:
    """Mix in before `AgentBackend` (or any ABC base) so its methods aren't shadowed."""

    _cooldown_until: float
    cooldown_s: float

    def _init_cooldown(self, cfg: dict) -> None:
        self._cooldown_until = 0.0
        self.cooldown_s = float(cfg.get("cooldown_s", 90.0))

    def _cooling_down(self) -> bool:
        return time.monotonic() < self._cooldown_until

    def _record_status(self, status_code: int) -> None:
        # Rate-limited (429) or server-busy (5xx): park this backend briefly so the swarm
        # reroutes. 4xx config errors (400/401/403) are NOT cooled -- surface them.
        if status_code == 429 or status_code >= 500:
            self._cooldown_until = time.monotonic() + self.cooldown_s
