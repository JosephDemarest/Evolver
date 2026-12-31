"""Shared TTL cache for expensive is_available() probes.

ClaudeCodeBackend/CodexCliBackend spawn a `<cli> --version` subprocess (with a 15s
timeout) and LocalHttpBackend makes a blocking httpx.get -- all on EVERY is_available()
call. choose_backend() calls is_available() on every dispatch, so an uncached probe
means a subprocess spawn or HTTP round trip per dispatch. TTL-caching the result lets
repeated dispatches within the window reuse the last answer instead of re-probing.

This is a separate, orthogonal mechanism from CooldownMixin (`_cooldown.py`): cooldown
is event-driven (park on a 429/5xx response), this is time-driven (re-probe after a
fixed TTL regardless of outcome). Keeping them as two mixins lets a backend use either,
both, or neither without one mechanism's logic leaking into the other's.
"""
from __future__ import annotations

import time


class CachedAvailabilityMixin:
    """Mix in before `AgentBackend` (or any ABC base) so its methods aren't shadowed."""

    _AVAILABILITY_TTL_S = 20.0

    _avail_cached: bool | None
    _avail_checked_at: float

    def _init_availability_cache(self) -> None:
        self._avail_cached = None
        self._avail_checked_at = 0.0

    def is_available(self) -> bool:
        stale = (time.monotonic() - self._avail_checked_at) >= self._AVAILABILITY_TTL_S
        if self._avail_cached is None or stale:
            self._avail_cached = self._probe_available()
            self._avail_checked_at = time.monotonic()
        return self._avail_cached

    def _probe_available(self) -> bool:
        """Subclass-provided real liveness check (subprocess/HTTP). Override this,
        not is_available()."""
        raise NotImplementedError
