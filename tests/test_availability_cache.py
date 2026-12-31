"""Shared CachedAvailabilityMixin: TTL-caches an expensive is_available() probe.

ClaudeCodeBackend/CodexCliBackend/LocalHttpBackend all spawn a subprocess or make a
blocking HTTP call on every is_available() call, and choose_backend() calls
is_available() on every dispatch -- so an uncached probe means a subprocess/HTTP round
trip per dispatch. This mixin is a separate, orthogonal mechanism from CooldownMixin
(time-driven TTL cache vs event-driven park-on-429/5xx), tested once here against the
mixin directly rather than duplicated per backend."""
from __future__ import annotations

from evolver.backends._availability_cache import CachedAvailabilityMixin


class _Dummy(CachedAvailabilityMixin):
    """Minimal test-double: counts _probe_available() calls, nothing else."""

    def __init__(self):
        self._init_availability_cache()
        self.probe_calls = 0

    def _probe_available(self) -> bool:
        self.probe_calls += 1
        return True


def test_cached_availability_probes_once_within_ttl(monkeypatch):
    d = _Dummy()
    t = [1000.0]
    monkeypatch.setattr("evolver.backends._availability_cache.time.monotonic", lambda: t[0])

    d.is_available()
    d.is_available()
    d.is_available()

    assert d.probe_calls == 1


def test_cached_availability_reprobes_after_ttl_expires(monkeypatch):
    d = _Dummy()
    t = [1000.0]
    monkeypatch.setattr("evolver.backends._availability_cache.time.monotonic", lambda: t[0])

    d.is_available()
    assert d.probe_calls == 1

    t[0] += d._AVAILABILITY_TTL_S + 0.1  # fast-forward the mocked clock past the TTL
    d.is_available()

    assert d.probe_calls == 2


def test_cached_availability_first_call_always_probes(monkeypatch):
    """A fresh instance's first is_available() call must probe -- guards against an
    off-by-one where the cache starts 'valid' with an undefined value: self._avail_cached
    is None must force a probe even though (monotonic() - 0.0) may already exceed the TTL."""
    d = _Dummy()
    t = [0.05]  # tiny elapsed time since epoch-zero _avail_checked_at -- well within any TTL
    monkeypatch.setattr("evolver.backends._availability_cache.time.monotonic", lambda: t[0])

    assert d.probe_calls == 0  # sanity: no probe yet
    d.is_available()

    assert d.probe_calls == 1
