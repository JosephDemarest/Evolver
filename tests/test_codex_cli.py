"""CodexCliBackend.is_available() caching.

is_available() used to spawn a `codex --version` subprocess (via shell_run) with a 15s
timeout on EVERY call, and choose_backend() calls is_available() on every dispatch --
so an uncached probe means a subprocess spawn per dispatch. CachedAvailabilityMixin now
TTL-caches the result; this locks in that the real probe (shell_run) only fires once
across repeated is_available() calls within the TTL window.
"""
from __future__ import annotations

from evolver.backends import codex_cli as codex_cli_mod
from evolver.backends.codex_cli import CodexCliBackend


def test_codex_is_available_probes_subprocess_once(monkeypatch):
    calls = []

    def fake_shell_run(cmd, **kwargs):
        calls.append(cmd)
        return (0, "", "", 0.01)

    monkeypatch.setattr(codex_cli_mod, "shell_run", fake_shell_run)

    backend = CodexCliBackend()
    first = backend.is_available()
    second = backend.is_available()

    assert first is True
    assert second is True
    assert len(calls) == 1, f"expected shell_run to be called once, was called {len(calls)} times"
