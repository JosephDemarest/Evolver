"""Shared test fixtures.

The test suite runs TRUSTED code (seed solutions, canned stub variants), so it opts out of
the default container isolation and uses the in-process/subprocess sandbox. Real LLM-backed
runs keep the mandatory-isolation default (see evolver.sandbox)."""
from __future__ import annotations

import os
import re
import time
from pathlib import Path

import pytest

pytest_plugins = ["pytester"]

# Canonical provider-key list, sourced from .env.example (not hardcoded) so it can't drift.
_ENV_EXAMPLE = Path(__file__).resolve().parents[1] / ".env.example"
_PROVIDER_KEY_NAMES = tuple(
    re.findall(r"^([A-Z][A-Z0-9_]*_API_KEY)=", _ENV_EXAMPLE.read_text(encoding="utf-8"), re.M)
)


@pytest.fixture(scope="session", autouse=True)
def _trusted_sandbox():
    """Force the subprocess sandbox for the whole test session (no Docker needed in CI)."""
    prev = os.environ.get("EVOLVER_SANDBOX")
    os.environ["EVOLVER_SANDBOX"] = "subprocess"
    yield
    if prev is None:
        os.environ.pop("EVOLVER_SANDBOX", None)
    else:
        os.environ["EVOLVER_SANDBOX"] = prev


@pytest.fixture(autouse=True)
def _isolated_environ():
    """Snapshot the ENTIRE os.environ before every test and restore it byte-for-byte after —
    a general safety net for any direct os.environ mutation a test (or code it calls) makes that
    bypasses monkeypatch and would otherwise persist into later tests.

    A CliRunner test invoked without --project runs _bootstrap(), which calls load_dotenv(".") and
    writes the developer's real repo-root .env straight into os.environ, where monkeypatch can't see
    it. Snapshotting the whole environ closes that class of leak instead of chasing variable names.

    This only reverts leaks a test introduces. The two fixtures below are still needed to make an
    ambient value absent DURING a test."""
    saved = dict(os.environ)
    yield
    os.environ.clear()
    os.environ.update(saved)


@pytest.fixture(autouse=True)
def _isolated_db_url():
    """Clear EVOLVER_DB_URL before every test so the suite can never route at a real (possibly
    remote/Tailscale) Postgres host. Function-scope (not session-scope) matters: a CliRunner test
    that writes its own tmp_path/.env with EVOLVER_DB_URL set would otherwise leak that value into
    every later test in the session, since load_dotenv only fills unset vars and nothing re-clears
    mid-session."""
    prev = os.environ.get("EVOLVER_DB_URL")
    os.environ.pop("EVOLVER_DB_URL", None)
    yield
    if prev is None:
        os.environ.pop("EVOLVER_DB_URL", None)
    else:
        os.environ["EVOLVER_DB_URL"] = prev


@pytest.fixture(autouse=True)
def _isolated_provider_keys():
    """Clear provider API keys before every test so an ambient shell env var (or a .env-loading
    CliRunner test) can't leak a real provider key into a backend constructor. Function-scope (not
    session-scope) matters for the same reason as _isolated_db_url."""
    saved = {name: os.environ.get(name) for name in _PROVIDER_KEY_NAMES}
    for name in _PROVIDER_KEY_NAMES:
        os.environ.pop(name, None)
    yield
    for name, prev in saved.items():
        if prev is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = prev


@pytest.fixture(autouse=True)
def _no_real_backend_dispatch():
    """Hide every real (external-I/O) backend from DISPATCH-time backend selection during each test,
    so no test can escape onto a dev machine's real CLI/API backends.

    Clearing API keys is not enough: the cross-check audit calls choose_backend with no `forced=`, so
    a test that inherits the shipped config could select a CLI backend the developer has installed and
    make a live call. Those need no key.

    The filter is on instance type, not name: a test may only dispatch to StubBackend instances, and
    every fake in this suite is one. It wraps `evolver.controller.choose_backend`, the sole dispatch
    site, so the unit tests of `policy.choose_backend` and `is_available()` still see the real code."""
    from evolver import controller as _ctrl
    from evolver.backends.stub import StubBackend
    from evolver.policy import choose_backend as _genuine_choose_backend

    class _StubOnlyRegistry:
        """Registry view that exposes only StubBackend instances to choose_backend; every other
        attribute/method delegates unchanged to the wrapped real registry."""

        def __init__(self, real):
            self._real = real

        def get(self, name):
            b = self._real.get(name)
            return b if isinstance(b, StubBackend) else None

        def names(self):
            return [n for n in self._real.names()
                    if isinstance(self._real.get(n), StubBackend)]

        def __getattr__(self, item):
            return getattr(self._real, item)

    def guarded(store, registry, role, **kw):
        return _genuine_choose_backend(store, _StubOnlyRegistry(registry), role, **kw)

    _ctrl.choose_backend = guarded
    try:
        yield
    finally:
        _ctrl.choose_backend = _genuine_choose_backend


@pytest.fixture
def best_of():
    """Fastest of n calls, on one torch thread as the sandbox pins it. A mean over a multi-threaded
    BLAS turns a sub-millisecond comparison into noise whenever the machine is busy."""
    torch = pytest.importorskip("torch")
    threads = torch.get_num_threads()
    torch.set_num_threads(1)

    def measure(fn, *args, n: int = 20) -> float:
        times = []
        for _ in range(n):
            t0 = time.perf_counter()
            fn(*args)
            times.append(time.perf_counter() - t0)
        return min(times)

    yield measure
    torch.set_num_threads(threads)
