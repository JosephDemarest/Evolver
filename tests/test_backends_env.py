"""Backend identity, deferred env-task registration, and fail-closed rate limiting (Phase 6)."""
from __future__ import annotations

import pytest

import evolver.tasks as tasks
import evolver.tasks.kernelbench as kb
from evolver.backends.registry import Registry
from evolver.ratelimit import RateLimitTimeout, acquire
from evolver.store import Store


# 6.1 — a named Ollama/local server keeps its identity (was always reporting "local")
def test_named_ollama_backend_keeps_identity():
    reg = Registry({"remote_ollama": {"kind": "ollama", "base_url": "http://h:11434", "model": "x"}})
    b = reg.get("remote_ollama")
    assert b is not None and b.name == "remote_ollama"


def test_builtin_local_backend_name():
    reg = Registry({"local": {"base_url": "http://localhost:11434", "model": "m"}})
    assert reg.get("local").name == "local"


# max_tokens (output-cap) is config-driven for LocalHttpBackend, same as base_url/model/mode,
# defaulting to 2048 (matching every other backend's convention) when unset in TOML.
def test_builtin_local_backend_max_tokens_defaults_to_2048():
    reg = Registry({"local": {"base_url": "http://localhost:11434", "model": "m"}})
    assert reg.get("local").max_tokens == 2048


def test_builtin_local_backend_max_tokens_configurable():
    reg = Registry({"local": {"base_url": "http://localhost:11434", "model": "m", "max_tokens": 512}})
    assert reg.get("local").max_tokens == 512


def test_kind_ollama_backend_max_tokens_configurable():
    reg = Registry({"remote_ollama": {"kind": "ollama", "base_url": "http://h:11434",
                                       "model": "x", "max_tokens": 4096}})
    assert reg.get("remote_ollama").max_tokens == 4096


# 6.2 — env-driven task dirs are read when register_env_tasks() runs (post-dotenv), not at import
def test_register_env_tasks_reads_env_at_call_time(monkeypatch):
    called = {}
    monkeypatch.setattr(kb, "load_kernelbench_dir", lambda d: called.__setitem__("dir", d))
    monkeypatch.setenv("EVOLVER_KERNELBENCH_DIR", "/some/kb/dir")
    monkeypatch.setattr(tasks, "_ENV_REGISTERED", False)   # reset the idempotency guard
    tasks.register_env_tasks()
    assert called.get("dir") == "/some/kb/dir"


# 6.3 — the rate limiter fails CLOSED (raises) instead of silently dispatching over the limit
def test_acquire_fails_closed_on_timeout(tmp_path):
    st = Store(tmp_path / "evolver.db")
    st.init_schema()
    st.ensure_rate_bucket("api", tpm=60, rpm=6)
    st.rate_try("api", 60)                                 # drain the bucket
    with pytest.raises(RateLimitTimeout):
        acquire(st, "api", 60, cap_sleep=0.01, max_total=0.05)
    st.close()
