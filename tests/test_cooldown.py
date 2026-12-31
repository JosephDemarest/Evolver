"""Shared CooldownMixin: parks a backend on 429/5xx so choose_backend() reroutes.

Both OpenAICompatBackend and AnthropicBackend mix this in and must behave identically,
so it's tested once here against the mixin directly rather than duplicated per backend."""
from __future__ import annotations

from evolver.backends._cooldown import CooldownMixin


class _Dummy(CooldownMixin):
    """Minimal test-double: nothing but the mixin, no AgentBackend machinery needed."""


def test_cooldown_mixin_parks_on_429():
    d = _Dummy()
    d._init_cooldown({})
    d._record_status(429)
    assert d._cooling_down() is True


def test_cooldown_mixin_parks_on_5xx():
    d = _Dummy()
    d._init_cooldown({})
    d._record_status(503)
    assert d._cooling_down() is True


def test_cooldown_mixin_does_not_park_on_4xx_config_errors():
    d = _Dummy()
    d._init_cooldown({})
    d._record_status(401)
    assert d._cooling_down() is False
    d._record_status(400)
    assert d._cooling_down() is False


def test_cooldown_mixin_self_heals_after_cooldown_s(monkeypatch):
    d = _Dummy()
    d._init_cooldown({"cooldown_s": 10.0})
    t = [1000.0]
    monkeypatch.setattr("evolver.backends._cooldown.time.monotonic", lambda: t[0])
    d._record_status(429)
    assert d._cooling_down() is True
    t[0] += 10.1  # fast-forward the mocked clock past cooldown_s
    assert d._cooling_down() is False


def test_cooldown_mixin_respects_per_cfg_cooldown_s():
    d = _Dummy()
    d._init_cooldown({"cooldown_s": 5.0})
    assert d.cooldown_s == 5.0
