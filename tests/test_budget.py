"""Budget & ledger integrity.

- A failed/raising backend call must SETTLE its reservation (refund) — never strand a 'reserved'
  row (which would deadlock the global/per-backend quota).
- Pre-flight estimates must UPPER-BOUND the real request, and every API request must cap output
  tokens, so the 'hard' caps can't be silently exceeded.
- The global-spend check uses the cached per-backend total (no O(N) committed-ledger scan)."""
from __future__ import annotations

import time

import pytest

from evolver.backends.anthropic_api import AnthropicBackend
from evolver.backends.base import AgentRequest, Role
from evolver.backends.openai_compat import OpenAICompatBackend
from evolver.controller import Evolver
from evolver.store import Store


def _reserved(st, backend) -> int:
    return st.conn.execute(
        "SELECT COUNT(*) n FROM ledger WHERE backend=? AND phase='reserved'", (backend,)
    ).fetchone()["n"]


# --- 2.1 refund on failure ----------------------------------------------------
def test_call_refunds_reservation_on_backend_exception(tmp_path, monkeypatch):
    ev = Evolver(str(tmp_path), "example_vecops")
    ev.init_project()

    def boom(req):
        raise RuntimeError("network down")

    monkeypatch.setattr(ev.registry.get("stub"), "run", boom)
    with pytest.raises(RuntimeError):
        ev._call(Role.PROPOSER, "hi", "sys", forced="stub")

    assert _reserved(ev.store, "stub") == 0, "a failed call must not strand a reservation"
    job = ev.store.conn.execute("SELECT status FROM jobs ORDER BY id DESC LIMIT 1").fetchone()
    assert job["status"] == "failed"
    ev.close()


# --- 2.2 estimates upper-bound the real request -------------------------------
def test_estimate_cost_uses_configured_max_tokens():
    b = AnthropicBackend("claude_api", {"price_in": 0.005, "price_out": 0.025, "max_tokens": 4096})
    req = AgentRequest(prompt="x" * 400, role=Role.PROPOSER, system="")  # ~100 in-tokens, no max
    expect = (100 / 1000) * 0.005 + (4096 / 1000) * 0.025
    assert b.estimate_cost(req) == pytest.approx(expect)


def test_openai_compat_sends_bounded_max_tokens(monkeypatch):
    captured: dict = {}

    class _Resp:
        status_code = 200
        text = ""

        def json(self):
            return {"choices": [{"message": {"content": "hi"}}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 3}}

    def fake_post(url, body, headers, timeout, max_retries):
        captured["body"] = body
        return _Resp()

    monkeypatch.setattr("evolver.backends.openai_compat.post_json", fake_post)
    monkeypatch.setenv("OAI_KEY", "sk-test")
    b = OpenAICompatBackend("oai", {"base_url": "http://x", "model": "m",
                                    "key_env": "OAI_KEY", "max_tokens": 1234})
    b.run(AgentRequest(prompt="hello", role=Role.PROPOSER))  # caller omits max_tokens
    assert captured["body"].get("max_tokens") == 1234, "output must be bounded even when omitted"


# --- 2.5 global spend from the cache, not a committed-ledger scan -------------
def test_global_spend_includes_cache_plus_reserved(tmp_path):
    st = Store(tmp_path / "evolver.db")
    st.init_schema()
    st.ensure_backend("a", enabled=True)
    st.ensure_backend("b", enabled=True)
    for bk, c in [("a", 0.10), ("b", 0.05)]:
        led = st.reserve(bk, "proposer", 0.0)
        st.commit_cost(led, bk, cost_usd=c)
    st.reserve("a", "builder", 0.02)  # outstanding reservation still counts toward the global cap

    assert st._global_spent_usd() == pytest.approx(0.17)
    cached = st.conn.execute("SELECT COALESCE(SUM(spent_usd),0) s FROM backend_state").fetchone()["s"]
    assert cached == pytest.approx(0.15)  # committed total lives in the cache, not a ledger scan
    st.close()


# --- commit_cost is idempotent + symmetric with refund ----------
def _spent(st, backend) -> float:
    return float(st.backend_row(backend)["spent_usd"])


def test_commit_cost_is_idempotent_double_commit(tmp_path):
    """A retried/duplicate commit on an already-committed row must mutate NOTHING (no double-charge
    of the per-backend spend cache) and return False."""
    st = Store(tmp_path / "evolver.db")
    st.init_schema()
    st.ensure_backend("a", enabled=True)
    led = st.reserve("a", "proposer", 0.0)
    assert st.commit_cost(led, "a", cost_usd=0.10, job_count=1) is True
    assert _spent(st, "a") == pytest.approx(0.10)

    # Second commit of the SAME ledger row: a no-op, cache unchanged.
    assert st.commit_cost(led, "a", cost_usd=0.10, job_count=1) is False
    assert _spent(st, "a") == pytest.approx(0.10)
    assert st.backend_row("a")["used_jobs"] == 1
    st.close()


def test_commit_cost_invalid_id_no_backend_mutation(tmp_path):
    """Committing a ledger id that doesn't exist mutates no backend_state and returns False."""
    st = Store(tmp_path / "evolver.db")
    st.init_schema()
    st.ensure_backend("a", enabled=True)
    assert st.commit_cost(99999, "a", cost_usd=5.0, job_count=3) is False
    assert _spent(st, "a") == 0.0 and st.backend_row("a")["used_jobs"] == 0
    st.close()


def test_commit_cost_uses_row_backend_not_arg(tmp_path):
    """The spend cache is bumped on the ROW's backend (written at reserve time), never the caller's
    advisory `backend` arg — a wrong arg can't charge the wrong backend."""
    st = Store(tmp_path / "evolver.db")
    st.init_schema()
    st.ensure_backend("a", enabled=True)
    st.ensure_backend("b", enabled=True)
    led = st.reserve("a", "proposer", 0.0)        # reserved against 'a'
    assert st.commit_cost(led, "b", cost_usd=0.20, job_count=1) is True  # arg lies: says 'b'
    assert _spent(st, "a") == pytest.approx(0.20)  # charged to the row's backend 'a'
    assert _spent(st, "b") == 0.0                  # NOT the advisory arg
    st.close()


def test_commit_cost_refund_then_commit_is_noop(tmp_path):
    """A refunded row can't later be committed (the refund already settled it): commit returns
    False and the cache stays at the refunded value."""
    st = Store(tmp_path / "evolver.db")
    st.init_schema()
    st.ensure_backend("a", enabled=True)
    led = st.reserve("a", "proposer", 0.0)
    st.refund(led)                                 # reserved -> refunded (cache untouched: 0)
    assert st.commit_cost(led, "a", cost_usd=0.30, job_count=1) is False
    assert _spent(st, "a") == 0.0 and st.backend_row("a")["used_jobs"] == 0
    st.close()


# --- stranded cost reservations never reclaimed ----------------------
def _phase(st, ledger_id: int) -> str:
    return st.conn.execute(
        "SELECT phase FROM ledger WHERE id=?", (ledger_id,)).fetchone()["phase"]


def _backdate(st, ledger_id: int, age_s: float) -> None:
    """Directly poke created_at via the Store's own connection (no public API for
    backdating; mirrors test_run_once_exception_safety.py's pattern for backdating
    candidates.created_at)."""
    st.conn.execute("UPDATE ledger SET created_at=? WHERE id=?",
                    (time.time() - age_s, ledger_id))


def test_reap_stale_reservations_refunds_old_reserved_rows(tmp_path):
    st = Store(tmp_path / "evolver.db")
    st.init_schema()
    st.ensure_backend("a", enabled=True)
    led = st.reserve("a", "proposer", 0.10)
    _backdate(st, led, 7200.0)   # 2h old -- well past any plausible single-call timeout

    n = st.reap_stale_reservations(max_age_s=1800.0)

    assert n == 1
    assert _phase(st, led) == "refunded"
    st.close()


def test_reap_stale_reservations_leaves_fresh_reservations_alone(tmp_path):
    st = Store(tmp_path / "evolver.db")
    st.init_schema()
    st.ensure_backend("a", enabled=True)
    led = st.reserve("a", "proposer", 0.10)   # created_at stays "now"

    n = st.reap_stale_reservations(max_age_s=1800.0)

    assert n == 0, "a legitimately in-flight reservation must not be false-positive reaped"
    assert _phase(st, led) == "reserved"
    st.close()


def test_reap_stale_reservations_restores_budget_headroom(tmp_path):
    """The actual regression: a stranded reservation permanently shrinks the effective
    budget (_reserved_usd's live SUM counts it forever) until it is reaped. Prove the
    reap genuinely frees headroom -- a reserve() that was refused BEFORE the reap must
    SUCCEED after it, not just observe the phase field flip."""
    st = Store(tmp_path / "evolver.db")
    st.init_schema()
    st.ensure_backend("a", enabled=True, cap_usd=1.0)
    stale = st.reserve("a", "proposer", 0.90)
    assert stale is not None
    _backdate(st, stale, 7200.0)

    # With 0.90 stranded against a 1.0 cap, a fresh 0.90 reservation has no headroom.
    refused = st.reserve("a", "builder", 0.90)
    assert refused is None, "setup invariant: the stranded reservation must actually be blocking"

    n = st.reap_stale_reservations(max_age_s=1800.0)
    assert n == 1

    succeeded = st.reserve("a", "builder", 0.90)
    assert succeeded is not None, (
        "reap must restore real headroom -- the same reserve() that was refused pre-reap "
        "must now succeed, not merely flip the stale row's phase field")
    st.close()


def test_reap_stale_reservations_is_idempotent(tmp_path):
    st = Store(tmp_path / "evolver.db")
    st.init_schema()
    st.ensure_backend("a", enabled=True)
    led = st.reserve("a", "proposer", 0.10)
    _backdate(st, led, 7200.0)

    first = st.reap_stale_reservations(max_age_s=1800.0)
    second = st.reap_stale_reservations(max_age_s=1800.0)

    assert first == 1
    assert second == 0, "an already-refunded row must not be re-matched by phase='reserved'"
    st.close()


def test_evolver_init_reaps_stale_reservations_on_startup(tmp_path):
    """Integration-level: proves the wiring at Evolver.__init__, not just the Store
    method in isolation (mirrors test_reconcile_stuck_built_runs_at_evolver_init)."""
    ev1 = Evolver(str(tmp_path), "example_vecops")
    ev1.init_project()
    ev1.store.ensure_backend("a", enabled=True)
    led = ev1.store.reserve("a", "proposer", 0.10)
    ev1.store.conn.execute("UPDATE ledger SET created_at=? WHERE id=?",
                          (time.time() - 7200.0, led))
    ev1.close()

    ev2 = Evolver(str(tmp_path), "example_vecops")   # fresh process start, same project dir
    assert _phase(ev2.store, led) == "refunded", (
        "Evolver.__init__ must reap stale reservations on every process start")
    ev2.close()
