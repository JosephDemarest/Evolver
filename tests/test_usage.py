"""Usage tracking: model capture + token/model aggregation over the ledger."""
from __future__ import annotations

import pytest

from evolver.store import Store


def _store(tmp_path):
    st = Store(tmp_path / "evolver.db")
    st.init_schema()
    return st


def test_schema_has_model_column(tmp_path):
    st = _store(tmp_path)
    cols = {r["name"] for r in st.conn.execute("PRAGMA table_info(ledger)").fetchall()}
    assert "model" in cols


def test_commit_cost_persists_model(tmp_path):
    st = _store(tmp_path)
    st.ensure_backend("or_glm", enabled=True)
    led = st.reserve("or_glm", "proposer", 0.0)
    assert led is not None
    st.commit_cost(led, "or_glm", cost_usd=0.01, tokens_in=100, tokens_out=50,
                   model="z-ai/glm-5.2")
    row = st.conn.execute(
        "SELECT model, tokens_in, tokens_out FROM ledger WHERE id=?", (led,)).fetchone()
    assert row["model"] == "z-ai/glm-5.2"
    assert row["tokens_in"] == 100 and row["tokens_out"] == 50


def test_migration_adds_model_column_to_old_ledger(tmp_path):
    """An evolver.db created before this feature gains `model` via _migrate (NULL)."""
    st = Store(tmp_path / "evolver.db")
    st.conn.executescript(
        "CREATE TABLE ledger (id INTEGER PRIMARY KEY, job_id INTEGER, backend TEXT NOT NULL,"
        " role TEXT, phase TEXT NOT NULL DEFAULT 'reserved', est_cost_usd REAL NOT NULL DEFAULT 0,"
        " cost_usd REAL NOT NULL DEFAULT 0, tokens_in INTEGER NOT NULL DEFAULT 0,"
        " tokens_out INTEGER NOT NULL DEFAULT 0, job_count INTEGER NOT NULL DEFAULT 1,"
        " created_at REAL NOT NULL);")
    st.conn.execute(
        "INSERT INTO ledger(backend,phase,created_at) VALUES('or_glm','committed',0)")
    st.init_schema()  # CREATE IF NOT EXISTS is a no-op for ledger; _migrate adds `model`
    cols = {r["name"] for r in st.conn.execute("PRAGMA table_info(ledger)").fetchall()}
    assert "model" in cols
    assert st.conn.execute("SELECT model FROM ledger").fetchone()["model"] is None


def test_usage_totals_counts_only_committed(tmp_path):
    st = _store(tmp_path)
    st.ensure_backend("or_glm", enabled=True)
    led = st.reserve("or_glm", "proposer", 0.0)
    st.commit_cost(led, "or_glm", cost_usd=0.02, tokens_in=200, tokens_out=80,
                   model="z-ai/glm-5.2")
    st.reserve("or_glm", "builder", 0.0)          # reserved, never committed -> excluded
    led3 = st.reserve("or_glm", "verifier", 0.0)
    st.commit_cost(led3, "or_glm", cost_usd=0.01, tokens_in=10, tokens_out=5,
                   model="z-ai/glm-5.2")
    st.refund(led3)                                # refunded -> excluded
    tot = st.usage_totals()
    assert tot["calls"] == 1
    assert tot["tokens_in"] == 200
    assert tot["tokens_out"] == 80
    assert tot["cost_usd"] == pytest.approx(0.02)


def test_usage_by_model_groups_and_coalesces_null_to_backend(tmp_path):
    st = _store(tmp_path)
    st.ensure_backend("or_glm", enabled=True)
    st.ensure_backend("stub", enabled=True)
    for _ in range(2):
        led = st.reserve("or_glm", "proposer", 0.0)
        st.commit_cost(led, "or_glm", cost_usd=0.01, tokens_in=100, tokens_out=50,
                       model="z-ai/glm-5.2")
    led = st.reserve("stub", "proposer", 0.0)
    st.commit_cost(led, "stub", cost_usd=0.0, tokens_in=0, tokens_out=0, model=None)

    rows = {r["model"]: r for r in st.usage_by_model()}
    assert set(rows) == {"z-ai/glm-5.2", "stub"}    # null model coalesced to backend name
    assert rows["z-ai/glm-5.2"]["calls"] == 2
    assert rows["z-ai/glm-5.2"]["tokens_in"] == 200
    assert rows["z-ai/glm-5.2"]["tokens_out"] == 100
    assert rows["stub"]["calls"] == 1 and rows["stub"]["tokens_in"] == 0
    # busiest-first: the real model (300 tokens) outranks stub (0 tokens)
    assert [r["model"] for r in st.usage_by_model()][0] == "z-ai/glm-5.2"


def test_human_formats_counts():
    from evolver.cli import _human
    assert _human(0) == "0"
    assert _human(999) == "999"
    assert _human(2345) == "2.3K"
    assert _human(1_234_567) == "1.2M"
    assert _human(3_000_000_000) == "3.0B"


def test_dashboard_state_includes_usage(tmp_path):
    from evolver.dashboard import _state
    st = _store(tmp_path)
    st.ensure_backend("or_glm", enabled=True)
    led = st.reserve("or_glm", "proposer", 0.0)
    st.commit_cost(led, "or_glm", cost_usd=0.01, tokens_in=100, tokens_out=50,
                   model="z-ai/glm-5.2")
    st.close()
    state = _state(str(tmp_path), "example_vecops")
    assert "usage" in state
    assert state["usage"]["totals"]["tokens_in"] == 100
    assert state["usage"]["totals"]["calls"] == 1
    assert state["usage"]["by_model"][0]["model"] == "z-ai/glm-5.2"
