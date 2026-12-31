"""Postgres dialect tests.

Two layers:
  * ``test_schema_parity`` runs everywhere (no DB needed) — it asserts schema_pg.sql and schema.sql
    expose the *same* tables and columns, so the two backends can never silently drift apart.
  * the rest are gated on ``EVOLVER_TEST_PG_URL`` (a throwaway Postgres, e.g. a local Docker
    ``postgres:16``). They validate the things that genuinely differ on Postgres: ``RETURNING id``
    inserts, cap integrity through the advisory-locked cost ledger, and ``FOR UPDATE SKIP LOCKED``
    leasing. Set the env var to run them:

        EVOLVER_TEST_PG_URL=postgresql://evolver:evolver@127.0.0.1:5432/evolver  uv run pytest -k postgres
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import pytest

_DB = Path(__file__).resolve().parents[1] / "src" / "evolver" / "db"
PG_URL = os.environ.get("EVOLVER_TEST_PG_URL", "").strip()
pg = pytest.mark.skipif(not PG_URL, reason="set EVOLVER_TEST_PG_URL to run Postgres dialect tests")


def _tables(sql_text: str) -> dict[str, set[str]]:
    """Map table -> column-name set, parsed from a CREATE TABLE script (ignores types/constraints)."""
    out: dict[str, set[str]] = {}
    for m in re.finditer(r"CREATE TABLE(?:\s+IF NOT EXISTS)?\s+(\w+)\s*\((.*?)\n\);",
                         sql_text, re.S | re.I):
        cols: set[str] = set()
        for line in m.group(2).splitlines():
            line = line.strip().rstrip(",")
            if not line or line.startswith("--"):
                continue
            first = line.split()[0]
            if first.upper() in {"PRIMARY", "FOREIGN", "UNIQUE", "CHECK", "CONSTRAINT"}:
                continue
            cols.add(first.lower())
        out[m.group(1).lower()] = cols
    return out


def test_schema_parity():
    """The SQLite and Postgres schemas must define identical tables + columns (no drift)."""
    sqlite = _tables((_DB / "schema.sql").read_text(encoding="utf-8"))
    postgres = _tables((_DB / "schema_pg.sql").read_text(encoding="utf-8"))
    assert set(sqlite) == set(postgres), (
        f"table sets differ: sqlite-only={set(sqlite) - set(postgres)}, "
        f"pg-only={set(postgres) - set(sqlite)}")
    for table in sqlite:
        assert sqlite[table] == postgres[table], (
            f"columns differ for {table!r}: sqlite-only={sqlite[table] - postgres[table]}, "
            f"pg-only={postgres[table] - sqlite[table]}")


def test_pg_migrate_lock_key_exists():
    """_MIGRATE_LOCK_KEY must exist, be distinct from the other two advisory-lock keys, and fit the
    same numeric constraint (a stable, < 2**63 bigint) — no DB needed, runs everywhere."""
    from evolver.db import dialect
    assert hasattr(dialect, "_MIGRATE_LOCK_KEY")
    assert dialect._MIGRATE_LOCK_KEY < 2**63
    assert dialect._MIGRATE_LOCK_KEY not in (dialect._COST_LOCK_KEY, dialect._LEASE_LOCK_KEY)


@pytest.fixture
def pg_store(monkeypatch):
    """A fresh Store wired to the throwaway Postgres (schema dropped + recreated per test)."""
    import psycopg
    with psycopg.connect(PG_URL, autocommit=True) as c:
        c.execute("DROP SCHEMA public CASCADE; CREATE SCHEMA public;")
    monkeypatch.setenv("EVOLVER_DB_URL", PG_URL)
    from evolver.store import Store
    st = Store("unused-when-pg.db")
    assert st.is_postgres
    st.init_schema()
    yield st
    st.close()


@pg
def test_pg_insert_returning(pg_store):
    """INSERT … RETURNING id replaces lastrowid: ids come back as positive ints and round-trip."""
    cid = pg_store.add_candidate("t", None, 0, "/x", status="accepted")
    assert isinstance(cid, int) and cid > 0
    got = pg_store.get_candidate(cid)
    assert got["task_id"] == "t" and got["id"] == cid
    sid = pg_store.add_score(cid, "latency_ms", 1.5, is_primary=True)
    assert isinstance(sid, int) and sid > 0


@pg
def test_pg_reserve_caps_hold(pg_store):
    """The advisory-locked cost ledger enforces caps exactly the same as SQLite."""
    st = pg_store
    st.seed_config({"global_cap_usd": "0"}, {"b": {"enabled": True, "cap_usd": 1.0}})
    a = st.reserve("b", "proposer", 0.6)
    assert a is not None
    st.commit_cost(a, "b", cost_usd=0.6)
    assert st.reserve("b", "proposer", 0.6) is None        # 0.6 + 0.6 > cap 1.0 -> refused
    c = st.reserve("b", "proposer", 0.3)                   # 0.6 + 0.3 <= 1.0 -> fits
    assert c is not None
    st.commit_cost(c, "b", cost_usd=0.3)
    assert abs(st.total_spent_usd() - 0.9) < 1e-9
    st.refund(c)                                           # rolls 0.3 back out of the spend cache
    assert abs(st.backend_row("b")["spent_usd"] - 0.6) < 1e-9


@pg
def test_pg_migrate_lock_serializes_concurrent_init(pg_store, monkeypatch):
    """Two Store instances racing _migrate() on the same fresh schema must not crash: the
    migrate_lock() advisory lock serializes them cluster-wide, so the loser waits for the winner's
    transaction to commit, re-reads columns(), and (correctly, idempotently) adds nothing."""
    import threading

    import psycopg

    from evolver.store import Store

    # init_schema() (in the pg_store fixture) already added every migrate-relevant column; drop one
    # back out so _migrate() has real work to do, forcing both threads into the ALTER TABLE branch.
    with psycopg.connect(PG_URL, autocommit=True) as c:
        c.execute("ALTER TABLE candidates DROP COLUMN persona")

    monkeypatch.setenv("EVOLVER_DB_URL", PG_URL)
    errors: list[BaseException] = []
    barrier = threading.Barrier(2)

    def worker():
        st = Store("unused-when-pg.db")
        try:
            barrier.wait(timeout=5)   # line both threads up so _migrate() genuinely races
            st._migrate()
        except BaseException as e:    # capture on the worker thread; asserted on after joining
            errors.append(e)
        finally:
            st.close()

    threads = [threading.Thread(target=worker) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)

    assert not errors, f"concurrent _migrate() raised: {errors}"
    with psycopg.connect(PG_URL, autocommit=True) as c:
        cols = c.execute(
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_name='candidates' AND column_name='persona'").fetchall()
    assert len(cols) == 1                                  # present exactly once, not duplicated


@pg
def test_pg_migrate_duplicate_column_error_is_swallowed(pg_store):
    """Defense in depth, independent of the lock: if a column _migrate() would add already exists
    by the time its own ALTER TABLE runs (e.g. a pooler that doesn't preserve advisory-lock session
    semantics), the resulting DuplicateColumn must be swallowed, not raised — AND the surrounding
    migrate transaction must survive to commit later columns too (a caught error aborts the whole
    Postgres transaction server-side unless the swallow is scoped with a SAVEPOINT; this asserts the
    fix, not just "didn't raise")."""
    import psycopg

    # init_schema() (in the pg_store fixture) already created both columns via the base CREATE
    # TABLE, so first drop them back out to reach a genuine "missing" pre-migrate state. Drop TWO:
    # blackboard.author_agent (re-added out-of-band below, to provoke the swallowed collision) and
    # ledger.model (left missing, so _migrate() must still add it for real AFTER the swallow).
    with psycopg.connect(PG_URL, autocommit=True) as c:
        c.execute("ALTER TABLE blackboard DROP COLUMN author_agent")
        c.execute("ALTER TABLE ledger DROP COLUMN model")
        # Provoke exactly the race the lock might miss: re-add author_agent out-of-band, so the
        # column is back by the time _migrate()'s own ALTER TABLE ... ADD COLUMN runs below.
        c.execute("ALTER TABLE blackboard ADD COLUMN author_agent TEXT")
        cols = c.execute(
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_name='blackboard' AND column_name='author_agent'").fetchall()
    assert len(cols) == 1

    pg_store._migrate()          # must not raise psycopg.errors.DuplicateColumn

    # The swallow must not have poisoned the rest of the transaction: ledger.model — processed
    # after blackboard in _migrate()'s adds dict — must have been added for real and committed.
    with psycopg.connect(PG_URL, autocommit=True) as c:
        cols = c.execute(
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_name='ledger' AND column_name='model'").fetchall()
    assert len(cols) == 1


def test_sqlite_migrate_is_idempotent_under_pre_existing_column(tmp_path, monkeypatch):
    """No @pg gate — must run in this environment. Defense-in-depth coverage for the catch-and-
    ignore branch, independent of Postgres/CI: force _migrate() to see a stale column
    snapshot (the same shape of race an advisory-lock-blind pooler could hit on Postgres), so its own
    ALTER TABLE collides with a column that's already there, and assert that raises nothing — AND
    that the rest of the same _migrate() transaction still commits a different, genuinely-missing
    column (ledger.model), so the swallow doesn't quietly abort or short-circuit the whole call."""
    from evolver.store import Store

    db = tmp_path / "evolver.db"
    st = Store(db)
    st.init_schema()                                   # normal path: adds every column once

    # Simulate the race _migrate() can't see coming: another writer already added the column, but
    # the snapshot this call reads back is stale (mirrors init_schema()'s own has-not-yet-committed
    # read). Real DDL first, so the ALTER TABLE below hits a genuine duplicate-column collision...
    st.conn.execute("ALTER TABLE blackboard DROP COLUMN author_agent")
    st.conn.execute("ALTER TABLE blackboard ADD COLUMN author_agent TEXT")
    # ...and drop a second, later-processed column for real, so _migrate() has genuine work left to
    # do AFTER the swallowed collision (proves the transaction wasn't poisoned/short-circuited).
    st.conn.execute("ALTER TABLE ledger DROP COLUMN model")
    real_columns = st.db.columns

    def stale_columns(table: str) -> set[str]:
        cols = real_columns(table)
        return cols - {"author_agent"} if table == "blackboard" else cols

    monkeypatch.setattr(st.db, "columns", stale_columns)

    st._migrate()                                       # must not raise sqlite3.OperationalError
    assert "author_agent" in real_columns("blackboard")
    assert "model" in real_columns("ledger")             # added for real, after the swallow
    st.close()


@pg
def test_pg_require_init_runs_on_postgres(pg_store):
    """cli._require_init must work on Postgres (regression: it queried SQLite-only sqlite_master,
    which broke every run/status/up against the shared DB)."""
    from evolver.cli import _require_init
    _require_init(pg_store)        # config_kv exists after init_schema -> must NOT raise


@pg
def test_pg_lease_distinct(pg_store):
    """FOR UPDATE SKIP LOCKED leasing hands each owner a different job; none is leased twice."""
    st = pg_store
    st.enqueue_generations("t", 3)
    a = st.lease_generation("w1", "t")
    b = st.lease_generation("w2", "t")
    assert a is not None and b is not None and a["id"] != b["id"]
    assert st.renew_lease(a["id"], "w1") is True
    assert st.renew_lease(a["id"], "w2") is False          # only the lease holder can renew
    assert st.finish_generation(a["id"], "done", owner="w1") is True
    counts = st.queue_counts("t")
    assert counts.get("done") == 1 and counts.get("leased") == 1 and counts.get("queued") == 1
