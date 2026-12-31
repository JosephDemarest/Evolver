"""The additive migration brings an old-shape evolver.db up to the current columns.

`init_schema` uses CREATE TABLE IF NOT EXISTS, so a DB created before the swarm
columns existed must be upgraded in place by `Store._migrate`.
"""
import sqlite3

from evolver.store import Store


def _columns(conn, table: str) -> set[str]:
    return {r["name"] for r in conn.execute(f"PRAGMA table_info({table})").fetchall()}


def test_migrate_adds_new_columns(tmp_path):
    db = tmp_path / "evolver.db"
    # Simulate an OLD DB: the three tables with their original columns only (enough
    # to satisfy the indexes schema.sql will (re)create), but WITHOUT the new ones.
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE gen_jobs (id INTEGER PRIMARY KEY, task_id TEXT NOT NULL, "
                 "backend TEXT, status TEXT NOT NULL DEFAULT 'queued', "
                 "created_at REAL NOT NULL DEFAULT 0, updated_at REAL NOT NULL DEFAULT 0)")
    conn.execute("CREATE TABLE candidates (id INTEGER PRIMARY KEY, task_id TEXT NOT NULL, "
                 "parent_id INTEGER, builder_backend TEXT, "
                 "status TEXT NOT NULL DEFAULT 'built', created_at REAL NOT NULL DEFAULT 0)")
    conn.execute("CREATE TABLE blackboard (id INTEGER PRIMARY KEY, author_backend TEXT, "
                 "kind TEXT NOT NULL DEFAULT 'note', body TEXT NOT NULL DEFAULT '', "
                 "created_at REAL NOT NULL DEFAULT 0)")
    conn.commit()
    conn.close()

    st = Store(db)
    st.init_schema()                                  # runs _migrate

    assert {"agent", "role_backends", "persona"} <= _columns(st.conn, "gen_jobs")
    assert {"verifier_backend", "agent", "persona"} <= _columns(st.conn, "candidates")
    assert "author_agent" in _columns(st.conn, "blackboard")
    st.close()


def test_migrate_is_idempotent(tmp_path):
    db = tmp_path / "evolver.db"
    st = Store(db)
    st.init_schema()
    st.init_schema()                                  # second run must not raise
    assert "role_backends" in _columns(st.conn, "gen_jobs")
    st.close()
