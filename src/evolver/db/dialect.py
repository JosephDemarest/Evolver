"""DB dialect shim — local SQLite (default) or shared Postgres (multi-host), one tiny interface.

Single-host use stays **zero-config, byte-identical SQLite**. When ``EVOLVER_DB_URL`` is set to a
``postgresql://…`` URL, every ``Store(path)`` call transparently targets that Postgres instead, so a
Windows PC, a Linux box, and AWS spot workers can all drain one queue and converge on one champion.

Only four things actually differ between the two backends; everything else (the leasing, the
two-phase cost ledger, the rate buckets) is plain SQL that already works for many workers:

* **connection** — a WAL SQLite file vs. an autocommit psycopg3 connection with ``dict_row``;
* **placeholders** — ``?`` (SQLite) vs. ``%s`` (Postgres), rewritten centrally;
* **new-row id** — ``cursor.lastrowid`` (SQLite) vs. ``INSERT … RETURNING id`` (Postgres);
* **concurrency** — SQLite serializes every writer with ``BEGIN IMMEDIATE``'s whole-database write
  lock, so it needs no row locks; Postgres gets ``FOR UPDATE [SKIP LOCKED]`` on the governing rows
  plus one advisory lock around the cost-ledger critical section to keep caps exact across hosts.

``open_db(path)`` reads the env and returns the right dialect; the ``Store`` holds it as ``self.db``
and keeps using ``self.db.conn`` exactly as it used the old raw sqlite connection.
"""
from __future__ import annotations

import os
import sqlite3
from pathlib import Path

_DB_DIR = Path(__file__).resolve().parent          # …/src/evolver/db
SCHEMA_SQLITE = _DB_DIR / "schema.sql"
SCHEMA_PG = _DB_DIR / "schema_pg.sql"

# NOTE (efficiency, not correctness): both keys below are single fixed constants shared across ALL
# backends, so on Postgres they serialize cost/lease operations cluster-wide even between two
# completely unrelated backends (e.g. a stub-backend job and a claude_code-backend job on different
# hosts contend for the same advisory lock). On a busy multi-host deployment with many backends this
# is more contention than strictly required. A future improvement could derive a per-backend lock key
# (e.g. hash the backend name into the lock's bigint space) so unrelated backends stop serializing
# against each other -- but note the *global* cost/compute caps still need SOME cross-backend
# serialization point to stay exact, so per-backend keys alone wouldn't be a complete answer; that
# needs more design thought than a one-line change. Not implemented here -- noting the direction only.
#
# Advisory-lock key (signed bigint) for the cost-ledger critical section. reserve/commit/refund all
# take it on Postgres, mirroring SQLite's single-global-writer guarantee so concurrent workers on
# different hosts can't both slip a reservation past a cap. Arbitrary fixed constant ("evolver$").
_COST_LOCK_KEY = 0x65766C7263737431          # < 2**63, stable across hosts
# Advisory-lock key for the lease critical section. lease_generation takes it on Postgres so the
# "count in-flight leases + lease one more" check stays atomic cluster-wide and the global
# compute_cap can't be overrun by workers racing on different hosts. Distinct from the cost key so
# leasing and cost-reservation never serialize against (or deadlock with) each other.
_LEASE_LOCK_KEY = 0x65766C726C737431          # < 2**63, stable across hosts
# Advisory-lock key for the schema-migration critical section. _migrate() takes it on Postgres so
# two processes starting concurrently (e.g. a coordinator's `evolver init` racing a worker's
# `evolver up`) can't both see the same column missing and both issue the same ALTER TABLE — the
# loser would otherwise crash its own startup on an uncaught DuplicateColumn. Distinct from the
# other two keys so migration never serializes against (or deadlocks with) cost/lease sections.
_MIGRATE_LOCK_KEY = 0x65766C726D696731         # < 2**63, stable across hosts


# --------------------------------------------------------------------------- SQLite
class SqliteDialect:
    """The original substrate: one WAL-mode SQLite file. The connection IS the workhorse object the
    Store talks to (``?`` placeholders, ``BEGIN IMMEDIATE``, ``cursor.lastrowid`` all native)."""

    is_postgres = False
    for_update = ""          # BEGIN IMMEDIATE already serializes every writer — no row locks needed
    skip_locked = ""
    schema_path = SCHEMA_SQLITE

    def __init__(self, db_path: str | Path):
        self.url = str(db_path)
        self.conn = sqlite3.connect(self.url, timeout=30, isolation_level=None)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA busy_timeout=15000")   # absorb write contention under N workers
        self.conn.execute("PRAGMA foreign_keys=ON")

    def executescript(self, sql: str) -> None:
        self.conn.executescript(sql)

    def columns(self, table: str) -> set[str]:
        return {r["name"] for r in
                self.conn.execute(f"PRAGMA table_info({table})").fetchall()}

    def cost_lock(self) -> None:
        """No-op: SQLite's BEGIN IMMEDIATE already holds an exclusive write lock on the whole DB."""

    def lease_lock(self) -> None:
        """No-op: BEGIN IMMEDIATE already serializes the lease count+claim against every writer."""

    def migrate_lock(self) -> None:
        """No-op: BEGIN IMMEDIATE already serializes _migrate() against every other writer."""

    def close(self) -> None:
        self.conn.close()


# --------------------------------------------------------------------------- Postgres
class _PgConn:
    """Adapts a psycopg3 connection to the exact surface the Store used on sqlite3:
    ``execute(sql, params) -> cursor`` (with ``fetchone``/``fetchall``), ``executescript``, ``close``.

    Two rewrites make the Store's SQLite-flavoured SQL run unchanged on Postgres: ``?`` → ``%s`` and
    the leading ``BEGIN IMMEDIATE`` → ``BEGIN``. The connection is autocommit so the Store's explicit
    ``BEGIN``/``COMMIT``/``ROLLBACK`` statements drive transactions manually, just like sqlite's
    ``isolation_level=None``.
    """

    def __init__(self, url: str):
        try:
            import psycopg
            from psycopg.rows import dict_row
        except ModuleNotFoundError as e:   # pragma: no cover - exercised only without the extra
            raise RuntimeError(
                "EVOLVER_DB_URL points at Postgres but the 'psycopg' driver isn't installed. "
                "Install the extra:  uv sync --extra postgres") from e
        self.conn = psycopg.connect(url, autocommit=True, row_factory=dict_row)

    def execute(self, sql: str, params: tuple = ()):
        s = sql.lstrip()
        if s[:15].upper() == "BEGIN IMMEDIATE":     # SQLite-ism → plain Postgres BEGIN
            sql = "BEGIN" + s[15:]
        cur = self.conn.cursor()
        # blind ? -> %s rewrite: a literal ? in a future query (e.g. Postgres JSONB's ?/?|/?&
        # operators) would corrupt this. If JSONB operators are ever needed, use a different
        # placeholder scheme or escape literal ?s before this rewrite.
        cur.execute(sql.replace("?", "%s"), params or None)
        return cur

    def executescript(self, sql: str) -> None:
        # psycopg3 runs multiple ';'-separated statements in one execute() when no params are bound.
        with self.conn.cursor() as cur:
            cur.execute(sql)

    def close(self) -> None:
        self.conn.close()


class PostgresDialect:
    """Shared Postgres — the collaboration layer. Adds row-lock clauses + a cost-ledger advisory lock
    that SQLite gets for free from its global write lock."""

    is_postgres = True
    for_update = " FOR UPDATE"                       # lock the governing row for read-modify-write
    skip_locked = " FOR UPDATE SKIP LOCKED"          # lease: each worker grabs a different job
    schema_path = SCHEMA_PG

    def __init__(self, url: str):
        self.url = url
        self.conn = _PgConn(url)

    def executescript(self, sql: str) -> None:
        self.conn.executescript(sql)

    def columns(self, table: str) -> set[str]:
        rows = self.conn.execute(
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_name=? AND table_schema=current_schema()", (table,)).fetchall()
        return {r["column_name"] for r in rows}

    def cost_lock(self) -> None:
        """Serialize the cost-ledger critical section cluster-wide (xact lock auto-releases on
        COMMIT/ROLLBACK), so per-backend + global caps stay exact no matter how many hosts reserve."""
        self.conn.execute("SELECT pg_advisory_xact_lock(?)", (_COST_LOCK_KEY,))

    def lease_lock(self) -> None:
        """Serialize the lease critical section cluster-wide (xact lock auto-releases on
        COMMIT/ROLLBACK), so the global compute_cap stays exact no matter how many hosts lease."""
        self.conn.execute("SELECT pg_advisory_xact_lock(?)", (_LEASE_LOCK_KEY,))

    def migrate_lock(self) -> None:
        """Serialize schema migration cluster-wide (xact lock auto-releases on COMMIT/ROLLBACK), so
        two processes starting concurrently can't both see a column missing and both ALTER TABLE."""
        self.conn.execute("SELECT pg_advisory_xact_lock(?)", (_MIGRATE_LOCK_KEY,))

    def close(self) -> None:
        self.conn.close()


def open_db(db_path: str | Path):
    """Return the dialect selected by ``EVOLVER_DB_URL`` (Postgres) else a local SQLite file.

    The env var wins over the path so EVERY ``Store(path)`` caller — controller, heartbeat thread,
    standalone worker — points at the shared Postgres with zero call-site changes the moment it's set.
    """
    url = os.environ.get("EVOLVER_DB_URL", "").strip()
    if url:
        return PostgresDialect(url)
    return SqliteDialect(db_path)
