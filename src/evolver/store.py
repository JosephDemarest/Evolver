"""The store — the single coordination substrate.

One WAL-mode SQLite file by default, or a shared Postgres when EVOLVER_DB_URL is set. Holds the
queue, candidate lineage, scores, blackboard, the two-phase cost ledger, the per-backend control
dials, and global config (kill-switch et al.). Cost reservations run inside a write transaction so
concurrent workers can't both slip past a cap.
"""
from __future__ import annotations

import json
import re
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Optional

from .db.dialect import open_db

# reject_signature normalizers. Order matters at the call site: ASCII-fold first (so the regexes
# see clean input), paths before digits (half-normalizing "C:\...\42\solution.py" into a digitless
# path fragment would split one failure class into many), whitespace-collapse last.
_SIG_WIN_PATH = re.compile(r"[A-Za-z]:[\\/][^\s'\"]+")
_SIG_POSIX_PATH = re.compile(r"(?<!\w)/[^\s'\"]+")     # lookbehind keeps "3/19 moons" intact
_SIG_DIGITS = re.compile(r"\d+")
_SIG_CHARSET = re.compile(r"[^A-Za-z0-9 :._/()<>+-]")  # drop anything outside a safe display set
_SIG_WS = re.compile(r"\s+")


def reject_signature(reason: str) -> str:
    """Normalize a rejection reason into a groupable failure signature: ASCII-folded, paths ->
    <path>, digit runs -> N (line numbers, band widths, row counts vary per candidate; the
    failure CLASS doesn't), restricted to a safe charset, whitespace collapsed, bounded to 120
    chars. Pure function so the CLI/dashboard/prompt layers all group identically. The charset
    restriction is defense-in-depth for the prompt path (rejection_signatures already builds
    candidate-derived signatures from structural fields only); it drops exotic punctuation a
    crafted exception could carry."""
    s = str(reason).encode("ascii", "replace").decode("ascii")
    s = _SIG_WIN_PATH.sub("<path>", s)
    s = _SIG_POSIX_PATH.sub("<path>", s)
    s = _SIG_DIGITS.sub("N", s)
    s = _SIG_CHARSET.sub(" ", s)
    s = _SIG_WS.sub(" ", s).strip()
    return s[:120]


def _signature_source(detail: dict) -> str:
    """The raw string a reject signature is built from. When the reject derives from a CANDIDATE
    exception (candidate_error present), the free-form `reason`/`msg` is attacker-controlled and
    must NOT reach the builder prompt via the pitfalls block — build from STRUCTURAL fields only
    (reject code + error kind + exception type + location). The exception type and the `where`
    function name are Python identifiers (no spaces), so they cannot carry multi-word injected
    instructions. When there is no candidate_error, the `reason` is supervisor-generated (defect
    diagnosis, significance verdict, sandbox timeout) and is trusted verbatim — that is the useful
    signal (e.g. 'constant output on all N val moons')."""
    reject = detail.get("reject", "?")
    ce = detail.get("candidate_error")
    if isinstance(ce, dict):
        return f'{reject}: {ce.get("kind", "")} {ce.get("type", "Error")} {ce.get("where", "")}'
    return f'{reject}: {detail.get("reason", "")}'

# Terminal gen_job states: a job here is finished for good and must never be re-leased or
# re-finished. 'paused' is deliberately NOT terminal — a backend-out-of-usage pause is meant to
# auto-recover (re-lease) when the backend returns, so it stays a transient, re-leasable state.
_TERMINAL = ("done", "failed", "cancelled")


class _CapBlocked:
    """Sentinel returned by lease_generation when the global compute_cap is saturated — distinct
    from None (a drained queue). A worker that gets this should back off and RETRY, not exit: the
    in-flight slots are held by other workers and will reopen as they finish. (None still means
    'nothing to lease', so the worker may stop.)"""
    __slots__ = ()

    def __repr__(self) -> str:   # pragma: no cover - debugging aid only
        return "CAP_BLOCKED"


CAP_BLOCKED = _CapBlocked()

# Globals an operator can change live via the CLI (the kill switch, the USD spend cap, the backend
# lock). seed_config seeds these ONCE and then leaves them to the DB, so a worker re-boot's re-seed
# can't silently revert an operator override. Every OTHER global is static config that seed_config
# re-propagates from evolver.toml on each boot (the pool reads the file, the lease reads the DB; the
# two must agree).
_RUNTIME_OWNED_GLOBALS = frozenset({"kill_switch", "global_cap_usd", "active_backend_lock"})


class Store:
    def __init__(self, db_path: str | Path):
        # Local SQLite file by default; a shared Postgres when EVOLVER_DB_URL is set (the env wins
        # over the path, so controller/heartbeat/worker all retarget Postgres with no call-site change).
        self.db = open_db(db_path)
        self.conn = self.db.conn                  # the workhorse: ?→%s + BEGIN IMMEDIATE shims live in db
        self.is_postgres = self.db.is_postgres
        self.path = self.db.url

    # ---- lifecycle -------------------------------------------------------
    def init_schema(self) -> None:
        self.db.executescript(self.db.schema_path.read_text(encoding="utf-8"))
        self._migrate()

    def _insert(self, sql: str, params: tuple) -> int:
        """Run an INSERT and return the new row id, across dialects: SQLite's ``cursor.lastrowid``
        vs. Postgres' ``INSERT … RETURNING id`` (Postgres has no lastrowid)."""
        if self.is_postgres:
            return int(self.conn.execute(sql + " RETURNING id", params).fetchone()["id"])
        return int(self.conn.execute(sql, params).lastrowid)

    def _migrate(self) -> None:
        """Additively add columns introduced after a DB was first created.

        `init_schema` uses CREATE TABLE IF NOT EXISTS, which never adds columns to an
        existing table — so an older evolver.db keeps its original shape. This issues
        ALTER TABLE ... ADD COLUMN only for columns that are missing. SQLite ADD COLUMN
        is O(1) and re-running is a no-op (every column already present), so this is
        safe on every init. Re-run `evolver init` once to upgrade an existing project.

        Wrapped in migrate_lock() so two processes starting concurrently (a coordinator's
        `evolver init` racing a worker's `evolver up`) can't both see the same column missing and
        both issue the same ALTER TABLE: on Postgres this serializes cluster-wide — the loser waits
        for the winner's transaction to commit, then re-reads columns() and finds it already
        present, so it (correctly, idempotently) adds nothing. SQLite gets this for free from
        BEGIN IMMEDIATE's whole-database write lock (migrate_lock() is a no-op there).

        Defense in depth: the ALTER TABLE is also individually guarded against a duplicate-column
        error specifically (narrow exception types only), for scenarios the lock alone doesn't fully
        cover — e.g. a connection pooler that doesn't preserve advisory-lock session semantics, or
        any future code path that calls _migrate() outside this lock. Catching it is treated as
        success: the column now exists, which is exactly the desired outcome.
        """
        adds = {
            "gen_jobs":   [("agent", "TEXT"), ("role_backends", "TEXT"), ("persona", "TEXT")],
            "candidates": [("verifier_backend", "TEXT"), ("agent", "TEXT"), ("persona", "TEXT"),
                           ("code", "TEXT")],
            "blackboard": [("author_agent", "TEXT")],
            "ledger":     [("model", "TEXT")],
        }
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            self.db.migrate_lock()   # Postgres: serialize cluster-wide (no-op on SQLite)
            for table, specs in adds.items():
                have = self.db.columns(table)
                if not have:                   # table absent (shouldn't happen post-executescript)
                    continue
                for name, typ in specs:
                    if name not in have:
                        self._add_column_if_missing(table, name, typ)
            self.conn.execute("COMMIT")
        except Exception:
            self.conn.execute("ROLLBACK")
            raise

    def _add_column_if_missing(self, table: str, name: str, typ: str) -> None:
        """Run one ALTER TABLE ... ADD COLUMN, swallowing only a duplicate-column error (the column
        already exists — exactly the desired end state, e.g. a peer won the migrate_lock() race and
        already added it). Narrow exception-type matching only: a genuinely different schema problem
        (wrong type, bad table state) is a different exception and still propagates.

        Postgres wraps the statement in its own SAVEPOINT: a failed statement inside a transaction
        block puts the WHOLE transaction into an aborted state server-side (any later statement,
        including the eventual COMMIT, is then rejected with "current transaction is aborted")
        regardless of whether the Python exception is caught — only ROLLBACK TO SAVEPOINT regains
        control without losing the rest of the migrate transaction. SQLite has no such server-side
        abort-on-error state (a caught OperationalError leaves the transaction otherwise healthy),
        so no savepoint is needed there.
        """
        if self.is_postgres:
            import psycopg.errors
            self.conn.execute("SAVEPOINT migrate_add_column")
            try:
                self.conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {typ}")
            except psycopg.errors.DuplicateColumn:
                # SQLSTATE 42701 — column already exists; the desired end state. Roll back to the
                # savepoint (not the whole transaction) so migrate_lock()'s later COMMIT still works.
                self.conn.execute("ROLLBACK TO SAVEPOINT migrate_add_column")
            else:
                self.conn.execute("RELEASE SAVEPOINT migrate_add_column")
        else:
            try:
                self.conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {typ}")
            except sqlite3.OperationalError as e:
                if "duplicate column name" not in str(e):
                    raise

    def seed_config(self, globals_cfg: dict, backends_cfg: dict[str, dict]) -> None:
        now = time.time()
        with self._tx():   # batch the seed inserts into one transaction (one fsync, not N)
            for k, v in globals_cfg.items():
                if k in _RUNTIME_OWNED_GLOBALS:      # seed once; the operator owns it via the CLI
                    self.conn.execute(
                        "INSERT INTO config_kv(key,value) VALUES(?,?) "
                        "ON CONFLICT(key) DO NOTHING", (k, str(v)))
                else:                                # static config: TOML edits must reach the DB
                    self.conn.execute(
                        "INSERT INTO config_kv(key,value) VALUES(?,?) "
                        "ON CONFLICT(key) DO UPDATE SET value=excluded.value", (k, str(v)))
            for name, cfg in backends_cfg.items():
                self.conn.execute(
                    "INSERT INTO backend_state(backend,enabled,cap_usd,cap_jobs,updated_at) "
                    "VALUES(?,?,?,?,?) ON CONFLICT(backend) DO NOTHING",
                    (name, 1 if cfg.get("enabled") else 0,
                     cfg.get("cap_usd"), cfg.get("cap_jobs"), now))
        # rate buckets open their own transaction — keep them out of the batch above.
        for name, cfg in backends_cfg.items():
            if cfg.get("tpm") or cfg.get("rpm"):
                self.ensure_rate_bucket(name, cfg.get("tpm"), cfg.get("rpm"))

    # ---- config_kv -------------------------------------------------------
    def get_config(self, key: str, default: Optional[str] = None) -> Optional[str]:
        r = self.conn.execute("SELECT value FROM config_kv WHERE key=?", (key,)).fetchone()
        return r["value"] if r else default

    def set_config(self, key: str, value: Any) -> None:
        self.conn.execute(
            "INSERT INTO config_kv(key,value) VALUES(?,?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value", (key, str(value)))

    # ---- backend_state ---------------------------------------------------
    def backend_row(self, name: str) -> Optional[sqlite3.Row]:
        return self.conn.execute(
            "SELECT * FROM backend_state WHERE backend=?", (name,)).fetchone()

    def list_backends(self) -> list[sqlite3.Row]:
        return self.conn.execute(
            "SELECT * FROM backend_state ORDER BY backend").fetchall()

    def ensure_backend(self, name: str, *, enabled: bool = False,
                       cap_usd: float | None = None, cap_jobs: int | None = None) -> None:
        """Insert a backend_state row if missing (for providers added after init)."""
        self.conn.execute(
            "INSERT INTO backend_state(backend,enabled,cap_usd,cap_jobs,updated_at) "
            "VALUES(?,?,?,?,?) ON CONFLICT(backend) DO NOTHING",
            (name, 1 if enabled else 0, cap_usd, cap_jobs, time.time()))

    def set_backend(self, name: str, **fields) -> None:
        if not fields:
            return
        cols = ", ".join(f"{k}=?" for k in fields)
        self.conn.execute(
            f"UPDATE backend_state SET {cols}, updated_at=? WHERE backend=?",
            (*fields.values(), time.time(), name))

    @contextmanager
    def _tx(self):
        """Wrap a multi-statement mutation in one BEGIN IMMEDIATE/COMMIT so it can't tear
        (e.g. ledger committed but the backend_state cache not incremented). Rolls back on error."""
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            yield
            self.conn.execute("COMMIT")
        except Exception:
            self.conn.execute("ROLLBACK")
            raise

    def lock_backend(self, name: str | None) -> None:
        with self._tx():
            self.conn.execute("UPDATE backend_state SET is_locked_active=0")
            self.set_config("active_backend_lock", name or "")
            if name:
                self.conn.execute(
                    "UPDATE backend_state SET is_locked_active=1 WHERE backend=?", (name,))

    # ---- cost ledger (two-phase) ----------------------------------------
    def _reserved_usd(self, backend: str) -> float:
        r = self.conn.execute(
            "SELECT COALESCE(SUM(est_cost_usd),0) s FROM ledger "
            "WHERE backend=? AND phase='reserved'", (backend,)).fetchone()
        return float(r["s"])

    def _global_spent_usd(self) -> float:
        # Committed spend is the cached per-backend total (bounded by #backends), NOT a full scan
        # of the committed ledger inside the reserve() write lock; plus outstanding reservations.
        r = self.conn.execute(
            "SELECT COALESCE((SELECT SUM(spent_usd) FROM backend_state),0) c, "
            "COALESCE((SELECT SUM(est_cost_usd) FROM ledger WHERE phase='reserved'),0) e"
        ).fetchone()
        return float(r["c"]) + float(r["e"])

    def reserve(self, backend: str, role: str, est_usd: float,
                job_id: Optional[int] = None) -> Optional[int]:
        """Atomically check caps and write a 'reserved' ledger row.

        Returns the ledger id on success, or None if a cap (per-backend USD,
        per-backend job count, or global USD) would be breached.
        """
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            self.db.cost_lock()   # Postgres: serialize the whole cost section so caps stay exact across
            bs = self.backend_row(backend)   # hosts (SQLite already holds a global write lock here).
            if bs is None or not bs["enabled"]:
                self.conn.execute("ROLLBACK"); return None
            gcap = float(self.get_config("global_cap_usd", "0") or 0)
            if gcap > 0 and self._global_spent_usd() + est_usd > gcap + 1e-12:
                self.conn.execute("ROLLBACK"); return None
            if bs["cap_usd"] is not None:
                projected = bs["spent_usd"] + self._reserved_usd(backend) + est_usd
                if projected > float(bs["cap_usd"]) + 1e-12:
                    self.conn.execute("ROLLBACK"); return None
            if bs["cap_jobs"] is not None:
                reserved_jobs = self.conn.execute(
                    "SELECT COUNT(*) n FROM ledger WHERE backend=? AND phase='reserved'",
                    (backend,)).fetchone()["n"]
                if bs["used_jobs"] + reserved_jobs + 1 > int(bs["cap_jobs"]):
                    self.conn.execute("ROLLBACK"); return None
            led = self._insert(
                "INSERT INTO ledger(job_id,backend,role,phase,est_cost_usd,created_at) "
                "VALUES(?,?,?,'reserved',?,?)", (job_id, backend, role, est_usd, time.time()))
            self.conn.execute("COMMIT")
            return led
        except Exception:
            self.conn.execute("ROLLBACK")
            raise

    def commit_cost(self, ledger_id: int, backend: str, *, cost_usd: float,
                    tokens_in: int = 0, tokens_out: int = 0, job_count: int = 1,
                    model: str | None = None) -> bool:
        """Settle a reserved ledger row into 'committed' and roll its actuals INTO the per-backend
        spend cache. Symmetric with ``refund`` (SELECT-then-decide under the cost lock): a missing
        row, an already-committed row (idempotent double-commit), or a refunded row mutates NOTHING
        and returns False — so a retried/duplicate commit can't double-charge the cap cache. The
        ``backend`` argument is advisory; the cache is bumped on the ROW's backend (the authoritative
        one written at reserve time), never the caller-supplied name. Returns True on a real commit.

        Atomic: the ledger row and the backend_state spend-cache move together inside one
        transaction, so a crash can't mark a call committed while leaving the cap-governing cache
        un-incremented (or vice versa)."""
        with self._tx():
            self.db.cost_lock()    # serialize with reserve/refund (no-op on SQLite)
            row = self.conn.execute(
                "SELECT backend, phase FROM ledger WHERE id=?" + self.db.for_update,
                (ledger_id,)).fetchone()
            if row is None or row["phase"] in ("committed", "refunded"):
                return False
            self.conn.execute(
                "UPDATE ledger SET phase='committed', cost_usd=?, tokens_in=?, tokens_out=?, "
                "job_count=?, model=? WHERE id=? AND phase='reserved'",
                (cost_usd, tokens_in, tokens_out, job_count, model, ledger_id))
            self.conn.execute(
                "UPDATE backend_state SET spent_usd=spent_usd+?, used_jobs=used_jobs+?, "
                "updated_at=? WHERE backend=?",
                (cost_usd, job_count, time.time(), row["backend"]))
            return True

    def refund(self, ledger_id: int) -> None:
        """Release a ledger entry. A still-RESERVED row is simply marked refunded (its cost was
        never added to the cache). A COMMITTED row also rolls its cost + jobs back OUT of the
        backend_state cache so cap accounting stays aligned. Idempotent on already-
        refunded rows. Atomic so the ledger and the cache never tear."""
        with self._tx():
            self.db.cost_lock()    # serialize with reserve/commit (no-op on SQLite)
            row = self.conn.execute(
                "SELECT backend, phase, cost_usd, job_count FROM ledger WHERE id=?",
                (ledger_id,)).fetchone()
            if row is None or row["phase"] == "refunded":
                return
            if row["phase"] == "committed":
                self.conn.execute(
                    "UPDATE backend_state SET spent_usd=spent_usd-?, used_jobs=used_jobs-?, "
                    "updated_at=? WHERE backend=?",
                    (row["cost_usd"], row["job_count"], time.time(), row["backend"]))
            self.conn.execute(
                "UPDATE ledger SET phase='refunded', cost_usd=0 WHERE id=?", (ledger_id,))

    def reap_stale_reservations(self, max_age_s: float = 1800.0) -> int:
        """Startup + opportunistic insurance sweep: flip orphaned ``phase='reserved'`` ledger rows to
        ``'refunded'`` once they're older than `max_age_s`.

        The normal call path (controller.py's ``_call``) reserves immediately before exactly ONE
        ``backend.run(req)`` call and always settles it (commit_cost or refund) right after that call
        returns, inside a try/except — so a reservation can only become permanently stranded if the
        *process itself* dies between those two points (SIGKILL, host power loss), not from a slow
        backend call (those are bounded by the backend's own ``timeout_s``, default 300s, and always
        reach the except/commit_cost branch on completion or timeout). A stranded row is a real bug:
        left alone it permanently shrinks the effective budget forever, since ``_reserved_usd()``'s
        live SUM counts every 'reserved' row with no expiry.

        A still-RESERVED row never added anything to the backend_state.spent_usd cache (only
        commit_cost does that — see its docstring); refund()'s COMMITTED-only rollback branch
        therefore doesn't apply here, so this reap needs no backend_state mutation, mirroring
        exactly what refund() itself does when the row it's handed is still 'reserved'.

        Age-gated by design, same rationale as reconcile_stuck_built: a row legitimately mid-flight
        in a concurrently running worker is ALSO 'reserved' until it resolves, so only rows older
        than `max_age_s` (default 1800s — comfortably above the realistic max single-call timeout)
        are touched. Idempotent: an already-refunded row no longer matches the phase='reserved'
        filter, so re-running finds nothing. Reused lock: takes the SAME cost lock as
        reserve/commit_cost/refund (self.db.cost_lock()), not a new one, so this can't race a
        concurrent reserve() into seeing a half-reaped state. Returns the number of rows reaped.
        """
        cutoff = time.time() - max_age_s
        with self._tx():
            self.db.cost_lock()    # serialize with reserve/commit/refund (no-op on SQLite)
            rows = self.conn.execute(
                "SELECT id, backend, est_cost_usd FROM ledger "
                "WHERE phase='reserved' AND created_at<?", (cutoff,)).fetchall()
            if not rows:
                return 0
            self.conn.execute(
                "UPDATE ledger SET phase='refunded', cost_usd=0 "
                "WHERE phase='reserved' AND created_at<?", (cutoff,))
        for r in rows:
            self.post("warning",
                      f"reaped stranded reservation: ledger {r['id']} on backend "
                      f"'{r['backend']}' held ${r['est_cost_usd']:.4f} 'reserved' past "
                      f"{max_age_s:.0f}s (a process likely crashed mid-call) -- refunded",
                      role="archivist", backend=r["backend"])
        return len(rows)

    def total_spent_usd(self) -> float:
        r = self.conn.execute(
            "SELECT COALESCE(SUM(cost_usd),0) c FROM ledger WHERE phase='committed'").fetchone()
        return float(r["c"])

    def usage_totals(self) -> dict[str, Any]:
        """Global committed usage — calls, tokens in/out, USD. Read-only.

        Counts only `committed` rows: reserved rows have no actuals yet, and
        refunded rows are zeroed. Job-metered backends (codex/agy) and stub report
        zero tokens but still count as calls.
        """
        r = self.conn.execute(
            "SELECT COUNT(*) calls, COALESCE(SUM(tokens_in),0) tin, "
            "COALESCE(SUM(tokens_out),0) tout, COALESCE(SUM(cost_usd),0) usd "
            "FROM ledger WHERE phase='committed'").fetchone()
        return {"calls": int(r["calls"]), "tokens_in": int(r["tin"]),
                "tokens_out": int(r["tout"]), "cost_usd": float(r["usd"])}

    def usage_by_model(self, limit: int = 12) -> list[sqlite3.Row]:
        """Per-model committed usage (calls/tokens/USD), busiest first.

        Groups by COALESCE(model, backend) so calls from backends that report no
        model slug (stub, job-metered codex/agy) appear under their backend name
        rather than collapsing into a single NULL bucket.
        """
        return self.conn.execute(
            "SELECT COALESCE(model, backend) AS model, COUNT(*) AS calls, "
            "COALESCE(SUM(tokens_in),0) AS tokens_in, "
            "COALESCE(SUM(tokens_out),0) AS tokens_out, "
            "COALESCE(SUM(cost_usd),0) AS cost_usd "
            "FROM ledger WHERE phase='committed' "
            "GROUP BY COALESCE(model, backend) "
            "ORDER BY (COALESCE(SUM(tokens_in),0)+COALESCE(SUM(tokens_out),0)) DESC, "
            "calls DESC LIMIT ?", (limit,)).fetchall()

    def rejection_signatures(self, task_id: str, limit_scores: int = 300, top: int = 5
                             ) -> list[dict[str, Any]]:
        """Top rejection signatures for a task — the failure Pareto. Reads the last
        `limit_scores` invalid primary scores (recency window: stale failure classes age out),
        normalizes each detail_json's reject-code + reason via reject_signature, groups and
        counts. Python-side grouping on portable SQL (no json1 dependency — Postgres-shim-safe);
        malformed detail_json rows are skipped. Baseline-infra failures never write score rows
        (controller._infra_error), so this is candidate-fault-only by construction."""
        rows = self.conn.execute(
            "SELECT s.detail_json FROM scores s JOIN candidates c ON c.id=s.candidate_id "
            "WHERE c.task_id=? AND s.is_primary=1 AND s.validity='invalid' "
            "ORDER BY s.id DESC LIMIT ?", (task_id, limit_scores)).fetchall()
        counts: dict[str, int] = {}
        for r in rows:
            try:
                d = json.loads(r["detail_json"] or "{}")
            except Exception:
                continue
            if not isinstance(d, dict):
                continue
            counts_key = reject_signature(_signature_source(d))
            counts[counts_key] = counts.get(counts_key, 0) + 1
        ranked = sorted(counts.items(), key=lambda kv: -kv[1])[:top]
        return [{"signature": s, "count": n} for s, n in ranked]

    # ---- jobs (observability) -------------------------------------------
    def add_job(self, task_id: str, role: str, backend: str | None,
                candidate_id: int | None, payload: dict | None) -> int:
        now = time.time()
        return self._insert(
            "INSERT INTO jobs(task_id,candidate_id,role,backend,status,payload_json,"
            "created_at,updated_at) VALUES(?,?,?,?,'running',?,?,?)",
            (task_id, candidate_id, role, backend,
             json.dumps(payload or {}), now, now))

    def finish_job(self, job_id: int, status: str, result: dict | None = None,
                   error: str | None = None) -> None:
        self.conn.execute(
            "UPDATE jobs SET status=?, result_json=?, error=?, updated_at=? WHERE id=?",
            (status, json.dumps(result or {}), error, time.time(), job_id))

    # ---- candidates ------------------------------------------------------
    def add_candidate(self, task_id: str, parent_id: int | None, generation: int,
                      code_path: str, hypothesis: str = "", proposer_backend: str = "",
                      builder_backend: str = "", status: str = "built", *,
                      agent: str | None = None, persona: str | None = None,
                      verifier_backend: str | None = None) -> int:
        return self._insert(
            "INSERT INTO candidates(task_id,parent_id,generation,code_path,hypothesis,"
            "proposer_backend,builder_backend,verifier_backend,agent,persona,status,"
            "created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
            (task_id, parent_id, generation, code_path, hypothesis,
             proposer_backend, builder_backend, verifier_backend, agent, persona,
             status, time.time()))

    def set_candidate_status(self, cand_id: int, status: str,
                             git_commit: str | None = None) -> None:
        if git_commit is not None:
            self.conn.execute("UPDATE candidates SET status=?, git_commit=? WHERE id=?",
                              (status, git_commit, cand_id))
        else:
            self.conn.execute("UPDATE candidates SET status=? WHERE id=?", (status, cand_id))

    def get_candidate(self, cand_id: int) -> Optional[sqlite3.Row]:
        return self.conn.execute("SELECT * FROM candidates WHERE id=?", (cand_id,)).fetchone()

    def reconcile_stuck_built(self, max_age_s: float = 3600.0) -> int:
        """Startup insurance sweep: flip orphaned ``status='built'`` rows to ``'swept'``.

        run_once's own try/except (controller.py) marks a candidate 'failed' on any uncaught
        mid-generation exception, but that can't fire on a hard SIGKILL or host power loss — the
        process dies before the except clause runs, leaving the row stuck at 'built' forever. This
        is the backstop, run once at every process start (see Evolver.__init__).

        Age-gated by design: a row legitimately mid-flight in a concurrently running worker is ALSO
        'built' until it resolves, so only rows older than `max_age_s` (default 1h — well beyond any
        plausible single generation) are touched. The status is deliberately distinct from 3a's
        explicit 'failed' (it reads as "found stuck on sweep", not "this generation's own exception
        handler observed the failure") so the two paths stay distinguishable in any status listing.
        Returns the number of rows swept.
        """
        cutoff = time.time() - max_age_s
        rows = self.conn.execute(
            "SELECT id FROM candidates WHERE status='built' AND created_at<?",
            (cutoff,)).fetchall()
        if not rows:
            return 0
        with self._tx():
            self.conn.execute(
                "UPDATE candidates SET status='swept' WHERE status='built' AND created_at<?",
                (cutoff,))
        for r in rows:
            self.post("warning",
                      f"cand {r['id']} swept: stuck at status='built' past {max_age_s:.0f}s "
                      "(orphaned by a crash/kill that skipped the normal exception handler)",
                      role="archivist", candidate_id=r["id"])
        return len(rows)

    def candidate_count(self, task_id: str, min_generation: int = 0) -> int:
        return self.conn.execute(
            "SELECT COUNT(*) n FROM candidates WHERE task_id=? AND generation>=?",
            (task_id, min_generation)).fetchone()["n"]

    def best_candidate(self, task_id: str) -> Optional[sqlite3.Row]:
        """Current champion: lowest primary latency among accepted+valid+verified."""
        return self.conn.execute(
            "SELECT c.*, s.value AS primary_value, s.unit AS primary_unit FROM candidates c "
            "JOIN scores s ON s.candidate_id=c.id AND s.is_primary=1 AND s.verified=1 "
            "WHERE c.task_id=? AND c.status='accepted' AND s.validity='valid' "
            "ORDER BY CASE WHEN s.higher_better=1 THEN -s.value ELSE s.value END LIMIT 1",
            (task_id,)).fetchone()

    def top_candidates(self, task_id: str, k: int) -> list[sqlite3.Row]:
        """The k best accepted+verified+valid EVOLVED candidates by primary value (best first),
        each carrying its `code` — the source pool for an ensemble export. Same acceptance filter
        and directional ordering as best_candidate (higher_better -> highest value first), but
        excludes the gen-0 seed (a deliberately weak baseline, never worth ensembling — the
        generation>=1 'evolved wins' convention shared with playbook()); LIMIT k, so fewer than k
        accepted returns what exists."""
        return self.conn.execute(
            "SELECT c.id, c.generation, c.code, c.code_path, s.value, s.unit FROM candidates c "
            "JOIN scores s ON s.candidate_id=c.id AND s.is_primary=1 AND s.verified=1 "
            "WHERE c.task_id=? AND c.status='accepted' AND s.validity='valid' AND c.generation>=1 "
            "ORDER BY CASE WHEN s.higher_better=1 THEN -s.value ELSE s.value END, c.id "
            "LIMIT ?", (task_id, max(0, int(k)))).fetchall()

    # ---- scores ----------------------------------------------------------
    def add_score(self, candidate_id: int, metric: str, value: float, *, unit: str = "",
                  is_primary: bool = False, higher_better: bool = False,
                  n_iters: int = 0, correctness_ok: bool | None = None,
                  significant: bool | None = None, validity: str = "pending",
                  verified: bool = False, detail: dict | None = None) -> int:
        return self._insert(
            "INSERT INTO scores(candidate_id,metric,value,unit,is_primary,higher_better,"
            "n_iters,correctness_ok,significant,validity,verified,detail_json,created_at) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (candidate_id, metric, value, unit, int(is_primary), int(higher_better),
             n_iters, _b(correctness_ok), _b(significant), validity, int(verified),
             json.dumps(detail or {}), time.time()))

    def leaderboard(self, task_id: str, limit: int = 10) -> list[sqlite3.Row]:
        return self.conn.execute(
            "SELECT c.id, c.generation, c.parent_id, c.status, c.agent, s.value, s.unit, "
            "s.validity, s.verified, c.hypothesis FROM candidates c "
            "JOIN scores s ON s.candidate_id=c.id AND s.is_primary=1 "
            "WHERE c.task_id=? ORDER BY c.id DESC LIMIT ?", (task_id, limit)).fetchall()

    def agent_stats(self, task_id: str) -> list[sqlite3.Row]:
        """Per-agent productivity: candidates built vs accepted (division of labor)."""
        return self.conn.execute(
            "SELECT COALESCE(agent,'(legacy)') agent, COUNT(*) n, "
            "SUM(CASE WHEN status='accepted' THEN 1 ELSE 0 END) accepted "
            "FROM candidates WHERE task_id=? AND generation>=1 "
            "GROUP BY agent ORDER BY accepted DESC, n DESC", (task_id,)).fetchall()

    def playbook(self, task_id: str, limit: int = 8) -> list[sqlite3.Row]:
        """Accepted wins (gen>=1), most recent first — the shared 'what has worked'.

        A proposer reads this to build on prior wins instead of re-deriving. It is
        backend- and agent-agnostic and lives in the shared DB, so an agent on one
        backend learns from a win produced by an agent on another (cross-agent
        knowledge transfer). The most recent accepted candidate is the champion, so
        recency order surfaces the strongest lineage first.
        """
        return self.conn.execute(
            "SELECT c.id, c.hypothesis, c.persona, c.builder_backend, s.detail_json "
            "FROM candidates c "
            "JOIN scores s ON s.candidate_id=c.id AND s.is_primary=1 AND s.verified=1 "
            "WHERE c.task_id=? AND c.status='accepted' AND c.generation>=1 "
            "ORDER BY c.generation DESC, c.id DESC LIMIT ?", (task_id, limit)).fetchall()

    # ---- blackboard ------------------------------------------------------
    def post(self, kind: str, body: str, *, role: str = "", backend: str = "",
             candidate_id: int | None = None, agent: str | None = None) -> None:
        self.conn.execute(
            "INSERT INTO blackboard(candidate_id,author_role,author_backend,author_agent,"
            "kind,body,created_at) VALUES(?,?,?,?,?,?,?)",
            (candidate_id, role, backend, agent, kind, body[:400], time.time()))

    def recent_posts(self, limit: int = 12, kinds: tuple[str, ...] | None = None
                     ) -> list[sqlite3.Row]:
        if kinds:
            q = ("SELECT * FROM blackboard WHERE kind IN (%s) ORDER BY id DESC LIMIT ?"
                 % ",".join("?" * len(kinds)))
            return self.conn.execute(q, (*kinds, limit)).fetchall()
        return self.conn.execute(
            "SELECT * FROM blackboard ORDER BY id DESC LIMIT ?", (limit,)).fetchall()

    # ---- gen_jobs queue (worker pool) -----------------------------------
    def enqueue_generations(self, task_id: str, n: int, *, backend: str | None = None,
                            agent: str | None = None, role_backends: dict | None = None,
                            persona: str | None = None) -> list[int]:
        now = time.time()
        rb = json.dumps(role_backends) if role_backends else None
        ids = []
        with self._tx():   # one transaction: avoid a WAL fsync per row in autocommit mode
            for _ in range(n):
                ids.append(self._insert(
                    "INSERT INTO gen_jobs(task_id,backend,agent,role_backends,persona,status,"
                    "created_at,updated_at) VALUES(?,?,?,?,?,'queued',?,?)",
                    (task_id, backend, agent, rb, persona, now, now)))
        return ids

    def lease_generation(self, owner: str, task_id: str,
                         lease_ttl: float = 900.0):
        """Atomically claim one runnable gen-job (queued, or a lease that expired on a crashed
        worker). Returns the row, None when the queue is drained, or CAP_BLOCKED when the global
        compute_cap is saturated (caller should back off and retry, not exit).

        compute_cap is the max number of jobs that may be LEASED (in-flight) at once, enforced here
        at the DB boundary so it holds even when more workers than the cap race to lease — not just
        as the pool's worker-thread clamp. The count is DB-wide: per-host for a local SQLite file,
        cluster-wide for a shared Postgres. 0/unset means no cap (the prior behavior)."""
        now = time.time()
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            self.db.lease_lock()   # Postgres: serialize the count+claim cluster-wide (no-op on SQLite)
            cap = int(self.get_config("compute_cap", "0") or 0)
            if cap > 0:
                in_flight = self.conn.execute(
                    "SELECT COUNT(*) AS c FROM gen_jobs WHERE status='leased' AND lease_expires>?",
                    (now,)).fetchone()["c"]
                if in_flight >= cap:
                    self.conn.execute("ROLLBACK")
                    return CAP_BLOCKED
            row = self.conn.execute(
                "SELECT * FROM gen_jobs WHERE task_id=? AND attempts<max_attempts AND "
                "(status='queued' OR status='paused' OR "
                "(status='leased' AND lease_expires<?)) "
                "ORDER BY id LIMIT 1" + self.db.skip_locked, (task_id, now)).fetchone()
            if row is None:
                self.conn.execute("ROLLBACK")
                return None
            self.conn.execute(
                "UPDATE gen_jobs SET status='leased', lease_owner=?, lease_expires=?, "
                "attempts=attempts+1, updated_at=? WHERE id=?",
                (owner, now + lease_ttl, now, row["id"]))
            self.conn.execute("COMMIT")
            return row
        except Exception:
            self.conn.execute("ROLLBACK")
            raise

    def finish_generation(self, job_id: int, status: str, result: dict | None = None,
                          error: str | None = None, owner: str | None = None) -> bool:
        """Mark a gen-job finished. If `owner` is given, ONLY the worker that still holds the lease
        may finish it: a job re-leased after its lease expired (a long but legitimate generation)
        must not be clobbered by the original owner's late completion. Returns True if updated.

        Both branches refuse to move a job already in a _TERMINAL state (done/failed/cancelled): a
        late or duplicate completion (e.g. a stale owner whose lease expired, was reaped to 'failed',
        and re-leased+finished by a peer) must not overwrite the authoritative terminal record.
        ('paused' is non-terminal, so a paused job CAN still be transitioned, e.g. back to 'queued'.)
        Uses the SELECT-then-decide idiom under a write lock (no reliance on rowcount)."""
        if owner is None:
            with self._tx():
                row = self.conn.execute(
                    "SELECT status FROM gen_jobs WHERE id=?" + self.db.for_update,
                    (job_id,)).fetchone()
                if row is None or row["status"] in _TERMINAL:
                    return False
                self.conn.execute(
                    "UPDATE gen_jobs SET status=?, result_json=?, error=?, updated_at=? WHERE id=?",
                    (status, json.dumps(result or {}), error, time.time(), job_id))
                return True
        with self._tx():
            row = self.conn.execute(
                "SELECT lease_owner, status FROM gen_jobs WHERE id=?" + self.db.for_update,
                (job_id,)).fetchone()
            if row is None or row["lease_owner"] != owner:
                return False
            if row["status"] in _TERMINAL:
                return False
            self.conn.execute(
                "UPDATE gen_jobs SET status=?, result_json=?, error=?, updated_at=? WHERE id=?",
                (status, json.dumps(result or {}), error, time.time(), job_id))
            return True

    def renew_lease(self, job_id: int, owner: str, lease_ttl: float = 900.0) -> bool:
        """Heartbeat: extend the lease on an in-flight job we still own, so a long but legitimate
        generation (several backend calls + verification) isn't re-leased mid-work and run twice
        (duplicate spend). Returns False if we no longer hold the lease."""
        with self._tx():
            row = self.conn.execute(
                "SELECT lease_owner, status FROM gen_jobs WHERE id=?" + self.db.for_update,
                (job_id,)).fetchone()
            if row is None or row["status"] != "leased" or row["lease_owner"] != owner:
                return False
            now = time.time()
            self.conn.execute(
                "UPDATE gen_jobs SET lease_expires=?, updated_at=? WHERE id=?",
                (now + lease_ttl, now, job_id))
            return True

    def bump_attempts(self, job_id: int, delta: int, owner: str | None = None) -> bool:
        """Adjust a gen-job's attempt counter by `delta`, clamped at >=0. Used to NOT burn an
        attempt on a transient, no-fault pause (backend out of usage, store-wide block, thread
        exhaustion): we decrement the attempt that lease_generation incremented, so the job stays
        re-leasable up to max_attempts of real tries. If `owner` is given, only the lease holder may
        bump (a stale owner must not rewind a job a peer has since re-leased). Returns True on a
        successful update, False if the job is missing or owned by someone else."""
        with self._tx():
            row = self.conn.execute(
                "SELECT lease_owner, attempts FROM gen_jobs WHERE id=?" + self.db.for_update,
                (job_id,)).fetchone()
            if row is None:
                return False
            if owner is not None and row["lease_owner"] != owner:
                return False
            new = max(0, int(row["attempts"]) + delta)
            self.conn.execute(
                "UPDATE gen_jobs SET attempts=?, updated_at=? WHERE id=?",
                (new, time.time(), job_id))
            return True

    def reap_expired(self, task_id: str, now: float | None = None) -> None:
        """Fail any gen-job whose lease has expired AND whose attempts are exhausted, so a job a
        crashed worker can no longer retry doesn't sit 'leased' forever (lease_generation skips it
        once attempts>=max_attempts, leaving it stuck). Called opportunistically at the top of the
        drain loop. A non-terminal status guard isn't needed: the WHERE already pins status='leased'.
        """
        now = time.time() if now is None else now
        self.conn.execute(
            "UPDATE gen_jobs SET status='failed', error='lease expired, attempts exhausted', "
            "updated_at=? WHERE task_id=? AND status='leased' AND lease_expires<? "
            "AND attempts>=max_attempts", (now, task_id, now))

    def queue_counts(self, task_id: str) -> dict[str, int]:
        rows = self.conn.execute(
            "SELECT status, COUNT(*) n FROM gen_jobs WHERE task_id=? GROUP BY status",
            (task_id,)).fetchall()
        return {r["status"]: r["n"] for r in rows}

    # ---- host_status (cross-host fleet view) -----------------------------
    def register_host(self, owner: str, host: str, cores: int, ram_gb: float,
                      sandbox: str, pid: int) -> None:
        """Record/refresh this worker's host facts on start. Best-effort: telemetry must never break a
        worker (an older DB without the table simply no-ops). Also prunes workers gone for >1 day."""
        now = time.time()
        try:
            self.conn.execute(
                "INSERT INTO host_status(owner,host,cores,ram_gb,sandbox,pid,started,last_seen,"
                "completed) VALUES(?,?,?,?,?,?,?,?,0) ON CONFLICT(owner) DO UPDATE SET "
                "host=excluded.host, cores=excluded.cores, ram_gb=excluded.ram_gb, "
                "sandbox=excluded.sandbox, pid=excluded.pid, started=excluded.started, "
                "last_seen=excluded.last_seen",
                (owner, host, cores, ram_gb, sandbox, pid, now, now))
            self.conn.execute("DELETE FROM host_status WHERE last_seen < ?", (now - 86400.0,))
        except Exception:
            pass

    def heartbeat_host(self, owner: str, completed: int) -> None:
        """Bump this worker's last_seen + generations-completed each generation. Best-effort."""
        try:
            self.conn.execute("UPDATE host_status SET last_seen=?, completed=? WHERE owner=?",
                              (time.time(), completed, owner))
        except Exception:
            pass

    def list_host_status(self) -> list[sqlite3.Row]:
        """Every known worker, for `evolver fleet`. [] if the table is absent (unmigrated DB)."""
        try:
            return self.conn.execute("SELECT * FROM host_status ORDER BY host, pid").fetchall()
        except Exception:
            return []

    # ---- rate-limit token buckets (per backend, TPM + RPM) ---------------
    def ensure_rate_bucket(self, name: str, tpm: int | None, rpm: int | None) -> None:
        now = time.time()
        self.conn.execute(
            "INSERT INTO rate_buckets(backend,tpm,rpm,tokens_avail,reqs_avail,last_refill,"
            "updated_at) VALUES(?,?,?,?,?,?,?) "
            "ON CONFLICT(backend) DO UPDATE SET tpm=excluded.tpm, rpm=excluded.rpm",
            (name, tpm, rpm, float(tpm or 0), float(rpm or 0), now, now))

    def rate_bucket(self, name: str) -> Optional[sqlite3.Row]:
        return self.conn.execute(
            "SELECT * FROM rate_buckets WHERE backend=?", (name,)).fetchone()

    def rate_try(self, backend: str, tokens: int, now: float | None = None,
                 tpm: int | None = None, rpm: int | None = None) -> float:
        """Atomically refill + try to acquire 1 request + `tokens` tokens.

        Returns 0.0 if acquired, else the seconds to wait before retrying. The whole
        refill→check→deduct is one `BEGIN IMMEDIATE` transaction so concurrent workers share one
        bucket.

        Bucket presence vs. configured caps: if the row is MISSING and caps are supplied (`tpm`/`rpm`), we lazily INSERT the
        full bucket inside this transaction and proceed — so a backend that declares a limit is
        always paced, even if its bucket was never pre-seeded. If the row is missing and NO caps are
        supplied, the backend is genuinely unlimited → return 0.0. An existing row with both caps
        NULL is also unlimited.

        Oversized requests are NOT clamped: a call larger than the whole per-minute budget waits
        until the bucket is brim-full, then is allowed once and drives tokens_avail NEGATIVE (honest
        debt, consistent with rate_reconcile) so subsequent calls pay it back — rather than silently
        capping the deduction and under-counting real usage. This still can't deadlock: a brim-full
        bucket always satisfies the `ta >= tpm` gate.
        """
        now = time.time() if now is None else now
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            r = self.conn.execute(
                "SELECT * FROM rate_buckets WHERE backend=?" + self.db.for_update,
                (backend,)).fetchone()
            if r is None:
                if tpm is None and rpm is None:
                    self.conn.execute("ROLLBACK")        # genuinely unlimited (no caps anywhere)
                    return 0.0
                # Configured backend with no bucket yet: seed it brim-full, then fall through and
                # acquire against it in this same transaction (don't bypass the limit).
                self.conn.execute(
                    "INSERT INTO rate_buckets(backend,tpm,rpm,tokens_avail,reqs_avail,last_refill,"
                    "updated_at) VALUES(?,?,?,?,?,?,?)",
                    (backend, tpm, rpm, float(tpm or 0), float(rpm or 0), now, now))
                r = {"tpm": tpm, "rpm": rpm, "tokens_avail": float(tpm or 0),
                     "reqs_avail": float(rpm or 0), "last_refill": now}
            elif r["tpm"] is None and r["rpm"] is None:
                self.conn.execute("ROLLBACK")
                return 0.0
            tpm, rpm = r["tpm"], r["rpm"]
            elapsed = max(0.0, now - r["last_refill"])
            ta, ra = r["tokens_avail"], r["reqs_avail"]
            if tpm:
                ta = min(float(tpm), ta + elapsed * tpm / 60.0)
            if rpm:
                ra = min(float(rpm), ra + elapsed * rpm / 60.0)
            need_t = tokens if tpm else 0   # do NOT clamp — oversized calls go into debt (below)
            need_r = 1 if rpm else 0
            # An oversized call (need_t > tpm) can never reach `ta >= need_t`; gate it on a
            # brim-full bucket instead, then let the deduction drive ta negative (honest debt).
            oversized = bool(tpm) and need_t > tpm
            tok_ok = (not tpm) or (ta >= tpm if oversized else ta >= need_t)
            ok = tok_ok and (not rpm or ra >= need_r)
            if ok:
                if tpm:
                    ta -= need_t
                if rpm:
                    ra -= need_r
            self.conn.execute(
                "UPDATE rate_buckets SET tokens_avail=?, reqs_avail=?, last_refill=?, "
                "updated_at=? WHERE backend=?", (ta, ra, now, now, backend))
            self.conn.execute("COMMIT")
            if ok:
                return 0.0
            # Wait estimate: for an oversized call, time to reach brim-full (tpm); otherwise time to
            # accumulate the shortfall. Either way honour the request-permit wait too.
            tgt_t = tpm if oversized else need_t
            wt = (tgt_t - ta) / (tpm / 60.0) if (tpm and ta < tgt_t) else 0.0
            wr = (need_r - ra) / (rpm / 60.0) if (rpm and ra < need_r) else 0.0
            return max(wt, wr, 0.01)
        except Exception:
            self.conn.execute("ROLLBACK")
            raise

    def rate_reconcile(self, backend: str, delta_tokens: float) -> None:
        """Adjust the bucket by actual-minus-estimated tokens after a call.

        A positive delta (we under-estimated) puts the bucket into 'debt' so the
        next calls wait longer — keeping us under the real cap."""
        if not delta_tokens:
            return
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            r = self.conn.execute(
                "SELECT tpm,tokens_avail FROM rate_buckets WHERE backend=?" + self.db.for_update,
                (backend,)).fetchone()
            if r and r["tpm"]:
                self.conn.execute(
                    "UPDATE rate_buckets SET tokens_avail=? WHERE backend=?",
                    (r["tokens_avail"] - delta_tokens, backend))
            self.conn.execute("COMMIT")
        except Exception:
            self.conn.execute("ROLLBACK")
            raise

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "Store":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def _b(v: bool | None) -> int | None:
    return None if v is None else int(v)
