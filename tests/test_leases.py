"""Lease ownership: a long generation can renew its lease (heartbeat) so it isn't re-leased and
run twice, and completion is owner-checked so a re-leased job isn't clobbered by a stale owner.

Also covers the self-healing job state machine: terminal-state guards, paused/blocked re-leasing,
attempt accounting (bump_attempts), expired-lease reaping, and lease-lost discard (the heartbeat
sets an Event when the lease is authoritatively lost; run_once bails before accepting, and
drain_queue discards the result instead of finishing the job)."""
from __future__ import annotations

import threading

from evolver.controller import Evolver, GenResult
from evolver.store import Store


def _store(tmp_path) -> Store:
    st = Store(tmp_path / "evolver.db")
    st.init_schema()
    return st


def test_lease_respects_global_compute_cap(tmp_path):
    """compute_cap is a GLOBAL in-flight cap enforced at the DB lease boundary, not only the pool
    worker count: with cap=1 a second concurrent lease is refused (CAP_BLOCKED), and finishing the
    first reopens the slot."""
    from evolver.store import CAP_BLOCKED
    st = _store(tmp_path)
    st.set_config("compute_cap", 1)
    st.enqueue_generations("t", 3)

    j1 = st.lease_generation("w0", "t")
    assert j1 is not None and j1 is not CAP_BLOCKED

    j2 = st.lease_generation("w1", "t")
    assert j2 is CAP_BLOCKED, "second lease must be refused while the cap-1 slot is held"

    st.finish_generation(j1["id"], "done", owner="w0")          # free the slot
    j3 = st.lease_generation("w1", "t")
    assert j3 is not None and j3 is not CAP_BLOCKED, "slot should reopen after the first job finishes"
    st.close()


def test_lease_cap_counts_globally_across_tasks(tmp_path):
    """The cap counts leased jobs across ALL tasks (host/cluster-wide), so a lease on task B is
    refused while task A already holds the only slot."""
    from evolver.store import CAP_BLOCKED
    st = _store(tmp_path)
    st.set_config("compute_cap", 1)
    st.enqueue_generations("a", 1)
    st.enqueue_generations("b", 1)
    assert st.lease_generation("w0", "a") not in (None, CAP_BLOCKED)
    assert st.lease_generation("w1", "b") is CAP_BLOCKED
    st.close()


def test_lease_cap_ignores_expired_leases(tmp_path):
    """An expired lease does not occupy a cap slot (it is reclaimable), so the cap reflects only
    live in-flight work."""
    import time

    from evolver.store import CAP_BLOCKED
    st = _store(tmp_path)
    st.set_config("compute_cap", 1)
    st.enqueue_generations("t", 2)
    j1 = st.lease_generation("w0", "t", lease_ttl=0.0)          # lease that is already at its expiry
    assert j1 is not None and j1 is not CAP_BLOCKED
    time.sleep(0.02)                                            # now strictly past j1's expiry
    j2 = st.lease_generation("w1", "t")
    assert j2 is not CAP_BLOCKED, "an expired lease must not keep occupying the cap slot"
    st.close()


def test_lease_no_cap_when_unset(tmp_path):
    """compute_cap=0/unset keeps the prior behavior: lease as many as are queued."""
    from evolver.store import CAP_BLOCKED
    st = _store(tmp_path)
    st.set_config("compute_cap", 0)
    st.enqueue_generations("t", 3)
    j1 = st.lease_generation("w0", "t")
    j2 = st.lease_generation("w1", "t")
    assert j1 not in (None, CAP_BLOCKED) and j2 not in (None, CAP_BLOCKED)
    st.close()


def test_finish_generation_is_owner_checked(tmp_path):
    st = _store(tmp_path)
    (jid,) = st.enqueue_generations("t", 1)
    job = st.lease_generation("A", "t")
    assert job["id"] == jid
    # Simulate the lease expiring and being re-leased to worker B.
    st.conn.execute("UPDATE gen_jobs SET lease_owner='B' WHERE id=?", (jid,))

    assert st.finish_generation(jid, "done", owner="A") is False   # A no longer owns it -> refused
    row = st.conn.execute("SELECT status, lease_owner FROM gen_jobs WHERE id=?", (jid,)).fetchone()
    assert row["lease_owner"] == "B" and row["status"] == "leased"  # B's lease not clobbered

    assert st.finish_generation(jid, "done", owner="B") is True     # the real owner can finish
    st.close()


def test_renew_lease_only_for_current_owner(tmp_path):
    st = _store(tmp_path)
    (jid,) = st.enqueue_generations("t", 1)
    st.lease_generation("A", "t", lease_ttl=10.0)
    exp0 = st.conn.execute("SELECT lease_expires FROM gen_jobs WHERE id=?", (jid,)).fetchone()[0]

    assert st.renew_lease(jid, "A", lease_ttl=1000.0) is True
    exp1 = st.conn.execute("SELECT lease_expires FROM gen_jobs WHERE id=?", (jid,)).fetchone()[0]
    assert exp1 > exp0, "heartbeat must push the lease expiry out"

    assert st.renew_lease(jid, "B") is False                        # a non-owner cannot renew
    st.close()


# --- terminal-state guards --------------------------------------
def test_finish_generation_terminal_guard_owner_none(tmp_path):
    """The owner-None branch refuses to move a job already in a terminal state — a late/duplicate
    finish must not overwrite the authoritative record."""
    st = _store(tmp_path)
    (jid,) = st.enqueue_generations("t", 1)
    assert st.finish_generation(jid, "done") is True
    assert st.finish_generation(jid, "failed") is False            # already terminal -> refused
    row = st.conn.execute("SELECT status FROM gen_jobs WHERE id=?", (jid,)).fetchone()
    assert row["status"] == "done"                                 # not clobbered to 'failed'
    st.close()


def test_finish_generation_terminal_guard_with_owner(tmp_path):
    """The owner branch also refuses once terminal (e.g. a stale owner whose job was reaped to
    'failed' then somehow still holds the owner string can't re-finish it)."""
    st = _store(tmp_path)
    (jid,) = st.enqueue_generations("t", 1)
    st.lease_generation("A", "t")
    assert st.finish_generation(jid, "done", owner="A") is True
    # Re-finish by the same owner after it is terminal: refused.
    assert st.finish_generation(jid, "failed", owner="A") is False
    row = st.conn.execute("SELECT status FROM gen_jobs WHERE id=?", (jid,)).fetchone()
    assert row["status"] == "done"
    st.close()


def test_paused_job_is_releasable(tmp_path):
    """A 'paused' job (backend out of usage) is NON-terminal and must be re-leasable so it
    auto-recovers when the backend's cap window reopens."""
    st = _store(tmp_path)
    (jid,) = st.enqueue_generations("t", 1)
    st.lease_generation("A", "t")
    st.bump_attempts(jid, -1, "A")                                 # pause refunds its attempt
    assert st.finish_generation(jid, "paused", owner="A") is True
    # attempts back to 0; paused is re-leasable.
    again = st.lease_generation("B", "t")
    assert again is not None and again["id"] == jid
    assert again["status"] == "paused"      # the leased ROW reflects the pre-update (paused) state
    row = st.conn.execute("SELECT status, attempts FROM gen_jobs WHERE id=?", (jid,)).fetchone()
    assert row["status"] == "leased" and row["attempts"] == 1      # re-leased, attempts re-counted
    st.close()


def test_bump_attempts_clamps_and_owner_checked(tmp_path):
    """bump_attempts clamps at >=0, refuses a missing job, and refuses a non-owner bump."""
    st = _store(tmp_path)
    (jid,) = st.enqueue_generations("t", 1)
    st.lease_generation("A", "t")                                  # attempts -> 1
    assert st.bump_attempts(99999, -1) is False                    # missing job
    assert st.bump_attempts(jid, -1, "B") is False                 # wrong owner
    assert st.bump_attempts(jid, -5, "A") is True                  # clamp: 1-5 -> 0, not negative
    assert st.conn.execute("SELECT attempts FROM gen_jobs WHERE id=?", (jid,)).fetchone()[0] == 0
    assert st.bump_attempts(jid, 2) is True                        # owner=None bumps unconditionally
    assert st.conn.execute("SELECT attempts FROM gen_jobs WHERE id=?", (jid,)).fetchone()[0] == 2
    st.close()


def test_reap_expired_fails_exhausted_leases(tmp_path):
    """reap_expired fails ONLY leases past their TTL with attempts exhausted; a still-valid lease
    and a not-yet-exhausted expired lease are left alone."""
    st = _store(tmp_path)
    ids = st.enqueue_generations("t", 3)
    # job0: leased, expired, attempts exhausted -> reaped to 'failed'
    # job1: leased, expired, attempts NOT exhausted -> left 'leased' (still retryable)
    # job2: leased, NOT expired -> left 'leased'
    st.conn.execute("UPDATE gen_jobs SET status='leased', lease_owner='w', lease_expires=?, "
                    "attempts=max_attempts WHERE id=?", (50.0, ids[0]))
    st.conn.execute("UPDATE gen_jobs SET status='leased', lease_owner='w', lease_expires=?, "
                    "attempts=0 WHERE id=?", (50.0, ids[1]))
    st.conn.execute("UPDATE gen_jobs SET status='leased', lease_owner='w', lease_expires=?, "
                    "attempts=max_attempts WHERE id=?", (10_000.0, ids[2]))
    st.reap_expired("t", now=100.0)
    statuses = {r["id"]: r["status"] for r in
                st.conn.execute("SELECT id, status FROM gen_jobs WHERE task_id='t'").fetchall()}
    assert statuses[ids[0]] == "failed"
    assert statuses[ids[1]] == "leased"
    assert statuses[ids[2]] == "leased"
    st.close()


# --- blocked + lease-lost behavior in the pool (audit fixes B, C) -------------
def test_blocked_releases_to_queued_not_done(tmp_path, monkeypatch):
    """A store-wide block (kill-switch) must return the leased job to 'queued' (not consume it as
    'done') and refund its attempt, so it runs once the block clears."""
    from evolver import pool

    ev = Evolver(str(tmp_path), "example_vecops")
    ev.init_project()
    ev.close()

    st = Store(tmp_path / "evolver.db")
    (jid,) = st.enqueue_generations("example_vecops", 1)

    # run_once returns blocked; is_blocked stays False so the loop reaches run_once (the block is
    # simulated INSIDE run_once, mirroring a kill-switch flipped mid-flight).
    monkeypatch.setattr(pool, "is_blocked", lambda store: False)
    monkeypatch.setattr(Evolver, "run_once",
                        lambda self, **kw: GenResult("blocked", "kill-switch is ON"))

    done = pool.drain_queue(str(tmp_path), "example_vecops", "w0", forced_backend="stub")
    assert done == 0                                               # the job was not completed
    row = st.conn.execute(
        "SELECT status, attempts FROM gen_jobs WHERE id=?", (jid,)).fetchone()
    assert row["status"] == "queued"                              # returned to the queue
    assert row["attempts"] == 0                                   # attempt refunded (1 -> 0)
    st.close()


def test_lease_lost_discards_result(tmp_path, monkeypatch):
    """When the heartbeat sets lease_lost, drain_queue DISCARDS the run: it does NOT finish the job
    (leaving it for a peer to re-run), does not count it completed, and doesn't raise."""
    from evolver import pool

    ev = Evolver(str(tmp_path), "example_vecops")
    ev.init_project()
    ev.close()

    st = Store(tmp_path / "evolver.db")
    (jid,) = st.enqueue_generations("example_vecops", 1)
    monkeypatch.setattr(pool, "is_blocked", lambda store: False)

    # run_once sets the passed-in lease_lost Event (simulating the heartbeat losing the lease),
    # then returns as if it bailed at the accept guard.
    def fake_run_once(self, *, forced_backend=None, promote_lock=None, spec=None, lease_lost=None):
        if lease_lost is not None:
            lease_lost.set()
        return GenResult("error", "lease lost before accept; discarding",
                         detail={"lease_lost": True})

    monkeypatch.setattr(Evolver, "run_once", fake_run_once)
    # The real heartbeat thread is harmless here: its first renew tick is _LEASE_TTL/3 away and
    # the loop sets stop_hb before then, so it just starts and is joined. (We don't stub
    # Thread.start — a no-op start would leave it un-joinable.)

    done = pool.drain_queue(str(tmp_path), "example_vecops", "w0", forced_backend="stub")
    assert done == 0                                              # discarded, not counted
    row = st.conn.execute("SELECT status FROM gen_jobs WHERE id=?", (jid,)).fetchone()
    assert row["status"] == "leased"                             # NOT finished -> re-leasable
    st.close()


def test_run_once_skips_accept_when_lease_lost(tmp_path):
    """The mandatory guard: if lease_lost is set before the accept block, run_once returns an
    error GenResult flagged lease_lost and writes NO accepted candidate."""
    ev = Evolver(str(tmp_path), "example_vecops")
    ev.init_project()

    lost = threading.Event()
    lost.set()                                                   # already lost before any work
    res = ev.run_once(forced_backend="stub", lease_lost=lost)
    assert res.status == "error" and (res.detail or {}).get("lease_lost") is True
    # No candidate beyond the gen-0 seed was accepted (the run bailed).
    accepted = ev.store.conn.execute(
        "SELECT COUNT(*) n FROM candidates WHERE task_id='example_vecops' "
        "AND status='accepted' AND generation>=1").fetchone()["n"]
    assert accepted == 0
    ev.close()
