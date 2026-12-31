"""Worker pool: the leased queue drains exactly once per job under concurrency, and a worker that
can't start its heartbeat thread (host out of threads) releases the job instead of stranding it."""
import os
import socket
import threading

from evolver.controller import Evolver, GenResult
from evolver.pool import run_pool, run_swarm
from evolver.store import Store


def test_pool_drains_and_is_race_safe(tmp_path):
    ev = Evolver(tmp_path)            # default task: example_vecops (CPU, free)
    ev.init_project()
    ev.close()

    done = []
    lock = threading.Lock()

    def on_done(w, j, r):
        with lock:
            done.append((w, j, r))

    run_pool(str(tmp_path), "example_vecops", n=6, workers=3,
             forced_backend="stub", on_done=on_done)

    st = Store(tmp_path / "evolver.db")
    counts = st.queue_counts("example_vecops")
    assert counts.get("done", 0) == 6                 # every gen-job completed
    assert counts.get("queued", 0) == 0 and counts.get("leased", 0) == 0

    # No gen-job was leased twice — atomic single-lease (proves race safety).
    attempts = [r["attempts"] for r in st.conn.execute(
        "SELECT attempts FROM gen_jobs WHERE task_id='example_vecops' ORDER BY id").fetchall()]
    assert attempts == [1] * 6

    assert st.total_spent_usd() == 0.0                # stub never spends
    assert len(done) == 6
    assert any(r and r.status == "accepted" for _, _, r in done)  # concurrent exploration found wins
    st.close()


def test_drain_queue_oversubscribed_backs_off_and_drains_all(tmp_path):
    """More concurrent workers than compute_cap: the extra workers get CAP_BLOCKED, back off and
    RETRY (not exit, not crash on the sentinel), so every job still drains exactly once. This is the
    multi-host case the DB-boundary cap protects -- the pool clamp alone can't bound it."""
    from evolver.pool import drain_queue

    ev = Evolver(str(tmp_path), "example_vecops")
    ev.init_project()
    ev.close()

    st = Store(tmp_path / "evolver.db")
    st.set_config("compute_cap", 2)                   # cap BELOW the worker count
    st.enqueue_generations("example_vecops", 6)
    st.close()

    errors: list = []

    def worker(name):
        try:
            drain_queue(str(tmp_path), "example_vecops", name, forced_backend="stub")
        except Exception as e:                         # pragma: no cover - failure path
            errors.append(repr(e))

    threads = [threading.Thread(target=worker, args=(f"w{i}",)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors, errors                          # no worker crashed on the CAP_BLOCKED sentinel
    st = Store(tmp_path / "evolver.db")
    try:
        counts = st.queue_counts("example_vecops")
        assert counts.get("done", 0) == 6              # every job drained despite over-subscription
        assert counts.get("queued", 0) == 0 and counts.get("leased", 0) == 0
        attempts = [r["attempts"] for r in st.conn.execute(
            "SELECT attempts FROM gen_jobs WHERE task_id='example_vecops' ORDER BY id").fetchall()]
        assert attempts == [1] * 6                     # each leased exactly once (no double-lease)
    finally:
        st.close()


def test_heartbeat_thread_start_failure_releases_job(tmp_path, monkeypatch):
    """If the heartbeat thread can't start (host out of threads -> RuntimeError), the worker must
    release the leased job back to 'queued' and refund its attempt — never strand it 'leased' nor
    mark it 'failed' — and not let the exception escape the worker loop."""
    from evolver import pool

    ev = Evolver(str(tmp_path), "example_vecops")
    ev.init_project()
    ev.close()

    st = Store(tmp_path / "evolver.db")
    (jid,) = st.enqueue_generations("example_vecops", 1)

    monkeypatch.setattr(pool, "is_blocked", lambda store: False)
    # The heartbeat is the only Thread started inside the loop — make its start() raise.
    def boom(self):
        raise RuntimeError("can't start new thread")
    monkeypatch.setattr(pool.threading.Thread, "start", boom)
    # Guard: run_once must NOT be reached (start fails first). If it is, fail loudly.
    monkeypatch.setattr(Evolver, "run_once",
                        lambda self, **kw: GenResult("error", "run_once should not run here"))

    completed = pool.drain_queue(str(tmp_path), "example_vecops", "w0", forced_backend="stub")
    assert completed == 0                                         # nothing completed
    row = st.conn.execute(
        "SELECT status, attempts FROM gen_jobs WHERE id=?", (jid,)).fetchone()
    assert row["status"] == "queued"                             # released, not stranded/failed
    assert row["attempts"] == 0                                  # attempt refunded (1 -> 0)
    st.close()


def test_run_pool_owner_is_host_and_pid_qualified(tmp_path, monkeypatch):
    """Cross-host lease identity collision: a bare 'w{i}' owner is identical across every host, so
    finish_generation's owner check (and host_status telemetry) can't tell two hosts' workers apart.
    run_pool must qualify each owner with this process's host + pid, matching worker.py's existing
    `f"{socket.gethostname()}-{os.getpid()}"` pattern -- not invent a new scheme."""
    # compute_cap defaults to 2 (config.py); run_pool/run_swarm construct a fresh Evolver that
    # re-reads evolver.toml from disk (Store.set_config alone would NOT be seen), so disable the
    # clamp on disk to let all 3 requested workers actually materialize as threads.
    (tmp_path / "evolver.toml").write_text("[globals]\ncompute_cap = 0\n", encoding="utf-8")
    ev = Evolver(tmp_path)
    ev.init_project()
    ev.close()

    seen = []
    monkeypatch.setattr("evolver.pool.drain_queue", lambda *a, **k: (seen.append(a[2]), 0)[1])
    run_pool(str(tmp_path), "example_vecops", n=3, workers=3)

    expected = {f"{socket.gethostname()}-{os.getpid()}-w{i}" for i in range(3)}
    assert set(seen) == expected, f"expected host/pid-qualified owners, saw {seen}"
    # The old bare scheme must be gone, not merely present alongside the new one.
    assert not any(o in {"w0", "w1", "w2"} for o in seen), f"bare owner leaked through: {seen}"


def test_run_swarm_owner_is_host_and_pid_qualified(tmp_path, monkeypatch):
    """Same collision fix, for run_swarm's worker threads."""
    from evolver.swarm import Agent

    (tmp_path / "evolver.toml").write_text("[globals]\ncompute_cap = 0\n", encoding="utf-8")
    ev = Evolver(tmp_path)
    ev.init_project()
    ev.close()

    seen = []
    monkeypatch.setattr("evolver.pool.drain_queue", lambda *a, **k: (seen.append(a[2]), 0)[1])
    roster = [Agent(name="a0", backend="stub"), Agent(name="a1", backend="stub"),
              Agent(name="a2", backend="stub")]
    run_swarm(str(tmp_path), "example_vecops", n=3, roster=roster, workers=3)

    expected = {f"{socket.gethostname()}-{os.getpid()}-w{i}" for i in range(3)}
    assert set(seen) == expected, f"expected host/pid-qualified owners, saw {seen}"
    assert not any(o in {"w0", "w1", "w2"} for o in seen), f"bare owner leaked through: {seen}"


def test_owners_unique_across_two_simulated_hosts(tmp_path, monkeypatch):
    """The actual collision-prevention proof: two hosts running run_pool with the SAME worker
    count must produce fully disjoint owner sets. Under the OLD bare `f"w{i}"` scheme every owner
    string would collide pairwise between the two hosts (both produce {"w0","w1","w2"}) -- that
    collision is exactly what let a stale worker on Host A clobber a lease Store had already
    re-issued to Host B's identically-named worker. Simulate two hosts by monkeypatching
    socket.gethostname to return a different value on each run_pool call."""
    (tmp_path / "evolver.toml").write_text("[globals]\ncompute_cap = 0\n", encoding="utf-8")
    ev = Evolver(tmp_path)
    ev.init_project()
    ev.close()

    hostnames = iter(["host-a", "host-b"])
    monkeypatch.setattr(socket, "gethostname", lambda: next(hostnames))

    owners_by_host = []
    for _ in range(2):
        seen = []
        monkeypatch.setattr("evolver.pool.drain_queue", lambda *a, **k: (seen.append(a[2]), 0)[1])
        run_pool(str(tmp_path), "example_vecops", n=3, workers=3)
        owners_by_host.append(set(seen))

    host_a_owners, host_b_owners = owners_by_host
    assert host_a_owners and host_b_owners                       # sanity: both actually captured
    assert host_a_owners & host_b_owners == set(), (
        f"owners must be disjoint across hosts, but collided: {host_a_owners & host_b_owners}")
