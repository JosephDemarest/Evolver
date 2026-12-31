"""Worker pool — concurrent swarm exploration over the leased gen_jobs queue.

`run_pool` enqueues N generations then runs a thread pool of workers; each worker
repeatedly LEASES a generation, runs it to completion (propose -> build -> verify
-> archive), and marks it done. Concurrency = pool size (the compute-cap). The
cost ledger's atomic reservations keep spend race-safe; git promotion is serialized
by a file lock.

`drain_queue` is the single worker loop, shared by the in-process thread pool and
the standalone `python -m evolver.worker` process (which can run on other hosts
against the same evolver.db — the scale-out path).
"""
from __future__ import annotations

import json
import os
import socket
import threading
import time
from pathlib import Path
from typing import Callable, Optional

from .backends.base import AgentSpec, Role
from .controller import Evolver, GenResult, _env_float
from .policy import _at_cap, is_blocked
from .store import CAP_BLOCKED, Store
from .swarm import Agent, distinct_backends

# Back-off between retries when a lease is refused because the global compute_cap is saturated. Short
# enough to pick up a freed slot promptly, long enough not to hammer the DB while other workers run.
_CAP_BACKOFF_S = 0.25

OnDone = Callable[[str, int, Optional[GenResult]], None]

_LEASE_TTL = 900.0   # lease lifetime; the heartbeat below renews every _LEASE_TTL/3 while running


def _heartbeat(db_path: str, job_id: int, owner: str, stop: threading.Event,
               lost: threading.Event) -> None:
    """Renew the lease every _LEASE_TTL/3 while a generation runs, so a long but legitimate run
    isn't re-leased and executed twice. Uses its OWN Store connection — a sqlite3 connection may
    only be used from the thread that created it.

    On an AUTHORITATIVE loss of the lease (renew_lease returns False: the job was re-leased to a
    peer, reaped, or finished elsewhere) we set `lost` and stop — run_once polls `lost` and bails
    before accepting, so the work isn't double-committed. A TRANSIENT error (DB blip) is swallowed
    and retried next tick: a momentary failure must NOT abort an in-flight generation."""
    hb = Store(db_path)
    try:
        while not stop.wait(_LEASE_TTL / 3):
            try:
                if hb.renew_lease(job_id, owner, _LEASE_TTL) is False:
                    lost.set()
                    return
            except Exception:
                pass   # transient (e.g. write contention) — retry on the next tick, don't abort
    finally:
        hb.close()


def _col(row, name: str):
    """Safe column access for a sqlite3.Row (an unmigrated DB lacks new columns)."""
    try:
        return row[name]
    except (IndexError, KeyError):
        return None


def _spec_for(job, agent: Optional[Agent]) -> Optional[AgentSpec]:
    """Build the per-generation AgentSpec from the leased job row + bound agent.

    Job-level fields (role_backends / agent / persona / backend) take precedence;
    the bound agent supplies defaults. Returns None on the legacy path (no bound
    agent and no role-split job) so run_once falls back to its forced_backend arg.
    """
    rb_json = _col(job, "role_backends")
    if agent is None and not rb_json and not _col(job, "agent"):
        return None                              # legacy run_pool path: use forced_backend
    role_backends: dict[Role, str] = {}
    if rb_json:
        role_backends = {Role(k): v for k, v in json.loads(rb_json).items()}
    elif agent and agent.role_affinity:
        role_backends = {Role(k): v for k, v in agent.role_affinity.items()}
    return AgentSpec(
        name=_col(job, "agent") or (agent.name if agent else "anon"),
        role_backends=role_backends,
        persona=_col(job, "persona") or (agent.persona if agent else None),
        default_backend=_col(job, "backend") or (agent.backend if agent else None))


def _exhausted(store, backend: Optional[str]) -> bool:
    """True if a bound backend can't dispatch — missing, disabled, or at a USD/job cap.

    Caps are cumulative, so an exhausted backend stays exhausted for the run: the right
    response is to PAUSE that agent's worker (don't fail jobs), leaving healthy agents to
    carry on. This is the 'pause when out of usage, don't break' behavior for codex/agy.
    """
    if not backend:
        return False
    bs = store.backend_row(backend)
    if bs is None or not bs["enabled"]:
        return True
    return _at_cap(store, bs)


def _cannot_dispatch(store, registry, backend: Optional[str]) -> bool:
    """True if a backend BOUND to this job can't dispatch right now — exhausted (missing/disabled/
    at-cap) OR enabled-but-UNAVAILABLE (no API key, no CLI, no local server).

    The availability arm is the livelock fix: an enabled backend with no key/CLI passes `_exhausted`
    (it's enabled, under cap) but `choose_backend` later rejects it (is_available() is False), so the
    generation slipped past this pre-lease pause into run_once, raised BackendUnavailable, and the
    mid-run handler refund-paused it forever. Catching it HERE pauses without refunding the attempt,
    so the job drains within max_attempts instead of looping. (No bound backend -> the policy picks
    one at run time, so this returns False.)"""
    if _exhausted(store, backend):
        return True
    if not backend:
        return False
    b = registry.get(backend)
    return b is None or not b.is_available()


def drain_queue(project: str, task_id: str, owner: str, *,
                forced_backend: Optional[str] = None, agent: Optional[Agent] = None,
                lock_path: Optional[str] = None,
                stop_check: Callable[[], bool] = lambda: False,
                on_done: Optional[OnDone] = None) -> int:
    """One worker: lease -> run_once -> finish, until drained / blocked / stopped / paused.

    Returns the number of generations this worker completed. Each worker owns its
    own Store connection + registry (thread/process safe via the shared SQLite file).
    When `agent` is set the worker runs every generation under that agent's spec
    (its backend + persona); a role-split job overrides it per role. If the agent's
    backend runs out of usage (cap hit) the worker pauses cleanly instead of failing.
    """
    ev = Evolver(project, task_id)
    completed = 0
    from . import resources
    hr = resources.detect()                 # report this host to the shared DB for `evolver fleet`
    ev.store.register_host(owner, socket.gethostname(), hr.cpu, hr.total_gb,
                           os.environ.get("EVOLVER_SANDBOX", "?"), os.getpid())
    try:
        while not stop_check():
            ev.store.reap_expired(task_id)   # opportunistic GC: fail leases past TTL + attempts
            # ...and stranded cost reservations from a peer worker that crashed mid-call (same env
            # var + default as Evolver._reap_stale_reservations in controller.py; read fresh each
            # iteration rather than cached at import time, matching reap_expired's own treatment).
            ev.store.reap_stale_reservations(
                max_age_s=_env_float("EVOLVER_RESERVATION_REAP_S", 1800.0))
            if is_blocked(ev.store):
                break
            job = ev.store.lease_generation(owner, task_id)
            if job is None:
                break
            if job is CAP_BLOCKED:
                # Global compute_cap saturated: other workers hold the in-flight slots. Back off and
                # retry rather than exit — exiting would idle this host while work remains (the
                # multi-host case). reap_expired + stop_check run again next loop, so a wedged cap
                # can't livelock us (expired leases are reclaimed) and stop/kill-switch stay responsive.
                time.sleep(_CAP_BACKOFF_S)
                continue
            spec = _spec_for(job, agent)
            # Pause (skip) a job whose bound backend is out of usage — don't fail-loop, don't
            # break the worker; other agents' jobs keep flowing. That is the "pause when out of
            # usage, don't break" behavior for codex/agy. (role-split jobs are checked per-role
            # inside run_once instead.) 'paused' is re-leasable (see lease_generation), so this job
            # auto-recovers if the cap window reopens — but we deliberately let it KEEP the attempt
            # lease_generation just consumed: a backend that is out of usage here (e.g. a hard
            # cap_jobs) may never recover, so bounding pre-lease re-pauses to max_attempts lets the
            # job drain instead of livelocking. (The mid-run backend_unavailable path below refunds
            # the attempt, per the auto-recover decision for a transient mid-flight outage.)
            jb = (spec.default_backend if spec else None) or job["backend"]
            if jb and not (spec and spec.role_backends) and _cannot_dispatch(ev.store, ev.registry, jb):
                ev.store.finish_generation(job["id"], "paused", error=f"{jb} out of usage",
                                           owner=owner)
                ev.store.post("warning", f"paused {_col(job, 'agent') or jb}: "
                              f"{jb} out of usage", role="archivist",
                              agent=_col(job, "agent"))
                continue
            res: Optional[GenResult] = None
            stop_hb = threading.Event()                  # heartbeat: keep our lease alive while running
            lease_lost = threading.Event()               # set by the heartbeat on an authoritative loss
            hb = threading.Thread(target=_heartbeat,
                                  args=(ev.store.path, job["id"], owner, stop_hb, lease_lost),
                                  daemon=True)
            hb_started = False
            try:
                # Start the heartbeat INSIDE the try, but catch ITS failure narrowly: if the host
                # is out of threads (RuntimeError from Thread.start) we must release the job, not
                # strand it 'leased' or burn an attempt marking it failed. A RuntimeError from
                # run_once itself is a real generation failure → the broad handler below.
                try:
                    hb.start()
                    hb_started = True
                except RuntimeError:
                    ev.store.finish_generation(job["id"], "queued", owner=owner)
                    ev.store.bump_attempts(job["id"], -1, owner)
                    break
                res = ev.run_once(forced_backend=job["backend"] or forced_backend,
                                  promote_lock=lock_path, spec=spec, lease_lost=lease_lost)
                if lease_lost.is_set():
                    # A peer re-leased this job mid-run and is redoing it. DISCARD our result: do
                    # NOT finish_generation — the job's expired lease already makes it re-leasable,
                    # and finishing here would clobber the peer (owner-check would also refuse us).
                    ev.store.post("warning",
                                  f"lease lost on job {job['id']} ({_col(job, 'agent') or owner}); "
                                  f"discarding to let a peer re-run it",
                                  role="archivist", agent=_col(job, "agent"))
                    continue
                if res and res.status == "blocked":
                    # Store-wide block (kill-switch / global cap) — the job was NOT consumed. Return
                    # it to the queue, refund its attempt, and stop leasing (the block is global).
                    ev.store.finish_generation(job["id"], "queued", owner=owner)
                    ev.store.bump_attempts(job["id"], -1, owner)
                    break
                if res and res.status == "error" and (res.detail or {}).get("backend_unavailable"):
                    # Backend exhausted mid-run: pause + refund the attempt (auto-recover), keep going.
                    ev.store.bump_attempts(job["id"], -1, owner)
                    ev.store.finish_generation(job["id"], "paused", error=res.reason, owner=owner)
                    continue
                if res and res.status == "error" and (res.detail or {}).get("infra"):
                    # Measurement infrastructure failed (e.g. the champion baseline crashed in a
                    # crunch compare): the candidate was never judged. Requeue for a bounded retry
                    # — the attempt is KEPT (unlike the transient backend_unavailable above), so a
                    # permanently broken champion drains at max_attempts instead of livelocking.
                    # NOTE the leased row snapshot holds PRE-bump attempts (lease_generation
                    # selects before its attempts+1 update), so the attempt just consumed is
                    # attempts+1; requeueing at attempts==max would strand the job 'queued'
                    # forever (the lease query skips exhausted rows) — mark it failed instead.
                    spent = job["attempts"] + 1
                    nxt = "queued" if spent < job["max_attempts"] else "failed"
                    ev.store.finish_generation(job["id"], nxt, error=res.reason, owner=owner)
                    continue
                ev.store.finish_generation(job["id"], "done", result={
                    "status": res.status, "speedup": res.speedup,
                    "candidate_id": res.candidate_id, "reason": res.reason}, owner=owner)
            except Exception as e:  # never let one bad generation kill the worker
                ev.store.finish_generation(job["id"], "failed", error=str(e), owner=owner)
            finally:
                stop_hb.set()
                if hb_started:
                    hb.join(timeout=2)
            completed += 1
            ev.store.heartbeat_host(owner, completed)   # fleet liveness + per-worker progress
            if on_done:
                on_done(owner, job["id"], res)
    finally:
        ev.close()
    return completed


def promote_lock_path(project: str) -> str:
    p = Path(project).resolve() / "runs" / ".promote.lock"
    p.parent.mkdir(parents=True, exist_ok=True)
    return str(p)


def _compute_cap(cfg) -> int:
    """Configured max concurrent in-flight jobs (host-protection limit); 0 = no cap."""
    try:
        return max(0, int((cfg.get("globals", {}) or {}).get("compute_cap", 0) or 0))
    except (TypeError, ValueError):
        return 0


def run_pool(project: str, task_id: str, n: int, workers: int, *,
             forced_backend: Optional[str] = None, on_done: Optional[OnDone] = None) -> None:
    """Enqueue n generations and drain them across `workers` in-process threads."""
    boot = Evolver(project, task_id)
    cap = _compute_cap(boot.cfg)
    if cap > 0:
        workers = min(workers, cap)            # never exceed the host-protection compute cap
    boot.store.enqueue_generations(task_id, n, backend=forced_backend)
    boot.close()
    lock_path = promote_lock_path(project)
    # Qualify with host + pid: a bare "w{i}" repeats on every host, which would let another host's
    # identically-named worker pass finish_generation's owner check.
    pid_prefix = f"{socket.gethostname()}-{os.getpid()}"
    threads = [
        threading.Thread(
            target=drain_queue, args=(project, task_id, f"{pid_prefix}-w{i}"),
            kwargs={"forced_backend": forced_backend, "lock_path": lock_path,
                    "on_done": on_done}, daemon=True)
        for i in range(max(1, workers))
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()


def run_swarm(project: str, task_id: str, n: int, roster: list[Agent], *,
              role_split: bool = False, workers: Optional[int] = None,
              on_done: Optional[OnDone] = None) -> None:
    """Enqueue n generations and drain them across a heterogeneous agent roster.

    Each worker thread is bound to one agent (its backend + persona), so a roster
    of "some local, some on API X, some on API Y" runs together in one loop. With
    role_split, every generation is pre-assigned a heterogeneous proposer/builder/
    verifier drawn round-robin from the roster's distinct backends, so a single
    generation spans multiple backends regardless of which agent leases it.

    Per-backend caps + rate buckets keep a heterogeneous roster spend-safe; the
    global cap still bounds the whole swarm.
    """
    if not roster:
        raise ValueError("run_swarm needs a non-empty roster")
    boot = Evolver(project, task_id)
    cap = _compute_cap(boot.cfg)
    pool = distinct_backends(roster)
    # Tag each generation with a round-robin agent from the roster, so ALL agents get
    # work regardless of the worker count (variety is the roster; concurrency is workers).
    for i in range(n):
        a = roster[i % len(roster)]
        rb = None
        if role_split:
            rb = {"proposer": pool[i % len(pool)],
                  "builder": pool[(i + 1) % len(pool)],
                  "verifier": pool[(i + 2) % len(pool)]}
        boot.store.enqueue_generations(task_id, 1, backend=a.backend, agent=a.name,
                                       persona=a.persona, role_backends=rb)
    boot.close()

    lock_path = promote_lock_path(project)
    n_workers = workers or min(len(roster), 16)
    if cap > 0:
        n_workers = min(n_workers, cap)        # never exceed the host-protection compute cap
    # Generic workers: each leases any job and runs it under the job's tagged agent
    # (via _spec_for), so a small pool can drive a large, heterogeneous roster. Qualify with
    # host + pid (same reasoning as run_pool above) to avoid cross-host owner collisions.
    pid_prefix = f"{socket.gethostname()}-{os.getpid()}"
    threads = [threading.Thread(
        target=drain_queue, args=(project, task_id, f"{pid_prefix}-w{i}"),
        kwargs={"lock_path": lock_path, "on_done": on_done}, daemon=True)
        for i in range(max(1, n_workers))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
