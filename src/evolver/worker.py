"""Standalone worker process — drains the gen_jobs queue for a task.

Run one or many (even on other machines that share evolver.db) for scale-out
beyond the in-process thread pool:

    uv run python -m evolver.worker --task kernel_gelu --backend stub

Each process leases generations atomically and stops when the queue drains or the
kill-switch is engaged. Queue work with `evolver run --task ... --loops N --enqueue-only`.
"""
from __future__ import annotations

import argparse
import os
import socket

from .pool import drain_queue, promote_lock_path


def main() -> None:
    ap = argparse.ArgumentParser(description="Evolver standalone worker.")
    ap.add_argument("--project", default=".")
    ap.add_argument("--task", default="example_vecops")
    ap.add_argument("--backend", default=None, help="Force a backend (else policy routing).")
    ap.add_argument("--agent", default=None,
                    help="Join the swarm as this named agent (attribution + persona).")
    ap.add_argument("--persona", default=None, help="Persona id bound to this agent.")
    ap.add_argument("--auto", dest="auto", action="store_true", default=True,
                    help="Auto-size BLAS threads + memory caps to this host (default on).")
    ap.add_argument("--no-auto", dest="auto", action="store_false")
    a = ap.parse_args()
    from ._env import load_dotenv
    from .tasks import register_env_tasks
    load_dotenv(a.project)
    register_env_tasks()   # AFTER load_dotenv: honor EVOLVER_KERNELBENCH_DIR/_CRUNCH_DIR from .env
    if a.auto:             # size this host's BLAS/memory caps; explicit EVOLVER_* (.env) still win
        from .resources import apply_to_env, autosize
        from .tasks import get_task
        apply_to_env(autosize(timed=get_task(a.task).is_timed))
    owner = a.agent or f"{socket.gethostname()}-{os.getpid()}"

    # A named or persona-carrying worker joins as a bound Agent; role-split jobs in
    # the shared queue still override its backend per role.
    agent = None
    if a.agent or a.persona:
        from .swarm import Agent
        agent = Agent(name=owner, backend=a.backend or "", persona=a.persona)

    def on_done(wid, jid, res):
        status = getattr(res, "status", "failed")
        print(f"[{wid}] gen-job {jid}: {status} — {getattr(res, 'reason', '')}", flush=True)

    n = drain_queue(a.project, a.task, owner, forced_backend=a.backend, agent=agent,
                    lock_path=promote_lock_path(a.project), on_done=on_done)
    print(f"{owner}: completed {n} generations", flush=True)


if __name__ == "__main__":
    main()
