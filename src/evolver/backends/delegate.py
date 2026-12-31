"""Adapter for coding CLIs reached through a delegate script you supply.

Some CLIs have no clean non-interactive mode. Rather than special-case each one here, Evolver calls a
script (EVOLVER_DELEGATE, default ~/.claude/bin/delegate.py) with this contract:

    delegate.py --tool <tool> --prompt-file <path> --timeout <seconds> [--model <model>]

It must print one JSON object: {"ok": bool, "answer": str, "elapsed_s": float, "error": str|null}.

The built-in `agy` backend is this adapter with tool="agy". Add more lanes with `kind = "delegate"`
plus `tool` and `model`; each lane has its own cap_jobs, and a lane that hits its cap is paused
without failing the run (see pool.drain_queue). Read-only and metered by job count, not dollars.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import threading

from ._shell import shell_run
from .base import AgentBackend, AgentRequest, AgentResult

# These CLIs keep one interactive session per tool and deadlock when several are invoked at once, so
# calls are serialized per tool. EVOLVER_DELEGATE_CONCURRENCY raises the limit.
_TOOL_GATES: dict[str, threading.BoundedSemaphore] = {}
_TOOL_GATES_LOCK = threading.Lock()


def _script() -> str:
    return os.path.expanduser(os.environ.get("EVOLVER_DELEGATE") or "~/.claude/bin/delegate.py")


def _tool_gate(tool: str) -> threading.BoundedSemaphore:
    try:
        n = max(1, int(os.environ.get("EVOLVER_DELEGATE_CONCURRENCY", "1")))
    except ValueError:
        n = 1
    with _TOOL_GATES_LOCK:
        return _TOOL_GATES.setdefault(tool, threading.BoundedSemaphore(n))


def _timeout_cap(req_timeout_s: int, default_s: int) -> int:
    """CLI timeout. EVOLVER_DELEGATE_TIMEOUT_S (>0) lowers it so a hung CLI is reaped quickly instead
    of pinning a worker for the full default."""
    try:
        override = int(os.environ.get("EVOLVER_DELEGATE_TIMEOUT_S", "0") or 0)
    except ValueError:
        override = 0
    return min(req_timeout_s, override if override > 0 else default_s)


class DelegateBackend(AgentBackend):
    can_write = False
    usd_per_1k_in = 0.0
    usd_per_1k_out = 0.0
    job_metered = True    # burns a real subscription quota, so it is excluded from free routing

    def __init__(self, name: str, cfg: dict):
        self.name = name
        self.tool = cfg.get("tool", name)
        self.model = cfg.get("model") or None       # None = the tool's default
        self.timeout_cap = int(cfg.get("timeout_s", 300))

    def is_available(self) -> bool:
        return os.path.exists(_script())

    def run(self, req: AgentRequest) -> AgentResult:
        body = req.prompt if not req.system else f"{req.system}\n\n{req.prompt}"
        fd, prompt_file = tempfile.mkstemp(prefix=f"evolver_{self.tool}_", suffix=".md")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(body)
            cap = _timeout_cap(req.timeout_s, self.timeout_cap)
            cmd = [sys.executable, _script(), "--tool", self.tool, "--prompt-file", prompt_file,
                   "--timeout", str(cap)]
            if self.model:
                cmd += ["--model", self.model]
            with _tool_gate(self.tool):
                rc, out, err, dt = shell_run(cmd, timeout_s=cap + 20)
        finally:
            try:
                os.unlink(prompt_file)
            except OSError:
                pass
        try:
            env = json.loads(out)
        except json.JSONDecodeError:
            env = None
        if not isinstance(env, dict):       # a script that just prints its answer still works
            text = out.strip()
            return AgentResult(ok=(rc == 0 and bool(text)), text=text, backend=self.name,
                               role=req.role, elapsed_s=dt, exit_code=rc,
                               error=(err[:300] if rc != 0 else None))
        answer = env.get("answer") or ""
        return AgentResult(ok=bool(env.get("ok")) and bool(answer), text=answer, backend=self.name,
                           role=req.role, elapsed_s=env.get("elapsed_s", dt), exit_code=rc,
                           error=env.get("error"), raw=env)
