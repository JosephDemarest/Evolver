"""OpenAI Codex CLI adapter (GPT-5 family), read-only.

Invokes `codex exec -s read-only --skip-git-repo-check` with the PROMPT fed on stdin
(codex reads instructions from stdin when no positional prompt is given) — keeping the
large prompt out of argv, which has a ~32KB limit on Windows.
`--skip-git-repo-check` is REQUIRED outside a git repo (without it codex aborts
with "Not inside a trusted directory" — the bug that breaks the stock delegate.py
in non-git dirs). Quota exhaustion surfaces on stderr and is mapped to ok=False
so the cost policy can fail over to another backend.
"""
from __future__ import annotations

from ._availability_cache import CachedAvailabilityMixin
from ._shell import shell_run
from .base import AgentBackend, AgentRequest, AgentResult


class CodexCliBackend(CachedAvailabilityMixin, AgentBackend):
    name = "codex"
    can_write = False
    usd_per_1k_in = 0.0   # subscription/quota-metered → tracked as job_count, not $
    usd_per_1k_out = 0.0
    job_metered = True    # burns a real subscription quota, not $0 — excluded from free routing

    def __init__(self):
        self._init_availability_cache()   # is_available() is called on every dispatch;
        # cache the `codex --version` probe so we don't spawn a subprocess every time.

    def _probe_available(self) -> bool:
        rc, *_ = shell_run(["codex", "--version"], timeout_s=15)
        return rc == 0

    def run(self, req: AgentRequest) -> AgentResult:
        prompt = req.prompt if not req.system else f"{req.system}\n\n{req.prompt}"
        # Pass the prompt on STDIN, not argv: a full champion prompt overruns the Windows
        # ~32KB command-line limit. Per `codex exec --help`, codex reads instructions from
        # stdin when NO positional prompt is given; passing a prompt arg (even "-") instead
        # makes codex wrap stdin in a spurious <stdin> block, so we omit it entirely.
        cmd = ["codex", "exec", "-s", "read-only", "--skip-git-repo-check"]
        rc, out, err, dt = shell_run(cmd, timeout_s=req.timeout_s, cwd=req.cwd,
                                     stdin=prompt.encode("utf-8"))
        text = out.strip()
        low = (text + " " + err).lower()
        quota = ("usage limit" in low or "quota" in low or "rate limit" in low)
        return AgentResult(
            ok=(rc == 0 and bool(text) and not quota),
            text=text, backend=self.name, role=req.role, elapsed_s=dt, exit_code=rc,
            error=(f"quota/limit: {err[:200]}" if quota else (err[:300] if rc != 0 else None)),
        )
