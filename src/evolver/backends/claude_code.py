"""Claude Code CLI adapter — the only write-capable backend today.

Invokes `claude -p --output-format json` with the PROMPT fed on stdin (print mode
reads a piped prompt — `cat prompt.md | claude -p` — so a large prompt avoids the
Windows ~32KB argv limit). It returns an envelope containing the AUTHORITATIVE
`total_cost_usd` and token usage — we use that as ledger truth. Enabling Claude as a
*builder* (file writes) requires a permission mode; we pass `--permission-mode
acceptEdits` only when the request needs write.

DISABLED by default in config so it never silently drains your Claude credits.
"""
from __future__ import annotations

import json

from ._availability_cache import CachedAvailabilityMixin
from ._shell import shell_run
from .base import AgentBackend, AgentRequest, AgentResult


class ClaudeCodeBackend(CachedAvailabilityMixin, AgentBackend):
    name = "claude_code"
    can_write = True
    # Placeholder rates; the real cost comes from total_cost_usd in the envelope.
    usd_per_1k_in = 0.003
    usd_per_1k_out = 0.015

    def __init__(self, model: str = "sonnet"):
        self.model = model
        self._init_availability_cache()   # is_available() is called on every dispatch;
        # cache the `claude --version` probe so we don't spawn a subprocess every time.

    def _probe_available(self) -> bool:
        rc, *_ = shell_run(["claude", "--version"], timeout_s=15)
        return rc == 0

    def run(self, req: AgentRequest) -> AgentResult:
        # Feed the prompt on STDIN, not argv: a full champion prompt overruns the Windows
        # ~32KB command-line limit. In print mode (`-p`) claude reads the prompt from a pipe
        # (`cat prompt.md | claude -p`); --input-format defaults to plain text. Short flags
        # (model, --append-system-prompt) stay in argv — they're small and bounded.
        cmd = ["claude", "-p", "--output-format", "json",
               "--model", req.model or self.model]
        if req.system:
            cmd += ["--append-system-prompt", req.system]
        if req.needs_write:
            cmd += ["--permission-mode", "acceptEdits"]
        rc, out, err, dt = shell_run(cmd, timeout_s=req.timeout_s, cwd=req.cwd,
                                     stdin=req.prompt.encode("utf-8"))
        try:
            env = json.loads(out)
        except json.JSONDecodeError:
            return AgentResult(ok=False, backend=self.name, role=req.role,
                               error=f"bad json (rc={rc}): {out[:300]} {err[:200]}",
                               elapsed_s=dt, exit_code=rc)
        usage = env.get("usage", {}) or {}
        return AgentResult(
            ok=(rc == 0 and not env.get("is_error", False)),
            text=env.get("result", ""), backend=self.name, role=req.role,
            tokens_in=usage.get("input_tokens", 0),
            tokens_out=usage.get("output_tokens", 0),
            cost_usd=float(env.get("total_cost_usd", 0.0) or 0.0),
            elapsed_s=dt, exit_code=rc, raw=env,
        )
