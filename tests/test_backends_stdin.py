"""Backend prompts must travel via stdin, not argv (Windows ~32KB CreateProcess limit).

A long champion prompt in the command list silently truncates / fails on Windows. Both the
codex and claude CLIs read the prompt from stdin (codex by omitting the positional prompt;
claude via a plain pipe), so the adapters MUST feed the (large) prompt through ``stdin=`` and keep only short flags
in argv. These tests monkeypatch ``shell_run`` to capture (cmd, stdin) and assert exactly that.
"""
from __future__ import annotations

import json

from evolver.backends import claude_code, codex_cli
from evolver.backends.base import AgentRequest, Role

# A prompt long enough that, in argv, it would blow the Windows command-line limit.
BIG_PROMPT = "rewrite the kernel for speed. " * 2000
SYSTEM = "you are a careful engineer"


class _Capture:
    """Stand-in for shell_run that records how it was called and returns a canned result."""

    def __init__(self, out: str = "ok", rc: int = 0):
        self.out = out
        self.rc = rc
        self.cmd: list[str] | None = None
        self.stdin: bytes | None = None

    def __call__(self, cmd, *, timeout_s=300, cwd=None, stdin=None, env=None):
        self.cmd = list(cmd)
        self.stdin = stdin
        return self.rc, self.out, "", 0.01


def test_codex_passes_prompt_via_stdin_not_argv(monkeypatch):
    cap = _Capture(out="done")
    monkeypatch.setattr(codex_cli, "shell_run", cap)
    req = AgentRequest(prompt=BIG_PROMPT, role=Role.PROPOSER, system=SYSTEM)

    res = codex_cli.CodexCliBackend().run(req)

    assert res.ok
    # The big prompt text is NOT anywhere in argv...
    assert all(BIG_PROMPT not in part for part in cap.cmd)
    assert all(SYSTEM not in part for part in cap.cmd)
    # ...it arrives on stdin (system prepended), encoded to bytes.
    assert cap.stdin is not None and isinstance(cap.stdin, bytes)
    decoded = cap.stdin.decode("utf-8")
    assert BIG_PROMPT in decoded and SYSTEM in decoded
    # codex reads instructions from stdin when NO positional prompt is given (no bare "-").
    assert "-" not in cap.cmd
    # the required non-git flag is still present
    assert "--skip-git-repo-check" in cap.cmd


def test_claude_passes_prompt_via_stdin_not_argv(monkeypatch):
    env = {"result": "built", "is_error": False,
           "usage": {"input_tokens": 1, "output_tokens": 2}, "total_cost_usd": 0.01}
    cap = _Capture(out=json.dumps(env))
    monkeypatch.setattr(claude_code, "shell_run", cap)
    req = AgentRequest(prompt=BIG_PROMPT, role=Role.BUILDER, system=SYSTEM, needs_write=True)

    res = claude_code.ClaudeCodeBackend().run(req)

    assert res.ok and res.text == "built"
    # The big prompt is NOT in argv...
    assert all(BIG_PROMPT not in part for part in cap.cmd)
    # ...it arrives on stdin, encoded to bytes.
    assert cap.stdin is not None and isinstance(cap.stdin, bytes)
    assert BIG_PROMPT in cap.stdin.decode("utf-8")
    # -p/--print is still set, and short flags may stay in argv.
    assert "-p" in cap.cmd
    assert "--output-format" in cap.cmd
    assert "--permission-mode" in cap.cmd
    # the short system flag value MAY remain in argv (it's small) — just confirm it's wired.
    assert "--append-system-prompt" in cap.cmd
