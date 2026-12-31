"""Uniform subprocess helper for CLI-backed adapters.

Returns (returncode, stdout, stderr, elapsed_s). A timeout is reported as
rc=-9 with err="timeout: ..." rather than raising, so adapters can map it to a
clean AgentResult(ok=False) instead of crashing the worker.
"""
from __future__ import annotations

import subprocess
import time
from typing import Optional


def shell_run(
    cmd: list[str],
    *,
    timeout_s: int = 300,
    cwd: Optional[str] = None,
    stdin: Optional[bytes] = None,
    env: Optional[dict] = None,
) -> tuple[int, str, str, float]:
    t0 = time.monotonic()
    try:
        p = subprocess.run(
            cmd,
            input=stdin if stdin is not None else b"",
            capture_output=True,
            cwd=cwd,
            timeout=timeout_s,
            env=env,
        )
    except subprocess.TimeoutExpired as e:
        out = (e.stdout or b"").decode("utf-8", "replace")
        return -9, out, f"timeout after {timeout_s}s", time.monotonic() - t0
    except FileNotFoundError as e:
        return -127, "", f"not found: {e}", time.monotonic() - t0
    return (
        p.returncode,
        p.stdout.decode("utf-8", "replace"),
        p.stderr.decode("utf-8", "replace"),
        time.monotonic() - t0,
    )
