"""Tiny .env loader (no dependency). Lets you paste all provider keys into one file
instead of running many `setx` commands. Real environment variables always win — a
.env value is only used when the var isn't already set.
"""
from __future__ import annotations

import os
from pathlib import Path


def load_dotenv(path: str | Path = ".") -> int:
    """Load KEY=VALUE lines from <path>/.env into os.environ (without overriding
    existing vars). Returns how many keys were set. Lines starting with # are comments."""
    f = Path(path) / ".env"
    if not f.exists():
        return 0
    n = 0
    for line in f.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val
            n += 1
    return n
