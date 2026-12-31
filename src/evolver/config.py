"""Config loading: package default.toml merged with an optional ./evolver.toml."""
from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any

# Two places the bundled default.toml may live, tried in order:
#   1. INSIDE the installed package — where the wheel force-include lands it
#      (src/evolver/config/default.toml -> evolver/config/default.toml). This is what makes an
#      installed wheel use the real defaults instead of the _FALLBACK dict below.
#   2. The repo's top-level config/ dir — the dev/editable-install layout (parents[2]/config).
_IN_PACKAGE_DEFAULT = Path(__file__).resolve().parent / "config" / "default.toml"
_REPO_DEFAULT = Path(__file__).resolve().parents[2] / "config" / "default.toml"

# Used only if NEITHER default.toml above can be found.
_FALLBACK = {
    "globals": {"kill_switch": "off", "global_cap_usd": 2.0, "compute_cap": 2,
                "active_backend_lock": "", "diversity_window": 10},
    "swarm": {"agents": "", "role_split": False, "cross_check": False,
              "repair_attempts": 0, "pitfalls": True, "critic": "on", "screen_moons": 0},
    "backends": {
        "stub": {"enabled": True, "cap_jobs": 100000},
        "local": {"enabled": True, "mode": "ollama",
                  "base_url": "http://localhost:11434", "model": "qwen2.5-coder:7b"},
        "agy": {"enabled": False, "cap_jobs": 40},
        "codex": {"enabled": False, "cap_jobs": 40},
        "claude_code": {"enabled": False, "cap_usd": 1.0, "model": "sonnet"},
    },
}


def _deep_merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(project_dir: str | Path = ".") -> dict[str, Any]:
    # Prefer the in-package copy (installed wheel), then the repo copy (dev), then the dict.
    default_path = next((p for p in (_IN_PACKAGE_DEFAULT, _REPO_DEFAULT) if p.exists()), None)
    if default_path is not None:
        cfg = tomllib.loads(default_path.read_text(encoding="utf-8"))
    else:
        cfg = {k: dict(v) if isinstance(v, dict) else v for k, v in _FALLBACK.items()}
    override = Path(project_dir) / "evolver.toml"
    if override.exists():
        cfg = _deep_merge(cfg, tomllib.loads(override.read_text(encoding="utf-8")))
    cfg.setdefault("globals", {})
    cfg.setdefault("backends", {})
    cfg.setdefault("swarm", {})
    return cfg
