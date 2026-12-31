"""The agent roster — turn a human's "3 local, 2 azure, 1 deepseek" into Agents.

An Agent is a named identity pinned to a backend, optionally carrying a persona
(strategy) and a per-role backend affinity. A roster is a flat list of Agents; it
is declared in evolver.toml ([swarm].agents) or passed ad-hoc via
`evolver run --agents "..."`. Agents map onto the existing gen_jobs queue: each
leased generation runs under one agent's AgentSpec, so heterogeneous backends
(some local, some on different APIs) run together in a single loop.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

from .backends.base import AgentSpec, Role

# backend[:persona]*count  — e.g. "local", "azure_gpt54*2", "local:aggressive*3"
_TOKEN = re.compile(r"^([A-Za-z0-9_.\-]+)(?::([A-Za-z0-9_\-]+))?(?:\s*\*\s*(\d+))?$")


@dataclass(frozen=True)
class Agent:
    """One swarm member: a named identity pinned to a backend (+ optional persona)."""
    name: str
    backend: str
    persona: Optional[str] = None
    role_affinity: Optional[dict[str, str]] = None   # role name -> backend (optional)

    def spec(self) -> AgentSpec:
        rb = ({Role(k): v for k, v in self.role_affinity.items()}
              if self.role_affinity else {})
        return AgentSpec(name=self.name, role_backends=rb, persona=self.persona,
                         default_backend=self.backend)


def parse_roster(spec: str) -> list[Agent]:
    """Parse "backend[:persona]*count, ..." into a flat list of Agents.

    Examples:
        "local*3,azure_gpt54*2,deepseek"               -> 6 agents
        "local:aggressive*2,azure_gpt54:conservative"  -> 3 agents
    Agent names are unique per backend: "<backend>#<i>" (1-based).
    """
    agents: list[Agent] = []
    counts: dict[str, int] = {}
    for raw in spec.split(","):
        tok = raw.strip()
        if not tok:
            continue
        m = _TOKEN.match(tok)
        if not m:
            raise ValueError(
                f"bad roster token {raw!r}; expected 'backend[:persona]*count'")
        backend, persona, count = m.group(1), m.group(2), int(m.group(3) or 1)
        if count < 1:
            raise ValueError(f"roster count must be >= 1: {raw!r}")
        for _ in range(count):
            counts[backend] = counts.get(backend, 0) + 1
            agents.append(Agent(name=f"{backend}#{counts[backend]}",
                                 backend=backend, persona=persona))
    if not agents:
        raise ValueError("empty roster")
    return agents


def roster_from_config(cfg: dict, override: Optional[str] = None) -> list[Agent]:
    """Resolve the roster: explicit override > [swarm].agents > [] (no roster)."""
    spec = (override or (cfg.get("swarm", {}) or {}).get("agents", "") or "").strip()
    return parse_roster(spec) if spec else []


def distinct_backends(roster: list[Agent]) -> list[str]:
    """The roster's distinct backends, in first-seen order (for role-split rotation)."""
    return list(dict.fromkeys(a.backend for a in roster))
