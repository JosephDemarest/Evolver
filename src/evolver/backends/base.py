"""The uniform backend contract.

Every agent backend (Claude Code, Codex CLI, agy/Gemini, local Ollama/vLLM, and
the offline `stub`) implements `AgentBackend`. The controller and cost policy
speak ONLY this interface, so backends are interchangeable and the human can
swap which one runs a given role without touching the loop.

Every role returns *text* today, and the controller writes the candidate file itself, so
read-only backends can build. `can_write` marks backends that could edit files directly;
policy.choose_backend filters on it when a call sets `needs_write`.
"""
from __future__ import annotations

import abc
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class Role(str, Enum):
    PROPOSER = "proposer"   # read-only: emit an improvement hypothesis
    BUILDER = "builder"     # turn a hypothesis into a candidate program (the controller writes it)
    VERIFIER = "verifier"   # read-only: critique a candidate the harness has already measured


@dataclass(slots=True)
class AgentSpec:
    """Per-generation backend routing for one agent in the swarm.

    `role_backends` pins individual roles (proposer/builder/verifier) to specific
    backends so one generation can mix backends — e.g. a cheap local proposer, a
    strong API builder, and an independent third-party verifier. `default_backend`
    is the fallback for any role left unpinned (the agent's worker-level backend).
    An empty spec routes nothing: the controller then falls back to its
    `forced_backend` argument, reproducing the pre-swarm single-backend behavior.
    """
    name: str = "anon"
    role_backends: dict[Role, str] = field(default_factory=dict)
    persona: Optional[str] = None
    default_backend: Optional[str] = None


@dataclass(slots=True)
class AgentRequest:
    prompt: str
    role: Role
    system: Optional[str] = None
    cwd: Optional[str] = None
    model: Optional[str] = None
    timeout_s: int = 300
    max_tokens: Optional[int] = None
    needs_write: bool = False
    meta: dict = field(default_factory=dict)  # candidate_id, task_id, variant_hint, ...


@dataclass(slots=True)
class AgentResult:
    ok: bool
    text: str = ""
    backend: str = ""
    role: Optional[Role] = None
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0          # AUTHORITATIVE actual $ when the backend reports it
    job_count: int = 1            # quota-metered backends (codex/agy) count jobs, not $
    elapsed_s: float = 0.0
    exit_code: Optional[int] = None
    error: Optional[str] = None
    raw: dict = field(default_factory=dict)


class AgentBackend(abc.ABC):
    """One instance per configured backend."""

    name: str = "base"
    can_write: bool = False
    usd_per_1k_in: float = 0.0
    usd_per_1k_out: float = 0.0
    # True for subscription/quota-metered lanes (agy/codex): they report usd_per_1k=0 but burn a
    # real job quota, so they are NOT "$0 free" for cost-avoidance routing (e.g. the free critic).
    job_metered: bool = False

    @abc.abstractmethod
    def is_available(self) -> bool:
        """Cheap liveness/auth probe. MUST NOT spend premium quota."""

    @abc.abstractmethod
    def run(self, req: AgentRequest) -> AgentResult:
        """Blocking call; runs in a worker, never on the control thread."""

    def estimate_cost(self, req: AgentRequest) -> float:
        """Pre-flight UPPER-BOUND USD for the cost gate. Local/quota backends → 0.0.

        The output estimate uses the backend's configured `max_tokens` (the true ceiling the
        request will send) so the reservation can't under-shoot the real cost — otherwise a
        'hard' cap could be silently exceeded."""
        est_in = (len(req.prompt) + len(req.system or "")) // 4
        est_out = req.max_tokens or getattr(self, "max_tokens", 0) or 2000
        return (est_in / 1000) * self.usd_per_1k_in + (est_out / 1000) * self.usd_per_1k_out

    def estimate_tokens(self, req: AgentRequest) -> int:
        """Pre-flight total-token estimate for the rate limiter (input + output)."""
        est_in = (len(req.prompt) + len(req.system or "")) // 4
        est_out = req.max_tokens or getattr(self, "max_tokens", 0) or 1024
        return est_in + est_out
