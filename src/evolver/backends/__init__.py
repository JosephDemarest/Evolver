"""Backend adapters: one uniform interface over heterogeneous agent CLIs/APIs."""

from .base import AgentBackend, AgentRequest, AgentResult, Role

__all__ = ["AgentBackend", "AgentRequest", "AgentResult", "Role"]
