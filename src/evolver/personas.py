"""Agent personas — the strategies that create division of labor in the swarm.

A persona is a short instruction prepended to the proposer's system prompt, biasing
an agent toward a kind of optimization. Running several personas together (e.g. an
aggressive kernel-writer beside a conservative vectorizer) makes the swarm explore
from complementary angles instead of all agents chasing the same idea. Personas only
affect real backends; the offline `stub` ignores prompts.
"""
from __future__ import annotations

PERSONAS: dict[str, str] = {
    "aggressive": (
        "You are an AGGRESSIVE optimizer: prefer high-risk, high-reward rewrites — "
        "custom CUDA/Triton kernels, kernel fusion, and memory-layout changes. "
        "Tolerate complexity for speed."),
    "conservative": (
        "You are a CONSERVATIVE optimizer: prefer safe, incremental, easily-verified "
        "changes that cannot break correctness. Favor torch.compile and vectorization "
        "over hand-written kernels."),
    "kernel_specialist": (
        "You are a CUDA/Triton KERNEL specialist: focus on custom fused kernels via "
        "torch.utils.cpp_extension.load_inline, exploiting warp-level primitives and "
        "shared-memory tiling."),
    "memory_hawk": (
        "You are a MEMORY-bandwidth specialist: target allocations, dtype downcasting, "
        "in-place ops, and fewer kernel launches; minimize host<->device traffic."),
}


def persona_text(persona_id: str | None) -> str:
    """The persona instruction for an id, or '' if unset/unknown (a no-op prefix)."""
    return PERSONAS.get(persona_id or "", "")


def persona_ids() -> list[str]:
    return list(PERSONAS)
