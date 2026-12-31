"""LM-inference task: make generation faster WITHOUT changing the model's outputs.

The candidate (`class ModelNew(nn.Module)`, wrapping a trusted base LM) must reproduce the reference
model's greedy tokens while generating faster (tokens/sec). Token match is the binding quality gate;
per-step KL is reported but advisory (see `stats.decide_quality`).

Bundled CPU demo (`lm_tiny_local`): a tiny deterministic causal LM built in-process (no network), so it
runs in CI at zero cost. The offline `stub` cycles three canned candidates, one per outcome:
  * FAST     a correct KV-cache: faster, same tokens               -> ACCEPTED
  * SLOWER   redundant recompute: same tokens, slower              -> REJECTED (speed gate)
  * DEGRADE  drops the LayerNorm: faster, different tokens         -> REJECTED (quality gate)
"""
from __future__ import annotations

from .base import Task, register

# --- the trusted problem: a tiny deterministic causal LM + held-out prompts ----------
_PROBLEM = '''
import torch
import torch.nn as nn

VOCAB, DIM, PROMPT_LEN = 128, 96, 4

class TinyLM(nn.Module):
    """A tiny causal LM: position t depends only on tokens 0..t (a cumulative-mean
    context), so greedy decoding is well-defined and a KV-cache can be exact."""
    def __init__(self):
        super().__init__()
        torch.manual_seed(0)                      # fixed weights => deterministic everywhere
        self.emb = nn.Embedding(VOCAB, DIM)
        self.h = nn.Linear(DIM, DIM)
        self.ln = nn.LayerNorm(DIM)
        self.head = nn.Linear(DIM, VOCAB)

    def forward(self, ids):                       # ids [B,T] -> logits [B,T,VOCAB]
        x = self.emb(ids)
        csum = x.cumsum(dim=1)
        idx = torch.arange(1, x.shape[1] + 1, device=ids.device).view(1, -1, 1)
        ctx = csum / idx                          # causal mean of past embeddings
        h = torch.tanh(self.h(self.ln(x + ctx)))
        return self.head(h)

def load_model():
    return TinyLM()

def make_prompts(seed, num_prompts):
    g = torch.Generator().manual_seed(int(seed))
    return torch.randint(0, VOCAB, (num_prompts, PROMPT_LEN), generator=g)
'''

# --- gen-0 seed: identity wrapper, recomputes the full prefix each step (the baseline)
_SEED = '''
import torch.nn as nn

class ModelNew(nn.Module):
    def __init__(self, base_model):
        super().__init__()
        self.m = base_model

    def forward(self, ids):
        return self.m(ids)                        # full forward; no cache (slow baseline)
'''

# --- FAST: an EXACT KV-cache (O(1)/step instead of O(T)) -> faster, identical outputs
_FAST = '''
import torch
import torch.nn as nn

class ModelNew(nn.Module):
    def __init__(self, base_model):
        super().__init__()
        self.m = base_model

    def forward(self, ids):                       # full forward (teacher-forced KL path)
        return self.m(ids)

    def step_logits(self, ids, past):             # incremental decode (a real KV-cache)
        m = self.m
        emb = m.emb(ids)
        if past is None:
            csum = emb.sum(dim=1, keepdim=True)
            n = ids.shape[1]
        else:
            prev_csum, prev_n = past
            csum = prev_csum + emb.sum(dim=1, keepdim=True)
            n = prev_n + ids.shape[1]
        ctx = csum / n
        h = torch.tanh(m.h(m.ln(emb[:, -1:, :] + ctx)))
        return m.head(h)[:, -1, :], (csum, n)
'''

# --- DEGRADE: fast (cached) but DROPS the LayerNorm -> faster yet lossy (must be caught)
_DEGRADE = '''
import torch
import torch.nn as nn

class ModelNew(nn.Module):
    def __init__(self, base_model):
        super().__init__()
        self.m = base_model

    def forward(self, ids):
        m = self.m
        x = m.emb(ids)
        csum = x.cumsum(dim=1)
        idx = torch.arange(1, x.shape[1] + 1, device=ids.device).view(1, -1, 1)
        ctx = csum / idx
        h = torch.tanh(m.h(x + ctx))              # BUG: skips m.ln -> degraded outputs
        return m.head(h)

    def step_logits(self, ids, past):
        m = self.m
        emb = m.emb(ids)
        if past is None:
            csum = emb.sum(dim=1, keepdim=True)
            n = ids.shape[1]
        else:
            prev_csum, prev_n = past
            csum = prev_csum + emb.sum(dim=1, keepdim=True)
            n = prev_n + ids.shape[1]
        ctx = csum / n
        h = torch.tanh(m.h(emb[:, -1:, :] + ctx))  # skips m.ln -> degraded
        return m.head(h)[:, -1, :], (csum, n)
'''

# --- SLOWER: exact but recomputes 3x per step -> identical outputs, clearly slower
_SLOWER = '''
import torch.nn as nn

class ModelNew(nn.Module):
    def __init__(self, base_model):
        super().__init__()
        self.m = base_model

    def forward(self, ids):
        out = self.m(ids)
        for _ in range(2):
            out = self.m(ids)                     # redundant recompute -> slower, same result
        return out
'''

_COMMON = dict(
    contract="lm_generate",
    framework="torch",
    primary_metric="tokens_per_sec",
    higher_better=True,
    seed_solution=_SEED,
    min_token_match=0.99,
    max_mean_kl=0.02,
    max_max_kl=0.5,
)

register(Task(
    task_id="lm_tiny_local",
    description="Tiny causal LM: speed up greedy generation without degrading outputs "
                "(token-match + per-step KL gate). CPU, deterministic, zero-cost.",
    problem_src=_PROBLEM,
    stub_variants=[_FAST, _SLOWER, _DEGRADE],
    stub_hypotheses=["Add a KV cache so each step is O(1).",
                     "KV cache, recomputing each step to be safe.",
                     "KV cache, and drop the LayerNorm."],
    # 64 tokens and 9 reps keep the KV cache's win well clear of the 3-sigma tie band on a loaded CI
    # runner. With short generations the O(T) and O(T^2) decodes are too close to tell apart.
    max_new_tokens=64,
    num_prompts=8,
    reps_default=9,
    warmup=2,
    **_COMMON,
))


# --- optional: a real tiny HF model (needs `uv sync --extra lm`); looser thresholds ---
_HF_PROBLEM = '''
import torch

def load_model():
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained("sshleifer/tiny-gpt2", torch_dtype=torch.float32)

def make_prompts(seed, num_prompts):
    g = torch.Generator().manual_seed(int(seed))
    return torch.randint(0, 5000, (num_prompts, 6), generator=g)
'''

register(Task(
    task_id="lm_tiny_gpt2",
    description="sshleifer/tiny-gpt2: speed up greedy generation without degrading "
                "outputs. Needs `uv sync --extra lm`.",
    problem_src=_HF_PROBLEM,
    lm_model_id="sshleifer/tiny-gpt2",
    max_new_tokens=16,
    num_prompts=4,
    reps_default=3,
    warmup=1,
    # real model: relax thresholds slightly for fp reassociation across kernels
    contract="lm_generate",
    framework="torch",
    primary_metric="tokens_per_sec",
    higher_better=True,
    seed_solution=_SEED,
    min_token_match=0.98,
    max_mean_kl=0.05,
    max_max_kl=1.0,
))
