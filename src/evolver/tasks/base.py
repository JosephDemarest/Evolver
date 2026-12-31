"""Task contract + registry.

A Task is the frozen spec of WHAT is optimized: how to generate inputs, the
trusted reference oracle, correctness tolerance, the primary metric, the seed
(starting) program, and — for the offline `stub` backend — a list of canned
candidate variants so the whole loop can be demonstrated with zero API cost.

The same interface generalizes beyond kernels (a bugfix task's `reference` is a
test suite); see docs/ARCHITECTURE.md.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class Task:
    task_id: str
    description: str
    # function contract ("run(X)"): gen_inputs/reference are used directly.
    # module contract (KernelBench): these are None; `problem_src` defines the Model.
    gen_inputs: Callable[[int], Any] | None = None
    reference: Callable[[Any], Any] | None = None
    contract: str = "function"         # "function" run(X) | "module" ModelNew | "lm_generate"
    problem_src: str = ""              # module/lm contract: the problem file (Model/get_inputs/...)
    atol: float = 1e-6
    rtol: float = 1e-6
    primary_metric: str = "latency_ms"
    higher_better: bool = False
    n_correctness: int = 6
    reps_default: int = 40
    warmup: int = 3                    # discarded warmup iters (GPU needs more)
    framework: str = "numpy"           # "numpy" (CPU) | "torch" (GPU-capable kernel)
    device: str = "auto"               # torch only: "auto" | "cuda" | "cpu"
    seed_solution: str = ""            # gen-0 program (deliberately unoptimized)
    stub_variants: list[str] = field(default_factory=list)  # offline demo candidates
    stub_hypotheses: list[str] = field(default_factory=list)  # one per variant, for the board
    # --- lm_generate contract: model-quality gate (token-match + per-step KL) ---
    min_token_match: float = 0.99      # min exact-match rate of generated tokens vs reference
    max_mean_kl: float = 0.02          # max mean per-step KL(ref||cand), nats
    max_max_kl: float = 0.5            # max single-step KL (guards a rare catastrophic step)
    max_new_tokens: int = 32           # tokens to generate per prompt (greedy)
    num_prompts: int = 8               # held-out prompts per verification
    lm_model_id: str = ""              # HF model id for real runs; "" => problem_src.load_model()
    stub_repair: str = ""              # offline demo: the canned "fixed" solution the stub fixer
    #                                    returns on a repair attempt ("" => stub fixer unavailable)
    # --- crunch_model contract: predictive-model tournaments (per-moon Spearman corr) ---
    train_frac: float = 0.6            # fraction of moons to train on (rest = held-out validation)
    min_corr_gain: float = 0.003       # min mean per-moon correlation gain vs parent to accept
    corr_method: str = "spearman"      # "spearman" | "pearson" (DataCrunch scores per-moon Pearson)
    tie_sigma_mult: float = 3.0        # k in the k-sigma significance band

    @property
    def is_timed(self) -> bool:
        """True when acceptance rests on a wall-clock measurement (every contract but crunch_model)."""
        return self.contract != "crunch_model"


_REGISTRY: dict[str, Task] = {}


def register(task: Task) -> Task:
    _REGISTRY[task.task_id] = task
    return task


def get_task(task_id: str) -> Task:
    return _REGISTRY[task_id]


def all_tasks() -> dict[str, Task]:
    return dict(_REGISTRY)
