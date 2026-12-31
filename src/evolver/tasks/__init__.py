from .base import Task, all_tasks, get_task, register
from . import example_vecops  # noqa: F401  (self-registers on import)
from . import torch_kernel    # noqa: F401  (GPU kernel task; torch imported lazily)
from . import kernelbench     # noqa: F401  (KernelBench bundled + real-checkout loader)
from . import lm_inference    # noqa: F401  (LM-inference quality gate; torch lazy)
from . import crunch_model    # noqa: F401  (predictive-model tournaments; numpy-only)

_ENV_REGISTERED = False


def register_env_tasks() -> None:
    """Register optional tasks whose data dirs come from env vars (EVOLVER_KERNELBENCH_DIR,
    EVOLVER_CRUNCH_DIR). MUST be called AFTER load_dotenv — task modules import before
    load_dotenv runs, so a path set only in .env would otherwise be missed. Idempotent."""
    global _ENV_REGISTERED
    if _ENV_REGISTERED:
        return
    kernelbench.register_env_kernelbench()
    crunch_model.register_env_crunch()
    _ENV_REGISTERED = True


__all__ = ["Task", "register", "get_task", "all_tasks", "register_env_tasks"]
