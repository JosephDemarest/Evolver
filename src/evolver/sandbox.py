"""Run untrusted candidate benchmark code in isolation.

The candidate's `solution.py` is executed only by the harness (`evolver.tasks._harness`), never
imported into this process. By default the harness runs in a locked-down container (`_maybe_docker`);
`EVOLVER_SANDBOX=subprocess` drops the container for trusted code. In both modes the environment is
stripped to an allowlist (no API keys cross the boundary), memory is capped, and a wall-clock timeout
kills the whole process tree. The child returns measurements; the trusted parent computes the verdict.
"""
from __future__ import annotations

import ctypes
import json
import os
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

_SRC = str(Path(__file__).resolve().parents[1])  # .../src  (so `-m evolver...` resolves)


class SandboxUnavailable(RuntimeError):
    """Raised when isolation is required (the default) but the container runtime/image is missing."""


_ENV_ALLOW = ("PATH", "SystemRoot", "windir", "TEMP", "TMP", "TMPDIR",
              "PATHEXT", "COMSPEC", "HOMEDRIVE", "HOMEPATH",
              "CUDA_VISIBLE_DEVICES", "NUMBER_OF_PROCESSORS", "LANG", "LC_ALL",
              # so the harness subprocess registers the same KernelBench / CrunchDAO data
              "EVOLVER_KERNELBENCH_DIR", "EVOLVER_CRUNCH_DIR", "EVOLVER_CRUNCH_MAX_ROWS",
              # timing sanity-check tuning, read by the trusted supervisor in the harness subprocess
              # (must be forwarded or the floor/ceiling overrides would be silently ignored in real runs)
              "EVOLVER_TIMING_FLOOR_CHECK", "EVOLVER_TIMING_CEIL_MULT", "EVOLVER_TIMING_FLOOR_MULT",
              # lm_generate HF tasks: cache location + offline mode (no network needed
              # after the first fetch); the bundled lm_tiny_local needs none of these
              "HF_HOME", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "EVOLVER_DEVICE",
              # subprocess mode has no install/network restriction, so the harness itself checks the
              # crunch_model import whitelist at runtime (crunch_whitelist.offlist_imports) -- it must
              # be able to see which mode launched it, or the guard would be silently unreachable
              # (this var is otherwise stripped by this very allowlist in subprocess mode; docker mode
              # doesn't need it forwarded here since the container gets its own explicit -e vars)
              "EVOLVER_SANDBOX")


# Set by _clean_env, and forwarded into the container by _maybe_docker.
_THREAD_ENVS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
_TIMING_ENVS = ("EVOLVER_TIMING_FLOOR_CHECK", "EVOLVER_TIMING_CEIL_MULT", "EVOLVER_TIMING_FLOOR_MULT")


def _clean_env() -> dict:
    env = {k: os.environ[k] for k in _ENV_ALLOW if k in os.environ}
    env["PYTHONPATH"] = _SRC + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONHASHSEED"] = "0"
    # One BLAS/OMP thread by default: it keeps kernel timing stable and prevents oversubscription.
    # Untimed tasks (crunch_model) go multi-core through EVOLVER_BLAS_THREADS; see resources.autosize.
    nthreads = os.environ.get("EVOLVER_BLAS_THREADS", "1")
    for var in _THREAD_ENVS:
        env[var] = nthreads
    return env


def _kill_tree(p: subprocess.Popen) -> None:
    """Kill the whole process tree (torch may spawn worker children that outlive a plain kill)."""
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True)
        else:
            import signal
            os.killpg(os.getpgid(p.pid), signal.SIGKILL)
    except Exception:
        try:
            p.kill()
        except Exception:
            pass


# --- per-candidate memory cap (Windows Job Object) ---------------------------------------
# Candidate model code is untrusted and LLM-generated. On a large dataset (e.g. 250k rows) a
# single O(n^2) op (RBF kernel, pairwise distances, PolynomialFeatures, X @ X.T) can request
# hundreds of GB. Windows has no effective OOM-killer, so it thrashes the pagefile and HARD-
# FREEZES the whole host instead of killing the offender. A Job Object with a per-process
# commit limit makes the offending allocation fail with MemoryError (candidate rejected),
# leaving the machine alive. Enable by exporting EVOLVER_MEM_LIMIT_GB (e.g. 6).

class _IO_COUNTERS(ctypes.Structure):
    _fields_ = [(n, ctypes.c_uint64) for n in (
        "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
        "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]


class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64),
                ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", ctypes.c_uint32),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", ctypes.c_uint32),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", ctypes.c_uint32),
                ("SchedulingClass", ctypes.c_uint32)]


class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
                ("IoInfo", _IO_COUNTERS),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t)]


_JOB_OBJECT_LIMIT_PROCESS_MEMORY = 0x00000100
_JOB_OBJECT_LIMIT_JOB_MEMORY = 0x00000200
_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
_JobObjectExtendedLimitInformation = 9


def _win_make_job(process_bytes: int = 0, total_bytes: int = 0, *, kill_on_close: bool = True):
    """Create a Job Object capping committed memory per process and/or across the whole job.

    Returns the job handle, or None (non-Windows, no cap requested, or API failure).
    """
    if os.name != "nt" or (process_bytes <= 0 and total_bytes <= 0):
        return None
    try:
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateJobObjectW.restype = ctypes.c_void_p
        k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p]
        job = k32.CreateJobObjectW(None, None)
        if not job:
            return None
        info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        flags = _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE if kill_on_close else 0
        if process_bytes > 0:
            flags |= _JOB_OBJECT_LIMIT_PROCESS_MEMORY
            info.ProcessMemoryLimit = process_bytes
        if total_bytes > 0:
            flags |= _JOB_OBJECT_LIMIT_JOB_MEMORY
            info.JobMemoryLimit = total_bytes
        info.BasicLimitInformation.LimitFlags = flags
        k32.SetInformationJobObject.argtypes = [ctypes.c_void_p, ctypes.c_int,
                                                ctypes.c_void_p, ctypes.c_uint32]
        if not k32.SetInformationJobObject(job, _JobObjectExtendedLimitInformation,
                                           ctypes.byref(info), ctypes.sizeof(info)):
            k32.CloseHandle(ctypes.c_void_p(job))
            return None
        return job
    except Exception:
        return None


def _win_assign(job, pid: int) -> bool:
    """Place process `pid` under `job`. Safe to call right after Popen — the harness loads
    a ~1GB parquet before exec'ing the candidate, so the cap is in force well before any
    candidate allocation."""
    if not job or os.name != "nt":
        return False
    try:
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        process_set_quota, process_terminate = 0x0100, 0x0001
        k32.OpenProcess.restype = ctypes.c_void_p
        k32.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
        hproc = k32.OpenProcess(process_set_quota | process_terminate, False, pid)
        if not hproc:
            return False
        k32.AssignProcessToJobObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        ok = bool(k32.AssignProcessToJobObject(job, hproc))
        k32.CloseHandle(hproc)
        return ok
    except Exception:
        return False


def _win_close(job) -> None:
    if job and os.name == "nt":
        try:
            ctypes.WinDLL("kernel32", use_last_error=True).CloseHandle(job)
        except Exception:
            pass


_SHARED_JOB = None          # None = not yet built, False = no cap configured, else the handle
_SHARED_JOB_LOCK = threading.Lock()


def _env_gb(name: str) -> float:
    try:
        return float(os.environ.get(name, "0") or 0)
    except ValueError:
        return 0.0


def _shared_mem_job():
    """ONE process-wide Job Object that caps BOTH the aggregate committed memory of ALL
    candidate subprocesses (`EVOLVER_TOTAL_MEM_LIMIT_GB` -> JobMemoryLimit) AND each one
    individually (`EVOLVER_MEM_LIMIT_GB` -> ProcessMemoryLimit).

    The aggregate cap is the one that actually prevents host freezes: a per-process cap still
    lets N workers sum past physical RAM and thrash the pagefile. With a job-wide cap, once the
    candidates' COMBINED memory hits the ceiling the next allocation fails (one candidate is
    rejected) and the machine stays alive — so worker count can no longer freeze the host.
    Built once, lazily, and shared by every candidate for the life of the run.
    """
    global _SHARED_JOB
    if os.name != "nt":
        return None
    with _SHARED_JOB_LOCK:
        if _SHARED_JOB is not None:
            return _SHARED_JOB or None
        # No kill-on-close: the job outlives any one candidate, and _kill_tree handles runaways.
        job = _win_make_job(int(_env_gb("EVOLVER_MEM_LIMIT_GB") * (1 << 30)),
                            int(_env_gb("EVOLVER_TOTAL_MEM_LIMIT_GB") * (1 << 30)),
                            kill_on_close=False)
        _SHARED_JOB = job or False
        return job


def _apply_mem_limit(pid: int) -> None:
    """Put the candidate under the process-wide memory job. The job lives for the whole run, so
    there is nothing to release per candidate."""
    job = _shared_mem_job()
    if job:
        _win_assign(job, pid)


# --- system-memory governor (host-freeze guard at the WHOLE-MACHINE level) ----------------
# Per-process / per-job caps bound ONE run, but several runs (orphans from repeated launches) or
# other apps can still SUM past physical RAM and thrash the pagefile into a freeze. This admission
# gate reads the SYSTEM's free RAM before every candidate spawn and blocks until there is headroom,
# so total concurrency is capped by actual free memory across every process on the box. Reservation
# accounting stops a thundering herd of workers from all clearing the check before any has allocated.

def _system_free_gb() -> float:
    """Free physical RAM in GB; inf when undetectable (fail-open — the Job/rlimit caps remain the hard
    backstop). Delegates to the cross-platform detector so the governor works on Linux too, not just
    Windows (on Linux it reads /proc/meminfo + the cgroup limit)."""
    from . import resources
    return resources.available_gb()


_MEM_LOCK = threading.Lock()
_MEM_FALLBACK_LOCK = threading.Lock()   # serializes forced admission so a herd can't allocate at once
_MEM_RESERVED_GB = 0.0
_MEM_WAIT_MAX_S = 180.0
_MEM_FALLBACK_STAGGER_S = 10.0          # space forced admissions so the host can recover between them


def _acquire_mem_slot() -> float:
    """Block until the system can admit another candidate — i.e. free RAM minus memory already
    reserved by in-flight candidates stays >= EVOLVER_MIN_FREE_GB. Returns the GB reserved (hand it
    back to _release_mem_slot). No-op (returns 0.0) when the governor is off (EVOLVER_MIN_FREE_GB
    unset). Cross-platform: `_system_free_gb` reads free RAM on Linux (/proc/meminfo + cgroup) and
    Windows alike, so the whole-machine freeze guard works on every host.

    If the box stays pinned past _MEM_WAIT_MAX_S (e.g. OTHER apps hold the RAM) we must not deadlock
    the run forever — but we also must not let every starved worker cross the line at once (a
    thundering herd that allocates simultaneously and freezes the host). So forced admission is
    SERIALIZED behind _MEM_FALLBACK_LOCK and STAGGERED: one worker at a time, each giving the host
    up to _MEM_FALLBACK_STAGGER_S to recover before forcing its own slot. The per-candidate cap
    (Job Object on Windows, RLIMIT_AS on POSIX) + aggregate accounting remain the hard backstop."""
    floor = _env_gb("EVOLVER_MIN_FREE_GB")
    if floor <= 0:
        return 0.0
    reserve = max(0.5, _env_gb("EVOLVER_MEM_LIMIT_GB") or 4.0)
    global _MEM_RESERVED_GB
    waited = 0.0
    while waited < _MEM_WAIT_MAX_S:
        with _MEM_LOCK:
            if (_system_free_gb() - _MEM_RESERVED_GB) >= floor:
                _MEM_RESERVED_GB += reserve
                return reserve
        time.sleep(0.5)
        waited += 0.5
    # Starved past the cap — admit ONE worker at a time, staggered, never the whole herd together.
    with _MEM_FALLBACK_LOCK:
        staggered = 0.0
        while staggered < _MEM_FALLBACK_STAGGER_S:
            with _MEM_LOCK:
                if (_system_free_gb() - _MEM_RESERVED_GB) >= floor:
                    _MEM_RESERVED_GB += reserve
                    return reserve
            nap = min(0.25, _MEM_FALLBACK_STAGGER_S - staggered)
            time.sleep(nap)
            staggered += nap
        with _MEM_LOCK:
            _MEM_RESERVED_GB += reserve
            return reserve


def _release_mem_slot(reserved: float) -> None:
    if reserved <= 0:
        return
    global _MEM_RESERVED_GB
    with _MEM_LOCK:
        _MEM_RESERVED_GB = max(0.0, _MEM_RESERVED_GB - reserved)


# --- GPU concurrency cap (admission gate, FAIL CLOSED) ------------------------------------
# `--gpus all` (see `_gpu_args` below) hands a candidate container the WHOLE GPU with no VRAM
# partitioning — this codebase has no NVIDIA MPS/MIG, so true per-process VRAM quotas aren't
# available. What we CAN bound is how many candidates use the GPU AT ONCE: this admission counter
# mirrors the memory governor's lock+counter shape, but where the RAM governor fails OPEN (stagger
# then force-admit past the wait bound, because host RAM thrashing is recoverable), this governor
# fails CLOSED. GPU OOM kills the offending process with no graceful recovery, and force-admitting
# past a concurrency cap defeats the entire point of the cap — so a candidate that cannot get a
# slot within the bounded wait is REJECTED, never force-admitted.

_GPU_LOCK = threading.Lock()
_GPU_INFLIGHT = 0
_GPU_WAIT_MAX_S = 180.0   # same bound as the RAM governor's _MEM_WAIT_MAX_S, for consistency


def _gpu_max_concurrent() -> int:
    """EVOLVER_GPU_MAX_CONCURRENT: max candidates allowed to use the GPU simultaneously. 0 or unset
    (default) = no cap."""
    try:
        return int(os.environ.get("EVOLVER_GPU_MAX_CONCURRENT", "0") or 0)
    except ValueError:
        return 0


def _acquire_gpu_slot(wants_gpu: bool) -> bool:
    """Block until a GPU concurrency slot is free, or FAIL CLOSED if the bounded wait expires.

    Returns True when a slot is held (the caller MUST pass this to `_release_gpu_slot`); False
    when nothing is held — either because `wants_gpu` is False, the cap is off
    (`_gpu_max_concurrent() <= 0`, the default), or admission was refused after
    `_GPU_WAIT_MAX_S` of waiting. Callers MUST treat a False return from a GPU-wanting candidate
    under an active cap as a rejection (see `_exec_harness`) — unlike the memory governor there is
    no forced-admission fallback here; a candidate that cannot get a slot is NOT run."""
    if not wants_gpu:
        return False
    cap = _gpu_max_concurrent()
    if cap <= 0:
        return False
    global _GPU_INFLIGHT
    waited = 0.0
    while True:
        with _GPU_LOCK:
            if _GPU_INFLIGHT < cap:
                _GPU_INFLIGHT += 1
                return True
        if waited >= _GPU_WAIT_MAX_S:
            return False   # FAIL CLOSED: no force-admit, unlike the memory governor
        nap = min(0.5, _GPU_WAIT_MAX_S - waited)
        time.sleep(nap)
        waited += nap


def _release_gpu_slot(held: bool) -> None:
    if not held:
        return
    global _GPU_INFLIGHT
    with _GPU_LOCK:
        _GPU_INFLIGHT = max(0, _GPU_INFLIGHT - 1)


def _posix_rlimit_preexec():
    """A `preexec_fn` that caps the candidate child's memory to EVOLVER_MEM_LIMIT_GB on POSIX — the
    Linux equivalent of the Windows Job Object per-process cap. A runaway allocation then gets a clean
    MemoryError (candidate rejected) instead of thrashing the host into a freeze. Returns None when not
    applicable (Windows uses Job Objects; docker mode uses `--memory`; or the cap is unset). Default
    RLIMIT_AS (virtual address space); `EVOLVER_RLIMIT=data` switches to RLIMIT_DATA for torch/BLAS
    workloads that reserve large virtual ranges without committing them."""
    if os.name == "nt" or _docker_enabled():
        return None
    gb = _env_gb("EVOLVER_MEM_LIMIT_GB")
    if gb <= 0:
        return None
    nbytes = int(gb * (1 << 30))
    use_data = os.environ.get("EVOLVER_RLIMIT", "as").strip().lower() == "data"

    def _apply() -> None:
        try:
            import resource
            which = resource.RLIMIT_DATA if use_data else resource.RLIMIT_AS
            _, hard = resource.getrlimit(which)
            new_hard = nbytes if hard == resource.RLIM_INFINITY else min(nbytes, hard)
            resource.setrlimit(which, (nbytes, new_hard))
        except (ValueError, OSError, ImportError):
            pass   # fail-open: the governor + aggregate accounting remain the backstop
    return _apply


# Isolation mode. "docker" runs each candidate inside a hardened container; "subprocess" is the
# trusted, env-stripped + kill-tree path (tests, the offline `stub` demo, no-Docker hosts). The
# DEFAULT requires real isolation because candidate code is untrusted, LLM-generated, and runs in
# the same process as the harness — see _require_isolation().
_DEFAULT_SANDBOX = "docker"
_CONTAINER_RESULT = "/sandbox-out/result.json"  # where the harness writes its result inside docker
# Where the supervisor reads the result nonce inside docker (see `_maybe_docker`/`_exec_harness`):
# written to the HOST side of the /sandbox-out mount BEFORE `docker run`, never passed via `-e`, so
# it never sits in the container's PID 1 long-lived environ (readable via /proc/1/environ by anyone
# sharing that UID -- see the docstring on `_maybe_docker` for the full threat model).
_CONTAINER_NONCE_FILE = "/sandbox-out/.nonce"


def _sandbox_mode() -> str:
    return os.environ.get("EVOLVER_SANDBOX", _DEFAULT_SANDBOX).strip().lower()


def _docker_enabled() -> bool:
    return _sandbox_mode() == "docker"


_ISO_OK: set[tuple[str, str]] = set()   # (mode, image) pairs already verified in this process
_WARNED: set[str] = set()


def _warn_once(msg: str) -> None:
    if msg not in _WARNED:
        _WARNED.add(msg)
        print(f"[evolver] WARNING: {msg}", file=sys.stderr, flush=True)


def _docker_available(image: str) -> tuple[bool, str]:
    """(True, "") if the docker CLI runs and `image` exists locally; else (False, reason)."""
    try:
        r = subprocess.run(["docker", "image", "inspect", image],
                           capture_output=True, timeout=20)
    except (FileNotFoundError, OSError, subprocess.SubprocessError) as e:
        return False, f"docker not runnable ({e})"
    if r.returncode != 0:
        return False, f"image {image!r} not found"
    return True, ""


def _require_isolation() -> None:
    """Enforce the isolation policy before running untrusted candidate code.

    docker mode (default): verify the runtime + image, else raise SandboxUnavailable with how to
    fix it. subprocess mode: allowed, but warn once that candidates run WITHOUT isolation. The
    verdict is cached per (mode, image), so a later mode/image change re-verifies instead of riding
    an earlier OK (one in-process project/test must not weaken another's isolation)."""
    mode = _sandbox_mode()
    image = os.environ.get("EVOLVER_SANDBOX_IMAGE", "evolver-sandbox") if mode == "docker" else ""
    if (mode, image) in _ISO_OK:
        return
    if mode == "subprocess":
        _warn_once("EVOLVER_SANDBOX=subprocess: candidate code runs WITHOUT container "
                   "isolation (full filesystem + network access). Use only for trusted code.")
        _ISO_OK.add((mode, image))
        return
    if mode != "docker":
        raise SandboxUnavailable(f"unknown EVOLVER_SANDBOX={mode!r} (use 'docker' or 'subprocess')")
    ok, why = _docker_available(image)
    if not ok:
        raise SandboxUnavailable(
            f"container isolation is required but unavailable: {why}. Build the sandbox image "
            f"(`docker build -t {image} .`) and ensure Docker is running, or explicitly set "
            f"EVOLVER_SANDBOX=subprocess to run candidates WITHOUT isolation (unsafe for "
            f"untrusted, LLM-generated code).")
    _ISO_OK.add((mode, image))


# Canonical CONTAINER paths. Host paths (incl. Windows `C:\...`) must appear ONLY as `-v`
# mount *sources* — never as `-w`, PYTHONPATH, or a `--solution`/`--baseline` argument, or the
# container gets a path it can't resolve. The evolver source mounts at /src; the candidate's host
# dir at /work; the baseline's host dir at /baseline (or /work when it shares the candidate's dir).
_CONTAINER_SRC = "/src"
_CONTAINER_WORK = "/work"
_CONTAINER_BASELINE = "/baseline"
_CONTAINER_KERNELBENCH = "/kernelbench"  # a real KernelBench checkout (EVOLVER_KERNELBENCH_DIR) mounts here
_CONTAINER_CRUNCH = "/crunch"            # a real CrunchDAO data dir (EVOLVER_CRUNCH_DIR) mounts here
_CONTAINER_HF = "/hf"                    # a pre-fetched HF cache (HF_HOME) mounts here, read-only (offline)


def _host_basename(path: str) -> str:
    """File name of a host path, splitting on BOTH separators so a Windows `C:\\a\\b.py` resolves
    to `b.py` even when this code runs on Linux (and a POSIX `/a/b.py` resolves on Windows)."""
    return path.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]


def _host_dir(path: str) -> str:
    """Directory of a host file path, preserving the host's native separators (it is only ever
    used as a `-v` mount SOURCE, where docker wants the real host path)."""
    norm = path.replace("\\", "/").rstrip("/")
    head = norm.rsplit("/", 1)[0] if "/" in norm else "."
    # Restore backslashes if the original was a Windows-style path (so the -v source is verbatim).
    return head.replace("/", "\\") if ("\\" in path and "/" not in path) else head


def _rewrite_arg(cmd: list[str], flag: str, new_value: str) -> None:
    """In-place: set the value following `flag` in `cmd` to `new_value` (no-op if flag absent)."""
    for i in range(len(cmd) - 1):
        if cmd[i] == flag:
            cmd[i + 1] = new_value
            return


def _nvidia_gpu_present() -> bool:
    """True when this HOST has at least one NVIDIA GPU visible to ``nvidia-smi``.

    Fail-closed and cheap: ``nvidia-smi`` must be on PATH AND ``nvidia-smi -L`` must exit 0 and list
    >=1 ``GPU`` line. Any error/timeout/missing tool returns False (we simply don't request
    ``--gpus``). Factored out so it is trivially monkeypatchable in tests (no real GPU/Docker)."""
    if not shutil.which("nvidia-smi"):
        return False
    try:
        r = subprocess.run(["nvidia-smi", "-L"], capture_output=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return False
    if r.returncode != 0:
        return False
    return any(line.strip().startswith("GPU")
               for line in r.stdout.decode("utf-8", "replace").splitlines())


def _gpu_args() -> list[str]:
    """``docker run`` GPU flags from ``EVOLVER_SANDBOX_GPUS`` so torch/CUDA kernel candidates can
    use the GPU inside the container. Values:

      * unset / ``none`` (default) — never add ``--gpus``. Auto-adding it on a GPU host that lacks
        the NVIDIA Container Toolkit makes every ``docker run`` fail, so GPU is explicit opt-in.
      * ``auto``                   — add ``--gpus all`` ONLY when a GPU is auto-detected on the host.
      * ``all``                    — always ``--gpus all``.
      * any other value            — passed through verbatim as the ``--gpus`` argument (``device=0``).

    ``--gpus`` needs the host's NVIDIA Container Toolkit AND a CUDA-enabled image (the default slim
    image is CPU-only — see Dockerfile). GPU compute needs no network, so ``--network none`` and
    every other hardening flag stay on."""
    mode = os.environ.get("EVOLVER_SANDBOX_GPUS", "none").strip()
    low = mode.lower()
    if low in ("", "none"):
        return []
    if low == "auto":
        return ["--gpus", "all"] if _nvidia_gpu_present() else []
    if low == "all":
        return ["--gpus", "all"]
    return ["--gpus", mode]  # literal docker --gpus value (verbatim, e.g. "device=0")


# Optional real-task DATA DIRS: (host env var -> canonical container mount). When the var is set on
# the HOST we mount that dir READ-ONLY at the container path and repoint the container-side env var
# there, so the host path appears ONLY as the ``-v`` source (a bare ``-e VAR`` would leak an
# unresolvable host path into the container). KernelBench checkouts, CrunchDAO data, and a
# pre-fetched HF cache (used offline) all follow this shape.
_DATA_DIR_MOUNTS = (
    ("EVOLVER_KERNELBENCH_DIR", _CONTAINER_KERNELBENCH),
    ("EVOLVER_CRUNCH_DIR", _CONTAINER_CRUNCH),
    ("HF_HOME", _CONTAINER_HF),
)
# Scalar (non-path) data knobs forwarded verbatim when set: the Crunch row cap + the HF offline
# switches. These carry no host path, so they pass as plain ``-e VAR=value`` (no mount).
_DATA_SCALAR_ENVS = ("EVOLVER_CRUNCH_MAX_ROWS", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")


def _data_mount_args() -> list[str]:
    """``docker run`` args making the optional real-task data dirs usable inside the container.

    For each host-path data dir that is set (KernelBench / CrunchDAO / HF cache) mount it READ-ONLY
    at its canonical container path and repoint the container-side env var there; for each scalar
    data knob that is set, forward it verbatim. Unset vars contribute nothing (the bundled synthetic
    problems need no mounts)."""
    args: list[str] = []
    for env_var, mount in _DATA_DIR_MOUNTS:
        host = os.environ.get(env_var)
        if host:
            args += ["-v", f"{host}:{mount}:ro", "-e", f"{env_var}={mount}"]
    for env_var in _DATA_SCALAR_ENVS:
        val = os.environ.get(env_var)
        if val:
            args += ["-e", f"{env_var}={val}"]
    return args


def _docker_mem_limit() -> str:
    """Per-container hard memory cap for docker mode. Prefer the autosized per-candidate cap
    (EVOLVER_MEM_LIMIT_GB) so a container honors the SAME RAM budget as the subprocess Job-Object
    cap — workers * cap then stays inside the host's fraction budget and no single container grows
    unbounded. (A fixed 8g default here, while N workers ran, is exactly what let docker mode blow
    past RAM and hard-freeze the host.) Falls back to an explicit EVOLVER_SANDBOX_MEM, then 8g."""
    cap = _env_gb("EVOLVER_MEM_LIMIT_GB")
    if cap > 0:
        return f"{cap:g}g"
    return os.environ.get("EVOLVER_SANDBOX_MEM", "8g")


def _docker_cpu_limit() -> str | None:
    """Per-container hard CPU cap for docker mode (``--cpus``), or None to add no flag at all.

    Unset/0 (the default) adds nothing. Opt-in, unlike the memory cap above.

    `--cpus` rather than `--cpu-shares`: shares only throttle under contention, so on an otherwise
    idle host a candidate would still take every core. Setting it below EVOLVER_BLAS_THREADS will
    distort timings."""
    cap = _env_gb("EVOLVER_CPU_LIMIT")
    return f"{cap:g}" if cap > 0 else None


_NONCE_FILENAME = ".nonce"  # host-side file name under res_dir; container sees it at _CONTAINER_NONCE_FILE


def _write_nonce_file(res_dir: str, nonce: str) -> None:
    """Write the result nonce to a file under `res_dir` (the host side of the /sandbox-out mount),
    called by `_exec_harness` BEFORE `docker run` executes, instead of passing the nonce via `-e`
    (see `_maybe_docker`'s docstring for why: a `docker run -e` value is readable for the
    container's whole lifetime via /proc/1/environ). Restrictive permissions (owner read/write
    only) limit exposure on hosts where other local users share the filesystem; the primary
    protection is structural (the value is never placed in any long-lived process environment),
    not the file mode. `res_dir` is a real, already-existing directory at the call site (created by
    `tempfile.mkdtemp` in `_exec_harness` just before this is called) and is deleted by that same
    caller once the harness run completes, so this file does not outlive the run even if the
    supervisor's own read-and-unlink (see `_harness.py main()`) is somehow skipped."""
    path = os.path.join(res_dir, _NONCE_FILENAME)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.write(fd, nonce.encode("utf-8"))
    finally:
        os.close(fd)


def _maybe_docker(cmd: list[str], cwd: str, res_dir: str, nonce: str, *,
                  solution_host: str, baseline_host: str | None = None) -> list[str]:
    """Wrap the harness command to run inside a hardened container when isolation is on.

    The container gets `--network none`, dropped capabilities, no-new-privileges, a read-only
    root + tmpfs `/tmp`, memory + pid caps, the evolver source and the candidate dir mounted
    READ-ONLY, and ONE small writable mount (`res_dir` -> /sandbox-out) for the authenticated
    result file. The result nonce authenticates the harness's verdict (the candidate never sees
    it, so it cannot author an accepted verdict) but is deliberately NOT passed via `-e`: a
    `docker run -e` value lands in the container's PID 1 (the supervisor) long-lived `os.environ`
    for the WHOLE container lifetime, readable via `/proc/1/environ` by anyone sharing that UID
    (there is no Dockerfile `USER` separation by default). Instead the CALLER (`_exec_harness`)
    writes the nonce to a file inside `res_dir` (the host side of the /sandbox-out mount) before
    this function ever runs `docker run`, and the supervisor (`_harness.py main()`) reads and
    unlinks that file as its very first action -- so the nonce never sits in any process's
    long-lived environment at all, sidestepping the /proc/1/environ exposure regardless of UID
    configuration.

    Path handling: HOST paths appear ONLY on the left of `-v`. The candidate's host dir mounts at
    /work and `--solution` is rewritten to `/work/<name>`; the baseline's host dir mounts at
    /baseline and `--baseline` is rewritten to `/baseline/<name>` — unless baseline and candidate
    share a dir, in which case ONE /work mount is emitted and `--baseline` points under /work too.
    In subprocess mode the command is returned unchanged (host paths are correct there).
    """
    if not _docker_enabled():
        return cmd
    cmd = list(cmd)  # rewrite a copy; never mutate the caller's list
    # The harness command starts with the HOST interpreter (sys.executable) — e.g. a Windows
    # `...\.venv\Scripts\python.exe`, which does not exist inside the Linux container. Run the
    # container's own `python` (on PATH). The inner two-process spawn is unaffected: inside the
    # container `sys.executable` already resolves to the container's python.
    if cmd and (cmd[0].endswith(("python", "python.exe", "python3", "python3.exe"))
                or "python" in os.path.basename(cmd[0]).lower()):
        cmd[0] = "python"

    sol_dir = _host_dir(solution_host)
    # candidate dir -> /work, --solution -> /work/<name>
    mounts = ["-v", f"{sol_dir}:{_CONTAINER_WORK}:ro"]
    _rewrite_arg(cmd, "--solution", f"{_CONTAINER_WORK}/{_host_basename(solution_host)}")

    if baseline_host is not None:
        base_dir = _host_dir(baseline_host)
        if base_dir == sol_dir:  # shared dir: single mount, baseline also under /work
            _rewrite_arg(cmd, "--baseline", f"{_CONTAINER_WORK}/{_host_basename(baseline_host)}")
        else:
            mounts += ["-v", f"{base_dir}:{_CONTAINER_BASELINE}:ro"]
            _rewrite_arg(cmd, "--baseline",
                         f"{_CONTAINER_BASELINE}/{_host_basename(baseline_host)}")

    image = os.environ.get("EVOLVER_SANDBOX_IMAGE", "evolver-sandbox")
    docker = ["docker", "run", "--rm", "--network", "none",
              "--memory", _docker_mem_limit(), "--pids-limit", "512",
              "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
              "--read-only", "--tmpfs", "/tmp:rw,size=512m",
              "-v", f"{_SRC}:{_CONTAINER_SRC}:ro", *mounts,
              "-v", f"{res_dir}:/sandbox-out:rw", "-w", _CONTAINER_WORK,
              "-e", "PYTHONDONTWRITEBYTECODE=1",
              "-e", f"PYTHONPATH={_CONTAINER_SRC}", "-e", "EVOLVER_DEVICE",
              "-e", f"EVOLVER_RESULT_FILE={_CONTAINER_RESULT}"]
    # Bare `-e NAME` copies the value from the docker client's environment (_clean_env) and is a
    # no-op when unset. Without these the container times kernels on every core.
    for var in (*_THREAD_ENVS, *_TIMING_ENVS):
        docker += ["-e", var]
    if os.environ.get("EVOLVER_SANDBOX_USER"):
        docker += ["--user", os.environ["EVOLVER_SANDBOX_USER"]]
    cpu_limit = _docker_cpu_limit()
    if cpu_limit is not None:
        docker += ["--cpus", cpu_limit]
    docker += _data_mount_args()          # mount real KernelBench/Crunch/HF data dirs RO + scalar knobs
    docker += _gpu_args()                 # opt-in --gpus (EVOLVER_SANDBOX_GPUS); GPU needs no network
    return docker + image.split() + cmd  # image may be "img extra args"; usually just "img"


def _read_authenticated_result(path: str, nonce: str) -> dict | None:
    """Return the harness's result ONLY if the file carries our per-run nonce; else None.

    This is the anti-forgery gate: candidate code cannot produce a file with the right nonce
    (it is scrubbed from the environment before any candidate code runs), so a fabricated
    stdout verdict or a self-written result file is rejected."""
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict) or data.get("_nonce") != nonce:
        return None
    data.pop("_nonce", None)
    return data


def _exec_harness(cmd: list[str], cwd: str, timeout_s: int, *,
                  solution_host: str, baseline_host: str | None = None) -> dict:
    """Run a harness subprocess and return ONLY the result it authenticated with our per-run
    nonce. stdout is NOT trusted for the verdict (a candidate can print anything): we require a
    clean exit AND a nonce-stamped result file the harness wrote. Timeouts fail closed. GPU
    admission also fails closed: a candidate that wants the GPU but cannot get a concurrency slot
    within the bounded wait is rejected here, before `subprocess.Popen` ever runs it.

    `solution_host`/`baseline_host` are the HOST paths of the candidate (and, in compare mode,
    the baseline) file. In docker mode `_maybe_docker` mounts their dirs and rewrites the in-cmd
    `--solution`/`--baseline` args to container paths; in subprocess mode the host paths stand."""
    _require_isolation()  # refuse to run untrusted code without isolation (or warn in subprocess mode)
    nonce = secrets.token_hex(16)
    res_dir = tempfile.mkdtemp(prefix="evolver_res_")
    host_res = os.path.join(res_dir, "result.json")
    if _docker_enabled():
        # Before `docker run`, and never via `-e`; see _maybe_docker.
        _write_nonce_file(res_dir, nonce)
    cmd = _maybe_docker(cmd, cwd, res_dir, nonce,
                        solution_host=solution_host, baseline_host=baseline_host)
    env = _clean_env()
    if not _docker_enabled():  # docker gets the path via -e and the nonce via the file above
        env["EVOLVER_RESULT_FILE"] = host_res
        env["EVOLVER_RESULT_NONCE"] = nonce
    t0 = time.monotonic()
    kwargs: dict = {"stdout": subprocess.PIPE, "stderr": subprocess.PIPE, "env": env, "cwd": cwd}
    if os.name == "nt":
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        kwargs["start_new_session"] = True
        pre = _posix_rlimit_preexec()       # per-candidate memory cap on POSIX (≈ the Windows Job cap)
        if pre is not None:
            kwargs["preexec_fn"] = pre
    reserved = _acquire_mem_slot()  # host-freeze governor: wait for whole-system RAM headroom
    gpu_held = False
    try:
        wants_gpu = bool(_gpu_args())  # same signal `_maybe_docker` uses to decide `--gpus`
        gpu_held = _acquire_gpu_slot(wants_gpu)
        if wants_gpu and not gpu_held:
            # FAIL CLOSED: the concurrency cap is full and the bounded wait expired — reject the
            # candidate rather than force-admit it onto an already-saturated GPU (unlike the
            # memory governor, there is no staggered-fallback path here; see _acquire_gpu_slot).
            return {"ok": False,
                    "error": f"GPU concurrency cap reached (EVOLVER_GPU_MAX_CONCURRENT="
                             f"{_gpu_max_concurrent()}); candidate rejected after "
                             f"{_GPU_WAIT_MAX_S:g}s wait",
                    "elapsed_s": time.monotonic() - t0}
        try:
            p = subprocess.Popen(cmd, **kwargs)
        except FileNotFoundError as e:
            return {"ok": False, "error": f"spawn failed: {e}"}
        _apply_mem_limit(p.pid)  # cap committed memory so a runaway candidate can't freeze the host
        timed_out = False
        try:
            _, err_b = p.communicate(timeout=timeout_s)
            rc = p.returncode
        except subprocess.TimeoutExpired:
            timed_out = True
            _kill_tree(p)
            try:
                _, err_b = p.communicate(timeout=5)
            except Exception:
                err_b = b""
            rc = -9
        err = err_b.decode("utf-8", "replace")
        if timed_out:  # fail CLOSED — never trust a partial result from a killed run
            return {"ok": False, "error": f"timeout after {timeout_s}s (tree killed)", "rc": rc,
                    "elapsed_s": time.monotonic() - t0}
        payload = _read_authenticated_result(host_res, nonce)
        if payload is None or rc != 0:
            return {"ok": False, "error": f"no authenticated result (rc={rc}): {err[:400]}",
                    "rc": rc, "stderr": err[:400], "elapsed_s": time.monotonic() - t0}
        payload["elapsed_s"] = time.monotonic() - t0
        return payload
    finally:
        _release_gpu_slot(gpu_held)
        _release_mem_slot(reserved)
        shutil.rmtree(res_dir, ignore_errors=True)


def run_harness(solution_path: str, task_id: str, *, seed: int, reps: int,
                mode: str = "both", timeout_s: int = 120, screen_moons: int = 0) -> dict:
    """Bench/check a single solution. Returns parsed JSON measurements (ok:False on failure).
    screen_moons>0 restricts a crunch_model run to the first N moons (a cheap correctness
    pre-screen); 0 (default) uses the full data — every non-screen caller is unchanged."""
    cmd = [sys.executable, "-m", "evolver.tasks._harness",
           "--solution", solution_path, "--task", task_id,
           "--seed", str(seed), "--reps", str(reps), "--mode", mode,
           "--screen-moons", str(int(screen_moons))]
    return _exec_harness(cmd, str(Path(solution_path).parent), timeout_s,
                         solution_host=solution_path)


def run_compare(baseline_path: str, solution_path: str, task_id: str, *, seed: int,
                reps: int, timeout_s: int = 180) -> dict:
    """PAIRED timing of baseline vs candidate in ONE process (correct relative speedup),
    plus the candidate's correctness. Returns baseline_durations_ms + candidate_durations_ms.
    """
    cmd = [sys.executable, "-m", "evolver.tasks._harness",
           "--baseline", baseline_path, "--solution", solution_path, "--task", task_id,
           "--seed", str(seed), "--reps", str(reps), "--mode", "compare"]
    return _exec_harness(cmd, str(Path(solution_path).parent), timeout_s,
                         solution_host=solution_path, baseline_host=baseline_path)
