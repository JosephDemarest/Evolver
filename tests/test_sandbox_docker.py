"""Docker command-builder: candidate code only ever sees CANONICAL container paths.

Host paths (Windows ``C:\\...`` included) must appear ONLY as ``-v`` mount *sources*,
never as ``-w``, ``PYTHONPATH``, or as a ``--solution``/``--baseline`` argument — otherwise
the container gets a host path it cannot resolve and compare-mode silently breaks (the
baseline file lives in a different host dir than the candidate and was never mounted).

The KEY regression guard here is a UNIT test that needs NO Docker: it calls the docker
command-builder seam directly and asserts the rewrite. The integration test that actually
runs a container is skipped unless Docker + the ``evolver-sandbox`` image are present.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import textwrap

import pytest

from evolver import sandbox

# NOTE: derive the expected host dir of a WINDOWS test path via `sandbox._host_dir` (the exact
# function the code uses), NOT `pathlib.Path(...).parent` — the latter is platform-dependent
# (`WindowsPath` on Windows vs `PosixPath` on the Linux CI runner, where a `C:\...` path has no
# parent), which silently passed on Windows and failed on Linux.


def _has_pair(args, a, b) -> bool:
    return any(args[i] == a and args[i + 1] == b for i in range(len(args) - 1))


def _arg_value(args, flag):
    """Return the value following ``flag`` in the arg list (or None)."""
    for i in range(len(args) - 1):
        if args[i] == flag:
            return args[i + 1]
    return None


def _split_mount(spec: str) -> tuple[str, str, str]:
    """Parse a docker ``-v src:dst[:opts]`` spec into (src, dst, opts), drive-letter aware so a
    Windows source like ``C:\\a:/work:ro`` splits to (``C:\\a``, ``/work``, ``ro``) — docker itself
    special-cases the ``X:`` drive prefix the same way."""
    s = spec
    # A leading Windows drive letter (``C:``) is part of the source, not a field separator.
    drive = ""
    if len(s) >= 2 and s[1] == ":" and s[0].isalpha():
        drive, s = s[:2], s[2:]
    parts = s.split(":")
    src = drive + parts[0]
    dst = parts[1] if len(parts) > 1 else ""
    opts = parts[2] if len(parts) > 2 else ""
    return src, dst, opts


def _v_sources(args) -> list[str]:
    """The host-side source of every ``-v src:dst:opts`` mount."""
    srcs = []
    for i in range(len(args) - 1):
        if args[i] == "-v":
            srcs.append(_split_mount(args[i + 1])[0])
    return srcs


# Windows-style and POSIX host dirs for the candidate / baseline. Using a Windows drive
# path here is the whole point: it must NEVER leak into a container-side position.
WIN_SOL = r"C:\work\Evolver\runs\gen1\cand\solution.py"
WIN_BASE = r"C:\work\Evolver\runs\gen1\base\solution.py"


def test_docker_uses_canonical_container_paths(monkeypatch):
    """The unit regression guard: -w /work, PYTHONPATH=/src, and --solution/--baseline
    rewritten to /work//baseline; no host path in any container-side position."""
    monkeypatch.setenv("EVOLVER_SANDBOX", "docker")
    sol_dir = sandbox._host_dir(WIN_SOL)
    base_dir = sandbox._host_dir(WIN_BASE)
    cmd = ["python", "-m", "evolver.tasks._harness",
           "--baseline", WIN_BASE, "--solution", WIN_SOL,
           "--task", "t", "--mode", "compare"]
    args = sandbox._maybe_docker(cmd, sol_dir, "/tmp/res", "NONCE",
                                 solution_host=WIN_SOL, baseline_host=WIN_BASE)

    assert args[0] == "docker"
    # working dir + import path are CONTAINER paths
    assert _has_pair(args, "-w", "/work")
    assert "PYTHONPATH=/src" in args
    # solution/baseline args rewritten to container paths
    assert _arg_value(args, "--solution") == "/work/solution.py"
    assert _arg_value(args, "--baseline") == "/baseline/solution.py"
    # the canonical mounts are present, host dir ONLY on the left of -v
    assert f"{sandbox._SRC}:/src:ro" in args
    assert f"{sol_dir}:/work:ro" in args
    assert f"{base_dir}:/baseline:ro" in args
    assert "/tmp/res:/sandbox-out:rw" in args
    # the result PATH reaches the container via -e (it is not a secret); the NONCE does NOT --
    # see test_docker_nonce_never_passed_via_env below (a regression guard for the fix that moved
    # the nonce from `-e` to a file under the /sandbox-out mount, closing the /proc/1/environ
    # exposure described in the companion audit doc).
    assert f"EVOLVER_RESULT_FILE={sandbox._CONTAINER_RESULT}" in args
    assert not any(tok.startswith("EVOLVER_RESULT_NONCE") for tok in args)


# ---- the result nonce never travels via `docker run -e` ----------------------------------------
# A `-e` value sits in PID 1's environment for the container's lifetime, readable via /proc/1/environ.
# The nonce goes through a file on the /sandbox-out mount that the supervisor unlinks first thing.

def test_docker_nonce_never_passed_via_env(monkeypatch):
    """Environment-independent regression guard (needs no Docker daemon): the constructed `docker
    run` argv must not carry EVOLVER_RESULT_NONCE in ANY `-e` flag, regardless of what nonce value
    is requested -- it must never appear as a bare token, an `-e NAME` token, or an `-e NAME=value`
    token anywhere in the built command."""
    monkeypatch.setenv("EVOLVER_SANDBOX", "docker")
    cmd = ["python", "-m", "evolver.tasks._harness", "--solution", WIN_SOL, "--task", "t"]
    args = sandbox._maybe_docker(cmd, sandbox._host_dir(WIN_SOL), "/tmp/res",
                                 "super-secret-nonce-value", solution_host=WIN_SOL)

    assert not any("EVOLVER_RESULT_NONCE" in tok for tok in args), (
        f"the nonce must never appear in the docker run argv at all: {args}")
    assert not any("super-secret-nonce-value" in tok for tok in args), (
        f"the nonce VALUE must never appear in the docker run argv at all: {args}")
    # the result FILE path is still forwarded via -e -- only the nonce moved, not the path (a path
    # is not a secret, and the supervisor still needs to know where to write the result)
    assert f"EVOLVER_RESULT_FILE={sandbox._CONTAINER_RESULT}" in args


def test_write_nonce_file_creates_restricted_file(tmp_path):
    """Unit test for the new host-side write: `_write_nonce_file` creates a file under `res_dir`
    holding exactly the nonce value, and (on POSIX, where os.chmod bits are meaningful) restricts
    it to owner read/write only. This is the file the supervisor (`_harness.py main()`) is expected
    to read-and-unlink as its first action inside the container."""
    res_dir = str(tmp_path)
    sandbox._write_nonce_file(res_dir, "abc123nonce")

    nonce_path = os.path.join(res_dir, sandbox._NONCE_FILENAME)
    assert os.path.isfile(nonce_path)
    with open(nonce_path, encoding="utf-8") as fh:
        assert fh.read() == "abc123nonce"
    if os.name != "nt":  # POSIX file-mode bits aren't meaningful on Windows via os.stat
        mode = os.stat(nonce_path).st_mode & 0o777
        assert mode == 0o600, f"expected owner-only rw (0o600), got {oct(mode)}"


def test_exec_harness_writes_and_names_nonce_file_before_docker_run(monkeypatch, tmp_path):
    """`_exec_harness` (the real call site, not a hand-rolled test of `_maybe_docker` alone) must
    write the nonce file into the SAME `res_dir` it mounts at /sandbox-out, before constructing the
    docker argv -- i.e. by the time `_maybe_docker` returns, the file the container will see at
    `sandbox._CONTAINER_NONCE_FILE` already exists on the host side of that mount. This is verified
    without actually invoking docker: `subprocess.Popen` is monkeypatched to capture res_dir's
    on-disk state at call time and then raise, so `_exec_harness` returns its own error dict rather
    than trying to run anything for real."""
    monkeypatch.setenv("EVOLVER_SANDBOX", "docker")
    monkeypatch.setattr(sandbox, "_require_isolation", lambda: None)  # skip the real docker-image check

    seen: dict = {}

    def _fake_popen(cmd, **kwargs):
        # At this point _exec_harness has already: made res_dir, written the nonce file, and built
        # the docker argv via _maybe_docker -- the nonce has to be in place first. Use
        # _split_mount (drive-letter aware), NOT a naive tok.split(":")[0]: a Windows res_dir like
        # "D:\tmp\evolver_res_xyz" contains a colon after the drive letter, so a naive
        # split would wrongly yield "C" instead of the real path.
        res_mount = next(_split_mount(tok)[0] for tok in cmd if tok.endswith(":/sandbox-out:rw"))
        seen["nonce_file"] = os.path.join(res_mount, sandbox._NONCE_FILENAME)
        seen["nonce_file_exists_at_popen_time"] = os.path.isfile(seen["nonce_file"])
        raise FileNotFoundError("intentionally not actually running docker")

    monkeypatch.setattr(sandbox.subprocess, "Popen", _fake_popen)

    sol = tmp_path / "solution.py"
    sol.write_text("def run(x):\n    return x\n", encoding="utf-8")
    result = sandbox.run_harness(str(sol), "example_vecops", seed=0, reps=1)

    assert result["ok"] is False and "spawn failed" in result["error"]  # the intentional short-circuit
    assert seen.get("nonce_file_exists_at_popen_time") is True
    # res_dir (and therefore the nonce file) is cleaned up by _exec_harness's own `finally` block
    assert not os.path.exists(seen["nonce_file"])


def test_harness_container_nonce_path_matches_sandbox_constant():
    """The two independent constants -- `sandbox._CONTAINER_NONCE_FILE` (the container-side path
    the HOST-side code documents/expects) and `_harness._DOCKER_NONCE_FILE` (the literal the
    IN-CONTAINER supervisor actually reads) -- must name the exact same path. They are deliberately
    two separate literals, not a shared import (see `_harness.py`'s comment on `_DOCKER_NONCE_FILE`
    for why: the harness module runs standalone inside the sandbox and does not import `sandbox.py`
    at all), so nothing else would catch the two drifting apart if one were edited without the
    other."""
    from evolver.tasks._harness import _DOCKER_NONCE_FILE
    assert _DOCKER_NONCE_FILE == sandbox._CONTAINER_NONCE_FILE


def test_supervisor_reads_and_unlinks_nonce_file_as_first_action(tmp_path, monkeypatch):
    """Directly exercises `_harness._read_docker_nonce`, the function `main()` calls as its very
    first action in docker mode: given a nonce file at the (monkeypatched, so the test needs no
    real /sandbox-out mount) container path, it must return the exact nonce content AND unlink the
    file -- so the file does not survive past the supervisor's first action, closing the window in
    which any other process could read it a second time."""
    from evolver.tasks import _harness

    nonce_file = tmp_path / "nonce-under-test"
    monkeypatch.setattr(_harness, "_DOCKER_NONCE_FILE", str(nonce_file))

    nonce_file.write_text("the-real-nonce-value", encoding="utf-8")
    result = _harness._read_docker_nonce()

    assert result == "the-real-nonce-value"
    assert not nonce_file.exists(), "the nonce file must be unlinked after being read"


def test_supervisor_nonce_read_returns_none_when_absent(tmp_path, monkeypatch):
    """Subprocess mode (and any docker-mode race where the file is already gone) must not raise --
    `_read_docker_nonce` returns None so `main()` falls back to the EVOLVER_RESULT_NONCE
    environment variable exactly as before this fix."""
    from evolver.tasks import _harness

    monkeypatch.setattr(_harness, "_DOCKER_NONCE_FILE", str(tmp_path / "does-not-exist"))
    assert _harness._read_docker_nonce() is None


def test_docker_no_host_path_in_container_position(monkeypatch):
    """Host/Windows paths may appear ONLY as -v sources — never as -w, PYTHONPATH, or
    a container-side --solution/--baseline value."""
    monkeypatch.setenv("EVOLVER_SANDBOX", "docker")
    sol_dir = sandbox._host_dir(WIN_SOL)
    base_dir = sandbox._host_dir(WIN_BASE)
    cmd = ["python", "-m", "evolver.tasks._harness",
           "--baseline", WIN_BASE, "--solution", WIN_SOL, "--task", "t", "--mode", "compare"]
    args = sandbox._maybe_docker(cmd, sol_dir, "/tmp/res", "n",
                                 solution_host=WIN_SOL, baseline_host=WIN_BASE)

    host_paths = {WIN_SOL, WIN_BASE, sol_dir, base_dir, sandbox._SRC}
    sources = _v_sources(args)

    # The container-side positions are ALL canonical /-paths, never host paths.
    assert _arg_value(args, "-w") == "/work"
    assert _arg_value(args, "--solution") == "/work/solution.py"
    assert _arg_value(args, "--baseline") == "/baseline/solution.py"

    # Collect the indices that are legitimately host-path-bearing: the value right after each -v.
    v_value_idx = {i + 1 for i in range(len(args) - 1) if args[i] == "-v"}
    for idx, tok in enumerate(args):
        if idx in v_value_idx:
            continue  # the -v source is allowed (and only) here
        # No bare host path may appear anywhere else, and a Windows drive prefix is a red flag.
        assert tok not in host_paths, f"host path {tok!r} appears outside a -v mount source"
        if tok.startswith("PYTHONPATH="):
            assert tok == "PYTHONPATH=/src"

    # but each host dir DID get mounted as a -v source
    assert sol_dir in sources
    assert base_dir in sources
    assert sandbox._SRC in sources


def test_docker_shared_dir_single_mount(monkeypatch):
    """When baseline and candidate live in the SAME host dir, emit ONE mount (/work) and
    point --baseline at /work too — not a duplicate -v for the same source."""
    monkeypatch.setenv("EVOLVER_SANDBOX", "docker")
    shared = r"C:\work\Evolver\runs\gen1"
    sol = shared + r"\solution.py"
    base = shared + r"\baseline.py"
    cmd = ["python", "-m", "evolver.tasks._harness",
           "--baseline", base, "--solution", sol, "--task", "t", "--mode", "compare"]
    args = sandbox._maybe_docker(cmd, shared, "/tmp/res", "n",
                                 solution_host=sol, baseline_host=base)

    # one shared mount, both files under /work
    assert f"{shared}:/work:ro" in args
    assert _arg_value(args, "--solution") == "/work/solution.py"
    assert _arg_value(args, "--baseline") == "/work/baseline.py"
    # no /baseline mount when the dir is shared
    assert not any(tok.endswith(":/baseline:ro") for tok in args)
    # the shared host dir is mounted exactly once
    assert _v_sources(args).count(shared) == 1


def test_docker_single_solution_no_baseline(monkeypatch):
    """run_harness path: only --solution; mount /work + /src, rewrite --solution, no /baseline."""
    monkeypatch.setenv("EVOLVER_SANDBOX", "docker")
    sol_dir = sandbox._host_dir(WIN_SOL)
    cmd = ["python", "-m", "evolver.tasks._harness", "--solution", WIN_SOL, "--task", "t"]
    args = sandbox._maybe_docker(cmd, sol_dir, "/tmp/res", "n", solution_host=WIN_SOL)

    assert _arg_value(args, "--solution") == "/work/solution.py"
    assert _has_pair(args, "-w", "/work")
    assert f"{sol_dir}:/work:ro" in args
    assert _arg_value(args, "--baseline") is None
    assert not any(tok.endswith(":/baseline:ro") for tok in args)


def test_docker_hardening_flags_preserved(monkeypatch):
    """The container lockdown flags must survive the path refactor."""
    monkeypatch.setenv("EVOLVER_SANDBOX", "docker")
    sol_dir = sandbox._host_dir(WIN_SOL)
    cmd = ["python", "-m", "evolver.tasks._harness", "--solution", WIN_SOL, "--task", "t"]
    args = sandbox._maybe_docker(cmd, sol_dir, "/tmp/res", "n", solution_host=WIN_SOL)

    assert args[0] == "docker"
    assert _has_pair(args, "--network", "none")
    assert _has_pair(args, "--cap-drop", "ALL")
    assert _has_pair(args, "--security-opt", "no-new-privileges")
    assert "--read-only" in args
    assert "--rm" in args
    assert any(tok.startswith("/tmp:") for tok in args)  # tmpfs /tmp


def test_docker_noop_in_subprocess_mode(monkeypatch):
    """Subprocess mode keeps HOST paths untouched (no rewrite, no docker wrapper)."""
    monkeypatch.setenv("EVOLVER_SANDBOX", "subprocess")
    cmd = ["python", "-m", "evolver.tasks._harness", "--solution", WIN_SOL]
    assert sandbox._maybe_docker(cmd, "/p", "/tmp/res", "n", solution_host=WIN_SOL) == cmd


# ---- integration: actually run a container (skips cleanly in the dev worktree) ----

def _docker_image_ready() -> bool:
    if shutil.which("docker") is None:
        return False
    try:
        r = subprocess.run(["docker", "image", "inspect", "evolver-sandbox"],
                           capture_output=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return False
    return r.returncode == 0


_SUM_SOLUTION = textwrap.dedent(
    """
    import numpy as np
    def run(X):
        return np.sum(X, axis=1)
    """
)


@pytest.mark.skipif(not _docker_image_ready(),
                    reason="docker + evolver-sandbox image not available")
def test_docker_compare_reads_baseline(tmp_path):
    """End-to-end compare in docker mode with baseline and candidate in DIFFERENT dirs.

    This is the real proof that the baseline dir is mounted: pre-refactor the baseline lived
    in a dir that was never mounted, so the harness could not load it inside the container.
    """
    monkey_env = dict(os.environ)
    os.environ["EVOLVER_SANDBOX"] = "docker"
    try:
        cand_dir = tmp_path / "cand"
        base_dir = tmp_path / "base"
        cand_dir.mkdir()
        base_dir.mkdir()
        cand = cand_dir / "solution.py"
        base = base_dir / "solution.py"
        cand.write_text(_SUM_SOLUTION, encoding="utf-8")
        base.write_text(_SUM_SOLUTION, encoding="utf-8")

        res = sandbox.run_compare(str(base), str(cand), "example_vecops",
                                  seed=0, reps=3, timeout_s=180)
    finally:
        os.environ.clear()
        os.environ.update(monkey_env)

    assert res.get("ok") is not False, res
    # both baseline and candidate timings came back -> the baseline file was reachable
    assert res.get("baseline_durations_ms"), res
    assert res.get("candidate_durations_ms"), res


@pytest.mark.skipif(not _docker_image_ready(),
                    reason="docker + evolver-sandbox image not available")
def test_docker_proc1_environ_has_no_nonce(tmp_path):
    """Inside an ACTUAL running container, /proc/1/environ (PID 1 == the
    supervisor process docker starts) must not contain EVOLVER_RESULT_NONCE. Starts a real container
    from the argv `_maybe_docker` builds, with a benign long-running command as PID 1, and reads
    /proc/1/environ through `docker exec`."""
    res_dir = str(tmp_path)
    nonce = "definitely-should-not-leak-into-environ"
    sandbox._write_nonce_file(res_dir, nonce)  # exercises the real host-side write, as _exec_harness does

    # Build the REAL hardened docker argv via the code under test, then swap only the trailing
    # command (normally the harness invocation) for a long-running benign sleep, and run detached
    # (-d) so the container stays up long enough for `docker exec` to probe it. Everything up to
    # and including the -e flags is exactly what a real candidate run would get.
    cmd = ["python", "-m", "evolver.tasks._harness", "--solution", "/work/solution.py", "--task", "t"]
    (tmp_path / "solution.py").write_text("def run(x):\n    return x\n", encoding="utf-8")
    args = sandbox._maybe_docker(cmd, str(tmp_path), res_dir, nonce, solution_host=str(tmp_path / "solution.py"))
    assert args[0:2] == ["docker", "run"]
    # Replace the harness tail (image + harness invocation) with the image + a benign long-running
    # command (PID 1 inside the container), and run detached instead of --rm-and-wait so we get a
    # window to `docker exec` into it. The harness cmd's rewritten interpreter is a bare "python"
    # (see sandbox._maybe_docker: cmd[0] is rewritten to the container's own python), and it is the
    # ONLY standalone "python" token in the whole argv -- every other occurrence is part of a longer
    # token (e.g. "PYTHONPATH=/src", the image name) -- so locating it splits flags from the tail.
    py_idx = args.index("python")
    image = args[py_idx - 1]                       # the token immediately before the harness cmd
    docker_flags = [a for a in args[:py_idx - 1] if a != "--rm"]  # drop --rm; keep it alive to exec into
    assert docker_flags[0:2] == ["docker", "run"]
    docker_flags.insert(2, "-d")                    # docker run -d ... (flag belongs to `run`, not `docker`)
    long_running = docker_flags + [image, "sleep", "30"]

    container_id = None
    try:
        r = subprocess.run(long_running, capture_output=True, timeout=60, text=True)
        assert r.returncode == 0, f"docker run -d failed: {r.stderr}"
        container_id = r.stdout.strip()
        assert container_id, f"no container id from: {long_running}"

        # The real probe: read PID 1's environ from INSIDE the running container.
        r = subprocess.run(["docker", "exec", container_id, "cat", "/proc/1/environ"],
                           capture_output=True, timeout=20)
        assert r.returncode == 0, f"docker exec failed: {r.stderr!r}"
        environ_blob = r.stdout  # NUL-separated KEY=VALUE entries, per /proc/<pid>/environ format
        assert b"EVOLVER_RESULT_NONCE" not in environ_blob, (
            "the nonce must not appear in PID 1's /proc/environ at all -- "
            f"got: {environ_blob!r}")
        assert nonce.encode() not in environ_blob, (
            "the nonce VALUE must not appear in PID 1's /proc/environ at all")
    finally:
        if container_id:
            subprocess.run(["docker", "rm", "-f", container_id], capture_output=True, timeout=30)


# ---- GPU passthrough (EVOLVER_SANDBOX_GPUS) + KernelBench mount: arg-builder unit tests ----


def _docker_args(monkeypatch, *, cwd="/p/runs/1"):
    """Build the docker argv for a single-solution harness command in docker mode."""
    monkeypatch.setenv("EVOLVER_SANDBOX", "docker")
    sol = f"{cwd}/solution.py"
    cmd = ["python", "-m", "evolver.tasks._harness", "--solution", sol, "--task", "t"]
    return sandbox._maybe_docker(cmd, cwd, "/tmp/res", "n", solution_host=sol)


def test_gpu_unset_and_none_omit_gpus(monkeypatch):
    """Safe default: no --gpus unless explicitly asked (auto-adding it breaks a GPU host without
    the NVIDIA Container Toolkit), preserving the prior unset==no-GPU behavior."""
    monkeypatch.delenv("EVOLVER_SANDBOX_GPUS", raising=False)
    assert "--gpus" not in _docker_args(monkeypatch)
    monkeypatch.setenv("EVOLVER_SANDBOX_GPUS", "none")
    assert "--gpus" not in _docker_args(monkeypatch)


def test_gpu_all_and_literal_value(monkeypatch):
    monkeypatch.setenv("EVOLVER_SANDBOX_GPUS", "all")
    assert _has_pair(_docker_args(monkeypatch), "--gpus", "all")
    monkeypatch.setenv("EVOLVER_SANDBOX_GPUS", "device=0")
    assert _has_pair(_docker_args(monkeypatch), "--gpus", "device=0")


def test_gpu_auto_follows_detection(monkeypatch):
    monkeypatch.setenv("EVOLVER_SANDBOX_GPUS", "auto")
    monkeypatch.setattr(sandbox, "_nvidia_gpu_present", lambda: True)
    assert _has_pair(_docker_args(monkeypatch), "--gpus", "all")
    monkeypatch.setattr(sandbox, "_nvidia_gpu_present", lambda: False)
    assert "--gpus" not in _docker_args(monkeypatch)


def test_kernelbench_dir_mounted_and_remapped(monkeypatch, tmp_path):
    """A real KernelBench checkout mounts RO at /kernelbench; the host path appears ONLY as the
    -v source, and the container-side env points at /kernelbench (no leaked host path)."""
    hostdir = str(tmp_path)
    monkeypatch.setenv("EVOLVER_KERNELBENCH_DIR", hostdir)
    args = _docker_args(monkeypatch)
    assert _has_pair(args, "-v", f"{hostdir}:/kernelbench:ro")
    assert _has_pair(args, "-e", "EVOLVER_KERNELBENCH_DIR=/kernelbench")
    assert f"EVOLVER_KERNELBENCH_DIR={hostdir}" not in args   # host path not leaked via -e
    assert "EVOLVER_KERNELBENCH_DIR" not in args              # the legacy bare -e inherit is gone
    assert hostdir in _v_sources(args)
    assert "/kernelbench" not in _v_sources(args)


def test_kernelbench_dir_unset_changes_nothing(monkeypatch):
    monkeypatch.delenv("EVOLVER_KERNELBENCH_DIR", raising=False)
    args = _docker_args(monkeypatch)
    assert not any("/kernelbench" in a for a in args)
    assert not any(a.startswith("EVOLVER_KERNELBENCH_DIR=") for a in args)


def test_crunch_dir_mounted_and_remapped(monkeypatch, tmp_path):
    """A real CrunchDAO data dir mounts RO at /crunch; the host path appears ONLY as the -v source
    and the container-side env points at /crunch (no leaked host path)."""
    hostdir = str(tmp_path)
    monkeypatch.setenv("EVOLVER_CRUNCH_DIR", hostdir)
    args = _docker_args(monkeypatch)
    assert _has_pair(args, "-v", f"{hostdir}:/crunch:ro")
    assert _has_pair(args, "-e", "EVOLVER_CRUNCH_DIR=/crunch")
    assert f"EVOLVER_CRUNCH_DIR={hostdir}" not in args   # host path not leaked via -e
    assert hostdir in _v_sources(args)
    assert "/crunch" not in _v_sources(args)


def test_hf_home_mounted_and_remapped(monkeypatch, tmp_path):
    """A pre-fetched HF cache (HF_HOME) mounts RO at /hf with the container env repointed there."""
    hostdir = str(tmp_path)
    monkeypatch.setenv("HF_HOME", hostdir)
    args = _docker_args(monkeypatch)
    assert _has_pair(args, "-v", f"{hostdir}:/hf:ro")
    assert _has_pair(args, "-e", "HF_HOME=/hf")
    assert f"HF_HOME={hostdir}" not in args
    assert hostdir in _v_sources(args)


def test_scalar_data_envs_forwarded_without_mount(monkeypatch):
    """Scalar data knobs (row cap, HF offline switches) pass through as -e VAR=value, never a mount."""
    monkeypatch.delenv("EVOLVER_CRUNCH_DIR", raising=False)
    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.setenv("EVOLVER_CRUNCH_MAX_ROWS", "5000")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    args = _docker_args(monkeypatch)
    assert _has_pair(args, "-e", "EVOLVER_CRUNCH_MAX_ROWS=5000")
    assert _has_pair(args, "-e", "HF_HUB_OFFLINE=1")
    assert _has_pair(args, "-e", "TRANSFORMERS_OFFLINE=1")
    assert not any(":/crunch" in a or ":/hf" in a for a in args)  # scalars never create a mount


def test_data_dirs_unset_changes_nothing(monkeypatch):
    for v in ("EVOLVER_CRUNCH_DIR", "HF_HOME", "EVOLVER_CRUNCH_MAX_ROWS",
              "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        monkeypatch.delenv(v, raising=False)
    args = _docker_args(monkeypatch)
    assert not any("/crunch" in a or "/hf" in a for a in args)
    assert not any(a.startswith(("EVOLVER_CRUNCH_DIR=", "HF_HOME=", "EVOLVER_CRUNCH_MAX_ROWS="))
                   for a in args)


# ---- CPU limit (EVOLVER_CPU_LIMIT -> --cpus) ----------------------------------------
# Unset adds nothing; an explicit value becomes a hard --cpus ceiling (not --cpu-shares, which only
# throttles under contention).


def test_thread_pins_and_timing_overrides_reach_the_container(monkeypatch):
    """Without the pins the container times kernels on every core; without the overrides
    EVOLVER_TIMING_* would be silently ignored in the default mode."""
    args = _docker_args(monkeypatch)
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "EVOLVER_TIMING_FLOOR_MULT"):
        assert _has_pair(args, "-e", var)


def test_gpus_stay_off_by_default_on_a_gpu_host(monkeypatch):
    """A host with a GPU but no NVIDIA Container Toolkit would fail every `docker run --gpus`."""
    monkeypatch.delenv("EVOLVER_SANDBOX_GPUS", raising=False)
    monkeypatch.setattr(sandbox, "_nvidia_gpu_present", lambda: True)
    assert "--gpus" not in _docker_args(monkeypatch)


def test_cpu_limit_unset_omits_cpus_flag(monkeypatch):
    """Default (no EVOLVER_CPU_LIMIT) adds no --cpus at all."""
    monkeypatch.delenv("EVOLVER_CPU_LIMIT", raising=False)
    args = _docker_args(monkeypatch)
    assert "--cpus" not in args


def test_cpu_limit_zero_omits_cpus_flag(monkeypatch):
    """An explicit 0 means "no limit", same as unset -- matches _docker_mem_limit's 0-means-off."""
    monkeypatch.setenv("EVOLVER_CPU_LIMIT", "0")
    args = _docker_args(monkeypatch)
    assert "--cpus" not in args


def test_cpu_limit_set_adds_cpus_flag(monkeypatch):
    """An explicit EVOLVER_CPU_LIMIT adds --cpus <value> to the constructed docker argv."""
    monkeypatch.setenv("EVOLVER_CPU_LIMIT", "2.5")
    args = _docker_args(monkeypatch)
    assert _has_pair(args, "--cpus", "2.5")


def test_docker_rewrites_host_interpreter_to_container_python(monkeypatch):
    """cmd[0] is the HOST interpreter (sys.executable); inside the Linux container it must become
    the container's `python`, not a Windows `...\\python.exe` path that doesn't exist there.
    (Regression for the rc=127 'executable file not found in $PATH' caught running on Windows.)"""
    monkeypatch.setenv("EVOLVER_SANDBOX", "docker")
    win_py = r"C:\work\Evolver\.venv\Scripts\python.exe"
    cmd = [win_py, "-m", "evolver.tasks._harness", "--solution", WIN_SOL, "--task", "t"]
    args = sandbox._maybe_docker(cmd, sandbox._host_dir(WIN_SOL), "/tmp/res", "n",
                                 solution_host=WIN_SOL)
    assert "python" in args                                   # container runs plain `python`
    assert win_py not in args                                 # the host interpreter path is gone
    assert not any(a.endswith("python.exe") for a in args)
