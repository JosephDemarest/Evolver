"""Mandatory container isolation: the default refuses to run untrusted code without a working
container runtime, the subprocess opt-out is allowed (with a warning), and the docker command is
hardened (no network, dropped caps, read-only rootfs, write only to the result mount)."""
from __future__ import annotations

import pytest

from evolver import sandbox


def _has_pair(args, a, b) -> bool:
    return any(args[i] == a and args[i + 1] == b for i in range(len(args) - 1))


def test_subprocess_mode_allowed(monkeypatch):
    monkeypatch.setenv("EVOLVER_SANDBOX", "subprocess")
    monkeypatch.setattr(sandbox, "_ISO_OK", set())
    sandbox._require_isolation()  # must not raise — trusted opt-out


def test_require_isolation_raises_without_docker(monkeypatch):
    monkeypatch.setenv("EVOLVER_SANDBOX", "docker")
    monkeypatch.setattr(sandbox, "_ISO_OK", set())
    monkeypatch.setattr(sandbox, "_docker_available", lambda image: (False, "docker not runnable"))
    with pytest.raises(sandbox.SandboxUnavailable):
        sandbox._require_isolation()


def test_isolation_reverifies_when_mode_changes(monkeypatch):
    """The per-process isolation cache must be keyed on (mode, image): a verified subprocess opt-out
    must NOT suppress a later docker check."""
    monkeypatch.setattr(sandbox, "_ISO_OK", set())
    monkeypatch.setenv("EVOLVER_SANDBOX", "subprocess")
    sandbox._require_isolation()                          # caches the subprocess verdict
    monkeypatch.setenv("EVOLVER_SANDBOX", "docker")       # now demand docker with a missing image
    monkeypatch.setattr(sandbox, "_docker_available", lambda image: (False, "image not found"))
    with pytest.raises(sandbox.SandboxUnavailable):       # must RE-verify, not early-return
        sandbox._require_isolation()


def test_maybe_docker_hardened_flags(monkeypatch):
    monkeypatch.setenv("EVOLVER_SANDBOX", "docker")
    cmd = ["python", "-m", "evolver.tasks._harness", "--solution", "/p/runs/1/solution.py"]
    args = sandbox._maybe_docker(cmd, "/p/runs/1", "/tmp/res", "NONCE123",
                                 solution_host="/p/runs/1/solution.py")

    assert args[0] == "docker"
    assert _has_pair(args, "--network", "none")
    assert _has_pair(args, "--cap-drop", "ALL")
    assert _has_pair(args, "--security-opt", "no-new-privileges")
    assert "--read-only" in args
    # source + candidate dir are READ-ONLY at CANONICAL container paths; only the result dir is writable
    assert "/p/runs/1:/work:ro" in args
    assert f"{sandbox._SRC}:/src:ro" in args
    assert "/tmp/res:/sandbox-out:rw" in args
    # the candidate path is rewritten to the /work container path (host path never reaches the cmd)
    sol_i = args.index("--solution")
    assert args[sol_i + 1] == "/work/solution.py"
    # the result path reaches the container via -e (not a secret, not visible-value-sensitive);
    # the nonce must NOT -- it goes via a file under /sandbox-out instead (see
    # test_sandbox_docker.py::test_docker_nonce_never_passed_via_env for the dedicated regression
    # guard on this specific point).
    assert f"EVOLVER_RESULT_FILE={sandbox._CONTAINER_RESULT}" in args
    assert not any(tok.startswith("EVOLVER_RESULT_NONCE") for tok in args)


def test_maybe_docker_noop_in_subprocess_mode(monkeypatch):
    monkeypatch.setenv("EVOLVER_SANDBOX", "subprocess")
    cmd = ["python", "-m", "evolver.tasks._harness", "--solution", "/p/runs/1/solution.py"]
    assert sandbox._maybe_docker(cmd, "/p", "/tmp/res", "n",
                                 solution_host="/p/runs/1/solution.py") == cmd
