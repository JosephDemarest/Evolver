"""Cross-agent integrity policing: avoid-sets, the auditor, and audit→escalate→warn."""
from evolver import controller as _controller_module
from evolver import roles
from evolver.backends.base import AgentBackend, AgentResult, AgentSpec, Role
from evolver.backends.stub import StubBackend
from evolver.controller import Evolver, _flagged_reward_hack
from evolver.policy import choose_backend
from evolver.tasks import get_task


class _HackFlagger(StubBackend):
    """A stub whose VERIFIER reply flags reward-hacking (drives the audit path)."""
    def run(self, req):
        if req.role == Role.VERIFIER:
            return AgentResult(ok=True, role=req.role, backend=self.name,
                               text='{"reward_hack": true, "note": "stub audit flag"}')
        return super().run(req)


def _register(monkeypatch, name, cls=StubBackend):
    from evolver.backends import registry as reg

    def make(n, cfg):
        b = cls()
        b.name = n
        return b
    monkeypatch.setitem(reg._BUILTIN, name, make)


def test_auditor_contract():
    sys, prompt = roles.auditor(get_task("example_vecops"), "def run(X): return X")
    assert "reward-hacking" in sys.lower()
    assert "reward_hack" in prompt


def test_flagged_reward_hack_parsing():
    assert _flagged_reward_hack('{"reward_hack": true}') is True
    assert _flagged_reward_hack('{"reward_hack": false}') is False
    assert _flagged_reward_hack("not json") is False


def test_choose_backend_avoids_a_set(tmp_path, monkeypatch):
    _register(monkeypatch, "critic")
    _register(monkeypatch, "audit", _HackFlagger)
    (tmp_path / "evolver.toml").write_text(
        "[backends.critic]\nenabled = true\n[backends.audit]\nenabled = true\n",
        encoding="utf-8")
    ev = Evolver(tmp_path)
    ev.init_project()
    pick = choose_backend(ev.store, ev.registry, Role.VERIFIER, avoid={"stub", "critic"})
    assert pick is not None
    assert pick not in ("stub", "critic")            # avoided BOTH
    ev.close()


def test_cross_check_audit_escalates_and_warns(tmp_path, monkeypatch):
    _register(monkeypatch, "critic")
    _register(monkeypatch, "audit", _HackFlagger)
    (tmp_path / "evolver.toml").write_text(
        "[swarm]\ncross_check = true\n"
        "[backends.local]\nenabled = false\n"
        "[backends.agy]\nenabled = false\n"
        "[backends.codex]\nenabled = false\n"
        "[backends.critic]\nenabled = true\n"
        "[backends.audit]\nenabled = true\n", encoding="utf-8")
    ev = Evolver(tmp_path)
    ev.init_project()
    assert ev._cross_check is True
    # builder=stub, critic=critic, so the auditor must land on the 3rd backend (audit),
    # which flags → escalation runs an extra held-out seed. FAST is genuinely correct,
    # so it survives and is accepted, but the audit warning is posted.
    res = ev.run_once(spec=AgentSpec(name="t", role_backends={
        Role.PROPOSER: "stub", Role.BUILDER: "stub", Role.VERIFIER: "critic"}))
    assert res.status == "accepted", res.reason
    posts = [p["body"] for p in ev.store.recent_posts(30)]
    assert any("reward-hacking" in p for p in posts), posts
    ev.close()


def test_audit_still_runs_when_the_critic_is_off(tmp_path, monkeypatch):
    """With no critic there is no critic backend to avoid. That used to raise after tier-1, so every
    candidate that had just proved itself was marked failed."""
    _register(monkeypatch, "builder")
    _register(monkeypatch, "audit", _HackFlagger)
    (tmp_path / "evolver.toml").write_text(
        '[swarm]\ncross_check = true\ncritic = "off"\n'
        "[backends.local]\nenabled = false\n"
        "[backends.stub]\nenabled = false\n"
        "[backends.builder]\nenabled = true\n"
        "[backends.audit]\nenabled = true\n", encoding="utf-8")
    ev = Evolver(tmp_path)
    ev.init_project()
    res = ev.run_once(forced_backend="builder")
    assert res.status == "accepted", res.reason
    assert any("audit flagged" in p["body"] for p in ev.store.recent_posts(30))
    ev.close()


# ---- cross-check skips ONLY forced_backend == "stub" ------------------------------------------
# run_swarm forces a real backend name on every job, so gating on "any forced backend" would switch the
# audit off for every real swarm run. Only the stub's canned solutions are beyond suspicion.

def test_cross_check_skipped_when_backend_forced_to_stub(tmp_path, monkeypatch):
    """A forced-stub run must not reach the audit: choose_backend is unforced there, so it could pick
    a real backend that happens to be installed."""
    calls: list[dict] = []
    real_choose_backend = _controller_module.choose_backend

    def recording_choose_backend(store, registry, role, *, needs_write=False,
                                  forced=None, avoid=None):
        calls.append({"forced": forced, "avoid": avoid})
        return real_choose_backend(store, registry, role, needs_write=needs_write,
                                   forced=forced, avoid=avoid)

    monkeypatch.setattr(_controller_module, "choose_backend", recording_choose_backend)

    ev = Evolver(tmp_path)          # no evolver.toml override -> inherits
    ev.init_project()               # config/default.toml's cross_check = true
    assert ev._cross_check is True

    res = ev.run_once(forced_backend="stub")   # no spec -> single-backend path
    assert res.status == "accepted", res.reason   # reaches tier-1 significance

    # The critic call (role VERIFIER, forced="stub" via backend_for) is expected and
    # fine — it's correctly forced. What must NEVER happen is a cross-check
    # `choose_backend` call with forced=None while the generation itself was forced
    # to "stub": that is the exact call that can escape onto a real, unforced backend.
    unforced_calls = [c for c in calls if c["forced"] is None]
    assert not unforced_calls, (
        "cross-check ignored forced_backend='stub' and made an unforced "
        f"choose_backend() call that can select a real backend: {unforced_calls}")
    ev.close()


def test_cross_check_still_fires_when_backend_forced_to_real_backend(tmp_path, monkeypatch):
    """Forcing a real backend must still trigger the audit. This is the production shape: run_swarm
    forces one on every job. "local" is a stub-alike here so the test needs no network."""
    _register(monkeypatch, "local")   # override _BUILTIN["local"]; no real Ollama call

    calls: list[dict] = []
    real_choose_backend = _controller_module.choose_backend

    def recording_choose_backend(store, registry, role, *, needs_write=False,
                                  forced=None, avoid=None):
        calls.append({"forced": forced, "avoid": avoid})
        return real_choose_backend(store, registry, role, needs_write=needs_write,
                                   forced=forced, avoid=avoid)

    monkeypatch.setattr(_controller_module, "choose_backend", recording_choose_backend)

    ev = Evolver(tmp_path)          # no evolver.toml override -> inherits
    ev.init_project()               # config/default.toml's cross_check = true;
    assert ev._cross_check is True  # [backends.local] enabled = true by default

    # Single-backend path (no spec), forced to a REAL (non-stub) backend name —
    # exactly what drain_queue passes into run_once for every run_swarm/worker job.
    res = ev.run_once(forced_backend="local")
    assert res.status == "accepted", res.reason   # reaches tier-1 significance

    # The cross-check's own choose_backend call is identifiable by its avoid-set
    # (build.backend + crit.backend, both "local" here since PROPOSER/BUILDER/
    # VERIFIER are all forced to "local" via backend_for()).
    audit_calls = [c for c in calls if c["avoid"] == {"local"}]
    assert audit_calls, (
        f"cross-check did not fire for a forced real backend: {calls}")
    # And it must have been an unforced consideration (forced=None), i.e. genuinely
    # independent backend selection, not accidentally re-forced to "local" too.
    assert any(c["forced"] is None for c in audit_calls), audit_calls
    ev.close()


def test_cross_check_still_fires_when_backend_not_forced(tmp_path, monkeypatch):
    """Sanity/regression guard: the fix must be additive, not a broader weakening
    of cross-check. With cross_check=true and NO forced_backend (a normal,
    non-test-forced generation via AgentSpec, as production swarms use), the
    cross-check audit must still run exactly as before.
    """
    _register(monkeypatch, "critic")
    _register(monkeypatch, "audit", _HackFlagger)
    (tmp_path / "evolver.toml").write_text(
        "[swarm]\ncross_check = true\n"
        "[backends.local]\nenabled = false\n"
        "[backends.agy]\nenabled = false\n"
        "[backends.codex]\nenabled = false\n"
        "[backends.critic]\nenabled = true\n"
        "[backends.audit]\nenabled = true\n", encoding="utf-8")
    ev = Evolver(tmp_path)
    ev.init_project()
    assert ev._cross_check is True

    calls: list[dict] = []
    real_choose_backend = _controller_module.choose_backend

    def recording_choose_backend(store, registry, role, *, needs_write=False,
                                  forced=None, avoid=None):
        calls.append({"forced": forced, "avoid": avoid})
        return real_choose_backend(store, registry, role, needs_write=needs_write,
                                   forced=forced, avoid=avoid)

    monkeypatch.setattr(_controller_module, "choose_backend", recording_choose_backend)

    res = ev.run_once(spec=AgentSpec(name="t", role_backends={
        Role.PROPOSER: "stub", Role.BUILDER: "stub", Role.VERIFIER: "critic"}))
    assert res.status == "accepted", res.reason

    # The cross-check's own choose_backend call is identifiable by its avoid-set
    # (build.backend + crit.backend) — confirm it happened, unaffected by the fix.
    audit_calls = [c for c in calls if c["avoid"] == {"stub", "critic"}]
    assert audit_calls, f"cross-check choose_backend() never fired: {calls}"
    posts = [p["body"] for p in ev.store.recent_posts(30)]
    assert any("reward-hacking" in p for p in posts), posts
    ev.close()


# ---- Test-isolation guard: dispatch must never escape onto a real (non-stub) backend ----------
#
# config/default.toml ships cross_check=true, so the unforced audit could pick any enabled backend the
# developer has installed and turn an offline stub test into a live call. conftest.py's
# `_no_real_backend_dispatch` hides every non-StubBackend from dispatch; this test pins that.


class _FakeRealBackend(AgentBackend):
    """Deliberately NOT a StubBackend — stands in for a real agy/codex/local, enabled and
    'available', so the assertion holds on ANY machine (dev box with the real CLIs, or bare CI
    without them) rather than depending on whether agy/codex happen to be installed."""
    name = "fakereal"
    can_write = True

    def is_available(self) -> bool:
        return True

    def run(self, req):
        return AgentResult(ok=True, role=req.role, backend=self.name, text='{"agree": true}')


def test_conftest_hides_real_backends_from_dispatch(tmp_path, monkeypatch):
    from evolver.backends import registry as reg
    monkeypatch.setitem(reg._BUILTIN, "fakereal", lambda n, c: _FakeRealBackend())
    # Disable the built-in real backends so the ONLY non-stub candidate is our fake — the assertion
    # then holds identically on a dev box (where agy/codex are also available) and on bare CI.
    (tmp_path / "evolver.toml").write_text(
        "[backends.local]\nenabled = false\n"
        "[backends.agy]\nenabled = false\n"
        "[backends.codex]\nenabled = false\n"
        "[backends.fakereal]\nenabled = true\n", encoding="utf-8")
    ev = Evolver(tmp_path)
    ev.init_project()
    # Exactly the unforced call the cross-check audit makes. Resolve choose_backend off the module
    # (not a top-level import) so the conftest guard's runtime patch is in effect. Without the guard
    # this returns "fakereal"; with it, the non-stub backend is invisible and stub is chosen.
    pick = _controller_module.choose_backend(
        ev.store, ev.registry, Role.VERIFIER, avoid={"stub"})
    assert pick != "fakereal", "test isolation leaked a real (non-stub) backend into dispatch"
    assert pick in (None, "stub"), pick
    ev.close()
