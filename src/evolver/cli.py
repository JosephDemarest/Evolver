"""`evolver` CLI - the human control surface.

Cost safety is front-and-center: premium backends ship disabled, every spend goes
through the capped ledger, and `evolver kill` halts dispatch immediately.
"""
from __future__ import annotations

import os
import sys
import threading
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table
from typer.core import TyperGroup
from typer.main import get_current_context  # re-exported click.get_current_context (stable in Typer)

from . import crunch_export_template, crunch_whitelist, runlock
from .backends.registry import CONFIG_PRICED_KINDS
from .config import load_config
from .controller import Evolver
from .store import Store
from .swarm import roster_from_config
from .tasks import all_tasks

# Key under which the root group stashes the ACTUAL invocation args on the Click context, so the
# callback can resolve --project from what Click really parsed -- see _BootstrapGroup / _invocation_argv.
_INVOCATION_ARGV_KEY = "evolver.invocation_argv"


class _BootstrapGroup(TyperGroup):
    """Root command group that records the real invocation args for the @app.callback().

    The callback (`_bootstrap`) must know the selected --project BEFORE Typer has parsed any
    command's options, yet `sys.argv` is the WRONG source under Typer's CliRunner: Click invokes
    the command in-process without rewriting `sys.argv`, so a callback reading `sys.argv[1:]` sees
    the host process's argv (e.g. pytest's) and never finds --project. Here we capture the argument
    list Click was actually given -- `sys.argv[1:]` for a real OS process, or the explicit list from
    `CliRunner.invoke()` -- and stash it on `ctx.meta` (per-invocation, no shared global). By the time
    `TyperGroup.invoke` runs the callback it has already cleared `ctx.args`/`ctx._protected_args`, so
    capturing here in `parse_args` (where the full list is still intact) is what makes it reachable.
    """

    def parse_args(self, ctx: typer.Context, args: list[str]) -> list[str]:
        ctx.meta[_INVOCATION_ARGV_KEY] = list(args)
        return super().parse_args(ctx, args)


app = typer.Typer(add_completion=False, cls=_BootstrapGroup,
                  help="Evolver - self-improving multi-backend agent swarm.")
backend_app = typer.Typer(help="Manage backends: enable/disable, caps, and the active-backend lock.")
app.add_typer(backend_app, name="backend")
swarm_app = typer.Typer(help="Inspect the heterogeneous agent roster and per-agent productivity.")
app.add_typer(swarm_app, name="swarm")
creds_app = typer.Typer(help="Bundle credentials to copy to another host once (no re-auth).")
app.add_typer(creds_app, name="creds")
console = Console(highlight=False)   # the auto-highlighter colours half of "15.34x"

DB = "evolver.db"


def _project_from_argv(argv: list[str]) -> str:
    """Resolve the --project value straight from argv, defaulting to ".".

    The callback runs BEFORE Typer has parsed any command's options, so we can't read the
    parsed `project` here -- yet we must load the SELECTED project's .env (not always ./.env).
    Scan argv ourselves, in both the "--project X" and "--project=X" forms. `-p` is not a project
    flag: `ping` uses it for --prompt.
    """
    for i, tok in enumerate(argv):
        if tok == "--project":
            if i + 1 < len(argv):
                return argv[i + 1]
        elif tok.startswith("--project="):
            return tok.split("=", 1)[1]
    return "."


def _invocation_argv() -> list[str]:
    """The argument list Click actually parsed for this invocation, or `sys.argv[1:]`.

    Under a real OS process these are identical, but under Typer's CliRunner only the former reflects
    the args passed to `invoke()` (Click never rewrites `sys.argv`). `_BootstrapGroup.parse_args`
    stashes the real list on `ctx.meta`; we read it back via the active Click context. The
    `sys.argv[1:]` fallback covers the no-active-context case (e.g. a unit test that calls `_bootstrap`
    directly), preserving the original behavior there.
    """
    ctx = get_current_context(silent=True)
    if ctx is not None:
        argv = ctx.meta.get(_INVOCATION_ARGV_KEY)
        if argv is not None:
            return argv
    return sys.argv[1:]


@app.callback()
def _bootstrap():
    """Load provider keys from the selected project's .env (if present) before any command runs."""
    from ._env import load_dotenv
    from .tasks import register_env_tasks
    # Defense-in-depth: a UTF-8 stdout means even a stray non-ASCII glyph in output can't raise
    # UnicodeEncodeError on the legacy Windows console (the ASCII help strings are the real fix).
    try:
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    except (AttributeError, ValueError):
        pass
    # Load the SELECTED project's .env, not always ./.env: commands consume `project` (-> _store)
    # to find evolver.db, so its keys must come from that same dir. Real env vars still win.
    # Resolve --project from the args Click actually parsed (see _invocation_argv) -- NOT sys.argv,
    # which is wrong under CliRunner and would otherwise load the test harness's cwd .env instead.
    load_dotenv(_project_from_argv(_invocation_argv()))
    register_env_tasks()   # AFTER load_dotenv: honor EVOLVER_KERNELBENCH_DIR/_CRUNCH_DIR from .env


def _require_dir(project: str) -> None:
    if not Path(project).is_dir():
        console.print(f"[red]No such project directory:[/red] {escape(project)}. "
                      f"Create it with [bold]evolver init --project {escape(project)}[/bold].")
        raise typer.Exit(1)


def _store(project: str = ".") -> Store:
    _require_dir(project)
    return Store(Path(project) / DB)


def _require_init(st: Store) -> None:
    # "is the project initialized?" = does the config_kv table exist. Go through the dialect's
    # columns() (empty set = table absent) so this works on both SQLite and Postgres -- a raw
    # sqlite_master query would blow up against the shared Postgres.
    if not st.db.columns("config_kv"):
        st.close()   # close before bailing so we never leak the connection / orphan WAL files
        console.print("[red]Not initialized.[/red] Run [bold]evolver init[/bold] first.")
        raise typer.Exit(1)


def _human(n: int) -> str:
    """Compact human-readable count: 1234567 -> '1.2M', 2345 -> '2.3K'."""
    n = int(n)
    if n < 1000:
        return str(n)
    if n < 1_000_000:
        return f"{n / 1000:.1f}K"
    if n < 1_000_000_000:
        return f"{n / 1_000_000:.1f}M"
    return f"{n / 1_000_000_000:.1f}B"


def _ensure_framework_ready(ev: Evolver) -> None:
    import importlib.util
    if ev.task.framework == "torch" and importlib.util.find_spec("torch") is None:
        ev.close()   # close before bailing so the Evolver's store connection isn't leaked
        console.print(f"[red]Task '{ev.task.task_id}' needs PyTorch.[/red] "
                      "Install with: [bold]uv sync --extra gpu[/bold]")
        raise typer.Exit(1)
    if getattr(ev.task, "lm_model_id", "") and importlib.util.find_spec("transformers") is None:
        ev.close()
        console.print(f"[red]Task '{ev.task.task_id}' needs transformers.[/red] "
                      "Install with: [bold]uv sync --extra lm[/bold]")
        raise typer.Exit(1)


@app.command()
def init(project: str = typer.Option(".", help="Project directory."),
         task: str = typer.Option("example_vecops", "--task", "-t",
                                  help="Optimization task (see `evolver tasks`).")):
    """Create evolver.db, seed config, and the gen-0 seed candidate (measures a baseline)."""
    Path(project).mkdir(parents=True, exist_ok=True)
    with Evolver(project, task_id=task) as ev:   # context-managed so the connection never leaks
        _ensure_framework_ready(ev)
        try:
            ev.init_project()
        except RuntimeError as e:                # e.g. a broken/incorrect seed baseline
            console.print(f"[red]init failed:[/red] {e}")
            raise typer.Exit(1)
        console.print(f"[green]Initialized[/green] {Path(project).resolve()}  "
                      f"(db: {DB}, task: {task})")
        where = "" if project == "." else f" --project {escape(project)}"
        console.print("Backends seeded (premium OFF by default). Try: "
                      f"[bold]evolver run --task {task} --backend stub{where}[/bold]")


def _print_gen(label: str, res) -> None:
    status = res.status if res else "failed"
    tag = {"accepted": "green", "rejected": "yellow", "blocked": "red",
           "error": "red", "failed": "red"}.get(status, "white")
    cid = res.candidate_id if res else None
    reason = res.reason if res else ""
    # escape: agent labels like "stub#1" / "[w0]" would otherwise be read as Rich markup
    console.print(f"[{tag}]{escape(label)}: {status}[/{tag}] cand={cid} - "
                  f"{escape(reason)}")


@app.command()
def run(
    loops: int = typer.Option(1, "--loops", "-n", help="How many generations to run."),
    workers: int = typer.Option(-1, "--workers", "-w",
        help="Concurrent worker threads (the compute cap). -1 (default) = auto-size to the host."),
    backend: Optional[str] = typer.Option(None, "--backend", "-b",
        help="Force ALL roles onto this backend (e.g. stub, local, agy, codex, claude_code)."),
    task: str = typer.Option("example_vecops", "--task", "-t", help="Optimization task."),
    enqueue_only: bool = typer.Option(False, "--enqueue-only",
        help="Only enqueue gen-jobs (drain them with `python -m evolver.worker`)."),
    agents: Optional[str] = typer.Option(None, "--agents",
        help='Heterogeneous roster, e.g. "local*3,azure_gpt54*2,deepseek*1" (optional '
             ':persona per token). Overrides [swarm].agents; runs the agents together.'),
    role_split: bool = typer.Option(False, "--role-split",
        help="Draw proposer/builder/verifier from distinct roster backends each generation."),
    force: bool = typer.Option(False, "--force",
        help="Stop any run already active on this project, then start (else refuse, to never stack runs)."),
    auto: bool = typer.Option(True, "--auto/--no-auto",
        help="Auto-size workers + memory caps to this host (~75%). Explicit --workers / EVOLVER_* always win."),
    project: str = typer.Option(".", help="Project directory."),
):
    """Run N evolutionary generations (sequentially, or concurrently with --workers).

    Pass --agents to run a heterogeneous swarm - any combination of backends (some
    local, some on different APIs) cooperating in one loop. Otherwise --backend pins
    every role to a single backend (the classic path).
    """
    _require_dir(project)
    ev = Evolver(project, task_id=task)
    _require_init(ev.store)
    _ensure_framework_ready(ev)
    # Single-instance: never let a second (or orphaned) run stack on this project -- stacked runs
    # each carry their own memory budget and together thrash the host into a freeze.
    try:
        runlock.acquire(project, force=force)
    except RuntimeError as e:
        console.print(f"[red]{e}[/red]")
        ev.close()
        raise typer.Exit(1)

    # Enforce the configured compute cap (max concurrent in-flight jobs / host-protection limit):
    # CLI args must never exceed it. 0/unset = no cap.
    cap = int((ev.cfg.get("globals", {}) or {}).get("compute_cap", 0) or 0)
    if cap > 0 and workers > cap:
        console.print(f"[dim]compute_cap={cap}: clamping --workers {workers} -> {cap}[/dim]")
        workers = cap

    # Auto-size workers + the memory caps to THIS host (never 100%). apply_to_env uses setdefault, so
    # an explicit --workers or EVOLVER_* always wins. This is what lets one bootstrap run safely on a
    # 2-vCPU spot box and a 32-thread workstation alike.
    if auto:
        from . import resources
        sz = resources.autosize(compute_cap=cap, timed=ev.task.is_timed)
        resources.apply_to_env(sz)
        if workers < 0:                        # caller didn't pin -w -> take the host-sized worker count
            workers = sz.workers if cap <= 0 else min(sz.workers, cap)
        console.print(f"[dim]autosize: {workers} workers - {sz.blas_threads} BLAS/worker - per-cand "
                      f"{sz.mem_limit_gb:g}GB - aggregate {sz.total_mem_limit_gb:g}GB - keep "
                      f"{sz.min_free_gb:g}GB free[/dim]")
    if workers < 0:                            # --no-auto and no explicit -w -> single worker
        workers = 1

    # Heterogeneous swarm path: a roster from --agents or [swarm].agents. An explicit --backend pins
    # the CLASSIC single-backend path and SUPPRESSES a configured [swarm].agents roster -- only
    # --agents (or no --backend) opts into the swarm. Without this, a fresh host that inherited the
    # committed evolver.toml roster would ignore `evolver run --backend stub` and stall on backends it
    # has no key/CLI for.
    roster = [] if (backend and not agents) else roster_from_config(ev.cfg, agents)
    use_split = role_split or bool((ev.cfg.get("swarm", {}) or {}).get("role_split"))
    if roster and not enqueue_only:
        unknown = sorted({a.backend for a in roster} - set(ev.registry.names()))
        if unknown:
            console.print(f"[red]roster references unregistered backends:[/red] "
                          f"{', '.join(unknown)}  (check spelling; see `evolver doctor`)")
            ev.close()
            raise typer.Exit(1)
        n_workers = workers if workers >= 1 else min(len(roster), 16)
        if cap > 0:
            n_workers = min(n_workers, cap)   # roster default must also respect the compute cap
        ev.close()
        from .pool import run_swarm
        kind = "role-split" if use_split else "per-agent"
        console.print(f"[bold]swarm[/bold]: {loops} generations - {len(roster)} agents "
                      f"({kind}) - {n_workers} workers")
        lock = threading.Lock()
        state = {"n": 0, "accepted": 0}

        def on_swarm_done(wid, jid, res):
            with lock:
                state["n"] += 1
                if res and res.status == "accepted":
                    state["accepted"] += 1
                _print_gen(f"[{wid}] {state['n']}/{loops}", res)

        run_swarm(project, task, loops, roster, role_split=use_split,
                  workers=n_workers, on_done=on_swarm_done)
        st = _store(project)
        console.print(f"[bold]done[/bold]: {state['accepted']}/{loops} accepted - "
                      f"total spend ${st.total_spent_usd():.4f}")
        st.close()
        return

    if enqueue_only:
        ids = ev.store.enqueue_generations(task, loops, backend=backend)
        ev.close()
        cmd = f"python -m evolver.worker --task {task}" + (f" --backend {backend}" if backend else "")
        console.print(f"[green]enqueued[/green] {len(ids)} gen-jobs for [bold]{task}[/bold]. "
                      f"Drain with: [bold]{cmd}[/bold]  (run several, even on other hosts)")
        return

    if workers <= 1:
        # Always serialize git promotion with the SAME lock the detached workers use, so a
        # concurrently launched `python -m evolver.worker` can't race the git index.
        from .pool import promote_lock_path
        single_lock = promote_lock_path(project)
        accepted = 0
        for i in range(loops):
            res = ev.run_once(forced_backend=backend, promote_lock=single_lock)
            _print_gen(f"gen {i + 1}/{loops}", res)
            if res.status == "blocked":
                break
            if res.status == "accepted":
                accepted += 1
        console.print(f"[bold]done[/bold]: {accepted}/{loops} accepted - "
                      f"total spend ${ev.store.total_spent_usd():.4f}")
        ev.close()
        return

    # ---- worker pool: concurrent swarm exploration ----
    ev.close()
    from .pool import run_pool
    console.print(f"[bold]pool[/bold]: {loops} generations across {workers} workers "
                  f"(task {task}, backend {backend or 'policy'})")
    lock = threading.Lock()
    state = {"n": 0, "accepted": 0}

    def on_done(wid, jid, res):
        with lock:
            state["n"] += 1
            if res and res.status == "accepted":
                state["accepted"] += 1
            _print_gen(f"[{wid}] {state['n']}/{loops}", res)

    run_pool(project, task, loops, workers, forced_backend=backend, on_done=on_done)
    st = _store(project)
    console.print(f"[bold]done[/bold]: {state['accepted']}/{loops} accepted - "
                  f"total spend ${st.total_spent_usd():.4f}")
    st.close()


@app.command()
def autosize(project: str = typer.Option(".", help="Project directory."),
             fraction: float = typer.Option(0.9, "--fraction", "-f",
                 help="Fraction of CPU/RAM to use (never 1.0).")):
    """Show detected host resources and the auto-sized run parameters (sets nothing)."""
    from . import resources
    res = resources.detect()
    cap = 0
    try:
        cap = int((load_config(project).get("globals", {}) or {}).get("compute_cap", 0) or 0)
    except Exception as e:                     # display-only command: surface the issue, don't crash
        console.print(f"[yellow]warning:[/yellow] could not read compute_cap from config ({e}); "
                      "assuming 0 (no cap)")
    sz = resources.autosize(res, fraction=fraction, compute_cap=cap)
    t = Table(title=f"host resources -> autosize @ {fraction:.0%}")
    t.add_column("metric"); t.add_column("value", justify="right")
    t.add_row("logical CPUs", str(res.cpu))
    t.add_row("total RAM (GB)", f"{res.total_gb:g}")
    t.add_row("available RAM (GB)", "unknown" if res.available_gb == float("inf") else f"{res.available_gb:g}")
    t.add_section()
    t.add_row("workers", str(sz.workers))
    t.add_row("BLAS threads / worker", f"{sz.blas_threads} (timed tasks: 1)")
    t.add_row("per-candidate cap (GB)", f"{sz.mem_limit_gb:g}")
    t.add_row("aggregate cap (GB)", f"{sz.total_mem_limit_gb:g}" if sz.total_mem_limit_gb else "-")
    t.add_row("keep free (GB)", f"{sz.min_free_gb:g}")
    if cap:
        t.add_row("compute_cap clamp", str(cap))
    console.print(t)
    console.print("[dim]`evolver run` applies these automatically (--auto, on by default).[/dim]")


@app.command()
def up(task: str = typer.Option("example_vecops", "--task", "-t", help="Optimization task."),
       loops: int = typer.Option(10000, "--loops", "-n", help="Generations to run."),
       workers: Optional[int] = typer.Option(None, "--workers", "-w",
           help="Override the auto-sized worker count."),
       agents: Optional[str] = typer.Option(None, "--agents", help="Heterogeneous roster (see `run`)."),
       backend: Optional[str] = typer.Option(None, "--backend", "-b", help="Force a single backend."),
       systemd: bool = typer.Option(False, "--systemd",
           help="POSIX: wrap the run in a systemd-run scope with a MemoryMax cgroup ceiling."),
       project: str = typer.Option(".", help="Project directory.")):
    """Start a long-running swarm DETACHED - survives this shell / SSH - auto-sized to the host.

    Cross-platform replacement for the old launch script: logs to <project>/runs/up.log, replaces any
    stale run via the single-instance lock, and reaps cleanly with `evolver stop`."""
    st = _store(project)
    _require_init(st)
    st.close()
    from .launch import launch_detached
    existing = runlock.active_pid(project)
    if existing:
        console.print(f"[yellow]a run is already active (PID {existing}) -- replacing it.[/yellow]")
    pid, log = launch_detached(project, task=task, loops=loops, workers=workers,
                               agents=agents, backend=backend, systemd=systemd)
    console.print(f"[green]detached run[/green] PID {pid} - task {task} - log {log}")
    console.print(f"  watch: [bold]tail -f {log}[/bold]   -   stop: "
                  f"[bold]evolver stop --project {project}[/bold]")


@app.command()
def stop(project: str = typer.Option(".", help="Project directory."),
         force: bool = typer.Option(False, "--force", "-f",
             help="Skip the confirmation prompt (for scripted use).")):
    """Stop the run currently active on this project (kills the whole process tree + clears the lock)."""
    # Check BEFORE confirming, so "no active run" never blocks on a confirmation prompt (or on
    # stdin, in a non-interactive/scripted invocation) for a no-op.
    pid = runlock.active_pid(project)
    if not pid:
        console.print(f"no active run on {project}")
        return
    if not force:
        confirmed = typer.confirm(f"Stop the active run (PID {pid}) on {project}?", default=False)
        if not confirmed:
            console.print("[yellow]aborted[/yellow] (not stopped)")
            raise typer.Exit(0)
    pid = runlock.stop(project)
    if pid:
        console.print(f"[green]stopped[/green] active run (PID {pid}) on {project}")
    else:
        console.print(f"no active run on {project}")


_FLEET_STALE_S = 90.0   # a worker silent longer than this isn't counted "live"


def _ago(seconds: float) -> str:
    s = int(max(0, seconds))
    if s < 60:
        return f"{s}s"
    if s < 3600:
        return f"{s // 60}m"
    if s < 86400:
        return f"{s // 3600}h"
    return f"{s // 86400}d"


def _render_fleet(st: Store) -> None:
    import time
    now = time.time()
    hosts: dict[str, dict] = {}
    for r in st.list_host_status():           # group per-worker rows by host
        h = hosts.setdefault(r["host"] or "?",
                             {"cores": 0, "ram": 0.0, "live": 0, "total": 0, "gens": 0, "last": 0.0})
        h["cores"] = max(h["cores"], r["cores"] or 0)
        h["ram"] = max(h["ram"], r["ram_gb"] or 0.0)
        h["total"] += 1
        h["gens"] += int(r["completed"] or 0)
        h["last"] = max(h["last"], r["last_seen"] or 0.0)
        if now - (r["last_seen"] or 0.0) < _FLEET_STALE_S:
            h["live"] += 1
    if not hosts:
        console.print("[dim]No host telemetry yet -- workers report in once they start. "
                      "(Existing DB? re-run `evolver init` to add the table.)[/dim]")
        return
    table = Table(title="Evolver fleet")
    for col, j in (("host", "left"), ("cores", "right"), ("RAM", "right"), ("workers", "right"),
                   ("gens", "right"), ("last seen", "right"), ("status", "left")):
        table.add_column(col, justify=j)
    live_workers = live_hosts = total_gens = live_cores = 0
    for name, h in sorted(hosts.items()):
        alive = h["live"] > 0
        live_workers += h["live"]
        total_gens += h["gens"]
        if alive:
            live_hosts += 1
            live_cores += h["cores"]
        table.add_row(escape(name), str(h["cores"]), f"{h['ram']:.0f}G",
                      f"{h['live']}/{h['total']}", str(h["gens"]), _ago(now - h["last"]),
                      "[green]live[/green]" if alive else "[dim]idle[/dim]")
    console.print(table)
    console.print(f"[bold]{live_workers}[/bold] live workers - [bold]{live_hosts}[/bold] host(s) - "
                  f"{live_cores} cores engaged - {total_gens} generations")


@app.command()
def fleet(project: str = typer.Option(".", help="Project directory."),
          watch: bool = typer.Option(False, "--watch", "-w", help="Live-refresh until Ctrl-C."),
          interval: float = typer.Option(3.0, "--interval",
              help="Seconds between refreshes (with --watch).")):
    """Show every host/worker in the swarm - cores, live workers, generations - from the shared DB.

    [bold]evolver fleet --watch[/bold] refreshes live. The cross-host view needs EVOLVER_DB_URL (the
    shared Postgres); on a single SQLite host it shows just this machine."""
    st = _store(project)
    try:
        if not watch:
            _render_fleet(st)
            return
        import time
        try:
            while True:
                console.clear()
                console.print(f"[dim]evolver fleet - refreshing every {interval:g}s - Ctrl-C to exit[/dim]")
                _render_fleet(st)
                time.sleep(interval)
        except KeyboardInterrupt:
            console.print("\nstopped watching.")
    finally:
        st.close()


@creds_app.command("pack")
def creds_pack(project: str = typer.Option(".", help="Project dir holding .env."),
               out: str = typer.Option("evolver-creds.tgz", "--out", "-o", help="Output bundle path."),
               cli: bool = typer.Option(False, "--cli",
                   help="Also bundle codex/agy/claude CLI auth from ~ (for a future codex/agy host).")):
    """Pack .env (+ optionally home CLI auth) into a private, gitignored tarball to seed another host."""
    from . import creds
    try:
        path, included, skipped = creds.pack(project, out, include_cli=cli)
    except FileNotFoundError as e:
        console.print(f"[red]{escape(str(e))}[/red]"); raise typer.Exit(1)
    console.print(f"[green]packed[/green] {path}  [dim](chmod 600)[/dim]")
    for arc in included:
        console.print(f"  + {arc}")
    for spec in skipped:
        console.print(f"  [dim]- {spec} (absent, skipped)[/dim]")
    console.print("[yellow]contains SECRETS[/yellow] -- move it host-to-host over Tailscale "
                  "(scp/rsync), never via S3 or AWS metadata; delete it after install.")


@creds_app.command("install")
def creds_install(bundle: str = typer.Argument(..., help="The .tgz produced by `creds pack`."),
                  project: str = typer.Option(".", help="Where to write .env."),
                  force: bool = typer.Option(False, "--force",
                      help="Overwrite existing files (default: keep them, only fill in what's missing).")):
    """Install a creds bundle: .env into the project + any home CLI auth into ~ (0600/0700)."""
    from . import creds
    try:
        installed, skipped = creds.install(bundle, project, force=force)
    except (FileNotFoundError, ValueError) as e:
        console.print(f"[red]{escape(str(e))}[/red]"); raise typer.Exit(1)
    console.print(f"[green]installed[/green] {len(installed)} file(s) from {bundle}:")
    for p in installed:
        console.print(f"  -> {p}")
    for p in skipped:
        console.print(f"  [dim]kept existing {p} (use --force to overwrite)[/dim]")


@app.command()
def status(project: str = typer.Option(".", help="Project directory."),
           task: str = typer.Option("example_vecops")):
    """Show kill-switch, spend, and the leaderboard."""
    st = _store(project)
    _require_init(st)
    kill = st.get_config("kill_switch", "off")
    gcap = st.get_config("global_cap_usd", "0")
    lock = st.get_config("active_backend_lock", "") or "(none)"
    best = st.best_candidate(task)
    console.print(f"kill-switch: [bold]{kill}[/bold]   spend: "
                  f"[bold]${st.total_spent_usd():.4f}[/bold] / ${gcap}   "
                  f"active-lock: [bold]{lock}[/bold]")
    if best:
        console.print(f"champion: cand {best['id']} (gen {best['generation']}) "
                      f"@ [bold]{best['primary_value']:.3f} {best['primary_unit'] or 'ms'}[/bold]")
    q = st.queue_counts(task)
    if q:
        console.print("gen queue: " + "  ".join(f"{k}={v}" for k, v in sorted(q.items())))

    u = st.usage_totals()
    console.print(
        f"tokens: [bold]{_human(u['tokens_in'])}[/bold] in / "
        f"[bold]{_human(u['tokens_out'])}[/bold] out | "
        f"{u['calls']} calls | ${u['cost_usd']:.4f}")
    by_model = st.usage_by_model(limit=12)
    if by_model:
        mt = Table(title="Usage by model", show_lines=False)
        for c in ("model", "calls", "tokens in", "tokens out", "$"):
            mt.add_column(c)
        for r in by_model:
            mt.add_row(escape(r["model"] or "(none)"), str(r["calls"]),
                       _human(r["tokens_in"]), _human(r["tokens_out"]),
                       f"{r['cost_usd']:.4f}")
        console.print(mt)

    rejects = st.rejection_signatures(task)
    if rejects:
        # the failure Pareto: what candidate work is being wasted on (cells are ASCII by
        # reject_signature's construction — cp1252-safe console)
        rt = Table(title="Recent reject reasons", show_lines=False)
        for c in ("count", "signature"):
            rt.add_column(c)
        for r in rejects:
            rt.add_row(str(r["count"]), escape(r["signature"]))
        console.print(rt)

    t = Table(title=f"Leaderboard - {task}", show_lines=False)
    for c in ("cand", "gen", "agent", "status", "value", "validity", "verified", "hypothesis"):
        t.add_column(c)
    for r in st.leaderboard(task, limit=12):
        t.add_row(str(r["id"]), str(r["generation"]), r["agent"] or "[dim]-[/dim]",
                  r["status"], f"{r['value']:.3f} {r['unit'] or ''}".strip(),
                  r["validity"], "yes" if r["verified"] else "no",
                  (r["hypothesis"] or "")[:40])
    console.print(t)
    st.close()


@app.command()
def board(n: int = typer.Option(12, "-n"), project: str = typer.Option(".")):
    """Show the recent blackboard (the swarm's public message board)."""
    st = _store(project)
    _require_init(st)
    t = Table(title="Blackboard")
    for c in ("kind", "role", "agent", "message"):
        t.add_column(c)
    for r in reversed(st.recent_posts(n)):
        t.add_row(r["kind"], r["author_role"] or "", r["author_agent"] or "", r["body"])
    console.print(t)
    st.close()


@app.command()
def kill(project: str = typer.Option(".")):
    """Engage the kill-switch - halts all new dispatch immediately."""
    st = _store(project)
    _require_init(st)
    st.set_config("kill_switch", "on")
    console.print("[red bold]KILL-SWITCH ON[/red bold] -- no further backend calls will dispatch.")
    st.close()


@app.command()
def resume(project: str = typer.Option(".")):
    """Release the kill-switch."""
    st = _store(project)
    _require_init(st)
    st.set_config("kill_switch", "off")
    console.print("[green]kill-switch off[/green]")
    st.close()


@app.command()
def budget(global_usd: float = typer.Option(..., "--global-usd"), project: str = typer.Option(".")):
    """Set the global spend ceiling (USD) across all backends."""
    st = _store(project)
    _require_init(st)
    st.set_config("global_cap_usd", global_usd)
    console.print(f"[green]global cap set[/green] ${global_usd:.2f}")
    st.close()


@app.command()
def doctor(project: str = typer.Option(".")):
    """Check every configured backend: registered, enabled, and reachable (key/CLI present)."""
    _require_dir(project)
    ev = Evolver(project)
    _require_init(ev.store)
    # register any providers added to evolver.toml since init (idempotent)
    ev.store.seed_config(ev.cfg.get("globals", {}), ev.cfg.get("backends", {}))
    t = Table(title="Backend doctor")
    for c in ("backend", "kind", "enabled", "available", "note"):
        t.add_column(c)
    for name in ev.registry.names():
        b = ev.registry.get(name)
        bs = ev.store.backend_row(name)
        enabled = bool(bs and bs["enabled"])
        try:
            avail = b.is_available()
        except Exception:
            avail = False
        note = ""
        if not avail:
            key_env = getattr(b, "key_env", "")
            note = (f"set ${key_env}" if key_env and not os.environ.get(key_env)
                    else "not reachable")
        kind = (ev.cfg.get("backends", {}).get(name, {}) or {}).get("kind", name)
        t.add_row(name, kind, "yes" if enabled else "[dim]no[/dim]",
                  "[green]yes[/green]" if avail else "[red]no[/red]", note)
    for name, why in ev.registry.skipped.items():
        t.add_row(name, "[red]SKIPPED[/red]", "-", "-", why)
    console.print(t)
    ev.close()


@app.command()
def ping(
    backends: Optional[list[str]] = typer.Argument(
        None, help="Backends to test (default: all configured)."),
    prompt: str = typer.Option("Say hi in five words.", "--prompt", "-p"),
    timeout: int = typer.Option(60, "--timeout"),
    project: str = typer.Option("."),
):
    """Send a tiny test prompt to each ENABLED backend, metered through the cost ledger.

    Honors the kill-switch and the per-backend / global USD + job caps (reserve -> commit), so a
    ping can never spend outside the budget. Disabled backends are skipped -- enable them in
    evolver.toml first. Set provider keys as env vars (see docs/PROVIDERS.md) before pinging.
    """
    from concurrent.futures import ThreadPoolExecutor

    from .backends.base import AgentRequest, Role
    from .backends.registry import Registry
    from .policy import is_blocked

    st = _store(project)
    try:
        _require_init(st)
        blocked = is_blocked(st)
        if blocked:
            console.print(f"[red]refusing to ping: {blocked}[/red] "
                          "(clear the kill-switch with [bold]evolver resume[/bold]).")
            raise typer.Exit(1)
        reg = Registry(load_config(project).get("backends", {}))
        names = list(backends) if backends else reg.names()

        # Phase 1 (single-threaded - SQLite): filter to eligible+reservable backends.
        plans: list[tuple] = []          # (name, backend, req, led)
        rows: list[dict] = []
        for name in names:
            b = reg.get(name)
            if b is None:
                rows.append({"name": name, "status": "skip", "info": "unknown backend"}); continue
            row = st.backend_row(name)
            if row is None or not row["enabled"]:
                rows.append({"name": name, "status": "skip",
                             "info": "disabled (enable in evolver.toml)"}); continue
            try:
                available = b.is_available()
            except Exception:
                available = False
            if not available:
                key = getattr(b, "key_env", "")
                rows.append({"name": name, "status": "skip",
                             "info": (f"set ${key}" if key else "not reachable")}); continue
            req = AgentRequest(prompt=prompt, role=Role.VERIFIER, max_tokens=256, timeout_s=timeout)
            led = st.reserve(name, Role.VERIFIER.value, b.estimate_cost(req))
            if led is None:
                rows.append({"name": name, "status": "skip", "info": "cap reached"}); continue
            plans.append((name, b, req, led))

        # Phase 2 (concurrent - network only, NO db access in threads).
        def _run(plan):
            name, b, req, _led = plan
            try:
                return plan, b.run(req), None
            except Exception as e:  # settled below
                return plan, None, str(e)

        console.print(f"[bold]pinging {len(plans)} enabled backends[/bold] (prompt: {prompt!r}) ...")
        with ThreadPoolExecutor(max_workers=8) as ex:
            outs = list(ex.map(_run, plans)) if plans else []

        # Phase 3 (single-threaded): settle the ledger - commit real cost, refund on failure.
        for plan, res, err in outs:
            name, b, _req, led = plan
            if res is None or not res.ok:
                st.refund(led)
                rows.append({"name": name, "status": "FAIL",
                             "info": (err or (res.error if res else None) or "no reply")[:70]})
                continue
            st.commit_cost(led, name, cost_usd=res.cost_usd, tokens_in=res.tokens_in,
                           tokens_out=res.tokens_out, model=getattr(b, "model", None))
            reply = (res.text or "").strip().replace("\n", " ")
            rows.append({"name": name, "status": "ok", "info": reply[:70],
                         "latency": res.elapsed_s, "cost": res.cost_usd})
    finally:
        st.close()

    names = [r["name"] for r in rows]
    t = Table(title="Backend ping")
    for c in ("backend", "status", "latency", "cost", "reply / note"):
        t.add_column(c)
    colors = {"ok": "green", "FAIL": "red", "skip": "dim"}
    ok = 0
    for r in sorted(rows, key=lambda r: (r["status"] != "ok", r["name"])):
        ok += r["status"] == "ok"
        lat = f"{r.get('latency', 0):.2f}s" if r["status"] != "skip" else ""
        cost = f"${r.get('cost', 0):.4f}" if r["status"] == "ok" else ""
        c = colors.get(r["status"], "white")
        t.add_row(r["name"], f"[{c}]{r['status']}[/{c}]", lat, cost, r["info"])
    console.print(t)
    console.print(f"[bold]{ok}/{len(names)} responded[/bold]")


@app.command()
def dashboard(task: str = typer.Option("example_vecops", "--task", "-t"),
              port: int = typer.Option(8765, "--port"),
              project: str = typer.Option(".")):
    """Serve a read-only web dashboard (leaderboard, blackboard, spend, queue, backends)."""
    st = _store(project)
    _require_init(st)
    st.close()
    from .dashboard import serve
    console.print(f"[green]dashboard[/green] -> http://127.0.0.1:{port}?task={task}  "
                  "(read-only; Ctrl+C to stop)")
    try:
        serve(project, task, port)
    except KeyboardInterrupt:
        console.print("\nstopped")


@app.command()
def gpu():
    """Report torch + GPU availability for the benchmark sandbox (CUDA, or ROCm/HIP on AMD)."""
    import importlib.util
    if importlib.util.find_spec("torch") is None:
        console.print("[yellow]torch not installed.[/yellow] CPU MVP works without it; "
                      "for GPU/kernel tasks install torch (see docs/GPU.md).")
        return
    import torch
    console.print(f"torch [bold]{torch.__version__}[/bold]")
    if torch.cuda.is_available():
        hip = getattr(torch.version, "hip", None)
        kind = f"ROCm/HIP {hip}" if hip else f"CUDA {torch.version.cuda}"
        console.print(f"[green]GPU available[/green]: {torch.cuda.get_device_name(0)}  ({kind})")
        import time
        x = torch.randn(2048, 2048, device="cuda")
        for _ in range(3):
            x @ x
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(10):
            x @ x
        torch.cuda.synchronize()
        console.print(f"2048^2 matmul: [bold]{(time.perf_counter() - t0) / 10 * 1000:.2f} ms[/bold] "
                      "avg on GPU - kernel tasks will use device=cuda automatically.")
    else:
        console.print("[yellow]no GPU visible to torch[/yellow] -> kernel tasks run on CPU. "
                      "AMD cards need a ROCm torch build under Linux/WSL2 (see docs/GPU.md); "
                      "`torch.cuda` then maps onto HIP and this turns green.")


@app.command()
def tasks():
    """List available optimization tasks."""
    t = Table(title="Tasks")
    t.add_column("id"); t.add_column("description")
    for tid, tk in all_tasks().items():
        t.add_row(tid, tk.description)
    console.print(t)


# ---- backend sub-app ----------------------------------------------------
@backend_app.command("list")
def backend_list(project: str = typer.Option(".")):
    st = _store(project)
    _require_init(st)
    t = Table(title="Backends")
    for c in ("backend", "enabled", "jobs (used/cap)", "usd (spent/cap)", "rate tpm/rpm", "locked"):
        t.add_column(c)
    for r in st.list_backends():
        jobs = f"{r['used_jobs']}/{r['cap_jobs'] if r['cap_jobs'] is not None else 'inf'}"
        usd = f"${r['spent_usd']:.4f}/{('$%.2f' % r['cap_usd']) if r['cap_usd'] is not None else 'inf'}"
        rb = st.rate_bucket(r["backend"])
        rate = (f"{rb['tpm'] or 'inf'}/{rb['rpm'] or 'inf'}" if rb else "[dim]-[/dim]")
        t.add_row(r["backend"], "yes" if r["enabled"] else "[dim]no[/dim]",
                  jobs, usd, rate, "*" if r["is_locked_active"] else "")
    console.print(t)
    st.close()


@backend_app.command("enable")
def backend_enable(name: str, cap_usd: Optional[float] = typer.Option(None),
                   cap_jobs: Optional[int] = typer.Option(None),
                   i_know_price_is_zero: bool = typer.Option(False, "--i-know-price-is-zero",
                       help="Enable anyway even though price_in/price_out are unset-or-zero. "
                            "Without a real price, cap_usd/global_cap_usd NEVER trip for this "
                            "backend regardless of actual spend -- the cost governor is inert."),
                   project: str = typer.Option(".")):
    st = _store(project); _require_init(st)
    st.ensure_backend(name)  # create the row if this provider was added after init
    # A backend enabled AFTER init (premium ones ship disabled) never went through seed_config's
    # backend-state pass, so any caps/rate-limits set in config would be silently dropped. Load its
    # config once and reconcile both below.
    bcfg = (load_config(project).get("backends", {}) or {}).get(name, {}) or {}
    # Zero/missing price on a CONFIG-DRIVEN kind (openai_compat/azure/anthropic all compute
    # cost_usd = (tokens/1000) * usd_per_1k_*, read straight from price_in/price_out) means
    # cost_usd is ALWAYS 0.0 no matter how much is really spent, so backend_state.spent_usd never
    # increments and cap_usd/global_cap_usd enforcement never trips -- silently unlimited spend,
    # not a cosmetic $0 display. Refuse unless the operator explicitly opts in. Deliberately NOT
    # applied to claude_code/codex/agy (no `kind`, hardcoded quota-metered pricing --
    # zero there is correct by design, not a gap).
    if bcfg.get("kind") in CONFIG_PRICED_KINDS and not i_know_price_is_zero:
        price_in = float(bcfg.get("price_in") or 0.0)
        price_out = float(bcfg.get("price_out") or 0.0)
        if price_in <= 0.0 and price_out <= 0.0:
            st.close()
            console.print(
                f"[red]refusing to enable[/red] {name}: price_in/price_out are unset-or-zero.\n"
                "cap_usd/global_cap_usd enforcement would be COMPLETELY INERT for this backend "
                "regardless of real spend -- cost_usd always computes to 0.0, so spent_usd never "
                "rises and the cap never trips.\n"
                "Set price_in/price_out in evolver.toml to this backend's real $/1k-token rate, "
                "or re-run with [bold]--i-know-price-is-zero[/bold] if this is intentional "
                "(e.g. a genuinely free custom endpoint).")
            raise typer.Exit(1)
    fields = {"enabled": 1}
    # Precedence: explicit CLI flag > configured cap > whatever is already on the row (an omitted
    # cap is left untouched, so we never NULL an already-set cap).
    cap_usd = cap_usd if cap_usd is not None else bcfg.get("cap_usd")
    cap_jobs = cap_jobs if cap_jobs is not None else bcfg.get("cap_jobs")
    if cap_usd is not None:
        fields["cap_usd"] = cap_usd
    if cap_jobs is not None:
        fields["cap_jobs"] = cap_jobs
    st.set_backend(name, **fields)
    # The same late-enable gap applies to the rate bucket: create it now from config, the same way
    # seed_config does -- idempotent upsert, so re-enabling is harmless.
    if bcfg.get("tpm") or bcfg.get("rpm"):
        st.ensure_rate_bucket(name, bcfg.get("tpm"), bcfg.get("rpm"))
    console.print(f"[green]enabled[/green] {name} {fields}")
    st.close()


@backend_app.command("disable")
def backend_disable(name: str, project: str = typer.Option(".")):
    st = _store(project); _require_init(st)
    st.set_backend(name, enabled=0)
    console.print(f"[yellow]disabled[/yellow] {name}")
    st.close()


@backend_app.command("lock")
def backend_lock(name: str, project: str = typer.Option(".")):
    """Pin ALL roles to one backend (the human picks who runs)."""
    st = _store(project); _require_init(st)
    st.lock_backend(name)
    console.print(f"[green]locked active backend[/green] -> {name}")
    st.close()


@backend_app.command("unlock")
def backend_unlock(project: str = typer.Option(".")):
    st = _store(project); _require_init(st)
    st.lock_backend(None)
    console.print("[green]unlocked[/green] -- policy routing restored")
    st.close()


# ---- swarm sub-app ------------------------------------------------------
@swarm_app.command("roster")
def swarm_roster(agents: Optional[str] = typer.Option(None, "--agents",
                 help='Roster to preview, e.g. "local*3,azure_gpt54*2".'),
                 project: str = typer.Option(".")):
    """Resolve and print the agent roster (backend + persona), without running.

    Flags whether each backend is registered and enabled, so you catch typos and
    disabled premium backends before spending anything.
    """
    cfg = load_config(project)
    roster = roster_from_config(cfg, agents)
    if not roster:
        console.print('[yellow]no roster[/yellow] -- set [swarm].agents in evolver.toml or '
                      'pass --agents "local*2,azure_gpt54*1".')
        raise typer.Exit(0)
    from .backends.registry import Registry
    known = set(Registry(cfg.get("backends", {})).names())
    enabled: dict[str, bool] = {}
    try:                                            # enabled flags need an initialized DB
        st = _store(project)
        enabled = {r["backend"]: bool(r["enabled"]) for r in st.list_backends()}
        st.close()
    except Exception:
        pass
    t = Table(title=f"Swarm roster - {len(roster)} agents")
    for c in ("agent", "backend", "persona", "registered", "enabled"):
        t.add_column(c)
    for a in roster:
        reg_ok = a.backend in known
        t.add_row(a.name, a.backend, a.persona or "[dim]-[/dim]",
                  "[green]yes[/green]" if reg_ok else "[red]no[/red]",
                  "yes" if enabled.get(a.backend) else "[dim]no[/dim]")
    console.print(t)
    console.print("[dim]disabled backends won't dispatch -- `evolver backend enable <name> "
                  "--cap-usd X` first.[/dim]")


@swarm_app.command("agents")
def swarm_agents(project: str = typer.Option("."),
                 task: str = typer.Option("example_vecops", "--task", "-t")):
    """Show agents that have acted: candidates built vs accepted (division of labor)."""
    st = _store(project)
    _require_init(st)
    t = Table(title=f"Agents - {task}")
    for c in ("agent", "candidates", "accepted"):
        t.add_column(c)
    rows = st.agent_stats(task)
    for r in rows:
        t.add_row(r["agent"], str(r["n"]), str(r["accepted"]))
    if not rows:
        console.print("[dim]no agent activity yet -- run `evolver run --agents \"...\"`.[/dim]")
    else:
        console.print(t)
    st.close()


def _offlist_or_block(src: str, label: str, allow_unlisted: bool) -> None:
    """Whitelist-guard one champion source; raise typer.Exit(1) if off-list and not allowed."""
    offlist = crunch_whitelist.offlist_imports(src)
    if offlist:
        console.print(f"[red]{label} imports not on the datacrunch-2 whitelist:[/red] "
                      f"{', '.join(offlist)}")
        console.print("`crunch push` would reject these. Verify each at "
                      "hub.crunchdao.com/competitions/datacrunch-2/resources/whitelisted-libraries"
                      + (" -- exporting anyway (--allow-unlisted)." if allow_unlisted
                         else "; if actually allowed, re-run with [bold]--allow-unlisted[/bold]."))
        if not allow_unlisted:
            raise typer.Exit(1)


@app.command(name="crunch-export")
def crunch_export(
    to: str = typer.Option(..., "--to",
        help="CrunchDAO workspace dir created by `crunch setup datacrunch-2 <project> --token ...`."),
    project: str = typer.Option(".", help="Evolver project directory."),
    task: str = typer.Option("crunch_datacrunch", "--task",
        help="Task whose accepted champions feed an --ensemble export."),
    solution: Optional[str] = typer.Option(None, "--solution",
        help="Champion solution.py (default: <project>/workspace/target/solution.py). Ignored with --ensemble."),
    ensemble: int = typer.Option(1, "--ensemble",
        help="Rank-average the top-N accepted champions (N>1) instead of the single champion."),
    allow_unlisted: bool = typer.Option(False, "--allow-unlisted",
        help="Export even if a champion imports names not on the datacrunch-2 whitelist."),
):
    """Wrap the evolved champion (numpy train/infer) into a CrunchDAO `main.py` for `crunch push`.

    Default: the single champion. `--ensemble N` (N>1) rank-averages the top-N accepted champions
    per moon -- a near-free correlation boost that also cuts week-to-week variance. Export only
    writes the local main.py; it never uploads.
    """
    ws = Path(to)
    if not ws.exists():
        console.print(f"[red]workspace not found: {to}[/red] -- run "
                      "[bold]crunch setup datacrunch-2 <project> --token <token>[/bold] first.")
        raise typer.Exit(1)

    if ensemble > 1:
        st = _store(project)
        _require_init(st)
        rows = st.top_candidates(task, ensemble)
        st.close()
        srcs: list[str] = []
        for r in rows:
            code = r["code"] or ""
            if not code and r["code_path"] and Path(r["code_path"]).exists():
                code = Path(r["code_path"]).read_text(encoding="utf-8")
            if code.strip():
                srcs.append(code)
            else:
                console.print(f"[yellow]skipping cand {r['id']}: no source available[/yellow]")
        if not srcs:
            console.print(f"[red]no accepted champions for {task}[/red] -- run some generations first.")
            raise typer.Exit(1)
        if len(srcs) < ensemble:
            console.print(f"[yellow]only {len(srcs)} accepted champion(s) available "
                          f"(asked for {ensemble}) -- ensembling those.[/yellow]")
        for i, s in enumerate(srcs):
            _offlist_or_block(s, f"champion #{i + 1}", allow_unlisted)
        main_py = crunch_export_template.render_ensemble(srcs)
        (ws / "main.py").write_text(main_py, encoding="utf-8")
        console.print(f"[green]wrote[/green] {ws / 'main.py'}  (rank-averaged ensemble of {len(srcs)})")
        console.print(f"test + submit:  [bold]cd {to}  &&  crunch test  &&  crunch push -m \"evolver ensemble\"[/bold]")
        return

    sol = Path(solution) if solution else Path(project) / "workspace" / "target" / "solution.py"
    if not sol.exists():
        console.print(f"[red]no champion at {sol}[/red] -- run some generations on crunch_datacrunch first.")
        raise typer.Exit(1)
    src = sol.read_text(encoding="utf-8")
    _offlist_or_block(src, "champion", allow_unlisted)
    main_py = crunch_export_template.render_single(src)
    (ws / "main.py").write_text(main_py, encoding="utf-8")
    console.print(f"[green]wrote[/green] {ws / 'main.py'}  (wraps {sol})")
    console.print(f"test + submit:  [bold]cd {to}  &&  crunch test  &&  crunch push -m \"evolver champion\"[/bold]")


if __name__ == "__main__":
    app()
