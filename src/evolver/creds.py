"""Credential bundling — copy secrets to another host once, so workers never re-auth.

A Linux/AWS worker needs only the project ``.env`` (the ~17 provider API keys, read by every backend
via ``os.environ``) plus the shared ``EVOLVER_DB_URL`` — put that URL **in .env** so the bundle carries
it (``pack`` archives .env as-is; a coordinator-shell-only env var is NOT collected). The codex/agy/
claude CLIs stay authed on the Windows coordinator, so by default a bundle is **just .env**. Pass
``--cli`` to also carry the home CLI auth (for a *future* codex/agy worker).

    evolver creds pack                 -> chmod-600 evolver-creds.tgz (gitignored)
    evolver creds install <bundle>     -> .env into the project, home auth into ~ (0600/0700)

The bundle holds plaintext secrets: move it host-to-host **over Tailscale** (scp/rsync), never via S3
or AWS instance metadata, and delete it after installing.
"""
from __future__ import annotations

import os
import tarfile
from pathlib import Path

# Home CLI-auth paths bundled only with --cli (a future codex/agy host). Normal cloud workers use API
# keys from .env and never need these. Stored under "home/…" in the archive.
# IMPORTANT: every entry must be a specific FILE, never a directory. `.codex` is a directory and
# `tar.add` recurses it — that would sweep in history, caches, and any stale nested creds bundle
# (unbounded/stale bundling). We list only the exact auth file(s) we mean to carry.
_CLI_AUTH = [
    ".codex/auth.json",            # codex CLI auth (the dir holds history/caches we DON'T want)
    ".gemini/oauth_creds.json",    # agy (Gemini) CLI oauth
    ".claude/.credentials.json",   # claude CLI
    ".claude/bin/delegate.py",     # the agy/codex delegate helper
]


def _home() -> Path:
    return Path(os.path.expanduser("~"))


def _chmod(path: Path, mode: int) -> None:
    try:
        os.chmod(path, mode)        # best-effort: POSIX perms are largely a no-op on Windows
    except OSError:
        pass


def pack(project: str = ".", out: str = "evolver-creds.tgz", *,
         include_cli: bool = False) -> tuple[Path, list[str], list[str]]:
    """Bundle ``.env`` (+ optional home CLI auth) into a chmod-600 tar.gz.

    Archives ``.env`` **as-is** — so ``EVOLVER_DB_URL`` rides along only if it's written in that file
    (a coordinator-shell-only env var is not collected). Returns ``(bundle_path, included_arcnames,
    skipped_specs)``. Raises FileNotFoundError if the project has no ``.env`` (a cloud worker can't run
    without it)."""
    env = Path(project) / ".env"
    if not env.exists():
        raise FileNotFoundError(f"no .env at {env} — nothing to pack (cloud workers need it)")
    items: list[tuple[Path, str]] = [(env, ".env")]
    skipped: list[str] = []
    if include_cli:
        for rel in _CLI_AUTH:
            src = _home() / rel
            # Only carry existing regular FILES that are NOT symlinks. Path.is_file() follows
            # symlinks for its true/false check, but tarfile.add() (no dereference=True) archives
            # the symlink itself — a zero-byte, dangling-on-the-target-host entry that LOOKS
            # included but carries no usable content. Treat a symlinked source the same as a
            # missing one: report it in `skipped` rather than silently bundling a useless entry.
            include = src.is_file() and not src.is_symlink()
            (items.append((src, "home/" + rel)) if include else skipped.append(rel))
    out_path = Path(out)
    with tarfile.open(out_path, "w:gz") as tar:
        for src, arc in items:
            # recursive=False is belt-and-suspenders: items are files, but never recurse a dir.
            tar.add(str(src), arcname=arc, recursive=False)
    _chmod(out_path, 0o600)
    return out_path, [arc for _, arc in items], skipped


def install(bundle: str, project: str = ".", *,
            force: bool = False) -> tuple[list[str], list[str]]:
    """Unpack a creds bundle: ``.env`` -> ``<project>/.env``; ``home/*`` -> ``~`` with 0600/0700.

    Existing files are left untouched unless ``force`` (so re-running a bootstrap is non-destructive).
    Returns ``(installed_paths, skipped_existing_paths)``. Guards against path-traversal members."""
    home, proj = _home(), Path(project)
    installed: list[str] = []
    skipped: list[str] = []
    with tarfile.open(bundle, "r:gz") as tar:
        for m in tar.getmembers():
            if m.issym() or m.islnk():                          # symlink/hardlink guard
                # tar.extractfile() resolves link members via linkname lookup, NOT the
                # member's own (safe-looking) name — a hardlink can point at an in-archive
                # decoy to substitute content at a trusted path, and a dangling/external
                # symlink target crashes extractfile() with an uncaught KeyError. Reject
                # both outright; installing link semantics from an untrusted bundle is
                # never something this function should do.
                raise ValueError(f"unsafe link member in bundle: {m.name!r}")
            parts = Path(m.name).parts
            if m.name.startswith("/") or ".." in parts:        # path-traversal guard
                raise ValueError(f"unsafe path in bundle: {m.name!r}")
            if m.name == ".env":
                root, dest = proj, proj / ".env"
            elif m.name.startswith("home/"):
                root, dest = home, home / m.name[len("home/"):]
            else:
                continue                                       # ignore anything unexpected
            # Resolve and re-check containment. The `..`/leading-slash guard above misses the
            # Windows case where a member like "home/C:/evil" makes `home / "C:/evil"` reset to
            # the drive root — escaping `home` entirely. Verify the resolved dest stays under
            # its intended root (relative_to raises ValueError otherwise).
            try:
                root_r = Path(root).resolve()
                Path(dest).resolve().relative_to(root_r)
            except ValueError:
                raise ValueError(f"unsafe path in bundle (escapes target): {m.name!r}")
            if m.isdir():
                dest.mkdir(parents=True, exist_ok=True)
                _chmod(dest, 0o700)
                continue
            if dest.exists() and not force:
                skipped.append(str(dest))
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            src = tar.extractfile(m)
            if src is None:
                continue
            dest.write_bytes(src.read())
            _chmod(dest.parent, 0o700)                          # secret-holding dirs stay private
            _chmod(dest, 0o600)
            installed.append(str(dest))
    return installed, skipped
