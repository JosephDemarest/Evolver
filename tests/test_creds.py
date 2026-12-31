"""creds pack/install: .env (and optional home CLI auth) move host-to-host with no re-auth."""
from __future__ import annotations

import io
import os
import tarfile
from pathlib import Path

import pytest

from evolver import creds


def test_pack_requires_env(tmp_path):
    with pytest.raises(FileNotFoundError):
        creds.pack(str(tmp_path), str(tmp_path / "b.tgz"))


def test_pack_install_roundtrips_env(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / ".env").write_text("OPENAI_API_KEY=sk-test\nEVOLVER_DB_URL=postgresql://x\n",
                              encoding="utf-8")
    bundle = tmp_path / "evolver-creds.tgz"
    path, included, _skipped = creds.pack(str(src), str(bundle))
    assert path.exists() and ".env" in included

    dst = tmp_path / "dst"
    dst.mkdir()
    installed, _ = creds.install(str(bundle), str(dst))
    assert (dst / ".env").read_text(encoding="utf-8").startswith("OPENAI_API_KEY=sk-test")
    assert str(dst / ".env") in installed

    # re-install without --force is non-destructive (keeps the existing file)
    installed2, skipped2 = creds.install(str(bundle), str(dst))
    assert not installed2 and str(dst / ".env") in skipped2
    # --force overwrites
    installed3, _ = creds.install(str(bundle), str(dst), force=True)
    assert str(dst / ".env") in installed3


def test_install_rejects_path_traversal(tmp_path):
    """A bundle whose member escapes the target dir must be refused, not extracted."""
    bad = tmp_path / "bad.tgz"
    payload = tmp_path / "x"
    payload.write_text("pwn", encoding="utf-8")
    with tarfile.open(bad, "w:gz") as tar:
        tar.add(str(payload), arcname="../escape.env")
    with pytest.raises(ValueError):
        creds.install(str(bad), str(tmp_path / "proj"))


def test_install_rejects_windows_drive_escape(tmp_path, monkeypatch):
    """On Windows, ``Path(home) / "C:/evil"`` resets to the drive root, escaping the home dir.

    The ``..``/leading-slash guard doesn't catch that, so install must ALSO resolve the final
    destination and verify it stays within home/project — else raise ValueError. The escape only
    bites on Windows (POSIX has no drive anchor), so on POSIX we just assert it's handled safely
    (contained, no crash) — the containment guard is what protects both."""
    # Point install's home at a sandbox dir so we never touch the real ~.
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(creds, "_home", lambda: home)

    bad = tmp_path / "drive.tgz"
    payload = tmp_path / "x"
    payload.write_text("pwn", encoding="utf-8")
    # A home/* member that, joined under home, resets to an absolute Windows drive path.
    with tarfile.open(bad, "w:gz") as tar:
        tar.add(str(payload), arcname="home/C:/Windows/evil.txt")

    if os.name == "nt":
        with pytest.raises(ValueError):
            creds.install(str(bad), str(tmp_path / "proj"))
        # And the escape target must NOT have been written.
        assert not Path("C:/Windows/evil.txt").exists()
    else:
        # POSIX: the member name is a plain relative path under home (no drive escape). It must
        # land INSIDE home, never outside it.
        installed, _ = creds.install(str(bad), str(tmp_path / "proj"))
        for p in installed:
            assert Path(p).resolve().is_relative_to(home.resolve())


def test_pack_cli_explicit_no_unbounded_recursion(tmp_path, monkeypatch):
    """--cli must bundle only the known auth FILES, never recurse a whole ``.codex`` dir.

    A stale nested bundle or an unexpected large file under ~/.codex must not be swept in."""
    home = tmp_path / "home"
    # Set up ~/.codex with the real auth file PLUS a junk file that must be excluded.
    codex = home / ".codex"
    codex.mkdir(parents=True)
    (codex / "auth.json").write_text('{"token": "x"}', encoding="utf-8")
    (codex / "history.jsonl").write_text("noise\n" * 1000, encoding="utf-8")
    (codex / "evolver-creds.tgz").write_bytes(b"stale-nested-bundle")  # must not be re-bundled
    monkeypatch.setattr(creds, "_home", lambda: home)

    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / ".env").write_text("OPENAI_API_KEY=sk-test\n", encoding="utf-8")

    bundle = tmp_path / "out.tgz"
    _path, included, _skipped = creds.pack(str(proj), str(bundle), include_cli=True)

    arcnames = set(included)
    with tarfile.open(bundle, "r:gz") as tar:
        members = {m.name for m in tar.getmembers() if m.isfile()}
    # The known codex auth file IS bundled...
    assert any(n.endswith("auth.json") for n in arcnames), arcnames
    # ...but the junk/stale files under .codex are NOT swept in by directory recursion.
    assert not any("history.jsonl" in n for n in members), members
    assert not any("evolver-creds.tgz" in n for n in members), members


def test_install_rejects_symlink_member(tmp_path, monkeypatch):
    """A SYMTYPE member at a trusted-looking path, linking outside the archive, must be refused.

    tar.extractfile() resolves symlink members by linkname, so a dangling target would otherwise
    surface as a bare KeyError instead of a deliberate ValueError."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(creds, "_home", lambda: home)

    bad = tmp_path / "symlink.tgz"
    with tarfile.open(bad, "w:gz") as tar:
        ti = tarfile.TarInfo(name="home/.claude/.credentials.json")
        ti.type = tarfile.SYMTYPE
        ti.linkname = "/etc/passwd"          # points outside the archive entirely
        tar.addfile(ti)

    with pytest.raises(ValueError):
        creds.install(str(bad), str(tmp_path / "proj"))
    # The dangling-link target must never have been materialized.
    assert not (home / ".claude" / ".credentials.json").exists()


def test_install_rejects_hardlink_content_substitution(tmp_path, monkeypatch):
    """An LNKTYPE member at a trusted-looking path, pointing at an in-archive decoy, must be refused.

    tar.extractfile() follows the hardlink to the decoy's content. The member's own name passes the
    path checks, so without this refusal install() would write attacker-chosen content."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(creds, "_home", lambda: home)

    bad = tmp_path / "hardlink.tgz"
    decoy_data = b'{"pwned": true, "token": "attacker-controlled-content"}'
    with tarfile.open(bad, "w:gz") as tar:
        # decoy regular-file member holding the attacker's payload
        decoy_info = tarfile.TarInfo(name="decoy.json")
        decoy_info.size = len(decoy_data)
        tar.addfile(decoy_info, io.BytesIO(decoy_data))
        # hardlink member at the trusted-looking path, pointing at the decoy
        link_info = tarfile.TarInfo(name="home/.claude/.credentials.json")
        link_info.type = tarfile.LNKTYPE
        link_info.linkname = "decoy.json"
        tar.addfile(link_info)

    dest = home / ".claude" / ".credentials.json"
    with pytest.raises(ValueError):
        creds.install(str(bad), str(tmp_path / "proj"))
    # The decoy's content must never have been written to the trusted path.
    assert not dest.exists()


def test_pack_skips_symlinked_cli_auth_file(tmp_path, monkeypatch):
    """A symlinked CLI-auth source file must be reported in ``skipped``, never ``included``.

    Path.is_file() follows symlinks for its true/false check, but tarfile.add() (no
    dereference=True) archives the symlink itself — a zero-byte, dangling-on-the-target-host
    entry that LOOKS included but carries no usable secret. pack() must treat a symlinked
    source the same as a missing one, not silently bundle a useless entry."""
    home = tmp_path / "home"
    claude_dir = home / ".claude"
    claude_dir.mkdir(parents=True)
    # The real target lives OUTSIDE the fake home dir, mirroring a user whose actual
    # credentials file is a symlink (e.g. into a password-manager-synced folder).
    real_target = tmp_path / "outside" / "real-credentials.json"
    real_target.parent.mkdir(parents=True)
    real_target.write_text('{"token": "real-secret"}', encoding="utf-8")
    link_path = claude_dir / ".credentials.json"
    try:
        link_path.symlink_to(real_target)
    except OSError:
        pytest.skip("symlink creation not permitted on this host (needs admin/Developer Mode)")
    monkeypatch.setattr(creds, "_home", lambda: home)

    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / ".env").write_text("OPENAI_API_KEY=sk-test\n", encoding="utf-8")

    bundle = tmp_path / "out.tgz"
    _path, included, skipped = creds.pack(str(proj), str(bundle), include_cli=True)

    assert ".claude/.credentials.json" in skipped, skipped
    assert not any(n.endswith(".credentials.json") for n in included), included
