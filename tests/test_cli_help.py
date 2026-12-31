"""`evolver <cmd> --help` must not crash the legacy Windows console.

Click/Rich write help to stdout; a non-ASCII glyph in a DOCSTRING (arrows, em dashes, bullets,
superscripts) raised UnicodeEncodeError under the cp1252 console. The fix replaced those glyphs in
all user-facing docstrings/help with ASCII. The real, testable invariant is that every command's
help TEXT is ASCII-only (the Rich panel borders themselves are box-drawing chars and are out of
scope -- a UTF-8 console renders them fine; the historical crash was the docstring content)."""
from __future__ import annotations

from typer.testing import CliRunner

from evolver.cli import app, ping

runner = CliRunner()


def _help_texts():
    """Yield (label, text) for every command's help/docstring across the app and its sub-apps."""
    apps = [("", app)]
    for grp in app.registered_groups:           # backend / swarm / creds sub-apps
        apps.append((grp.name or "", grp.typer_instance))
    for prefix, a in apps:
        if a is None:
            continue
        for cmd in a.registered_commands:
            doc = cmd.help or (cmd.callback.__doc__ if cmd.callback else None) or ""
            yield f"{prefix} {cmd.name or (cmd.callback.__name__ if cmd.callback else '?')}", doc
        if a.info.help:                          # the Typer group's own help string
            yield f"{prefix} <group>", a.info.help


def test_all_command_help_is_ascii():
    offenders = []
    for label, text in _help_texts():
        try:
            text.encode("ascii")
        except UnicodeEncodeError:
            bad = sorted({ch for ch in text if ord(ch) > 127})
            offenders.append((label.strip(), bad))
    assert not offenders, f"non-ASCII glyphs in help text (crash --help on Windows): {offenders}"


def test_top_level_help_runs():
    res = runner.invoke(app, ["--help"])
    assert res.exit_code == 0
    assert res.exception is None, res.exception


def test_ping_help_no_unicode_crash():
    """The primary offender: `ping`'s docstring had a '->' rendered as an arrow glyph."""
    res = runner.invoke(app, ["ping", "--help"])
    assert res.exit_code == 0
    assert res.exception is None, res.exception
    # The docstring itself (the bit that crashed on the cp1252 console) must be ASCII-only.
    (ping.__doc__ or "").encode("ascii")
    assert "reserve -> commit" in (ping.__doc__ or ""), "ping docstring should use the ASCII arrow"
