"""Static checks over the deploy scripts and docs. Text only, so they run without pwsh or bash.

Two things matter here: EVOLVER_RESERVE_GB stays discoverable, and no script builds a database URL from
an unescaped password or prints one.
"""
from __future__ import annotations

import re
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _deploy_file(name: str) -> str:
    return (_REPO_ROOT / "deploy" / name).read_text(encoding="utf-8")


def test_bootstrap_ps1_references_evolver_reserve_gb():
    assert "EVOLVER_RESERVE_GB" in _deploy_file("bootstrap.ps1")


def test_bootstrap_sh_references_evolver_reserve_gb():
    assert "EVOLVER_RESERVE_GB" in _deploy_file("bootstrap.sh")


def test_env_example_documents_evolver_reserve_gb():
    """.env.example is the first place a new operator looks for any EVOLVER_* override."""
    text = (_REPO_ROOT / ".env.example").read_text(encoding="utf-8")
    assert "EVOLVER_RESERVE_GB" in text


def test_deploy_doc_documents_evolver_reserve_gb():
    """docs/DEPLOY.md is where the sizing rationale (why a co-resident process needs a carve-out)
    actually lives -- .env.example only has room for a one-line comment."""
    text = (_REPO_ROOT / "docs" / "DEPLOY.md").read_text(encoding="utf-8")
    assert "EVOLVER_RESERVE_GB" in text


def test_bootstrap_ps1_prompt_has_a_skippable_default():
    """The PowerShell prompt must be a bare-Enter-to-accept default, not a hard block -- this
    script already runs unattended-ish (params default from env vars), so a mandatory prompt
    would be a regression. Guards against someone replacing the Read-Host default with a bare
    Read-Host that has no fallback."""
    text = _deploy_file("bootstrap.ps1")
    assert "Read-Host" in text
    # the line(s) around EVOLVER_RESERVE_GB must supply a default the operator can just Enter past
    assert "reserveInput = \"8\"" in text or "$reserveInput = \"8\"" in text


def test_bootstrap_sh_never_blocks_on_reserve_detection():
    """bootstrap.sh is documented as a one-liner for automated/AWS-userdata contexts, so the
    EVOLVER_RESERVE_GB detection must warn and continue -- never read a prompt or exit non-zero
    on Ollama's absence/presence alone."""
    text = _deploy_file("bootstrap.sh")
    # No interactive read tied to the reserve check.
    reserve_idx = text.index("EVOLVER_RESERVE_GB")
    window = text[reserve_idx - 200 : reserve_idx + 1500]
    assert "read -p" not in window and "read -r" not in window


# The unsafe pattern: raw interpolation of the password directly between the
# scheme's userinfo colon and the '@' host separator.
_UNSAFE_RAW_INTERPOLATION_PATTERN = "postgresql://evolver:$PgPassword@"


def test_bootstrap_ps1_does_not_build_db_url_via_raw_interpolation():
    """PowerShell does not URL-encode on interpolation, so '@' in a password would split the host."""
    text = _deploy_file("bootstrap.ps1")
    assert _UNSAFE_RAW_INTERPOLATION_PATTERN not in text


def test_bootstrap_ps1_uses_uribuilder_for_db_url():
    """The replacement construct: [System.UriBuilder] (or the bare [uri]/[UriBuilder] alias),
    assigning .Password from the raw $PgPassword requires percent-encoding it first via
    [uri]::EscapeDataString -- UriBuilder's own Password setter alone does NOT escape a literal
    space or ':' in the password, so encoding must be
    explicit, not implicit in the setter."""
    text = _deploy_file("bootstrap.ps1")
    assert "UriBuilder" in text
    assert "EscapeDataString" in text
    assert ".Password = $PgPassword" not in text, (
        "assigning the raw password directly to UriBuilder.Password skips percent-encoding "
        "for characters (e.g. a literal space) that UriBuilder does not escape on its own"
    )


def test_bootstrap_ps1_never_echoes_the_assembled_db_url():
    """The actual credential-exposure instance: printing the fully-assembled EVOLVER_DB_URL (which
    embeds the cleartext Postgres password) as copy-paste guidance for another host. Check every
    Log/Write-Host call site rather than just grepping for the variable name, so this test fails only
    when the *assembled value* is actually being logged/printed -- not merely referenced (e.g. in a
    comment, or written to .env, which is expected and fine)."""
    text = _deploy_file("bootstrap.ps1")

    # Every call site of the script's own logging helpers, plus any Write-Host/Write-Output.
    print_call_pattern = re.compile(r"^\s*(Log|Write-Host|Write-Output)\b.*$", re.MULTILINE)
    offending_lines: list[str] = []
    for match in print_call_pattern.finditer(text):
        line = match.group(0)
        # A print/log call that both interpolates the assembled URL variable AND is a print call.
        if "$env:EVOLVER_DB_URL" in line or "$($env:EVOLVER_DB_URL)" in line:
            offending_lines.append(line)

    assert not offending_lines, (
        "bootstrap.ps1 logs/prints the assembled EVOLVER_DB_URL (embeds the cleartext Postgres "
        f"password) via: {offending_lines!r}"
    )


def test_bootstrap_ps1_points_at_creds_pack_instead_of_url_echo():
    """The safe replacement guidance: point the operator at the already-documented, already-safer
    `evolver creds pack` bundle flow (docs/DEPLOY.md's Section 1) instead of hand-copying a URL."""
    text = _deploy_file("bootstrap.ps1")
    assert "creds pack" in text


def test_bootstrap_sh_never_echoes_the_db_url():
    """The Postgres password is embedded in EVOLVER_DB_URL, so no log line may expand it."""
    text = _deploy_file("bootstrap.sh")
    offending = [ln for ln in text.splitlines()
                 if re.match(r"\s*(log|echo|printf)\b", ln) and "$EVOLVER_DB_URL" in ln
                 and ">> .env" not in ln]
    assert not offending, offending
