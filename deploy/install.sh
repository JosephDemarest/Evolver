#!/usr/bin/env bash
# Evolver one-line installer — bootstrap a fresh Linux host from nothing to a running worker fleet.
#
# A fresh box (Ubuntu/Debian/Fedora/Arch, bare EC2, etc.) runs this single line:
#
#   curl -fsSL https://raw.githubusercontent.com/JosephDemarest/Evolver/HEAD/deploy/install.sh | bash
#
# It installs the two prerequisites this repo can't assume (git + uv), clones (or updates) the repo,
# then hands off to deploy/bootstrap.sh — which joins Tailscale, installs the .env creds bundle,
# and launches the detached, auto-sized swarm via `evolver up`. This script is the thin
# "get the code onto a clean machine" layer; bootstrap.sh owns the Evolver-specific setup, so we do
# NOT duplicate its logic — we only forward the environment it reads.
#
# Idempotent: re-running updates the checkout (git pull) and relaunches; safe to curl | bash again.
#
# Configuration is entirely via environment variables (all optional except the creds path / DB URL
# that bootstrap.sh itself requires). Pass them on the curl line, e.g.:
#
#   curl -fsSL .../deploy/install.sh | TS_AUTHKEY=tskey-... CREDS_BUNDLE=/tmp/evolver-creds.tgz bash
#
#   EVOLVER_REPO     git URL to clone            (default: this repo's origin)
#   EVOLVER_DIR      clone destination           (default: $HOME/Evolver)
#   TS_AUTHKEY       Tailscale auth key          -> bootstrap.sh joins the tailnet
#   CREDS_BUNDLE     path to evolver-creds.tgz   -> bootstrap.sh installs .env (API keys + DB URL)
#   EVOLVER_DB_URL   shared Postgres brain URL   (usually arrives inside the creds bundle instead)
#   EVOLVER_TASK     task id to work on          (default: bootstrap.sh's example_vecops)
#   EVOLVER_SANDBOX  isolation mode              (default: bootstrap.sh's 'docker' container isolation)
#   EVOLVER_EXTRAS   uv sync extras              (default: bootstrap.sh's '--extra postgres --extra crunch')
set -euo pipefail

# ---- config --------------------------------------------------------------------------------------
# Default repo URL: this checkout's own origin (https://github.com/JosephDemarest/Evolver.git). If
# you fork/relocate the repo, override with EVOLVER_REPO=... on the curl line.
REPO_URL="${EVOLVER_REPO:-https://github.com/JosephDemarest/Evolver.git}"
# Clone destination. Exported so the handed-off bootstrap.sh (which also reads EVOLVER_DIR) targets
# the SAME directory we cloned into, rather than its own default.
EVOLVER_DIR="${EVOLVER_DIR:-$HOME/Evolver}"
export EVOLVER_DIR

banner(){ printf '\n\033[1;35m========================================\n  %s\n========================================\033[0m\n' "$*"; }
log(){ printf '\033[1;36m[install]\033[0m %s\n' "$*"; }
warn(){ printf '\033[1;33m[install] WARN:\033[0m %s\n' "$*" >&2; }

banner "Evolver installer"
log "repo : $REPO_URL"
log "dir  : $EVOLVER_DIR"

# ---- 1. git (best-effort via the distro package manager; needs sudo) -----------------------------
# We try the common package managers in turn. If none is found or the install fails, we don't abort
# immediately — a box may already have git on PATH under an unusual setup; the explicit check after
# this block is the real gate.
if ! command -v git >/dev/null 2>&1; then
  log "git not found — attempting install via the system package manager"
  if command -v apt-get >/dev/null 2>&1; then
    sudo apt-get update -y && sudo apt-get install -y git
  elif command -v dnf >/dev/null 2>&1; then
    sudo dnf install -y git
  elif command -v yum >/dev/null 2>&1; then
    sudo yum install -y git
  elif command -v pacman >/dev/null 2>&1; then
    sudo pacman -Sy --noconfirm git
  elif command -v zypper >/dev/null 2>&1; then
    sudo zypper install -y git
  elif command -v apk >/dev/null 2>&1; then
    sudo apk add git
  else
    warn "no known package manager found; install git manually if the next step fails"
  fi
fi
command -v git >/dev/null 2>&1 || { warn "git is still unavailable — cannot continue"; exit 1; }

# ---- 2. uv (the official installer; no sudo, installs to ~/.local/bin) ---------------------------
if ! command -v uv >/dev/null 2>&1; then
  log "installing uv (astral.sh official installer)"
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
# uv lands in ~/.local/bin; make sure it's on PATH for the rest of this script AND for bootstrap.sh.
export PATH="$HOME/.local/bin:$PATH"
command -v uv >/dev/null 2>&1 || { warn "uv install failed — see astral.sh/uv"; exit 1; }

# ---- 3. clone or update the repo -----------------------------------------------------------------
if [ -d "$EVOLVER_DIR/.git" ]; then
  log "existing checkout found — updating ($EVOLVER_DIR)"
  git -C "$EVOLVER_DIR" pull --ff-only || warn "git pull failed (continuing with the existing checkout)"
else
  log "cloning into $EVOLVER_DIR"
  # Parent dir may not exist yet (e.g. a custom EVOLVER_DIR); create it so the clone lands.
  mkdir -p "$(dirname "$EVOLVER_DIR")"
  git clone "$REPO_URL" "$EVOLVER_DIR"
fi
cd "$EVOLVER_DIR"

# ---- 4. hand off to the Evolver bootstrap --------------------------------------------------------
BOOTSTRAP="$EVOLVER_DIR/deploy/bootstrap.sh"
[ -f "$BOOTSTRAP" ] || { warn "deploy/bootstrap.sh missing in $EVOLVER_DIR — bad checkout?"; exit 1; }

banner "handing off to deploy/bootstrap.sh"
log "what happened : installed git + uv, fetched the repo to $EVOLVER_DIR"
log "what's next   : bootstrap.sh joins Tailscale (if TS_AUTHKEY), installs .env, sizes + launches workers"
log "to watch them : tail -f $EVOLVER_DIR/runs/up.log        (stop: uv run evolver stop)"

# `exec` so bootstrap.sh replaces this process and inherits the full environment (TS_AUTHKEY,
# CREDS_BUNDLE, EVOLVER_DB_URL, EVOLVER_TASK, EVOLVER_SANDBOX, EVOLVER_EXTRAS, EVOLVER_DIR, PATH).
exec bash "$BOOTSTRAP"
