#!/usr/bin/env bash
# Evolver worker bootstrap — Linux / AWS EC2 spot (idempotent, paste-and-go).
#
# Joins the Tailscale mesh, pulls the repo + .env, and runs N auto-sized workers against the shared
# Postgres brain (EVOLVER_DB_URL). One box auto-sizes to its own cores: a 16-vCPU c8gd ≈ 6 workers,
# a 2-vCPU box ≈ 1. Workers use the provider API keys from .env; CLI backends stay on the coordinator.
# Re-running this script is safe (it updates + relaunches).
#
#   EVOLVER_DB_URL=postgresql://evolver:PW@<coordinator-tailnet-ip>:5432/evolver \
#   TS_AUTHKEY=tskey-... CREDS_BUNDLE=/tmp/evolver-creds.tgz \
#   bash deploy/bootstrap.sh
set -euo pipefail

# ---- config (env vars; sane defaults) ------------------------------------------------------------
# EVOLVER_DB_URL may be passed here OR arrive inside the creds bundle's .env (preferred — keeps the
# Postgres password out of AWS metadata). It's resolved + required after the bundle is installed.
EVOLVER_DB_URL="${EVOLVER_DB_URL:-}"
REPO_URL="${EVOLVER_REPO:-https://github.com/JosephDemarest/Evolver.git}"
REPO_DIR="${EVOLVER_DIR:-$HOME/Evolver}"
TASK="${EVOLVER_TASK:-example_vecops}"
TS_AUTHKEY="${TS_AUTHKEY:-}"          # Tailscale auth key (skip if the host is already on the tailnet)
CREDS_BUNDLE="${CREDS_BUNDLE:-}"      # path to evolver-creds.tgz from `evolver creds pack` on the coordinator
EXTRAS="${EVOLVER_EXTRAS:---extra postgres --extra crunch}"
# Candidate code is untrusted + LLM-generated: the DEFAULT is hardened container isolation.
# Step 4b below ensures Docker + the evolver-sandbox image are present; an operator may opt OUT
# explicitly with EVOLVER_SANDBOX=subprocess (runs candidates WITHOUT isolation). Never silently
# downgrade — if docker is the mode but can't be set up, the script FAILS LOUDLY.
export EVOLVER_SANDBOX="${EVOLVER_SANDBOX:-docker}"
SANDBOX_IMAGE="${EVOLVER_SANDBOX_IMAGE:-evolver-sandbox}"

log(){ printf '\n\033[1;36m[bootstrap]\033[0m %s\n' "$*"; }

# ---- 1. uv ---------------------------------------------------------------------------------------
if ! command -v uv >/dev/null 2>&1; then
  log "installing uv"; curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$PATH"

# ---- 2. Tailscale (private mesh; Postgres is bound to the tailnet, never public) ------------------
if [ -n "$TS_AUTHKEY" ]; then
  command -v tailscale >/dev/null 2>&1 || { log "installing tailscale"; curl -fsSL https://tailscale.com/install.sh | sh; }
  log "joining tailnet"; sudo tailscale up --authkey="$TS_AUTHKEY" --hostname="evolver-$(hostname)" --ssh || true
fi

# ---- 3. code -------------------------------------------------------------------------------------
if [ -d "$REPO_DIR/.git" ]; then
  log "updating repo"; git -C "$REPO_DIR" pull --ff-only || true
else
  log "cloning $REPO_URL"; git clone "$REPO_URL" "$REPO_DIR"
fi
cd "$REPO_DIR"

# ---- 4. deps -------------------------------------------------------------------------------------
log "syncing deps ($EXTRAS)"; uv sync $EXTRAS

# ---- 4b. sandbox isolation (Docker) — REQUIRED unless the operator opts out explicitly ----------
# The worker runs untrusted, LLM-generated candidate code. In the default (docker) mode we must
# have a working Docker daemon AND the hardened evolver-sandbox image, or we refuse to launch —
# better a loud failure with remediation than silently running candidates with no isolation.
if [ "$EVOLVER_SANDBOX" = "docker" ]; then
  if ! command -v docker >/dev/null 2>&1; then
    log "installing docker"; curl -fsSL https://get.docker.com | sh \
      || { echo "ERROR: docker install failed." >&2; exit 1; }
  fi
  # Let the run user talk to the daemon without sudo (effective on the NEXT login).
  sudo usermod -aG docker "$(id -un)" 2>/dev/null || true
  # Build the hardened image from the repo root (Dockerfile lives at "$REPO_DIR/Dockerfile").
  log "building sandbox image '$SANDBOX_IMAGE'"
  if ! sudo docker build -t "$SANDBOX_IMAGE" "$REPO_DIR"; then
    cat >&2 <<EOF
ERROR: could not build the '$SANDBOX_IMAGE' sandbox image (Docker required for isolation).
Candidate code is untrusted + LLM-generated, so the default refuses to run without it. Either:
  - fix Docker (is the daemon running? \`sudo systemctl start docker\`; re-login for the docker group), or
  - run UNSAFELY without isolation by re-invoking with: EVOLVER_SANDBOX=subprocess bash deploy/bootstrap.sh
EOF
    exit 1
  fi
  # Verify the image is actually present (build "succeeded" but image missing => fail closed).
  if ! sudo docker image inspect "$SANDBOX_IMAGE" >/dev/null 2>&1; then
    echo "ERROR: '$SANDBOX_IMAGE' image not found after build — refusing to launch without isolation." >&2
    exit 1
  fi
  export EVOLVER_SANDBOX_IMAGE="$SANDBOX_IMAGE"
  log "sandbox image '$SANDBOX_IMAGE' ready (candidates run in hardened containers)"
else
  log "WARNING: EVOLVER_SANDBOX=$EVOLVER_SANDBOX — candidate code runs WITHOUT container isolation (operator opt-out)"
fi

# ---- 5. credentials (.env) — pulled privately over Tailscale, NEVER via AWS metadata/S3 ----------
if [ -n "$CREDS_BUNDLE" ] && [ -f "$CREDS_BUNDLE" ]; then
  log "installing creds bundle"; uv run evolver creds install "$CREDS_BUNDLE" --project .
fi
if [ ! -f .env ]; then
  cat >&2 <<EOF
ERROR: no .env in $REPO_DIR.
Pack one on the coordinator (it bundles .env as-is — make sure EVOLVER_DB_URL is IN that .env so the
bundle carries it) and push it over Tailscale:
  (coordinator) uv run evolver creds pack --out evolver-creds.tgz
                rsync evolver-creds.tgz <this-host-tailnet-ip>:/tmp/
  (here)        CREDS_BUNDLE=/tmp/evolver-creds.tgz bash deploy/bootstrap.sh
EOF
  exit 1
fi
# Resolve the shared DB URL from the env or the bundle's .env, then require it. Keep .env in sync.
if [ -z "$EVOLVER_DB_URL" ]; then
  EVOLVER_DB_URL="$(grep -m1 '^EVOLVER_DB_URL=' .env | cut -d= -f2- || true)"
fi
: "${EVOLVER_DB_URL:?no EVOLVER_DB_URL in the environment or .env — the bundle must carry it (the coordinator appends it on \`creds pack\`)}"
export EVOLVER_DB_URL
grep -q '^EVOLVER_DB_URL=' .env || echo "EVOLVER_DB_URL=$EVOLVER_DB_URL" >> .env   # share the brain (idempotent)

# ---- 5b. co-resident process RAM reserve (e.g. a local Ollama server) — warn only, NEVER block ---
# EVOLVER_RESERVE_GB carves out host RAM the autosizer must never claim for candidates. Motivating
# case: a local Ollama server isn't a candidate subprocess, so it's outside every per-candidate
# memory cap, and it can lazy-load a model (growing by several GB) AFTER autosize() already sized
# workers off one free-RAM snapshot — the swarm then grows into RAM Ollama expects, and the host
# freezes. This script is meant to run unattended (paste-and-go / AWS user-data), so it must never
# block on a prompt: just detect the common trigger, warn loudly to stderr, and proceed. An operator
# who wants the reserve applied can set EVOLVER_RESERVE_GB (or add it to .env) and re-run.
if [ -z "${EVOLVER_RESERVE_GB:-}" ] && ! grep -q '^EVOLVER_RESERVE_GB=' .env 2>/dev/null; then
  ollama_detected=0
  command -v ollama >/dev/null 2>&1 && ollama_detected=1
  if [ "$ollama_detected" -eq 0 ] && command -v curl >/dev/null 2>&1 \
     && curl -fsS --max-time 1 http://127.0.0.1:11434/ >/dev/null 2>&1; then
    ollama_detected=1
  fi
  if [ "$ollama_detected" -eq 1 ]; then
    cat >&2 <<EOF
WARNING: detected a local Ollama install/listener (port 11434). Ollama isn't a candidate
subprocess, so evolver autosize can't see it and won't reserve RAM for it — if it lazy-loads a
model after this run is sized, the host can freeze. Consider setting EVOLVER_RESERVE_GB (e.g. 8 for
a 7B-class model) in .env or the environment, then re-running. Proceeding WITHOUT a reserve.
EOF
  fi
fi

# ---- 6. launch the detached, auto-sized swarm (one per host) -------------------------------------
# `evolver up` is the cross-platform replacement for the old per-worker command: it auto-sizes to
# this host, pools the workers internally, and runs DETACHED (survives this shell / SSH; logs to
# runs/up.log; stop with `evolver stop`). Every host running `up` against the
# same EVOLVER_DB_URL drains the one shared queue and converges on one champion.
uv run evolver autosize --project . || true
# Build the launch argv as an ARRAY and run it directly — never eval an interpolated string, or a
# quote/space in a value (e.g. a Postgres password) could break the command or inject into it.
up_cmd=(env "EVOLVER_DB_URL=$EVOLVER_DB_URL" "EVOLVER_SANDBOX=$EVOLVER_SANDBOX" \
        "EVOLVER_SANDBOX_IMAGE=${EVOLVER_SANDBOX_IMAGE:-$SANDBOX_IMAGE}" \
        uv run evolver up --task "$TASK" --project .)
# In docker mode `up`'s workers shell out to `docker`. The `usermod -aG docker` above only takes
# effect on the NEXT login, so activate the group for this launch via `sg docker` when it isn't
# active yet (subprocess mode needs no docker, so launch directly).
if [ "$EVOLVER_SANDBOX" = "docker" ] && ! id -nG | tr ' ' '\n' | grep -qx docker \
   && command -v sg >/dev/null 2>&1; then
  # `sg docker -c` takes a single command STRING; rebuild it with printf %q so every value stays
  # safely quoted (still no eval, no injection).
  sg docker -c "$(printf '%q ' "${up_cmd[@]}")"
else
  "${up_cmd[@]}"
fi

log "launched the detached, auto-sized swarm on $(nproc) vCPU"
log "logs:    tail -f $REPO_DIR/runs/up.log"
log "stop:    uv run evolver stop --project ."
log "status:  uv run evolver status --project ."   # .env carries EVOLVER_DB_URL; never print it
