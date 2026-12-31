#!/usr/bin/env bash
# AWS EC2 user-data (cloud-init) — boots an Evolver worker that auto-joins the swarm on first start.
# Paste into the launch template's "User data" and replace the <PLACEHOLDERS>. Runs as root on boot.
#
# Secrets policy: ONLY the (ephemeral) Tailscale key lives in this metadata. The provider API keys and
# EVOLVER_DB_URL arrive privately over Tailscale inside the creds bundle (evolver creds pack), never
# via instance metadata or S3. Works on arm64 (c8gd/Graviton) and x86 alike — deps are wheels.
set -euxo pipefail

TS_AUTHKEY="<TAILSCALE_EPHEMERAL_AUTHKEY>"   # ephemeral + tagged key (tag:evolver), pre-approved
COORD_HOST="<COORDINATOR_TAILNET_HOST>"      # coordinator MagicDNS name, e.g. evolver-coordinator
RUN_USER="ubuntu"                            # unprivileged user that owns the workers
TASK="example_vecops"
REPO_URL="https://github.com/JosephDemarest/Evolver.git"

export DEBIAN_FRONTEND=noninteractive
apt-get update -y && apt-get install -y git curl rsync

# --- join the private tailnet (Postgres is reachable only here) ---
curl -fsSL https://tailscale.com/install.sh | sh
# Disable xtrace JUST for the line carrying the secret so the auth key never lands in the
# cloud-init logs; restore it immediately after (only if it was on, so this is safe under set +x).
case $- in *x*) _xtrace=1;; *) _xtrace=0;; esac
set +x
tailscale up --authkey="$TS_AUTHKEY" --hostname="evolver-$(hostname)" --ssh
[ "$_xtrace" = 1 ] && set -x
for _ in $(seq 1 30); do tailscale status >/dev/null 2>&1 && break; sleep 2; done

# --- pull the creds bundle from the coordinator over Tailscale SSH (carries .env + EVOLVER_DB_URL) ---
# The coordinator must have run `evolver creds pack` (bundle at ~/evolver-creds.tgz). Alternatively
# PUSH it from the coordinator: rsync evolver-creds.tgz <this-host>:/tmp/  (then run bootstrap.sh).
sudo -u "$RUN_USER" -H bash -lc "rsync -az '${COORD_HOST}:evolver-creds.tgz' /tmp/evolver-creds.tgz" \
  || echo 'WARN: creds pull failed — push the bundle from the coordinator and re-run bootstrap.sh'

# --- run the worker bootstrap as the unprivileged user (tailscale already up -> TS_AUTHKEY empty) ---
sudo -u "$RUN_USER" -H bash -lc "
  set -e
  git clone '$REPO_URL' ~/Evolver 2>/dev/null || (cd ~/Evolver && git pull --ff-only || true)
  cd ~/Evolver
  CREDS_BUNDLE=/tmp/evolver-creds.tgz EVOLVER_TASK='$TASK' TS_AUTHKEY='' bash deploy/bootstrap.sh
"
