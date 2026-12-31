# Evolver coordinator bootstrap — an always-on Windows host. Run from the repo root in PowerShell 7+.
#
# Stands up the shared Postgres "brain", initializes the project into it, and starts the local
# coordinator run (codex/agy + API backends; Windows Job-Object memory caps cover this host). Other
# hosts (Linux, AWS) then join with deploy/bootstrap.sh against the same EVOLVER_DB_URL.
#
#   pwsh deploy/bootstrap.ps1 -PgPassword 'a-strong-password' -TsAuthKey 'tskey-...'
#
param(
  [string]$PgPassword = $env:EVOLVER_PG_PASSWORD,   # Postgres password for the 'evolver' role (required)
  [string]$TailnetIp  = "",                          # coordinator tailnet IP (auto-detected via tailscale)
  [string]$Task       = "example_vecops",
  [string]$Project    = ".",
  [string]$Roster     = "",                          # e.g. "codex,agy,openai_gpt5"; empty = policy routing
  [int]   $Loops      = 10000,
  [string]$TsAuthKey  = $env:TS_AUTHKEY
)
$ErrorActionPreference = "Stop"
function Log($m) { Write-Host "`n[bootstrap] $m" -ForegroundColor Cyan }

if (-not $PgPassword) { throw "Pass -PgPassword (or set `$env:EVOLVER_PG_PASSWORD) — the shared Postgres needs one." }

# ---- 1. uv + deps (codex/agy already live + authed on this host) ---------------------------------
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
  Log "installing uv"; irm https://astral.sh/uv/install.ps1 | iex
}
Log "syncing deps (+ crunch + postgres)"; uv sync --extra crunch --extra postgres

# ---- 2. Tailscale (private mesh) -----------------------------------------------------------------
if ($TsAuthKey -and (Get-Command tailscale -ErrorAction SilentlyContinue)) {
  Log "joining tailnet"; tailscale up --authkey=$TsAuthKey --hostname="evolver-coordinator" | Out-Null
}
if (-not $TailnetIp) {
  if (Get-Command tailscale -ErrorAction SilentlyContinue) { $TailnetIp = (tailscale ip -4 2>$null | Select-Object -First 1) }
}
if (-not $TailnetIp) { throw "Could not determine the tailnet IP — pass -TailnetIp (e.g. 100.x.y.z). Workers connect to it." }
Log "coordinator tailnet IP: $TailnetIp"

# ---- 3. Postgres — bound to the tailnet only, never public ---------------------------------------
$dockerOk = $false
if (Get-Command docker -ErrorAction SilentlyContinue) { docker info *> $null; $dockerOk = ($LASTEXITCODE -eq 0) }
if ($dockerOk) {
  if (-not (docker ps -a --format '{{.Names}}' | Select-String -Quiet '^evolver-pg$')) {
    Log "starting Postgres 16 in Docker (volume evolverpg, bound to ${TailnetIp}:5432 + 127.0.0.1)"
    docker run -d --name evolver-pg --restart unless-stopped `
      -e POSTGRES_USER=evolver -e POSTGRES_PASSWORD=$PgPassword -e POSTGRES_DB=evolver `
      -v evolverpg:/var/lib/postgresql/data `
      -p "${TailnetIp}:5432:5432" -p "127.0.0.1:5432:5432" postgres:16 | Out-Null
    Start-Sleep -Seconds 6
  } else { Log "Postgres container 'evolver-pg' already exists" }
} else {
  Write-Host @"
[bootstrap] Docker isn't available/healthy on this host. Stand up Postgres one of these ways, then re-run:
  - Native installer:  winget install -e --id PostgreSQL.PostgreSQL.16
       then create role/db:  psql -U postgres -c "CREATE ROLE evolver LOGIN PASSWORD '$PgPassword'; CREATE DATABASE evolver OWNER evolver;"
       and set listen_addresses + a pg_hba line for the tailnet ($TailnetIp/32).
  - WSL Ubuntu:  sudo apt-get install -y postgresql && sudo -u postgres psql -c "CREATE ROLE evolver LOGIN PASSWORD '$PgPassword'; CREATE DATABASE evolver OWNER evolver;"
       then bind to the tailnet IP in postgresql.conf / pg_hba.conf.
"@ -ForegroundColor Yellow
  throw "Postgres not started automatically — see the note above, then re-run this script (it's idempotent)."
}

# ---- 4. init the project INTO Postgres + seed the gen-0 baseline ---------------------------------
# Build the URL with [UriBuilder] rather than raw string interpolation: PowerShell does not
# URL-encode on interpolation, so a password containing '@', ':', '/', '#', '%', or whitespace
# would mis-parse (the '@' case is the sharp one -- it gets read as the userinfo/host separator,
# breaking the connection silently or in a confusing way). [UriBuilder]'s own Password setter only
# escapes a subset of reserved characters (verified: it leaves a literal space or ':' as-is), so
# percent-encode the password ourselves with [uri]::EscapeDataString first -- verified end-to-end
# against psycopg.conninfo.conninfo_to_dict, which decodes the fully-escaped form back to the exact
# original password for all of the characters above, including the space that EscapeDataString-less
# UriBuilder leaves broken.
$pgUriBuilder = [System.UriBuilder]::new("postgresql", $TailnetIp, 5432, "/evolver")
$pgUriBuilder.UserName = "evolver"
$pgUriBuilder.Password = [uri]::EscapeDataString($PgPassword)
$env:EVOLVER_DB_URL = $pgUriBuilder.Uri.ToString()
Log "EVOLVER_DB_URL set -> shared Postgres"
# persist it for this project's .env so `evolver up` / workers pick it up
$envFile = Join-Path $Project ".env"
if (-not (Select-String -Path $envFile -Pattern '^EVOLVER_DB_URL=' -Quiet -ErrorAction SilentlyContinue)) {
  Add-Content -Path $envFile -Value "EVOLVER_DB_URL=$($env:EVOLVER_DB_URL)"
}
Log "init project into Postgres"; uv run evolver init --project $Project --task $Task

# ---- 4b. co-resident process RAM reserve (e.g. a local Ollama server) ----------------------------
# EVOLVER_RESERVE_GB carves out host RAM the autosizer must never claim for candidates. Motivating
# case: a local Ollama server isn't a candidate subprocess, so it's outside every per-candidate
# memory cap, and it can lazy-load a model (growing by several GB) AFTER autosize() already sized
# workers off one free-RAM snapshot — the swarm then grows into RAM Ollama expects, and the host
# freezes. Detect the common trigger (Ollama
# on PATH, or something already listening on its default port) and, if the operator hasn't already
# set a reserve, ask — defaulting to a value they can accept with a bare Enter.
$reserveAlreadySet = [bool]$env:EVOLVER_RESERVE_GB
if (-not $reserveAlreadySet) {
  $reserveAlreadySet = [bool](Select-String -Path $envFile -Pattern '^EVOLVER_RESERVE_GB=' -Quiet -ErrorAction SilentlyContinue)
}
$ollamaOnPath = [bool](Get-Command ollama -ErrorAction SilentlyContinue)
$ollamaPortBusy = [bool](Get-NetTCPConnection -LocalPort 11434 -State Listen -ErrorAction SilentlyContinue)
if (($ollamaOnPath -or $ollamaPortBusy) -and -not $reserveAlreadySet) {
  Write-Host @"
[bootstrap] Detected a local Ollama install/listener (port 11434). Ollama isn't a candidate
subprocess, so evolver autosize can't see it and won't reserve RAM for it — if it lazy-loads a
model after this run is sized, the host can freeze. Set EVOLVER_RESERVE_GB to carve out headroom
for it now (or press Enter to accept the suggested default; enter 0 to skip the reserve).
"@ -ForegroundColor Yellow
  $reserveInput = Read-Host "EVOLVER_RESERVE_GB (GB to reserve) [8]"
  if (-not $reserveInput) { $reserveInput = "8" }
  if ($reserveInput -ne "0") {
    $env:EVOLVER_RESERVE_GB = $reserveInput
    if (-not (Select-String -Path $envFile -Pattern '^EVOLVER_RESERVE_GB=' -Quiet -ErrorAction SilentlyContinue)) {
      Add-Content -Path $envFile -Value "EVOLVER_RESERVE_GB=$reserveInput"
    }
    Log "EVOLVER_RESERVE_GB=$reserveInput reserved for the co-resident process"
  } else {
    Log "skipping EVOLVER_RESERVE_GB (operator opted out)"
  }
}

# ---- 5. start the coordinator run (detached, auto-sized; Job-Object caps cover this host) --------
$upArgs = @("evolver","up","--task",$Task,"--project",$Project,"--loops",$Loops)
if ($Roster) { $upArgs += @("--agents",$Roster) }
Log "starting coordinator run"; uv run @upArgs

Log "coordinator is live. Bundle creds for the other hosts:  uv run evolver creds pack --out evolver-creds.tgz"
# The bundle carries EVOLVER_DB_URL (and the API keys) inside its .env -- never re-print the
# assembled URL here, or the cleartext Postgres password lands in this script's stdout/transcript.
Log "then push the bundle over Tailscale and run on each Linux/AWS box:  CREDS_BUNDLE=/tmp/evolver-creds.tgz TS_AUTHKEY=... bash deploy/bootstrap.sh"
