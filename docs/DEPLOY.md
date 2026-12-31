# Running on several machines

One machine needs none of this. SQLite is the default and works out of the box.

With several machines, one of them (the coordinator) runs Postgres. Every worker connects to it, takes
generations from the same queue, and shares the same caps and champion. The scripts use
[Tailscale](https://tailscale.com/) so Postgres is never exposed to the internet.

| Machine | Runs | Needs |
|---|---|---|
| Coordinator | Postgres, optionally workers | Docker, Tailscale, your `.env` |
| Workers | `evolver up` | Docker, Tailscale, the credentials bundle |

`EVOLVER_DB_URL` is the switch. When it is set, Evolver uses Postgres instead of SQLite.

## 1. Coordinator

On Windows, from a clone with a filled-in `.env`:

```powershell
pwsh deploy/bootstrap.ps1 -PgPassword '<strong password>'
```

This starts Postgres bound to the Tailscale address, creates the schema, adds `EVOLVER_DB_URL` to `.env`,
and starts workers. On Linux or macOS, run any Postgres server, set `EVOLVER_DB_URL` yourself, and run
`uv run evolver init`.

Then pack the credentials for the workers:

```bash
uv run evolver creds pack --out evolver-creds.tgz
```

The bundle is **plain text secrets**: your API keys and the database URL. Copy it over Tailscale only, and
delete it after use.

## 2. Linux workers

```bash
scp evolver-creds.tgz <worker>:/tmp/
# on the worker:
CREDS_BUNDLE=/tmp/evolver-creds.tgz TS_AUTHKEY=<key> bash deploy/bootstrap.sh
```

`bootstrap.sh` installs uv, joins the tailnet, clones the repository, installs the bundle, builds the
sandbox image and starts `evolver up`. It is safe to run again. If Docker is not usable it stops rather
than quietly running without isolation.

On a machine without a clone, `deploy/install.sh` installs git and uv first and then calls it:

```bash
curl -fsSL https://raw.githubusercontent.com/JosephDemarest/Evolver/HEAD/deploy/install.sh \
  | CREDS_BUNDLE=/tmp/evolver-creds.tgz TS_AUTHKEY=<key> bash
```

Read a script before you pipe it into a shell.

## 3. EC2 spot workers

Paste `deploy/aws-user-data.sh` into the launch template's user data and fill in the placeholders. Use an
ephemeral, tagged Tailscale key. The instance fetches the credentials bundle from the coordinator over
Tailscale SSH, so API keys never go into AWS metadata.

Losing a spot instance is fine. Its lease expires and another worker picks up the generation.

## 4. Watching and stopping

```bash
uv run evolver fleet --watch      # every worker, its cores and generation count
uv run evolver status             # leaderboard and spend, from any machine
tail -f runs/up.log               # the log on one worker
uv run evolver stop               # stop this machine
uv run evolver kill               # stop new calls everywhere
```

## Sizing

`evolver autosize` prints what a machine would use. It leaves headroom, and explicit settings always win.

### Leaving RAM for another process (`EVOLVER_RESERVE_GB`)

Autosize looks at free memory once, at startup. A local Ollama server may load a model minutes later and
need several GB that the workers have already claimed. Reserve it up front:

```
EVOLVER_RESERVE_GB=8
```

Set it in `.env` or in the environment. A real environment variable wins over `.env`.

## Testing against Postgres

The Postgres tests are skipped unless you give them a server. Use a scratch database, not your live one:

```bash
EVOLVER_TEST_PG_URL=postgresql://evolver:<password>@localhost:5432/evolver_test uv run pytest -k postgres
```

CI runs them against a Postgres service container.
