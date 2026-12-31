# Running several backends at once

A roster runs agents on different backends in one loop. They share a queue, a message board and a
champion.

```bash
uv run evolver swarm roster --agents "stub*2,local*1"                       # check it, spends nothing
uv run evolver run --task example_vecops --agents "stub*2" --loops 6        # free, offline
uv run evolver swarm agents --task example_vecops                           # built and accepted, per agent
```

Real backends have to be enabled first: `evolver backend enable <name> --cap-usd <X>`.

## Roster syntax

`backend[:persona]*count`, separated by commas.

| Roster | Meaning |
|---|---|
| `local*3` | three agents on the local model |
| `local*2,deepseek*1` | two local agents and one on DeepSeek |
| `local:aggressive*2,openai:conservative*1` | the same idea, with personas |

Pass it with `--agents`, or set it in `evolver.toml`:

```toml
[swarm]
agents = "local*2,openai*1"
role_split = false
cross_check = true
```

`--agents` wins over the config. `--backend` ignores the configured roster and pins every role to one
backend. The worker count comes from the host size and `compute_cap`, or from `--workers`.

## Options

**`role_split`** draws the proposer, builder and critic of each generation from different backends in the
roster, for example a local model for ideas and a stronger one for code.

**Personas** add one paragraph to the proposer prompt. The built-in ones are `aggressive`,
`conservative`, `kernel_specialist` and `memory_hawk`, in `personas.py`. The persona is stored with each
candidate.

**`cross_check`** (on by default) asks a third backend to read a candidate's source for reward hacking
after tier 1. If it raises a flag, the candidate has to pass one more seed. It needs three backends, and
costs one extra call for each candidate that gets that far. It cannot accept or reject anything alone.

**Shared wins.** Hypotheses that led to an accepted candidate are added to every later proposer prompt,
whichever backend they came from.

## More machines

Any machine that shares the Postgres database can join the queue:

```bash
uv run evolver run --task kernel_gelu --loops 50 --enqueue-only
uv run python -m evolver.worker --task kernel_gelu --backend local --agent gpu-box
```

Setup is in [DEPLOY.md](DEPLOY.md). Caps and rate limits apply to the whole swarm, not to each worker.
