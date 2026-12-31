# Evolving a tournament model

The `crunch_model` contract evolves a predictive model instead of a kernel. The candidate writes
`train(X, y)` and `infer(model, X)`, and is scored on time periods it did not train on. It was built for
[CrunchDAO's DataCrunch](https://hub.crunchdao.com/competitions/datacrunch-2) competition, where the task
is to rank stocks within each period (a "moon").

## Offline demo

`crunch_synth` is a synthetic data set with a known signal. No download and no API key.

```bash
uv run evolver init --task crunch_synth
uv run evolver run  --task crunch_synth --backend stub --loops 3 --workers 1
```

| Generation | Model | Result |
|---|---|---|
| 1 | linear fit that finds the signal | accepted |
| 2 | nearest neighbour that memorizes the training rows | rejected, no gain on later periods |
| 3 | constant prediction | rejected, constant output |

## How a candidate is scored

- Periods are split by time. `crunch_datacrunch` trains on the first 70% and scores on the last 30%.
- The score is the mean correlation per period: Spearman for `crunch_synth`, Pearson for
  `crunch_datacrunch`, which is what the competition uses.
- The candidate and its parent are scored on the same periods. The mean gain has to beat a minimum and a
  two standard error band, in both verification tiers.

The validation targets are masked in the process that runs the candidate, but the data files are still
readable from there. Read the winning source before you submit it. See the
[threat model](ARCHITECTURE.md#threat-model).

## Real data

1. Install the extra and download the data. The setup token is on the competition's submit page.

   ```bash
   uv sync --extra crunch
   uv run crunch setup datacrunch-2 <your-project> --token <TOKEN> --size small
   ```

2. Point Evolver at the folder with `X.reduced.parquet` and `y.reduced.parquet`, enable a backend, and run.
   The `stub` backend cannot write models for this task.

   ```bash
   export EVOLVER_CRUNCH_DIR=/path/to/data
   uv run evolver backend enable openrouter --cap-usd 5
   uv run evolver init --task crunch_datacrunch
   uv run evolver run  --task crunch_datacrunch --backend openrouter --loops 40
   ```

3. Export the champion and test it before you push.

   ```bash
   uv run evolver crunch-export --to <crunch-workspace>
   cd <crunch-workspace> && crunch test
   ```

`crunch-export` writes a `main.py` around the evolved functions. `--ensemble N` averages the top N
candidates.

## Settings

| Setting | Effect |
|---|---|
| `EVOLVER_CRUNCH_MAX_ROWS` | sample this many rows, for smaller and faster candidates |
| `[swarm] screen_moons` | reject broken candidates on a few periods before the full run |
| `[swarm] repair_attempts` | let a model fix a crash once before the rejection stands |
| `[swarm] pitfalls` | show recent rejection reasons to the builder |
