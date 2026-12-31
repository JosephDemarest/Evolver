# Evolver

Evolver lets LLM agents rewrite code to make it faster, then checks whether they actually did.

Each generation, one model proposes a change, one writes it, and a harness benchmarks it against the
current best. A candidate is kept only if its output is still correct and it is faster than measurement
noise can explain, twice. Paid calls are reserved against spending caps before they are sent.

![How Evolver works](docs/assets/architecture.png)

It runs on one machine with SQLite, or on several with Postgres. It works with Claude Code, Codex, Ollama,
vLLM and most hosted LLM APIs. The demo below needs none of them.

## Try it offline

You need [uv](https://docs.astral.sh/uv/). No API key and no GPU.

```bash
git clone https://github.com/JosephDemarest/Evolver && cd Evolver
uv sync --extra gpu                      # installs PyTorch, for the kernel tasks
export EVOLVER_SANDBOX=subprocess        # PowerShell: $env:EVOLVER_SANDBOX = "subprocess"

uv run evolver init   --task kernel_gelu --project demo
uv run evolver run    --task kernel_gelu --project demo --backend stub --loops 3 --workers 1
uv run evolver status --task kernel_gelu --project demo
uv run evolver board  --project demo
```

![Real output of the kernel_gelu demo](docs/assets/demo.png)

The `stub` backend returns three canned candidates instead of calling a model, so the run is repeatable and
free. The benchmarking and the verdicts are real. The first candidate is a genuine speedup. The second is
correct but does extra work. The third is fast because it computes the wrong function.

`subprocess` mode has no isolation. It is fine for this demo, which only runs code from this repository.
For anything an LLM wrote, use the default Docker sandbox:

```bash
docker build -t evolver-sandbox .
```

### Bundled tasks

| Task | Goal | Accepted | Also rejects |
|---|---|---|---|
| `example_vecops` | standardize the rows of a matrix (NumPy only) | 66x to 86x | a slower version, a wrong formula |
| `kernel_gelu` | `gelu(x @ W + b)` in PyTorch | 15x to 24x | an extra matmul, ReLU instead of GELU |
| `kb_l1_softmax` | softmax, in KernelBench format | 16x to 18x | an extra pass, the wrong axis |
| `lm_tiny_local` | generate text faster with a tiny language model | 3.3x to 3.9x | a missing LayerNorm that changes the tokens |
| `crunch_synth` | predict synthetic returns on unseen periods | +0.81 correlation | a model that memorizes its training rows |

Measured on a Ryzen 7 9800X3D, CPU only, over repeated runs. The starting points are deliberately slow
Python loops, so these numbers show that the verifier works. They are not optimization results, and this
repository does not include a win found by a real model.

## Use a real model

```bash
cp .env.example .env                                  # add the keys you have
uv run evolver init --task kernel_gelu
uv run evolver backend enable openai --cap-usd 5
uv run evolver ping openai                            # one tiny call, counted against the cap
uv run evolver run --task kernel_gelu --backend openai --loops 5
```

Everything that costs money or quota ships disabled, with a $2 global ceiling.

```bash
uv run evolver backend list                 # enabled, caps, spend
uv run evolver budget --global-usd 10       # raise the global ceiling
uv run evolver kill                         # stop all new calls now
```

You can mix backends in one run, for example a local model for ideas and a stronger one for code:

```bash
uv run evolver run --task kernel_gelu --agents "local*2,openai*1" --role-split --loops 12
```

To run the full [KernelBench](https://github.com/ScalingIntelligence/KernelBench) set, set
`EVOLVER_KERNELBENCH_DIR` to a checkout. Every problem shows up in `evolver tasks`.

## How it decides

- **Paired timing.** Parent and candidate run back to back on the same input, on one BLAS thread. With one
  thread, 24 repeats of the `kernel_gelu` win measured 15x to 24x and all were accepted. With eight
  threads, 10 repeats ranged from 0.5x to 31x and one was rejected.
- **Faster means significant.** The gain must exceed three standard errors, and the bootstrap lower bound
  must be above 1.0x. Anything else is a tie, and ties lose.
- **Two tiers.** A win has to repeat on a second seed before it is archived.
- **Separate processes.** Candidate code runs in its own process, in a container with no network by default.
  A supervisor that never loads the candidate recomputes the reference answers and decides.
- **LLM opinions do not count.** A critic can comment and an auditor can ask for one more seed. Neither can
  accept a candidate.

## What it does not do

- **It is not cheat-proof.** The benchmark process generates its own inputs, so a hostile candidate can read
  the seed and precompute the answers. [`tests/test_known_gaps.py`](tests/test_known_gaps.py) has a working
  exploit. Read a winning `solution.py` before you use it. The full list is in the
  [threat model](docs/ARCHITECTURE.md#threat-model).
- **Caps rely on estimates.** A call is reserved at an estimated price and settled at the real one, so spend
  can pass a cap by the error on the calls in flight. Set a limit at your provider too.
- **The search is simple.** The best candidate is always the next parent. There are no islands and no
  MAP-Elites.

## Code

```
src/evolver/
  controller.py        one generation, start to finish
  tasks/_harness.py    benchmark supervisor and untrusted child
  tasks/               task definitions
  stats.py             is it really faster?
  sandbox.py           Docker and subprocess isolation, memory limits
  policy.py, store.py  spending caps, ledger, all state
  pool.py, worker.py   parallel and multi-machine workers
  backends/            one adapter per kind of model
  cli.py               the evolver command
```

More: [architecture and threat model](docs/ARCHITECTURE.md), [providers](docs/PROVIDERS.md),
[mixed swarms](docs/SWARM.md), [GPU setup](docs/GPU.md), [several machines](docs/DEPLOY.md),
[tournament models](docs/CRUNCH.md), [prior art](docs/PRIOR_ART.md).

## Develop

```bash
uv sync --extra gpu
uv run pytest
uv run ruff check .
```

The tests run offline. Those that need Docker, Postgres or optional packages skip when they are missing. CI
covers Python 3.11 to 3.13, Postgres, and the demo from a built wheel.

## License

[MIT](LICENSE)
