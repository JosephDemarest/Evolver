# Architecture

Evolver runs one loop: propose a change, build it, benchmark it, verify it, keep it if it won. This
document covers how the loop works, what the verifier guarantees, and what it does not.

![Architecture](assets/architecture.png)

## One generation

`controller.py`, `Evolver.run_once()`:

| Step | What happens | Can reject? |
|---|---|---|
| Gate | Stop if the kill-switch is on or the global spend ceiling is reached | yes |
| Propose | An LLM reads the task, recent proposals and past wins, and returns one hypothesis | no |
| Build | An LLM returns a full `solution.py`. The controller writes the file, not the model | no |
| Tier 1 | Benchmark parent and candidate, paired, on seed `100 + generation` | **yes** |
| Critic | A second LLM, preferably on a different backend, comments on the result | no, advisory |
| Audit | With `cross_check` on, a third backend reads the source for reward hacking. A flag adds one more verification seed | only through the extra seed |
| Tier 2 | Repeat the benchmark on seed `9000 + generation * 7`. It must still be correct and still be faster | **yes** |
| Archive | Record scores, mark the candidate accepted, commit `workspace/target/solution.py` | no |

LLM opinions never accept a candidate. Only measurements do.

Every rejection is stored with a reason (`broken`, `incorrect`, `tie_or_slower`, `quality_degraded`,
`replication_failed`), so failed attempts stay visible and can be fed back into later prompts.

The parent of a new candidate is always the best verified candidate so far. There is no island model and
no MAP-Elites archive. The proposer is told what was tried recently so it does not repeat itself.

## Verification

### Two processes

`tasks/_harness.py` splits every benchmark in two:

- The **supervisor** never imports candidate code. It holds the nonce that authenticates the result file.
- The **measure-child** loads the candidate, runs it, and sends raw outputs and timings back over stdout.

The supervisor then regenerates the inputs, computes the reference answers itself, compares them with the
raw outputs from the child, and builds the verdict. A candidate that prints a fake verdict, writes its own
result file, or patches `numpy`, `torch` or `time` changes nothing except its own output.

### Is it faster?

`stats.py`. Parent and candidate run back to back on the same input, so machine drift hits both. A
candidate is faster only if both of these hold:

1. The mean improvement is larger than three standard errors of the difference.
2. The lower bound of a paired bootstrap confidence interval on the speedup is above 1.0.

Anything inside the noise band is a tie, and ties are rejected.

Timed tasks run on one BLAS thread. This matters more than it sounds. On an 8-core desktop, the same
correct `kernel_gelu` candidate measured 15x to 24x over 24 runs with one thread, and was accepted every
time. With eight threads, 10 runs ranged from 0.5x to 31x and one was rejected.

Very short benchmarks are a weak spot. If all repetitions together take about a tenth of a millisecond,
one interruption by the operating system can trip the forgery check described below and reject an honest
candidate. Raise `reps_default` for tasks that fast.

### Is it correct?

| Contract | Candidate provides | Correctness rule |
|---|---|---|
| `function` | `run(X)` | `allclose` against the reference on every correctness input and every timed input |
| `module` | `ModelNew(nn.Module)`, KernelBench format | the same, with the reference `Model`'s weights |
| `lm_generate` | `ModelNew(base_model)`, optional `step_logits` for a KV cache | greedy tokens match the reference model (default 99%), on two prompt sets |
| `crunch_model` | `train(X, y)` and `infer(model, X)` | mean correlation on later time periods beats the parent by more than the noise band |

For `lm_generate`, per-step KL divergence is reported but does not gate. Checking it properly would mean
running candidate code inside the supervisor.

## Threat model

An optimizer will exploit its own benchmark if it can. Sakana's AI CUDA Engineer did exactly that in
2025 ([PRIOR_ART.md](PRIOR_ART.md)). The candidate is treated as hostile code.

**Stopped, and covered by tests:**

- Printing or writing a forged verdict. The result file needs a nonce the child never sees.
- Monkeypatching `numpy`, `torch`, clocks or the task object at import time.
- Faking a slow baseline or an impossibly fast candidate. Reported durations are bounded in both
  directions against a second clock read around the same calls.
- Reading API keys. The child gets a stripped environment.
- Hanging or eating memory. There is a timeout that kills the whole process tree, and a memory cap.
- Network access and host writes, in Docker mode. The container runs with `--network none`, a read-only
  root filesystem, no capabilities, `no-new-privileges`, and memory and pid limits. Its only writable
  mounts are a scratch `/tmp` and the result directory.

**Not stopped:**

- **Precomputed answers.** The child generates the benchmark inputs, so the seed is visible to the
  candidate. It can regenerate every input at import, cache the reference answers, and serve them from a
  dict. That passes both tiers. "Held-out" here means a different seed, not a secret one.
  [`tests/test_known_gaps.py`](../tests/test_known_gaps.py) contains a working exploit as a strict xfail.
  The fix is for the supervisor to generate inputs and stream them to the child one at a time.
- **Consistently forged timings.** The child reports both its durations and the wall-clock bracket around
  them. A child that forges both to match gets through. The fix is a clock owned by the supervisor.
- **Reading validation targets from disk.** `crunch_model` masks the targets in memory, but the loader and
  the data directory are readable from the child.
- **Anything, in subprocess mode.** `EVOLVER_SANDBOX=subprocess` has no filesystem or network isolation.
  Use it for the offline demo and your own code only.
- **Container escapes.** Docker is not a VM.

So read the winning source before you use it. It is in `runs/<candidate id>/solution.py`.

## Cost governor

`policy.py` decides who may run. `store.py` keeps the ledger.

1. **Reserve.** Before a call, a write transaction adds up committed spend, outstanding reservations and
   the estimate for this call. If that breaks the backend's USD cap, its job cap, or the global ceiling,
   the call is refused.
2. **Call** the backend.
3. **Settle.** Replace the estimate with the actual cost, or refund the reservation if the call failed.

Because the check and the insert are one transaction, parallel workers cannot both slip under the same
cap. On Postgres an advisory lock does the same job across hosts. Reservations left behind by a crashed
process are refunded after 30 minutes.

Limits worth knowing:

- The estimate is approximate: prompt length divided by four, plus the output token limit. A call can end
  up costing more than it reserved, so spend can pass a cap by the error of the calls in flight.
- Cost is tokens times the price in your config. If the price is wrong, so is the cap.
- A request that times out on our side is refunded, even if the provider bills for it.

Set a budget at the provider as well.

Other controls: `evolver kill` stops all new calls, `evolver backend lock <name>` pins every role to one
backend, and `tpm` / `rpm` pace calls through a token bucket shared by all workers.

## Workers

`pool.py`, `worker.py`, `resources.py`. Generations are rows in a `gen_jobs` queue. A worker leases a
row, runs one generation, and marks it done. A lease that expires goes back to the queue.

- `evolver run --workers N` uses threads. The slow parts are subprocesses and HTTP calls, so threads are
  enough.
- `python -m evolver.worker` runs the same loop as its own process, on this machine or another one that
  shares the Postgres database.
- `evolver autosize` picks a worker count and memory limits from the cores and free RAM of the host.

## Storage

One SQLite file in WAL mode, or Postgres when `EVOLVER_DB_URL` is set. Ten tables:

| Table | Holds |
|---|---|
| `candidates`, `scores` | lineage, source code, status, measurements |
| `jobs`, `gen_jobs` | call log and work queue |
| `ledger`, `backend_state`, `rate_buckets` | reservations, caps, rate limits |
| `blackboard` | the message board shown by `evolver board` |
| `config_kv`, `host_status` | kill-switch, global cap, worker heartbeats |

A test keeps the SQLite and Postgres schemas in step.

## Not built

- Supervisor-generated inputs and a supervisor-owned clock (see the threat model).
- Diversity in the archive: islands, MAP-Elites, or any parent other than the current best.
- Agentic builds, where the model edits a repository instead of returning one file.
- A real serving target, such as a vLLM endpoint measured under load.
