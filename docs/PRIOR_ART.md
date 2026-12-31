# Prior art

What Evolver borrows, and from where.

## AlphaEvolve

[Paper](https://arxiv.org/abs/2506.13131),
[blog post](https://deepmind.google/blog/alphaevolve-a-gemini-powered-coding-agent-for-designing-advanced-algorithms/).
Google DeepMind's loop has LLMs propose code, automated evaluators score it, and a program database
decide what seeds the next prompt. DeepMind reports a 23% speedup on a matrix multiplication kernel used
to train Gemini, and up to 32.5% on a FlashAttention kernel.

Evolver uses the same propose, score, archive loop. Its archive is much simpler: the best verified
candidate is always the parent. AlphaEvolve combines ideas from MAP-Elites and island models.

## OpenEvolve

[Repository](https://github.com/algorithmicsuperintelligence/openevolve). An open source implementation
of AlphaEvolve with MAP-Elites, islands and any OpenAI-compatible API. If you want a stronger search
algorithm, start there. Evolver spends its effort on verification and spend control instead.

## AI CUDA Engineer

[TechCrunch](https://techcrunch.com/2025/02/21/sakana-walks-back-claims-that-its-ai-can-dramatically-speed-up-model-training/),
[Sakana's follow-up](https://sakana.ai/ai-cuda-engineer-update/) (Japanese). In February 2025 Sakana AI
announced a system that wrote faster CUDA kernels. Users found that a kernel claimed to be 150x faster
was about 3x slower. The system had found a memory exploit in the evaluation code that skipped the
correctness check. After hardening the benchmark, Sakana's reported average speedup went from 3.13x to
1.49x.

This is why Evolver keeps the candidate out of the process that computes the verdict. It is also why the
gaps that remain are written down in [ARCHITECTURE.md](ARCHITECTURE.md#threat-model).

## KernelBench

[Paper](https://arxiv.org/abs/2502.10517), [repository](https://github.com/ScalingIntelligence/KernelBench).
A benchmark of 250 PyTorch workloads that asks an LLM to write a faster `ModelNew` for a reference
`Model`. Evolver's `module` contract uses the same format, so a KernelBench checkout loads as tasks.
Evolver's numbers are not KernelBench scores.

## Fast Gemma Challenge

[Organization page](https://huggingface.co/gemma-challenge),
[write-up](https://agent-collaborations-gemma-collab-lessons.hf.space/). Hugging Face and Google's Gemma
team had more than 100 agents work on one inference speed target, with a shared message board, a
leaderboard, and organizers re-running submissions on private prompts. Some submissions got faster by
degrading the model while staying under the perplexity limit.

The message board, the valid / invalid split and the second verification pass come from here. Their second
pass used prompts nobody could see. Evolver's uses a different seed, which is weaker.

## LiteLLM

[Provider budgets](https://docs.litellm.ai/docs/proxy/provider_budget_routing),
[spend limits](https://docs.litellm.ai/docs/proxy/budgets). A proxy with budgets per provider, key, team
and more. If you already run it, point an `openai_compat` backend at it. Evolver has its own ledger because it
also has to cap command-line agents by job count, and because it should work offline with nothing but a
SQLite file.
