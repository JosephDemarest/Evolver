# Backends and providers

Each backend is a `[backends.<name>]` table in [`config/default.toml`](../config/default.toml). Override it
in your own `evolver.toml`, which is gitignored. Everything that costs money or quota ships disabled.

## Enable one

```bash
cp .env.example .env                                   # paste the keys you have
uv run evolver doctor                                  # what is configured, enabled, reachable
uv run evolver backend enable openai --cap-usd 5
uv run evolver ping openai                             # one tiny metered call
uv run evolver run --task kernel_gelu --backend openai --loops 1
```

Keys are read from environment variables or `.env`. They are never written to the config or the database,
and they are removed from the environment that candidate code runs in.

`ping` skips disabled backends and counts against the caps like any other call.

## What is included

| Backend | Key | Kind |
|---|---|---|
| `stub` | none | offline, canned answers, on by default |
| `local` | none | Ollama or vLLM, on by default, skipped when not running |
| `claude_code` | your CLI login | Claude Code CLI, USD cap |
| `codex` | your CLI login | Codex CLI, job cap |
| `agy` | your CLI login | any CLI behind a delegate script, job cap |
| `openai` | `OPENAI_API_KEY` | OpenAI-compatible |
| `claude_api` | `ANTHROPIC_API_KEY` | Anthropic Messages API |
| `gemini` | `GEMINI_API_KEY` | OpenAI-compatible |
| `openrouter` | `OPENROUTER_API_KEY` | OpenAI-compatible |
| `deepseek` | `DEEPSEEK_API_KEY` | OpenAI-compatible |
| `groq` | `GROQ_API_KEY` | OpenAI-compatible |
| `together` | `TOGETHER_API_KEY` | OpenAI-compatible |
| `fireworks` | `FIREWORKS_API_KEY` | OpenAI-compatible |
| `mistral` | `MISTRAL_API_KEY` | OpenAI-compatible |
| `xai` | `XAI_API_KEY` | OpenAI-compatible |
| `perplexity` | `PERPLEXITY_API_KEY` | OpenAI-compatible |
| `deepinfra` | `DEEPINFRA_API_KEY` | OpenAI-compatible |
| `cohere` | `COHERE_API_KEY` | OpenAI-compatible |
| `azure_gpt54`, `azure_gpt54_mini` | `AZURE_OPENAI_API_KEY` | Azure AI Foundry |

Model names and prices in the config are examples and go out of date. Set `model`, `price_in` and
`price_out` (USD per 1,000 tokens) from your provider's page. The USD cap is only as good as those prices.

## Add another provider

Anything that speaks the OpenAI chat API works:

```toml
[backends.my_provider]
kind = "openai_compat"
base_url = "https://api.example.com/v1"
model = "some-model"
key_env = "MY_PROVIDER_API_KEY"
price_in = 0.0005
price_out = 0.0015
cap_usd = 5.0
```

## Azure AI Foundry

The bundled entries use the v1 endpoint. Set `base_url` to
`https://YOUR-RESOURCE.services.ai.azure.com/openai/v1` and `model` to your deployment name. Azure wants
the key in an `api-key` header, which is what `auth_style = "api-key"` does.

For older resources that only have deployment URLs, use `kind = "azure"` and set `api_version` to the
value shown next to your deployment in the portal.

## CLI agents

`claude_code` and `codex` call the CLIs you are already logged in to. `agy` calls a script you supply,
set with `EVOLVER_DELEGATE`. The contract is one JSON object on stdout, described in
[`delegate.py`](../src/evolver/backends/delegate.py). Add more with `kind = "delegate"`.

`codex` and `agy` do not report a price, so they are capped by number of jobs.

## Rate limits

`tpm` and `rpm` on a backend set tokens and requests per minute. All workers share one token bucket in the
database, and a call waits until there is room. Set them a little below your quota. Responses with status
429 or 5xx are also retried, honoring `Retry-After`.

## How a backend is chosen

1. `--backend` or a roster entry, if given.
2. `evolver backend lock <name>`, if set.
3. Otherwise the first enabled backend under its cap, in the order `local`, `agy`, `codex`, `claude_code`,
   `stub`.
4. If none of those is available, the enabled provider with the lowest output price.
