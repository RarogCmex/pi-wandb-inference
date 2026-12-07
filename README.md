# pi-wandb-inference

Provider plugin for [`pi`](https://github.com/badlogic/pi-mono) targeting **Weights & Biases / CoreWeave Forge Serverless Inference** (`https://api.inference.wandb.ai/v1`).

## Features

- **24 curated open-weights models** with verified CoreWeave Forge pricing, context windows, modalities (`text` + `image` vision on Qwen3-VL / Gemma 4), and per-model reasoning semantics (`none`, `toggle`, `always`).
- **Dual-surface support**: defaults to `openai-responses` (`/v1/responses`), with `WANDB_INFERENCE_SURFACE=chat` switching catalog-wide to `openai-completions` (`/v1/chat/completions`).
- **Additive live model discovery**: queries `GET /v1/models` when authenticated without discarding curated entries or failing when offline.
- **Actionable diagnostics & overflow normalization**: clarifies `401` auth, `402` quota/billing, `403` geo or `OpenAI-Project` gateway blocks, and `404` model errors without turning non-retryable errors into retry loops, and tags context-overflow responses for auto-compaction.

## Installation

```bash
pi install git:github.com/RarogCmex/pi-wandb-inference@main
# or from a checkout:  pi -e ./index.ts
```

## Authentication

Set any of these environment variables (checked in order):

- `WANDB_INFERENCE_API_KEY`
- `WANDB_API_KEY`
- `FORGE_API_KEY`

Or run `/login wandb-inference` inside `pi` (keys are verified against `GET /v1/models` with zero inference cost). Keys can be created at <https://forge.coreweave.com/settings> or <https://wandb.ai/settings>.

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `WANDB_INFERENCE_API_KEY` / `WANDB_API_KEY` / `FORGE_API_KEY` | — | Bearer API key |
| `WANDB_INFERENCE_SURFACE` | `responses` | `responses` (`/v1/responses`) or `chat` (`/v1/chat/completions`) |
| `WANDB_INFERENCE_BASE_URL` | `https://api.inference.wandb.ai/v1` | Custom endpoint override |
| `WANDB_INFERENCE_PROJECT` | — | Optional `<team>/<project>` sent as `OpenAI-Project` header |

## Development & Verification

```bash
npm run check   # TypeScript check + strictly offline test suite (no network)
npm run live    # Bounded live verification using env vars or gitignored secret.env
```
