/**
 * Curated W&B Serverless Inference (CoreWeave Forge) model catalog.
 *
 * Provenance (checked 2026-12-06):
 *  - Model IDs & live list: `GET https://api.inference.wandb.ai/v1/models` (24 models, identical across KEY1..KEY3)
 *  - Context windows & multimodal input:
 *    https://docs.coreweave.com/products/inference/serverless/models.md
 *    https://docs.coreweave.com/products/inference/serverless/multimodal.md
 *  - Reasoning defaults & `chat_template_kwargs.enable_thinking`:
 *    https://docs.coreweave.com/products/inference/serverless/response-settings/reasoning.md
 *  - Official USD/1M pricing (Input, Output, Cache Hit):
 *    https://coreweave.com/forge-pricing/inference-agents (cross-checked with models.dev/providers/wandb)
 *  - Live pre-inference cap oracle & capability probes (2026-12-06):
 *    - All 24 models responded on both `/v1/chat/completions` and `/v1/responses`.
 *    - `meta-llama/Llama-3.1-8B-Instruct` & `openai/gpt-oss-20b`: backend rejected `99999999` with
 *      `max_model_len=max_total_tokens=131072` (shared prompt+output budget).
 *    - Other 22 models: gateway validator rejected `99999999` at `1048576`; `maxTokens` is set
 *      conservatively to `contextWindow` (shared budget `prompt + output <= contextWindow`).
 *    - `deepseek-ai/DeepSeek-V3.1`: `models.dev` lists Reasoning=No and `reasoning.md` omits it,
 *      while `models.md` states it supports thinking via prompt templates; live probes on 2026-12-06
 *      confirmed thinking turns ON via `chat_template_kwargs.enable_thinking=true` (32 reasoning_tokens)
 *      and `/responses` `reasoning.effort="high"`, and OFF via `effort="none"`.
 *    - `google/gemma-4-26B-A4B-it`: confirmed vision (`"Blue"` on 32x32 PNG) on both `/responses`
 *      and `/chat/completions`, and thinking toggle on both surfaces.
 *    - `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B` & `Qwen/Qwen3.6-35B-A3B`: confirmed
 *      `reasoning.effort="none"` disables thinking on `/responses`.
 */

import type { ModelCost, ModelInputModality, ThinkingLevelMap } from "@earendil-works/pi-ai";

export type ThinkingControl =
  | { kind: "none" }
  | { kind: "toggle"; defaultEnabled: boolean; levels: ThinkingLevelMap }
  | { kind: "always"; levels: ThinkingLevelMap };

export interface CatalogEntry {
  id: string;
  name: string;
  input: readonly ModelInputModality[];
  contextWindow: number;
  maxTokens: number;
  cost: ModelCost;
  thinking: ThinkingControl;
}

const TOGGLE_LEVELS: ThinkingLevelMap = {
  off: "none",
  minimal: "low",
  low: "low",
  medium: "medium",
  high: "high",
  xhigh: "high",
  max: "high",
};

const ALWAYS_LEVELS: ThinkingLevelMap = {
  off: null,
  minimal: "low",
  low: "low",
  medium: "medium",
  high: "high",
  xhigh: "high",
  max: "high",
};

export const CATALOG: readonly CatalogEntry[] = [
  {
    id: "deepseek-ai/DeepSeek-V4.1-Flash",
    name: "DeepSeek V4.1 Flash",
    input: ["text", "image"],
    contextWindow: 1_048_576,
    maxTokens: 1_048_576,
    cost: { input: 0.13, output: 0.59, cacheRead: 0.002, cacheWrite: 0 },
    thinking: { kind: "toggle", defaultEnabled: true, levels: TOGGLE_LEVELS },
  },
  {
    id: "deepseek-ai/DeepSeek-V4.1-Flash-1017",
    name: "DeepSeek V4.1 Flash 1017",
    input: ["text", "image"],
    contextWindow: 1_048_576,
    maxTokens: 1_048_576,
    cost: { input: 0.30, output: 1.20, cacheRead: 0.006, cacheWrite: 0 },
    thinking: { kind: "toggle", defaultEnabled: true, levels: TOGGLE_LEVELS },
  },
  {
    id: "deepseek-ai/DeepSeek-V4-Flash-0731",
    name: "DeepSeek V4 Flash 0731",
    input: ["text"],
    contextWindow: 262_144,
    maxTokens: 262_144,
    cost: { input: 0.13, output: 0.27, cacheRead: 0.05, cacheWrite: 0 },
    thinking: { kind: "toggle", defaultEnabled: true, levels: TOGGLE_LEVELS },
  },
  {
    id: "deepseek-ai/DeepSeek-V4-Pro-0813",
    name: "DeepSeek V4 Pro 0813",
    input: ["text"],
    contextWindow: 1_048_576,
    maxTokens: 1_048_576,
    cost: { input: 1.31, output: 3.96, cacheRead: 0.044, cacheWrite: 0 },
    thinking: { kind: "toggle", defaultEnabled: true, levels: TOGGLE_LEVELS },
  },
  {
    id: "deepseek-ai/DeepSeek-V3.1",
    name: "DeepSeek V3.1",
    input: ["text"],
    contextWindow: 161_000,
    maxTokens: 161_000,
    cost: { input: 0.50, output: 1.50, cacheRead: 0.20, cacheWrite: 0 },
    thinking: { kind: "toggle", defaultEnabled: false, levels: TOGGLE_LEVELS },
  },
  {
    id: "google/gemma-4-31B-it",
    name: "Gemma 4 31B IT",
    input: ["text", "image"],
    contextWindow: 262_144,
    maxTokens: 262_144,
    cost: { input: 0.10, output: 0.34, cacheRead: 0.10, cacheWrite: 0 },
    thinking: { kind: "toggle", defaultEnabled: false, levels: TOGGLE_LEVELS },
  },
  {
    id: "google/gemma-4-26B-A4B-it",
    name: "Gemma 4 26B A4B IT",
    input: ["text", "image"],
    contextWindow: 262_144,
    maxTokens: 262_144,
    cost: { input: 0.10, output: 0.30, cacheRead: 0.05, cacheWrite: 0 },
    thinking: { kind: "toggle", defaultEnabled: false, levels: TOGGLE_LEVELS },
  },
  {
    id: "ibm-granite/granite-4.2-8b",
    name: "IBM Granite 4.2 8B",
    input: ["text"],
    contextWindow: 131_072,
    maxTokens: 131_072,
    cost: { input: 0.06, output: 0.15, cacheRead: 0.015, cacheWrite: 0 },
    thinking: { kind: "toggle", defaultEnabled: true, levels: TOGGLE_LEVELS },
  },
  {
    id: "meta-llama/Llama-3.3-70B-Instruct",
    name: "Llama 3.3 70B Instruct",
    input: ["text"],
    contextWindow: 128_000,
    maxTokens: 128_000,
    cost: { input: 0.71, output: 0.71, cacheRead: 0.71, cacheWrite: 0 },
    thinking: { kind: "none" },
  },
  {
    id: "meta-llama/Llama-3.1-8B-Instruct",
    name: "Llama 3.1 8B Instruct",
    input: ["text"],
    contextWindow: 131_072,
    maxTokens: 131_072, // probed 2026-12-06: max_model_len=max_total_tokens=131072
    cost: { input: 0.22, output: 0.22, cacheRead: 0.22, cacheWrite: 0 },
    thinking: { kind: "none" },
  },
  {
    id: "MiniMaxAI/MiniMax-M3",
    name: "MiniMax M3",
    input: ["text", "image"],
    contextWindow: 262_144,
    maxTokens: 262_144,
    cost: { input: 0.23, output: 0.96, cacheRead: 0.05, cacheWrite: 0 },
    thinking: { kind: "toggle", defaultEnabled: true, levels: TOGGLE_LEVELS },
  },
  {
    id: "moonshotai/Kimi-K2.7-Code",
    name: "Kimi K2.7 Code",
    input: ["text", "image"],
    contextWindow: 262_144,
    maxTokens: 262_144,
    cost: { input: 0.60, output: 3.00, cacheRead: 0.12, cacheWrite: 0 },
    thinking: { kind: "always", levels: ALWAYS_LEVELS },
  },
  {
    id: "moonshotai/Kimi-K2.6",
    name: "Kimi K2.6",
    input: ["text", "image"],
    contextWindow: 262_144,
    maxTokens: 262_144,
    cost: { input: 0.65, output: 3.41, cacheRead: 0.15, cacheWrite: 0 },
    thinking: { kind: "always", levels: ALWAYS_LEVELS },
  },
  {
    id: "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B",
    name: "NVIDIA Nemotron 3.5 Lightning 30B A3B",
    input: ["text"],
    contextWindow: 262_144,
    maxTokens: 262_144,
    cost: { input: 0.07, output: 0.20, cacheRead: 0.04, cacheWrite: 0 },
    thinking: { kind: "toggle", defaultEnabled: true, levels: TOGGLE_LEVELS },
  },
  {
    id: "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B",
    name: "NVIDIA Nemotron 3.5 Super VL 120B A12B",
    input: ["text", "image"],
    contextWindow: 1_048_576,
    maxTokens: 1_048_576,
    cost: { input: 0.15, output: 0.47, cacheRead: 0.02, cacheWrite: 0 },
    thinking: { kind: "toggle", defaultEnabled: true, levels: TOGGLE_LEVELS },
  },
  {
    id: "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B",
    name: "NVIDIA Nemotron 3 Ultra 550B A55B",
    input: ["text"],
    contextWindow: 262_144,
    maxTokens: 262_144,
    cost: { input: 0.50, output: 2.15, cacheRead: 0.10, cacheWrite: 0 },
    thinking: { kind: "toggle", defaultEnabled: true, levels: TOGGLE_LEVELS },
  },
  {
    id: "openai/gpt-oss-120b",
    name: "OpenAI GPT OSS 120B",
    input: ["text"],
    contextWindow: 131_072,
    maxTokens: 131_072,
    cost: { input: 0.03, output: 0.17, cacheRead: 0.03, cacheWrite: 0 },
    thinking: { kind: "always", levels: ALWAYS_LEVELS },
  },
  {
    id: "openai/gpt-oss-20b",
    name: "OpenAI GPT OSS 20B",
    input: ["text"],
    contextWindow: 131_072,
    maxTokens: 131_072, // probed 2026-12-06: max_model_len=max_total_tokens=131072
    cost: { input: 0.03, output: 0.13, cacheRead: 0.03, cacheWrite: 0 },
    thinking: { kind: "always", levels: ALWAYS_LEVELS },
  },
  {
    id: "Qwen/Qwen3.8-27B",
    name: "Qwen 3.8 27B",
    input: ["text", "image"],
    contextWindow: 262_144,
    maxTokens: 262_144,
    cost: { input: 0.40, output: 3.00, cacheRead: 0.15, cacheWrite: 0 },
    thinking: { kind: "toggle", defaultEnabled: true, levels: TOGGLE_LEVELS },
  },
  {
    id: "Qwen/Qwen3.6-35B-A3B",
    name: "Qwen 3.6 35B A3B",
    input: ["text", "image"],
    contextWindow: 262_144,
    maxTokens: 262_144,
    cost: { input: 0.10, output: 0.89, cacheRead: 0.035, cacheWrite: 0 },
    thinking: { kind: "toggle", defaultEnabled: true, levels: TOGGLE_LEVELS },
  },
  {
    id: "reflection/Beam-1.0-501B-A23B",
    name: "Reflection Beam 1.0 501B A23B",
    input: ["text"],
    contextWindow: 1_048_576,
    maxTokens: 1_048_576,
    cost: { input: 0.30, output: 1.00, cacheRead: 0.04, cacheWrite: 0 },
    thinking: { kind: "always", levels: ALWAYS_LEVELS },
  },
  {
    id: "zai-org/GLM-5.3",
    name: "GLM 5.3",
    input: ["text"],
    contextWindow: 1_048_576,
    maxTokens: 1_048_576,
    cost: { input: 0.75, output: 3.00, cacheRead: 0.19, cacheWrite: 0 },
    thinking: { kind: "always", levels: ALWAYS_LEVELS },
  },
  {
    id: "zai-org/GLM-5.3-Flash",
    name: "GLM 5.3 Flash",
    input: ["text", "image"],
    contextWindow: 1_048_576,
    maxTokens: 1_048_576,
    cost: { input: 0.12, output: 0.38, cacheRead: 0.02, cacheWrite: 0 },
    thinking: { kind: "always", levels: ALWAYS_LEVELS },
  },
  {
    id: "zai-org/GLM-5.2",
    name: "GLM 5.2",
    input: ["text"],
    contextWindow: 1_048_576,
    maxTokens: 1_048_576,
    cost: { input: 0.62, output: 2.42, cacheRead: 0.14, cacheWrite: 0 },
    thinking: { kind: "toggle", defaultEnabled: true, levels: TOGGLE_LEVELS },
  },
];

export const CATALOG_BY_ID: ReadonlyMap<string, CatalogEntry> = new Map(
  CATALOG.map((entry) => [entry.id, entry]),
);
