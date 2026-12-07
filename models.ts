/**
 * Catalog -> pi `Model` conversion, surface selection, and endpoint/project resolvers.
 *
 * W&B Serverless Inference (CoreWeave Forge) serves all 24 catalog models on both
 * `/v1/responses` and `/v1/chat/completions` (uniform matrix measured 2026-12-06).
 * Per house surface priority, `openai-responses` is the default surface, with
 * `WANDB_INFERENCE_SURFACE=chat` selecting `openai-completions` catalog-wide.
 */

import type {
  Model,
  OpenAICompletionsCompat,
  OpenAIResponsesCompat,
} from "@earendil-works/pi-ai";
import { CATALOG, type CatalogEntry, type ThinkingControl } from "./catalog.ts";

export type GatewayApi = "openai-responses" | "openai-completions";
export type WandbModel = Model<GatewayApi>;
export type SurfaceChoice = "responses" | "chat";

export const PROVIDER_ID = "wandb-inference";
export const PROVIDER_NAME = "W&B Inference";
export const DEFAULT_BASE_URL = "https://api.inference.wandb.ai/v1";

export const BASE_URL_ENV_VAR = "WANDB_INFERENCE_BASE_URL";
export const SURFACE_ENV_VAR = "WANDB_INFERENCE_SURFACE";
export const PROJECT_ENV_VAR = "WANDB_INFERENCE_PROJECT";

type EnvReader = (name: string) => string | undefined;

const processEnv: EnvReader = (name) =>
  typeof process !== "undefined" ? process.env?.[name] : undefined;

export function normalizeBaseUrl(url: string): string {
  return url
    .trim()
    .replace(/\/+$/, "")
    .replace(/\/(?:chat\/completions|responses|models)$/i, "")
    .replace(/\/+$/, "");
}

export function resolveBaseUrl(env: EnvReader = processEnv): string {
  const override = env(BASE_URL_ENV_VAR)?.trim();
  if (!override) return DEFAULT_BASE_URL;
  return normalizeBaseUrl(override) || DEFAULT_BASE_URL;
}

export interface ResolvedSurface {
  surface: SurfaceChoice;
  api: GatewayApi;
  requested: string | undefined;
  recognized: boolean;
}

export function surfaceToApi(surface: SurfaceChoice): GatewayApi {
  return surface === "chat" ? "openai-completions" : "openai-responses";
}

export function resolveSurface(env: EnvReader = processEnv): ResolvedSurface {
  const raw = env(SURFACE_ENV_VAR)?.trim();
  if (!raw) {
    return { surface: "responses", api: "openai-responses", requested: undefined, recognized: true };
  }
  const lower = raw.toLowerCase();
  if (lower === "responses" || lower === "openai-responses") {
    return { surface: "responses", api: "openai-responses", requested: raw, recognized: true };
  }
  if (lower === "chat" || lower === "completions" || lower === "openai-completions") {
    return { surface: "chat", api: "openai-completions", requested: raw, recognized: true };
  }
  return { surface: "responses", api: "openai-responses", requested: raw, recognized: false };
}

export interface ResolvedProject {
  project: string | undefined;
  requested: string | undefined;
  valid: boolean;
}

/**
 * Resolve optional `OpenAI-Project` header value (`<team>/<project>`).
 * Passing a project without `<team>/` triggers HTTP 403 from the gateway, so
 * malformed values are ignored and surfaced for a startup warning.
 */
export function resolveProject(env: EnvReader = processEnv): ResolvedProject {
  const raw = env(PROJECT_ENV_VAR)?.trim();
  if (!raw) return { project: undefined, requested: undefined, valid: true };
  const parts = raw.split("/").map((p) => p.trim());
  if (parts.length !== 2 || !parts[0] || !parts[1]) {
    return { project: undefined, requested: raw, valid: false };
  }
  return { project: `${parts[0]}/${parts[1]}`, requested: raw, valid: true };
}

const RESPONSES_COMPAT: OpenAIResponsesCompat = {
  supportsDeveloperRole: false,
  supportsStrictMode: false,
  supportsLongCacheRetention: false,
  supportsMaxOutputTokens: true,
  promptCacheKeyMode: "auto",
};

const CHAT_COMPAT_BASE: OpenAICompletionsCompat = {
  maxTokensField: "max_completion_tokens",
  supportsStore: false,
  supportsDeveloperRole: false,
  supportsStrictMode: false,
  supportsLongCacheRetention: false,
  supportsUsageInStreaming: true,
  supportsFinishReason: true,
  supportsOpenAIGrammarTools: false,
  requiresToolResultName: false,
  requiresAssistantAfterToolResult: false,
  requiresThinkingAsText: false,
};

const CHAT_COMPAT_TOGGLE: OpenAICompletionsCompat = {
  ...CHAT_COMPAT_BASE,
  thinkingFormat: "chat-template",
  supportsReasoningEffort: false,
  chatTemplateKwargs: {
    enable_thinking: { $var: "thinking.enabled" },
  },
};

const CHAT_COMPAT_ALWAYS: OpenAICompletionsCompat = {
  ...CHAT_COMPAT_BASE,
  thinkingFormat: "openai",
  supportsReasoningEffort: true,
};

const CHAT_COMPAT_NONE: OpenAICompletionsCompat = {
  ...CHAT_COMPAT_BASE,
  supportsReasoningEffort: false,
};

function chatCompatFor(thinking: ThinkingControl): OpenAICompletionsCompat {
  switch (thinking.kind) {
    case "toggle":
      return CHAT_COMPAT_TOGGLE;
    case "always":
      return CHAT_COMPAT_ALWAYS;
    case "none":
      return CHAT_COMPAT_NONE;
  }
}

function sharedFields(entry: CatalogEntry, baseUrl: string) {
  const levels = entry.thinking.kind === "none" ? undefined : entry.thinking.levels;
  const reasoning = levels !== undefined;
  return {
    type: "chat" as const,
    id: entry.id,
    name: entry.name,
    provider: PROVIDER_ID,
    baseUrl: normalizeBaseUrl(baseUrl),
    reasoning,
    ...(levels ? { thinkingLevelMap: { ...levels } } : {}),
    input: [...entry.input] as ("text" | "image")[],
    cost: {
      ...entry.cost,
      ...(entry.cost.tiers ? { tiers: entry.cost.tiers.map((t) => ({ ...t })) } : {}),
    },
    contextWindow: entry.contextWindow,
    maxTokens: entry.maxTokens,
  };
}

export function entryToModel(
  entry: CatalogEntry,
  baseUrl: string = DEFAULT_BASE_URL,
  api: GatewayApi = "openai-responses",
): WandbModel {
  const shared = sharedFields(entry, baseUrl);
  if (api === "openai-completions") {
    return {
      ...shared,
      api,
      compat: chatCompatFor(entry.thinking),
    } satisfies Model<"openai-completions">;
  }
  return {
    ...shared,
    api,
    compat: RESPONSES_COMPAT,
  } satisfies Model<"openai-responses">;
}

export function buildModels(
  baseUrl: string = resolveBaseUrl(),
  api: GatewayApi = resolveSurface().api,
): WandbModel[] {
  return CATALOG.map((entry) => entryToModel(entry, baseUrl, api));
}

/**
 * Conservative fallback for unseen model IDs returned by `GET /v1/models`.
 * Unprobed IDs keep `reasoning: false` and zero cost (never invent prices).
 */
export function unknownIdToModel(
  id: string,
  baseUrl: string = DEFAULT_BASE_URL,
  api: GatewayApi = "openai-responses",
): WandbModel {
  const lower = id.toLowerCase();
  const contextWindow = /deepseek-v4|glm-5|super-vl|beam-1/i.test(lower)
    ? 1_048_576
    : /qwen3\.[68]|gemma-4|kimi-k2|nemotron-3|minimax-m3/i.test(lower)
      ? 262_144
      : 131_072;
  const input: ("text" | "image")[] = /(?:vision|vl|gemma-4|kimi-k2|qwen3\.[68]|minimax-m3|v4\.1-flash|glm-5\.3-flash)/i.test(
    lower,
  )
    ? ["text", "image"]
    : ["text"];
  const entry: CatalogEntry = {
    id,
    name: id,
    input,
    contextWindow,
    maxTokens: contextWindow,
    cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
    thinking: { kind: "none" },
  };
  return entryToModel(entry, baseUrl, api);
}
