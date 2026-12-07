/**
 * Live model discovery for W&B Inference (`GET /v1/models`).
 *
 * Additive and unknowns-only: curated `CATALOG_BY_ID` entries keep their
 * verified pricing, context windows, and thinking metadata; unseen IDs are
 * synthesized conservatively via `unknownIdToModel`.
 */

import type { RefreshModelsContext } from "@earendil-works/pi-ai";
import { CATALOG_BY_ID } from "./catalog.ts";
import {
  DEFAULT_BASE_URL,
  normalizeBaseUrl,
  resolveProject,
  resolveSurface,
  unknownIdToModel,
  type GatewayApi,
  type WandbModel,
} from "./models.ts";

interface ModelsListResponse {
  data?: unknown[];
}

interface ListedModelItem {
  id?: unknown;
}

const EXCLUDED_NON_CHAT =
  /(embed|embedding|rerank|whisper|transcribe|translate|tts|-audio|audio-|realtime|speech-|image-gen|moderation)/i;

export const SKIP_MODEL_IDS = new Set<string>([]);

export const KNOWN_MODEL_IDS: ReadonlySet<string> = new Set([
  ...CATALOG_BY_ID.keys(),
  ...SKIP_MODEL_IDS,
]);

export function parseListedModelIds(payload: unknown): string[] {
  if (typeof payload !== "object" || payload === null) return [];
  const data = (payload as ModelsListResponse).data;
  if (!Array.isArray(data)) return [];
  const out: string[] = [];
  const seen = new Set<string>();
  for (const raw of data) {
    if (typeof raw !== "object" || raw === null) continue;
    const item = raw as ListedModelItem;
    if (typeof item.id !== "string") continue;
    const id = item.id.trim();
    if (!id || seen.has(id)) continue;
    if (SKIP_MODEL_IDS.has(id) || EXCLUDED_NON_CHAT.test(id)) continue;
    seen.add(id);
    out.push(id);
  }
  return out;
}

export function buildOverlay(
  listedIds: readonly string[],
  baseUrl: string = DEFAULT_BASE_URL,
  api: GatewayApi = "openai-responses",
  known: ReadonlySet<string> = KNOWN_MODEL_IDS,
): WandbModel[] {
  const normalized = normalizeBaseUrl(baseUrl);
  return listedIds
    .filter((id) => !known.has(id))
    .map((id) => unknownIdToModel(id, normalized, api));
}

function resolveKey(context: RefreshModelsContext): string | undefined {
  const stored = context.credential;
  if (stored?.type === "api_key" && typeof stored.key === "string" && stored.key.trim()) {
    return stored.key.trim();
  }
  if (typeof process === "undefined") return undefined;
  for (const name of ["WANDB_INFERENCE_API_KEY", "WANDB_API_KEY", "FORGE_API_KEY"]) {
    const val = process.env?.[name]?.trim();
    if (val) return val;
  }
  return undefined;
}

/**
 * `fetchModels` implementation. Never throws: `[]` leaves the baseline catalog
 * untouched when offline, unauthenticated, or on any HTTP error.
 */
export async function fetchWandbModels(
  baseUrl: string,
  context: RefreshModelsContext,
  options: {
    timeoutMs?: number;
    fetchImpl?: typeof fetch;
    api?: GatewayApi;
    project?: string;
  } = {},
): Promise<WandbModel[]> {
  if (!context.allowNetwork || context.signal.aborted) return [];
  const key = resolveKey(context);
  if (!key) return [];

  const targetBase = normalizeBaseUrl(context.baseUrl?.trim() || baseUrl);
  const api = options.api ?? resolveSurface().api;
  const project = options.project ?? resolveProject().project;
  const fetchImpl = options.fetchImpl ?? fetch;
  const timeoutMs = options.timeoutMs ?? 8_000;

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  const onAbort = () => controller.abort();
  context.signal.addEventListener("abort", onAbort, { once: true });

  try {
    const headers: Record<string, string> = { Authorization: `Bearer ${key}` };
    if (project) headers["OpenAI-Project"] = project;

    const response = await fetchImpl(`${targetBase}/models`, {
      headers,
      signal: controller.signal,
    });
    if (!response.ok) return [];
    const payload = await response.json();
    return buildOverlay(parseListedModelIds(payload), targetBase, api);
  } catch {
    return [];
  } finally {
    clearTimeout(timer);
    context.signal.removeEventListener("abort", onAbort);
  }
}
