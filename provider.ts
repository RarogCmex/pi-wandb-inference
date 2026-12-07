/**
 * W&B Inference provider assembly.
 *
 * Pure pi-ai core imports only: compat adapters (`openAIResponsesApi`,
 * `openAICompletionsApi`) are injected by `index.ts` so this module loads
 * and tests cleanly under plain Node.
 */

import {
  createProvider,
  envApiKeyAuth,
  type ApiKeyAuth,
  type Credential,
  type Provider,
  type ProviderAuthInteraction,
  type ProviderHeaders,
  type ProviderStreams,
} from "@earendil-works/pi-ai";
import { fetchWandbModels, parseListedModelIds } from "./discovery.ts";
import { API_KEYS_URL, remediateOverflowResponse, WANDB_SETTINGS_URL } from "./errors.ts";
import {
  buildModels,
  normalizeBaseUrl,
  PROVIDER_ID,
  PROVIDER_NAME,
  resolveBaseUrl,
  resolveProject,
  resolveSurface,
  type GatewayApi,
} from "./models.ts";

export const API_KEY_AUTH_NAME = "W&B Inference (CoreWeave Forge) API key";
export const WANDB_INFERENCE_API_KEY_ENV_VAR = "WANDB_INFERENCE_API_KEY";
export const WANDB_API_KEY_ENV_VAR = "WANDB_API_KEY";
export const FORGE_API_KEY_ENV_VAR = "FORGE_API_KEY";
export const API_KEY_ENV_VARS = [
  WANDB_INFERENCE_API_KEY_ENV_VAR,
  WANDB_API_KEY_ENV_VAR,
  FORGE_API_KEY_ENV_VAR,
] as const;

type EnvReader = (name: string) => string | undefined;

const processEnv: EnvReader = (name) =>
  typeof process !== "undefined" ? process.env?.[name] : undefined;

const REMEDIATED = Symbol("wandb-inference-overflow-remediated");

export function withOverflowRemediation(api: ProviderStreams): ProviderStreams {
  const inject = (options: { fetch?: typeof fetch } | undefined): { fetch?: typeof fetch } => {
    const inner = options?.fetch;
    if ((inner as { [REMEDIATED]?: boolean } | undefined)?.[REMEDIATED]) return options ?? {};
    const wrapped: typeof fetch = async (input, init) => {
      const response = await (inner ?? fetch)(input, init);
      return remediateOverflowResponse(response);
    };
    Object.defineProperty(wrapped, REMEDIATED, { value: true, enumerable: false });
    return { ...options, fetch: wrapped };
  };

  const wrapped: ProviderStreams = {
    stream: (model, context, options) => api.stream(model, context, inject(options) as typeof options),
    streamSimple: (model, context, options) =>
      api.streamSimple(model, context, inject(options) as typeof options),
  };
  if (api.fetchDeferred) {
    wrapped.fetchDeferred = (model, handle, options) =>
      api.fetchDeferred!(model, handle, inject(options) as typeof options);
  }
  if (api.cancelDeferred) {
    wrapped.cancelDeferred = (model, handle, options) =>
      api.cancelDeferred!(model, handle, inject(options) as typeof options);
  }
  return wrapped;
}

export interface WandbProbeResult {
  ok: boolean;
  status: number;
  count: number;
  sample: string[];
  detail?: string;
}

/**
 * Zero-inference key validation against `GET /v1/models`.
 * Note: an empty POST `{}` to `/chat/completions` cannot be used as a key oracle
 * on this gateway because body validation runs before auth (returns 400 even
 * for an invalid token); `GET /models` validates auth cleanly (`200` vs `401`).
 */
export async function probeWandbKey(
  key: string,
  baseUrl: string,
  options: { project?: string; timeoutMs?: number; fetchImpl?: typeof fetch } = {},
): Promise<WandbProbeResult> {
  const normalized = normalizeBaseUrl(baseUrl);
  const fetchImpl = options.fetchImpl ?? fetch;
  const timeoutMs = options.timeoutMs ?? 10_000;
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);

  try {
    const headers: Record<string, string> = { Authorization: `Bearer ${key}` };
    if (options.project) headers["OpenAI-Project"] = options.project;

    const response = await fetchImpl(`${normalized}/models`, {
      headers,
      signal: controller.signal,
    });

    if (!response.ok) {
      let detail = "";
      try {
        detail = (await response.text()).replace(/\s+/g, " ").trim().slice(0, 200);
      } catch {
        // Ignore unreadable body
      }
      return { ok: false, status: response.status, count: 0, sample: [], detail };
    }

    const payload = await response.json();
    const ids = parseListedModelIds(payload);
    return { ok: true, status: response.status, count: ids.length, sample: ids.slice(0, 5) };
  } finally {
    clearTimeout(timer);
  }
}

export function resolveEffectiveKey(
  credential: Credential | undefined,
  env: EnvReader = processEnv,
): string | undefined {
  const stored = credential?.type === "api_key" ? credential.key?.trim() : undefined;
  if (stored) return stored;
  for (const name of API_KEY_ENV_VARS) {
    const val = env(name)?.trim();
    if (val) return val;
  }
  return undefined;
}

export function wandbApiKeyAuth(
  baseUrl: string,
  options: { project?: string; fetchImpl?: typeof fetch } = {},
): ApiKeyAuth {
  const base = envApiKeyAuth(API_KEY_AUTH_NAME, [...API_KEY_ENV_VARS]);
  const normalized = normalizeBaseUrl(baseUrl);

  return {
    ...base,

    async login(interaction: ProviderAuthInteraction) {
      interaction.signal?.throwIfAborted();
      interaction.notify({
        type: "info",
        message: "Create a W&B / CoreWeave Forge API key:",
        links: [
          { url: API_KEYS_URL, label: "Forge Settings" },
          { url: WANDB_SETTINGS_URL, label: "W&B Settings" },
        ],
      });
      const entered = await interaction.prompt({
        type: "secret",
        message: API_KEY_AUTH_NAME,
        placeholder: "wandb_v1_...",
      });
      interaction.signal?.throwIfAborted();
      const key = entered.trim();
      if (!key) throw new Error("No API key entered.");

      let probe: WandbProbeResult;
      try {
        probe = await probeWandbKey(key, normalized, {
          project: options.project,
          fetchImpl: options.fetchImpl,
        });
      } catch (error) {
        interaction.notify({
          type: "info",
          message: `Could not reach ${normalized} (${(error as Error).message}). Saving key anyway.`,
        });
        return { type: "api_key", key };
      }

      if (!probe.ok) {
        throw new Error(
          `W&B Inference (${normalized}) rejected the key (HTTP ${probe.status}${probe.detail ? `: ${probe.detail}` : ""}).`,
        );
      }

      interaction.notify({
        type: "info",
        message:
          probe.count > 0
            ? `Key accepted (${normalized}): ${probe.count} models available (e.g. ${probe.sample.join(", ")}).`
            : `Key accepted (${normalized}).`,
      });
      return { type: "api_key", key };
    },

    async resolve(input) {
      const resolved = await base.resolve(input);
      const key = resolved?.auth.apiKey?.trim();
      if (!resolved || !key) return undefined;
      return { ...resolved, auth: { ...resolved.auth, apiKey: key } };
    },
  };
}

export interface BuildWandbProviderOptions {
  baseUrl?: string;
  apiType?: GatewayApi;
  project?: string;
  fetchImpl?: typeof fetch;
}

export function buildWandbProvider(
  streams: ProviderStreams,
  options: BuildWandbProviderOptions = {},
): Provider<GatewayApi> {
  const baseUrl = normalizeBaseUrl(options.baseUrl ?? resolveBaseUrl());
  const apiType = options.apiType ?? resolveSurface().api;
  const project = options.project ?? resolveProject().project;
  const headers: ProviderHeaders | undefined = project
    ? { "OpenAI-Project": project }
    : undefined;

  return createProvider<GatewayApi>({
    id: PROVIDER_ID,
    name: PROVIDER_NAME,
    baseUrl,
    ...(headers ? { headers } : {}),
    auth: { apiKey: wandbApiKeyAuth(baseUrl, { project, fetchImpl: options.fetchImpl }) },
    models: buildModels(baseUrl, apiType),
    fetchModels: (context) =>
      fetchWandbModels(baseUrl, context, {
        api: apiType,
        project,
        fetchImpl: options.fetchImpl,
      }),
    api: {
      [apiType]: withOverflowRemediation(streams),
    } as Partial<Record<GatewayApi, ProviderStreams>>,
  });
}
