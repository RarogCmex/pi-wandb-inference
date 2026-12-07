/**
 * Provider-scoped error normalization and actionable diagnostics for W&B Inference.
 *
 * CoreWeave / W&B Serverless Inference surfaces errors in two shapes:
 *  1. Standard OpenAI envelope: `{"error":{"message":...,"type":...,"code":...}}`
 *  2. Flat gateway JSON: `{"message":...,"type":...,"code":...}` (e.g. 400 validation, 404 resource not found)
 *
 * OpenAI SDK v6 preserves both in `errorMessage`, while `normalizeOverflowError`
 * ensures provider/backend context-overflow phrasings map onto pi's
 * `context_length_exceeded:` marker without ever misclassifying 429 rate limits.
 */

export const API_KEYS_URL = "https://forge.coreweave.com/settings";
export const WANDB_SETTINGS_URL = "https://wandb.ai/settings";

const CONTEXT_OVERFLOW_RE =
  /context_length_exceeded|maximum context length|max_model_len=max_total_tokens|prompt is too long|prompt tokens too long|tokens_too_long|exceed(?:s|ed)?[^.\n]{0,80}(?:context|length|window)|input tokens? exceed|request size exceeds/i;

const MAX_TOKENS_PARAM_RE =
  /Validation:\s*Max (?:completion )?tokens must not exceed/i;

const RATE_LIMIT_RE =
  /rate.?limit|too many requests|concurrency limit|throttl|\b429\b|\bRPM\b|\bTPM\b|\bTPD\b|\bquota\b/i;

export const AUTH_TAG = "[wandb-auth]";
export const QUOTA_TAG = "[wandb-quota]";
export const GEO_TAG = "[wandb-geo]";
export const ORG_TAG = "[wandb-org]";
export const NOT_FOUND_TAG = "[wandb-not-found]";

const OWN_TAGS = [AUTH_TAG, QUOTA_TAG, GEO_TAG, ORG_TAG, NOT_FOUND_TAG] as const;

export function isOwnDiagnosis(text: string): boolean {
  return OWN_TAGS.some((tag) => text.includes(tag));
}

/**
 * Ensure context-overflow errors carry pi-ai's `context_length_exceeded:` marker
 * so auto-compaction fires. Never rewrites rate limits, quota errors, or
 * `max_tokens` parameter-ceiling rejections.
 */
export function normalizeOverflowError(errorMessage: string): string | null {
  if (!errorMessage) return null;
  if (errorMessage.startsWith("context_length_exceeded")) return null;
  if (RATE_LIMIT_RE.test(errorMessage)) return null;
  if (MAX_TOKENS_PARAM_RE.test(errorMessage)) return null;
  if (!CONTEXT_OVERFLOW_RE.test(errorMessage)) return null;
  return `context_length_exceeded: ${errorMessage}`;
}

const QUOTA_RE =
  /\b402\b|exceeded your current quota|insufficient_quota|spending cap|billing details/i;
const GEO_RE = /Country,\s*region,\s*or territory not supported/i;
const ORG_RE = /inference gateway is not enabled for your organization/i;
const AUTH_RE =
  /\b401\b|invalid_api_key|Invalid Authentication|Missing bearer authentication|Authentication failed|unauthorized/i;
const NOT_FOUND_RE = /\b404\b|The requested resource was not found|model_not_found/i;

export type ActionableErrorKind = "quota" | "geo" | "org" | "auth" | "not-found";

export function classifyActionableError(errorMessage: string): ActionableErrorKind | undefined {
  if (!errorMessage) return undefined;
  if (errorMessage.includes(QUOTA_TAG) || QUOTA_RE.test(errorMessage)) return "quota";
  if (errorMessage.includes(GEO_TAG) || GEO_RE.test(errorMessage)) return "geo";
  if (errorMessage.includes(ORG_TAG) || ORG_RE.test(errorMessage)) return "org";
  if (errorMessage.includes(AUTH_TAG) || AUTH_RE.test(errorMessage)) return "auth";
  if (errorMessage.includes(NOT_FOUND_TAG) || NOT_FOUND_RE.test(errorMessage)) return "not-found";
  return undefined;
}

/**
 * Rewrite opaque/terse W&B Inference error messages into actionable guidance
 * while preserving the original error text and keeping pi's retry classification
 * intact (e.g. `quota exceeded` + `billing` stay non-retryable).
 */
export function clarifyWandbError(errorMessage: string): string | undefined {
  if (!errorMessage || isOwnDiagnosis(errorMessage)) return undefined;

  if (QUOTA_RE.test(errorMessage)) {
    return (
      `wandb-inference ${QUOTA_TAG}: W&B / CoreWeave Forge quota exceeded — inference allowance or spending cap reached (billing). ` +
      `Activate pay-as-you-go or raise your cap on the Forge/W&B Billing page. Original: ${errorMessage}`
    );
  }

  if (GEO_RE.test(errorMessage)) {
    return (
      `wandb-inference ${GEO_TAG}: request blocked by CoreWeave Serverless Inference geographic restrictions (HTTP 403). ` +
      `Original: ${errorMessage}`
    );
  }

  if (ORG_RE.test(errorMessage)) {
    return (
      `wandb-inference ${ORG_TAG}: inference gateway is not enabled for the requested organization/project (HTTP 403). ` +
      `Check WANDB_INFERENCE_PROJECT (<team>/<project>) or unset it to use your default team/inference project. Original: ${errorMessage}`
    );
  }

  if (AUTH_RE.test(errorMessage)) {
    return (
      `wandb-inference ${AUTH_TAG}: authentication rejected (HTTP 401). ` +
      `Set WANDB_INFERENCE_API_KEY, WANDB_API_KEY, or FORGE_API_KEY, or run /login wandb-inference ` +
      `(${API_KEYS_URL} / ${WANDB_SETTINGS_URL}). Original: ${errorMessage}`
    );
  }

  if (NOT_FOUND_RE.test(errorMessage)) {
    return (
      `wandb-inference ${NOT_FOUND_TAG}: model or resource not found (HTTP 404). ` +
      `Verify the case-sensitive model ID (e.g. Qwen/Qwen3.8-27B) and base URL https://api.inference.wandb.ai/v1. Original: ${errorMessage}`
    );
  }

  return undefined;
}

export function extractGatewayErrorMessage(body: string): string | null {
  const trimmed = body.trim();
  if (!trimmed) return null;
  try {
    const parsed = JSON.parse(trimmed) as {
      message?: unknown;
      error?: { message?: unknown } | string;
    };
    if (typeof parsed?.error === "object" && parsed.error !== null && typeof parsed.error.message === "string") {
      return parsed.error.message;
    }
    if (typeof parsed?.error === "string") return parsed.error;
    if (typeof parsed?.message === "string") return parsed.message;
  } catch {
    return trimmed;
  }
  return null;
}

/**
 * Re-emit non-OpenAI 400/413 overflow bodies as plain text so the OpenAI SDK
 * never drops the body before `normalizeOverflowError` inspects it.
 */
export async function remediateOverflowResponse(response: Response): Promise<Response> {
  if (response.ok) return response;
  if (response.status !== 400 && response.status !== 413) return response;

  let body: string;
  try {
    body = await response.clone().text();
  } catch {
    return response;
  }
  const message = extractGatewayErrorMessage(body);
  if (!message || !normalizeOverflowError(message)) return response;

  return new Response(message, {
    status: response.status,
    statusText: response.statusText,
    headers: { "content-type": "text/plain; charset=utf-8" },
  });
}
