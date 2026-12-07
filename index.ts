/**
 * W&B Serverless Inference (CoreWeave Forge) provider extension for pi.
 *
 * Isolates all `@earendil-works/pi-ai` compat imports in this entrypoint so every
 * domain module (`catalog.ts`, `models.ts`, `discovery.ts`, `errors.ts`,
 * `provider.ts`) loads and tests cleanly under plain Node.
 *
 * Surface selection: `openai-responses` by default (uniformly supported across
 * all 24 models, measured 2026-12-06); set `WANDB_INFERENCE_SURFACE=chat` for
 * `openai-completions`. Only the active adapter is constructed and registered.
 */

import { openAICompletionsApi, openAIResponsesApi } from "@earendil-works/pi-ai";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import {
  clarifyWandbError,
  classifyActionableError,
  normalizeOverflowError,
} from "./errors.ts";
import {
  PROJECT_ENV_VAR,
  PROVIDER_ID,
  resolveBaseUrl,
  resolveProject,
  resolveSurface,
  SURFACE_ENV_VAR,
} from "./models.ts";
import { buildWandbProvider } from "./provider.ts";

export default function (pi: ExtensionAPI) {
  const surface = resolveSurface();
  const project = resolveProject();
  const baseUrl = resolveBaseUrl();

  pi.on("session_start", (_event, ctx) => {
    if (!ctx.hasUI) return;
    if (!surface.recognized && surface.requested) {
      ctx.ui.notify(
        `wandb-inference: unrecognized ${SURFACE_ENV_VAR}="${surface.requested}"; using default "responses" (valid: responses, chat).`,
        "warning",
      );
    }
    if (!project.valid && project.requested) {
      ctx.ui.notify(
        `wandb-inference: ignoring malformed ${PROJECT_ENV_VAR}="${project.requested}"; expected <team>/<project>.`,
        "warning",
      );
    }
  });

  pi.on("message_end", (event) => {
    const message = event.message;
    if (message.role !== "assistant") return;
    if (message.stopReason !== "error") return;
    if (message.provider !== PROVIDER_ID) return;

    const raw = message.errorMessage ?? "";
    const overflow = normalizeOverflowError(raw);
    if (overflow) return { message: { ...message, errorMessage: overflow } };

    const clarified = clarifyWandbError(raw);
    if (!clarified) return;
    return { message: { ...message, errorMessage: clarified } };
  });

  pi.on("turn_end", (event, ctx) => {
    if (!ctx?.hasUI) return;
    if (event.outcome !== "error") return;
    const msg = event.message as unknown as {
      role: string;
      stopReason?: string;
      provider?: string;
      errorMessage?: string;
    };
    if (msg?.stopReason !== "error" || msg?.provider !== PROVIDER_ID) return;

    const raw = msg.errorMessage ?? "";
    if (!classifyActionableError(raw)) return;
    const content = clarifyWandbError(raw) ?? raw;
    if (
      event.entries.some(
        (e) => (e as { customType?: string }).customType === "wandb-inference-help",
      )
    ) {
      return;
    }
    return {
      entries: [
        ...event.entries,
        {
          type: "custom_message",
          customType: "wandb-inference-help",
          content,
          display: true,
        },
      ],
    };
  });

  const streams =
    surface.api === "openai-completions" ? openAICompletionsApi() : openAIResponsesApi();

  pi.registerProvider(
    buildWandbProvider(streams, {
      baseUrl,
      apiType: surface.api,
      project: project.project,
    }),
  );
}
