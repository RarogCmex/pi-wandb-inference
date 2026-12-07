import assert from "node:assert/strict";
import test, { describe } from "node:test";
import { hasApi } from "@earendil-works/pi-ai";
import { CATALOG_BY_ID } from "../catalog.ts";
import {
  buildModels,
  DEFAULT_BASE_URL,
  entryToModel,
  normalizeBaseUrl,
  PROVIDER_ID,
  resolveBaseUrl,
  resolveProject,
  resolveSurface,
  unknownIdToModel,
} from "../models.ts";

describe("URL, surface, and project resolvers", () => {
  test("normalizeBaseUrl trims slashes and endpoint suffixes", () => {
    assert.equal(normalizeBaseUrl("https://api.inference.wandb.ai/v1/"), "https://api.inference.wandb.ai/v1");
    assert.equal(
      normalizeBaseUrl("https://api.inference.wandb.ai/v1/chat/completions"),
      "https://api.inference.wandb.ai/v1",
    );
    assert.equal(
      normalizeBaseUrl("https://api.inference.wandb.ai/v1/responses"),
      "https://api.inference.wandb.ai/v1",
    );
  });

  test("resolveBaseUrl falls back to DEFAULT_BASE_URL", () => {
    assert.equal(resolveBaseUrl(() => undefined), DEFAULT_BASE_URL);
    assert.equal(resolveBaseUrl(() => "  "), DEFAULT_BASE_URL);
    assert.equal(
      resolveBaseUrl((k) => (k === "WANDB_INFERENCE_BASE_URL" ? "https://proxy.example/v1/" : undefined)),
      "https://proxy.example/v1",
    );
  });

  test("resolveSurface defaults to responses, supports chat, and flags unknown values", () => {
    const def = resolveSurface(() => undefined);
    assert.equal(def.surface, "responses");
    assert.equal(def.api, "openai-responses");
    assert.equal(def.recognized, true);

    const chat = resolveSurface((k) => (k === "WANDB_INFERENCE_SURFACE" ? "CHAT" : undefined));
    assert.equal(chat.surface, "chat");
    assert.equal(chat.api, "openai-completions");
    assert.equal(chat.recognized, true);

    const bad = resolveSurface((k) => (k === "WANDB_INFERENCE_SURFACE" ? "anthropic" : undefined));
    assert.equal(bad.surface, "responses");
    assert.equal(bad.api, "openai-responses");
    assert.equal(bad.recognized, false);
    assert.equal(bad.requested, "anthropic");
  });

  test("resolveProject accepts team/project and rejects malformed values", () => {
    assert.deepEqual(resolveProject(() => undefined), {
      project: undefined,
      requested: undefined,
      valid: true,
    });
    assert.deepEqual(
      resolveProject((k) => (k === "WANDB_INFERENCE_PROJECT" ? "my-team / my-proj" : undefined)),
      { project: "my-team/my-proj", requested: "my-team / my-proj", valid: true },
    );
    const bad = resolveProject((k) => (k === "WANDB_INFERENCE_PROJECT" ? "only-project" : undefined));
    assert.equal(bad.project, undefined);
    assert.equal(bad.valid, false);
  });
});

describe("entryToModel and buildModels", () => {
  test("builds 24 models for responses or chat surface with pinned compat", () => {
    const respModels = buildModels(DEFAULT_BASE_URL, "openai-responses");
    assert.equal(respModels.length, 24);
    for (const m of respModels) {
      assert.equal(m.provider, PROVIDER_ID);
      assert.equal(hasApi(m, "openai-responses"), true);
      if (hasApi(m, "openai-responses")) {
        assert.equal(m.compat?.supportsDeveloperRole, false);
        assert.equal(m.compat?.supportsLongCacheRetention, false);
        assert.equal(m.compat?.supportsMaxOutputTokens, true);
      }
    }

    const chatModels = buildModels(DEFAULT_BASE_URL, "openai-completions");
    assert.equal(chatModels.length, 24);
    for (const m of chatModels) {
      assert.equal(hasApi(m, "openai-completions"), true);
      if (hasApi(m, "openai-completions")) {
        assert.equal(m.compat?.maxTokensField, "max_completion_tokens");
        assert.equal(m.compat?.supportsStore, false);
        assert.equal(m.compat?.supportsDeveloperRole, false);
      }
    }
  });

  test("non-reasoning models omit thinkingLevelMap on both surfaces", () => {
    const llama = CATALOG_BY_ID.get("meta-llama/Llama-3.1-8B-Instruct")!;
    const resp = entryToModel(llama, DEFAULT_BASE_URL, "openai-responses");
    const chat = entryToModel(llama, DEFAULT_BASE_URL, "openai-completions");
    assert.equal(resp.reasoning, false);
    assert.equal(resp.thinkingLevelMap, undefined);
    assert.equal(chat.reasoning, false);
    assert.equal(chat.thinkingLevelMap, undefined);
  });

  test("unknownIdToModel uses zero cost and reasoning: false", () => {
    const m = unknownIdToModel("Qwen/Qwen4-72B", DEFAULT_BASE_URL, "openai-responses");
    assert.equal(m.reasoning, false);
    assert.equal(m.thinkingLevelMap, undefined);
    assert.deepEqual(m.cost, { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 });
  });
});
