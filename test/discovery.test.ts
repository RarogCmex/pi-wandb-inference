import assert from "node:assert/strict";
import test, { describe } from "node:test";
import type { RefreshModelsContext } from "@earendil-works/pi-ai";
import { CATALOG } from "../catalog.ts";
import { buildOverlay, fetchWandbModels, parseListedModelIds } from "../discovery.ts";
import { DEFAULT_BASE_URL } from "../models.ts";

function refreshCtx(overrides: Partial<RefreshModelsContext> = {}): RefreshModelsContext {
  return {
    allowNetwork: true,
    signal: new AbortController().signal,
    publish: async () => true,
    ...overrides,
  };
}

describe("parseListedModelIds & buildOverlay", () => {
  test("deduplicates and excludes non-chat modalities", () => {
    const ids = parseListedModelIds({
      data: [
        { id: "Qwen/Qwen3.8-27B" },
        { id: "Qwen/Qwen3.8-27B" },
        { id: "text-embedding-3-large" },
        { id: "openai/whisper-large-v3" },
        { id: "BAAI/bge-reranker-v2" },
        { id: "meta-llama/Llama-3.1-8B-Instruct" },
      ],
    });
    assert.deepEqual(ids, ["Qwen/Qwen3.8-27B", "meta-llama/Llama-3.1-8B-Instruct"]);
  });

  test("buildOverlay is strictly additive and unknowns-only", () => {
    const existing = CATALOG.map((c) => c.id);
    const overlay = buildOverlay([...existing, "acme/New-Model-100B"], DEFAULT_BASE_URL, "openai-responses");
    assert.equal(overlay.length, 1);
    assert.equal(overlay[0].id, "acme/New-Model-100B");
    assert.equal(overlay[0].api, "openai-responses");
    assert.equal(overlay[0].reasoning, false);
  });
});

describe("fetchWandbModels", () => {
  test("never throws and returns [] when offline, aborted, or missing key", async () => {
    assert.deepEqual(await fetchWandbModels(DEFAULT_BASE_URL, refreshCtx({ allowNetwork: false })), []);

    const aborted = new AbortController();
    aborted.abort();
    assert.deepEqual(
      await fetchWandbModels(DEFAULT_BASE_URL, refreshCtx({ signal: aborted.signal, credential: { type: "api_key", key: "k" } })),
      [],
    );

    const prevEnv = {
      a: process.env.WANDB_INFERENCE_API_KEY,
      b: process.env.WANDB_API_KEY,
      c: process.env.FORGE_API_KEY,
    };
    delete process.env.WANDB_INFERENCE_API_KEY;
    delete process.env.WANDB_API_KEY;
    delete process.env.FORGE_API_KEY;
    try {
      assert.deepEqual(await fetchWandbModels(DEFAULT_BASE_URL, refreshCtx()), []);
    } finally {
      if (prevEnv.a !== undefined) process.env.WANDB_INFERENCE_API_KEY = prevEnv.a;
      if (prevEnv.b !== undefined) process.env.WANDB_API_KEY = prevEnv.b;
      if (prevEnv.c !== undefined) process.env.FORGE_API_KEY = prevEnv.c;
    }
  });

  test("sends Bearer and optional OpenAI-Project, emits only unseen models", async () => {
    let seenHeaders: Record<string, string> | undefined;
    const overlay = await fetchWandbModels(
      DEFAULT_BASE_URL,
      refreshCtx({ credential: { type: "api_key", key: "test-key" } }),
      {
        api: "openai-completions",
        project: "team-x/proj-y",
        fetchImpl: (async (_url: RequestInfo | URL, init?: RequestInit) => {
          seenHeaders = Object.fromEntries(new Headers(init?.headers).entries());
          return new Response(
            JSON.stringify({
              data: [
                { id: "meta-llama/Llama-3.1-8B-Instruct" },
                { id: "deepseek-ai/DeepSeek-V5-Preview" },
              ],
            }),
            { status: 200, headers: { "content-type": "application/json" } },
          );
        }) as unknown as typeof fetch,
      },
    );

    assert.equal(seenHeaders?.authorization, "Bearer test-key");
    assert.equal(seenHeaders?.["openai-project"], "team-x/proj-y");
    assert.equal(overlay.length, 1);
    assert.equal(overlay[0].id, "deepseek-ai/DeepSeek-V5-Preview");
    assert.equal(overlay[0].api, "openai-completions");
  });

  test("returns [] on non-OK HTTP status or fetch error", async () => {
    const on401 = await fetchWandbModels(
      DEFAULT_BASE_URL,
      refreshCtx({ credential: { type: "api_key", key: "bad" } }),
      {
        fetchImpl: (async () => new Response("Unauthorized", { status: 401 })) as unknown as typeof fetch,
      },
    );
    assert.deepEqual(on401, []);

    const onThrow = await fetchWandbModels(
      DEFAULT_BASE_URL,
      refreshCtx({ credential: { type: "api_key", key: "bad" } }),
      {
        fetchImpl: (async () => {
          throw new Error("ECONNREFUSED");
        }) as unknown as typeof fetch,
      },
    );
    assert.deepEqual(onThrow, []);
  });
});
