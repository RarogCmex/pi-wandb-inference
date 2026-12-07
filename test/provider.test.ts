import assert from "node:assert/strict";
import test, { describe } from "node:test";
import type { ProviderAuthInteraction, ProviderStreams } from "@earendil-works/pi-ai";
import { openAICompletionsApi } from "@earendil-works/pi-ai/api/openai-completions.lazy";
import { DEFAULT_BASE_URL, PROVIDER_ID, PROVIDER_NAME } from "../models.ts";
import {
  buildWandbProvider,
  probeWandbKey,
  resolveEffectiveKey,
  wandbApiKeyAuth,
  withOverflowRemediation,
} from "../provider.ts";

describe("resolveEffectiveKey", () => {
  test("prefers stored credential and trims whitespace across env fallbacks", () => {
    assert.equal(resolveEffectiveKey({ type: "api_key", key: "  stored-k \n" }, () => "env-k"), "stored-k");
    assert.equal(
      resolveEffectiveKey(undefined, (k) => (k === "WANDB_API_KEY" ? "  wb-k  " : undefined)),
      "wb-k",
    );
    assert.equal(
      resolveEffectiveKey(undefined, (k) => (k === "FORGE_API_KEY" ? "fg-k" : undefined)),
      "fg-k",
    );
    assert.equal(resolveEffectiveKey(undefined, () => "   "), undefined);
  });
});

describe("probeWandbKey & wandbApiKeyAuth", () => {
  test("probeWandbKey parses 200 listing and captures 401/403 detail", async () => {
    const ok = await probeWandbKey("k-good", DEFAULT_BASE_URL, {
      project: "team/proj",
      fetchImpl: (async (_url: RequestInfo | URL, init?: RequestInit) => {
        const hdrs = new Headers(init?.headers);
        assert.equal(hdrs.get("authorization"), "Bearer k-good");
        assert.equal(hdrs.get("openai-project"), "team/proj");
        return new Response(JSON.stringify({ data: [{ id: "openai/gpt-oss-20b" }] }), { status: 200 });
      }) as unknown as typeof fetch,
    });
    assert.equal(ok.ok, true);
    assert.equal(ok.count, 1);

    const bad = await probeWandbKey("k-bad", DEFAULT_BASE_URL, {
      fetchImpl: (async () =>
        new Response('{"error":{"message":"Invalid Authentication"}}', { status: 401 })) as unknown as typeof fetch,
    });
    assert.equal(bad.ok, false);
    assert.equal(bad.status, 401);
    assert.match(bad.detail ?? "", /Invalid Authentication/);
  });

  test("login trims entered key, validates via /models, and rejects 401", async () => {
    const notes: string[] = [];
    const interaction: ProviderAuthInteraction = {
      signal: new AbortController().signal,
      notify: (ev) => {
        if (ev.type === "info" && ev.message) notes.push(ev.message);
      },
      prompt: async () => "  my-entered-key \n",
    };

    const goodAuth = wandbApiKeyAuth(DEFAULT_BASE_URL, {
      fetchImpl: (async () =>
        new Response(JSON.stringify({ data: [{ id: "openai/gpt-oss-20b" }] }), { status: 200 })) as unknown as typeof fetch,
    });
    const cred = await goodAuth.login!(interaction);
    assert.deepEqual(cred, { type: "api_key", key: "my-entered-key" });
    assert.ok(notes.some((n) => n.includes("1 models available")));

    const badAuth = wandbApiKeyAuth(DEFAULT_BASE_URL, {
      fetchImpl: (async () => new Response("Invalid Authentication", { status: 401 })) as unknown as typeof fetch,
    });
    await assert.rejects(() => badAuth.login!(interaction), /rejected the key \(HTTP 401/);
  });

  test("login saves key with info message if endpoint is unreachable", async () => {
    const notes: string[] = [];
    const auth = wandbApiKeyAuth(DEFAULT_BASE_URL, {
      fetchImpl: (async () => {
        throw new Error("ENOTFOUND");
      }) as unknown as typeof fetch,
    });
    const cred = await auth.login!({
      signal: new AbortController().signal,
      notify: (ev) => {
        if (ev.type === "info" && ev.message) notes.push(ev.message);
      },
      prompt: async () => "offline-key",
    });
    assert.deepEqual(cred, { type: "api_key", key: "offline-key" });
    assert.ok(notes.some((n) => n.includes("Saving key anyway")));
  });
});

describe("withOverflowRemediation & buildWandbProvider", () => {
  test("withOverflowRemediation preserves optional deferred handlers and avoids double-wrapping", async () => {
    let calls = 0;
    const baseStreams: ProviderStreams = {
      ...openAICompletionsApi(),
      fetchDeferred: ((_m: unknown, _h: unknown, opts?: { fetch?: typeof fetch }) => {
        calls++;
        const fn = opts?.fetch;
        assert.ok(fn);
        void fn("https://example.test", {});
        return {} as never;
      }) as unknown as ProviderStreams["fetchDeferred"],
      cancelDeferred: (async () => {
        calls++;
      }) as ProviderStreams["cancelDeferred"],
    };

    const wrapped = withOverflowRemediation(baseStreams);
    assert.ok(wrapped.fetchDeferred);
    assert.ok(wrapped.cancelDeferred);

    const innerFetch = (async () => new Response("ok", { status: 200 })) as unknown as typeof fetch;
    await wrapped.fetchDeferred!({} as never, {} as never, { fetch: innerFetch });
    assert.equal(calls, 1);
  });

  test("buildWandbProvider configures id, name, headers, and 24 models", () => {
    const provider = buildWandbProvider(openAICompletionsApi(), {
      apiType: "openai-completions",
      project: "my-team/my-proj",
    });
    assert.equal(provider.id, PROVIDER_ID);
    assert.equal(provider.name, PROVIDER_NAME);
    assert.deepEqual(provider.headers, { "OpenAI-Project": "my-team/my-proj" });
    assert.equal(provider.getModels().length, 24);
    assert.equal(provider.getModels()[0].api, "openai-completions");
  });
});
