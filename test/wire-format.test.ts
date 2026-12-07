/**
 * Wire-format tests across all 24 catalog models x all thinking levels on BOTH
 * surfaces (`openai-responses` and `openai-completions`) via pi-ai's real adapters.
 */

import assert from "node:assert/strict";
import test, { afterEach, describe } from "node:test";
import {
  clampThinkingLevel,
  getSupportedThinkingLevels,
  normalizeContext,
  type Context,
  type Model,
  type ThinkingLevel,
  type Tool,
  type TranscriptContext,
} from "@earendil-works/pi-ai";
import { openAICompletionsApi } from "@earendil-works/pi-ai/api/openai-completions.lazy";
import { openAIResponsesApi } from "@earendil-works/pi-ai/api/openai-responses.lazy";
import { Type } from "typebox";
import { CATALOG } from "../catalog.ts";
import { DEFAULT_BASE_URL, entryToModel, type GatewayApi } from "../models.ts";

const adapters = {
  "openai-responses": openAIResponsesApi(),
  "openai-completions": openAICompletionsApi(),
};

const weatherTool: Tool = {
  name: "get_weather",
  description: "Get weather for a city.",
  parameters: Type.Object({ city: Type.String() }),
};

const LEVELS: readonly (ThinkingLevel | undefined)[] = [
  undefined,
  "minimal",
  "low",
  "medium",
  "high",
  "xhigh",
  "max",
];

function makeTranscript(overrides: Partial<Context> = {}): TranscriptContext {
  return normalizeContext({
    systemPrompt: "You are a concise assistant.",
    messages: [{ role: "user", content: "Say ok.", timestamp: Date.now() }],
    ...overrides,
  });
}

let lastUrl: string | undefined;
let lastHeaders: Record<string, string> | undefined;

afterEach(() => {
  lastUrl = undefined;
  lastHeaders = undefined;
});

async function capturePayload<TApi extends GatewayApi>(
  target: Model<TApi>,
  options: {
    reasoning?: ThinkingLevel;
    maxTokens?: number;
    tools?: Tool[];
    headers?: Record<string, string>;
    messages?: Context["messages"];
  } = {},
): Promise<Record<string, any>> {
  let captured: Record<string, any> | undefined;
  const blocked = new Error("network blocked by wire-format test");
  const api = adapters[target.api];
  const stream = api.streamSimple(
    target as never,
    makeTranscript({ tools: options.tools, ...(options.messages ? { messages: options.messages } : {}) }),
    {
      apiKey: "test-token",
      sessionId: "sess-wire-001",
      reasoning: options.reasoning,
      maxTokens: options.maxTokens ?? 1024,
      headers: options.headers,
      onPayload: (body) => {
        captured = body as Record<string, any>;
      },
      fetch: ((url: RequestInfo | URL, init?: RequestInit) => {
        lastUrl = String(url);
        lastHeaders = Object.fromEntries(new Headers(init?.headers).entries());
        throw blocked;
      }) as unknown as typeof fetch,
    },
  );

  for await (const ev of stream) {
    if (ev.type === "error" || ev.type === "done") break;
  }

  assert.ok(captured, `adapter did not emit payload for ${target.id} (${target.api})`);
  return JSON.parse(JSON.stringify(captured));
}

describe("wire format: /v1/responses (default surface)", () => {
  test("full 24-model x all-levels audit matches ThinkingControl invariants", async () => {
    const validEfforts = new Set(["none", "low", "medium", "high"]);

    for (const entry of CATALOG) {
      const model = entryToModel(entry, DEFAULT_BASE_URL, "openai-responses") as Model<"openai-responses">;
      for (const level of LEVELS) {
        const body = await capturePayload(model, { reasoning: level, tools: [weatherTool] });
        assert.equal(lastUrl, `${DEFAULT_BASE_URL}/responses`);
        assert.equal(lastHeaders?.authorization, "Bearer test-token");
        assert.equal(body.model, entry.id);
        assert.equal(body.store, false);
        assert.equal(body.prompt_cache_key, "sess-wire-001");
        assert.equal("prompt_cache_retention" in body, false);
        assert.equal(body.input[0].role, "system");
        assert.equal(body.tools[0].name, "get_weather");
        assert.equal("strict" in body.tools[0], false);

        if (entry.thinking.kind === "none") {
          assert.equal("reasoning" in body, false, `${entry.id} must not emit reasoning`);
        } else if (entry.thinking.kind === "always") {
          assert.equal(getSupportedThinkingLevels(model).includes("off"), false, `${entry.id} must hide off`);
          assert.notEqual(clampThinkingLevel(model, "off"), "off", `${entry.id} clamps off upward`);
          if (level === undefined) {
            // With off: null and no reasoning option, pi-ai omits reasoning entirely
            assert.equal("reasoning" in body, false, `${entry.id} (${level}) must omit reasoning`);
          } else {
            // Positive assertion (L50): always-on emits valid effort, never "none"
            assert.ok(body.reasoning?.effort, `${entry.id} (${level}) missing reasoning.effort`);
            assert.notEqual(body.reasoning.effort, "none", `${entry.id} must never emit none`);
            assert.ok(validEfforts.has(body.reasoning.effort), `${entry.id} leaked ${body.reasoning.effort}`);
          }
        } else {
          // Toggle model: undefined -> effort: "none", positive -> effort in {low,medium,high}
          assert.equal(getSupportedThinkingLevels(model).includes("off"), true, `${entry.id} must allow off`);
          assert.equal(clampThinkingLevel(model, "off"), "off", `${entry.id} keeps off`);
          assert.ok(body.reasoning?.effort, `${entry.id} (${level}) missing reasoning.effort`);
          if (level === undefined) {
            assert.equal(body.reasoning.effort, "none", `${entry.id} off must emit effort=none`);
          } else {
            assert.ok(["low", "medium", "high"].includes(body.reasoning.effort), `${entry.id} -> ${body.reasoning.effort}`);
          }
        }
      }
    }
  });

  test("vision models emit input_image with string image_url on /responses", async () => {
    const entry = CATALOG.find((c) => c.id === "google/gemma-4-26B-A4B-it")!;
    const model = entryToModel(entry, DEFAULT_BASE_URL, "openai-responses") as Model<"openai-responses">;
    const body = await capturePayload(model, {
      reasoning: "high",
      messages: [
        {
          role: "user",
          content: [
            { type: "text", text: "What color?" },
            { type: "image", data: "AQID", mimeType: "image/png" },
          ],
          timestamp: Date.now(),
        },
      ],
    });
    assert.equal(body.reasoning?.effort, "high");
    const userMsg = body.input.find((item: any) => item.role === "user");
    const imgPart = userMsg.content.find((p: any) => p.type === "input_image");
    assert.equal(typeof imgPart?.image_url, "string");
    assert.match(imgPart.image_url, /^data:image\/png;base64,/);
  });
});

describe("wire format: /v1/chat/completions (WANDB_INFERENCE_SURFACE=chat)", () => {
  test("full 24-model x all-levels audit matches chat_template_kwargs / reasoning_effort rules", async () => {
    const validEfforts = new Set(["low", "medium", "high"]);

    for (const entry of CATALOG) {
      const model = entryToModel(entry, DEFAULT_BASE_URL, "openai-completions") as Model<"openai-completions">;
      for (const level of LEVELS) {
        const body = await capturePayload(model, {
          reasoning: level,
          tools: [weatherTool],
          headers: { "OpenAI-Project": "team-a/proj-b" },
        });
        assert.equal(lastUrl, `${DEFAULT_BASE_URL}/chat/completions`);
        assert.equal(lastHeaders?.["openai-project"], "team-a/proj-b");
        assert.equal(body.model, entry.id);
        assert.equal(body.max_completion_tokens, 1024);
        assert.equal("max_tokens" in body, false);
        assert.equal("store" in body, false);
        assert.equal("prompt_cache_retention" in body, false);
        assert.equal(body.messages[0].role, "system");
        assert.equal(body.tools[0].function.name, "get_weather");
        assert.equal("strict" in body.tools[0].function, false);

        if (entry.thinking.kind === "none") {
          assert.equal("reasoning_effort" in body, false);
          assert.equal("chat_template_kwargs" in body, false);
        } else if (entry.thinking.kind === "toggle") {
          assert.equal("reasoning_effort" in body, false, `${entry.id} toggle must not leak reasoning_effort`);
          assert.deepEqual(
            body.chat_template_kwargs,
            { enable_thinking: level !== undefined },
            `${entry.id} (${level})`,
          );
        } else {
          // always-on: hides off in picker; omits reasoning_effort when undefined, sends low/medium/high otherwise
          assert.equal("chat_template_kwargs" in body, false);
          if (level === undefined) {
            assert.equal("reasoning_effort" in body, false, `${entry.id} (${level}) must omit reasoning_effort`);
          } else {
            assert.ok(validEfforts.has(body.reasoning_effort), `${entry.id} leaked ${body.reasoning_effort}`);
          }
        }
      }
    }
  });
});
