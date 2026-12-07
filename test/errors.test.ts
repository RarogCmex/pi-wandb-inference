import assert from "node:assert/strict";
import test, { describe } from "node:test";
import {
  getOverflowPatterns,
  isContextOverflow,
  isRetryableAssistantError,
  normalizeContext,
  type AssistantMessage,
} from "@earendil-works/pi-ai";
import { openAICompletionsApi } from "@earendil-works/pi-ai/api/openai-completions.lazy";
import { openAIResponsesApi } from "@earendil-works/pi-ai/api/openai-responses.lazy";
import {
  clarifyWandbError,
  normalizeOverflowError,
  remediateOverflowResponse,
} from "../errors.ts";
import { buildModels, DEFAULT_BASE_URL, PROVIDER_ID } from "../models.ts";
import { withOverflowRemediation } from "../provider.ts";

function assistantError(errorMessage: string): AssistantMessage {
  return {
    role: "assistant",
    content: [],
    api: "openai-responses",
    provider: PROVIDER_ID,
    model: "meta-llama/Llama-3.1-8B-Instruct",
    usage: {
      input: 0,
      output: 0,
      cacheRead: 0,
      cacheWrite: 0,
      totalTokens: 0,
      cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
    },
    stopReason: "error",
    errorMessage,
    timestamp: Date.now(),
  };
}

describe("normalizeOverflowError", () => {
  test("tags recorded W&B / CoreWeave overflow phrasings", () => {
    const recorded =
      `400: {"message":"This model's maximum context length is 131072 tokens. However, you requested 1 output tokens and your prompt contains at least 131072 input tokens, for a total of at least 131073 tokens.","type":"BadRequestError","param":"input_tokens","code":400}`;
    const out = normalizeOverflowError(recorded);
    assert.ok(out?.startsWith("context_length_exceeded: "));
    assert.equal(isContextOverflow(assistantError(out!)), true);

    const totalBudget = normalizeOverflowError(
      "max_completion_tokens=131073 cannot be greater than max_model_len=max_total_tokens=131072.",
    );
    assert.ok(totalBudget?.startsWith("context_length_exceeded: "));
    assert.equal(isContextOverflow(assistantError(totalBudget!)), true);
  });

  test("vetoes rate limits, quota errors, and gateway max_tokens validation", () => {
    assert.equal(normalizeOverflowError("429 Concurrency limit reached for requests"), null);
    assert.equal(normalizeOverflowError("429 Too Many Requests: quota exceeded"), null);
    assert.equal(
      normalizeOverflowError("Validation: Max completion tokens must not exceed 1048576, got 99999999"),
      null,
    );
    assert.equal(normalizeOverflowError("context_length_exceeded: already marked"), null);
  });
});

describe("negative-safety against pi-ai real classifiers", () => {
  test("clarifyWandbError rewrites remain non-retryable and never trigger overflow", () => {
    const cases = [
      'wandb-inference API error (401): {"code":"invalid_api_key","message":"Invalid Authentication","type":"invalid_request_error"}',
      'wandb-inference API error (402): {"code":402,"message":"You exceeded your current quota, please check your plan and billing details"}',
      'wandb-inference API error (403): {"error":{"code":403,"message":"Country, region, or territory not supported"}}',
      'wandb-inference API error (403): {"code":"forbidden","message":"the inference gateway is not enabled for your organization","type":"invalid_request_error"}',
      'wandb-inference API error (404): {"code":"","type":"invalid_request_error","message":"The requested resource was not found"}',
    ];

    for (const raw of cases) {
      const msgBefore = assistantError(raw);
      assert.equal(isRetryableAssistantError(msgBefore), false, `raw retryable: ${raw}`);
      assert.equal(isContextOverflow(msgBefore), false, `raw overflow: ${raw}`);

      const clarified = clarifyWandbError(raw);
      assert.ok(clarified, `expected clarify for ${raw}`);
      assert.equal(clarifyWandbError(clarified), undefined, "must be idempotent");

      const msgAfter = assistantError(clarified);
      assert.equal(isRetryableAssistantError(msgAfter), false, `rewritten became retryable: ${clarified}`);
      assert.equal(isContextOverflow(msgAfter), false, `rewritten triggered overflow: ${clarified}`);
      for (const pat of getOverflowPatterns()) {
        assert.equal(pat.test(clarified), false, `overflow pattern ${pat} matched ${clarified}`);
      }
    }
  });

  test("429 Concurrency limit remains retryable", () => {
    const raw = 'wandb-inference API error (429): {"message":"Concurrency limit reached for requests"}';
    assert.equal(clarifyWandbError(raw), undefined);
    assert.equal(normalizeOverflowError(raw), null);
    assert.equal(isRetryableAssistantError(assistantError(raw)), true);
  });
});

describe("remediateOverflowResponse + adapter end-to-end", () => {
  test("non-OpenAI overflow JSON survives SDK message composition and triggers compaction", async () => {
    const customEnvelope = JSON.stringify({
      code: 20015,
      message: "Prompt tokens too long: 140000 > 131072",
    });
    const res = await remediateOverflowResponse(
      new Response(customEnvelope, { status: 400, headers: { "content-type": "application/json" } }),
    );
    assert.equal(res.headers.get("content-type"), "text/plain; charset=utf-8");
    const text = await res.text();
    assert.match(text, /Prompt tokens too long/);

    const nonOverflow = await remediateOverflowResponse(
      new Response(JSON.stringify({ code: 401, message: "Invalid Authentication" }), {
        status: 401,
        headers: { "content-type": "application/json" },
      }),
    );
    assert.equal(nonOverflow.status, 401);
    assert.equal(nonOverflow.headers.get("content-type"), "application/json");
  });

  test("withOverflowRemediation composes with both Responses and Completions adapters", async () => {
    const respModel = buildModels(DEFAULT_BASE_URL, "openai-responses")[0];
    const chatModel = buildModels(DEFAULT_BASE_URL, "openai-completions")[0];
    const body = JSON.stringify({
      code: 400,
      message: "This model's maximum context length is 131072 tokens.",
    });

    for (const [adapter, model] of [
      [openAIResponsesApi(), respModel],
      [openAICompletionsApi(), chatModel],
    ] as const) {
      const wrapped = withOverflowRemediation(adapter);
      const stream = wrapped.stream(
        model,
        normalizeContext({ messages: [{ role: "user", content: "hi", timestamp: Date.now() }] }),
        {
          apiKey: "dummy",
          fetch: (async () =>
            new Response(body, { status: 400, headers: { "content-type": "application/json" } })) as unknown as typeof fetch,
        },
      );
      const result = await stream.result();
      assert.equal(result.stopReason, "error");
      const normalized = normalizeOverflowError(result.errorMessage ?? "");
      assert.ok(normalized?.startsWith("context_length_exceeded: "));
      assert.equal(isContextOverflow(assistantError(normalized!)), true);
    }
  });
});
