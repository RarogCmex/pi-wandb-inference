import assert from "node:assert/strict";
import test, { describe } from "node:test";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import wandbExtension from "../index.ts";
import { PROVIDER_ID, PROVIDER_NAME } from "../models.ts";

type Handler = (event: any, ctx?: any) => any;

function fakePi() {
  const handlers = new Map<string, Handler[]>();
  const providers: any[] = [];
  const pi = {
    on: (event: string, handler: Handler) => {
      const list = handlers.get(event) ?? [];
      list.push(handler);
      handlers.set(event, list);
      return () => {};
    },
    registerProvider: (provider: any) => {
      providers.push(provider);
    },
    registerCommand: () => {},
    emit: (event: string, payload: any, ctx?: any) => {
      let result: any;
      for (const h of handlers.get(event) ?? []) {
        result = h(payload, ctx) ?? result;
      }
      return result;
    },
  };
  return { pi: pi as unknown as ExtensionAPI, emit: pi.emit, handlers, providers };
}

function replaceInPlace(target: Record<string, unknown>, replacement: Record<string, unknown>): void {
  for (const key of Object.keys(target)) delete target[key];
  Object.assign(target, replacement);
}

function runTurn(
  emit: (event: string, payload: any, ctx?: any) => any,
  rawErrorMessage: string,
  { hasUI = true, provider = PROVIDER_ID, entries = [] as unknown[] } = {},
) {
  const message: Record<string, unknown> = {
    role: "assistant",
    stopReason: "error",
    provider,
    errorMessage: rawErrorMessage,
  };
  const endResult = emit("message_end", { message }, { hasUI });
  if (endResult?.message) replaceInPlace(message, endResult.message as Record<string, unknown>);
  const turnResult = emit(
    "turn_end",
    { outcome: "error", message, entries },
    { hasUI },
  );
  return { message, turnResult };
}

describe("extension wiring & hooks", () => {
  test("registers wandb-inference on default responses surface and honors WANDB_INFERENCE_SURFACE=chat", () => {
    const prevSurface = process.env.WANDB_INFERENCE_SURFACE;
    const prevProject = process.env.WANDB_INFERENCE_PROJECT;
    delete process.env.WANDB_INFERENCE_SURFACE;
    delete process.env.WANDB_INFERENCE_PROJECT;

    try {
      const def = fakePi();
      wandbExtension(def.pi);
      assert.equal(def.providers.length, 1);
      assert.equal(def.providers[0].id, PROVIDER_ID);
      assert.equal(def.providers[0].name, PROVIDER_NAME);
      assert.equal(def.providers[0].getModels()[0].api, "openai-responses");
      assert.deepEqual([...def.handlers.keys()].sort(), ["message_end", "session_start", "turn_end"]);

      process.env.WANDB_INFERENCE_SURFACE = "chat";
      const chat = fakePi();
      wandbExtension(chat.pi);
      assert.equal(chat.providers[0].getModels()[0].api, "openai-completions");
    } finally {
      if (prevSurface === undefined) delete process.env.WANDB_INFERENCE_SURFACE;
      else process.env.WANDB_INFERENCE_SURFACE = prevSurface;
      if (prevProject === undefined) delete process.env.WANDB_INFERENCE_PROJECT;
      else process.env.WANDB_INFERENCE_PROJECT = prevProject;
    }
  });

  test("session_start warns on unrecognized WANDB_INFERENCE_SURFACE or malformed WANDB_INFERENCE_PROJECT when hasUI=true", () => {
    const prevSurface = process.env.WANDB_INFERENCE_SURFACE;
    const prevProject = process.env.WANDB_INFERENCE_PROJECT;
    process.env.WANDB_INFERENCE_SURFACE = "bogus";
    process.env.WANDB_INFERENCE_PROJECT = "no-slash";

    try {
      const { pi, emit, providers } = fakePi();
      wandbExtension(pi);
      assert.equal(providers[0].getModels()[0].api, "openai-responses");

      const warnings: string[] = [];
      emit("session_start", {}, { hasUI: true, ui: { notify: (msg: string) => warnings.push(msg) } });
      assert.equal(warnings.length, 2);
      assert.match(warnings[0], /WANDB_INFERENCE_SURFACE/);
      assert.match(warnings[1], /WANDB_INFERENCE_PROJECT/);

      const silent: string[] = [];
      emit("session_start", {}, { hasUI: false, ui: { notify: (msg: string) => silent.push(msg) } });
      assert.equal(silent.length, 0);
    } finally {
      if (prevSurface === undefined) delete process.env.WANDB_INFERENCE_SURFACE;
      else process.env.WANDB_INFERENCE_SURFACE = prevSurface;
      if (prevProject === undefined) delete process.env.WANDB_INFERENCE_PROJECT;
      else process.env.WANDB_INFERENCE_PROJECT = prevProject;
    }
  });

  test("runTurn drives message_end -> replaceInPlace -> turn_end cleanly across all actionable classes and respects hasUI", () => {
    const { pi, emit } = fakePi();
    wandbExtension(pi);

    const actionableSamples = [
      '401: {"error":{"code":"invalid_api_key","message":"Invalid Authentication"}}',
      '402: {"error":{"message":"You exceeded your current quota"}}',
      '403: {"error":{"message":"Country, region, or territory not supported"}}',
      '403: {"error":{"message":"the inference gateway is not enabled for your organization"}}',
      '404: {"code":"","message":"The requested resource was not found"}',
    ];

    for (const sample of actionableSamples) {
      const tui = runTurn(emit, sample, { hasUI: true });
      assert.match(String(tui.message.errorMessage), /\[wandb-/);
      assert.equal(tui.turnResult?.entries?.length, 1);
      assert.equal(tui.turnResult.entries[0].customType, "wandb-inference-help");

      // Deduplication on repeat emit
      const dup = runTurn(emit, sample, { hasUI: true, entries: tui.turnResult.entries });
      assert.equal(dup.turnResult, undefined);

      // Print mode (hasUI=false) suppresses custom_message entry
      const printMode = runTurn(emit, sample, { hasUI: false });
      assert.equal(printMode.turnResult, undefined);
    }

    // Overflow rewrites for compaction and produces no turn_end help entry
    const overflow = runTurn(emit, "This model's maximum context length is 131072 tokens.", { hasUI: true });
    assert.match(String(overflow.message.errorMessage), /^context_length_exceeded: /);
    assert.equal(overflow.turnResult, undefined);

    // Other providers are untouched
    const foreign = runTurn(emit, "401 Invalid Authentication", { hasUI: true, provider: "openai" });
    assert.equal(foreign.message.errorMessage, "401 Invalid Authentication");
    assert.equal(foreign.turnResult, undefined);
  });
});
