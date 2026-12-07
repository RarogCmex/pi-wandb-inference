/**
 * Bounded live verification script for pi-wandb-inference.
 *
 * Reads credentials from env (`WANDB_INFERENCE_API_KEY`, `WANDB_API_KEY`,
 * `FORGE_API_KEY`) or local gitignored `secret.env` (`KEY1`, `KEY2`, `KEY3`)
 * without ever printing key material.
 */

import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { deflateSync } from "node:zlib";
import {
  isRetryableAssistantError,
  normalizeContext,
  type Model,
  type Tool,
} from "@earendil-works/pi-ai";
import { openAICompletionsApi } from "@earendil-works/pi-ai/api/openai-completions.lazy";
import { openAIResponsesApi } from "@earendil-works/pi-ai/api/openai-responses.lazy";
import { Type } from "typebox";
import { CATALOG_BY_ID } from "../catalog.ts";
import { fetchWandbModels, parseListedModelIds } from "../discovery.ts";
import { clarifyWandbError } from "../errors.ts";
import { DEFAULT_BASE_URL, entryToModel } from "../models.ts";
import { probeWandbKey, withOverflowRemediation } from "../provider.ts";

function loadSecretsFile(): Record<string, string> {
  const path = new URL("../secret.env", import.meta.url).pathname;
  if (!existsSync(path)) return {};
  const out: Record<string, string> = {};
  for (const line of readFileSync(path, "utf8").split(/\r?\n/)) {
    const trimmed = line.trim();
    if (!trimmed || trimmed.startsWith("#")) continue;
    const eq = trimmed.indexOf("=");
    if (eq <= 0) continue;
    const k = trimmed.slice(0, eq).trim();
    const v = trimmed.slice(eq + 1).trim().replace(/^["']|["']$/g, "");
    if (k && v) out[k] = v;
  }
  return out;
}

function resolveKeys(): Array<{ label: string; key: string }> {
  const found: Array<{ label: string; key: string }> = [];
  for (const envName of ["WANDB_INFERENCE_API_KEY", "WANDB_API_KEY", "FORGE_API_KEY"]) {
    const val = process.env[envName]?.trim();
    if (val) found.push({ label: envName, key: val });
  }
  if (found.length > 0) return found;
  const secrets = loadSecretsFile();
  for (const k of ["KEY1", "KEY2", "KEY3"]) {
    if (secrets[k]) found.push({ label: `secret.env:${k}`, key: secrets[k] });
  }
  return found;
}

function makeSolidRedPng64(): string {
  const crc32 = (buf: Buffer) => {
    let c = 0xffffffff;
    for (const b of buf) {
      c ^= b;
      for (let i = 0; i < 8; i++) c = (c >>> 1) ^ (c & 1 ? 0xedb88320 : 0);
    }
    return (c ^ 0xffffffff) >>> 0;
  };
  const chunk = (type: string, data: Buffer) => {
    const t = Buffer.from(type);
    const len = Buffer.alloc(4);
    len.writeUInt32BE(data.length, 0);
    const crc = Buffer.alloc(4);
    crc.writeUInt32BE(crc32(Buffer.concat([t, data])), 0);
    return Buffer.concat([len, t, data, crc]);
  };
  const w = 64;
  const h = 64;
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(w, 0);
  ihdr.writeUInt32BE(h, 4);
  ihdr[8] = 8;
  ihdr[9] = 2;
  const raw = Buffer.alloc(h * (1 + w * 3));
  for (let y = 0; y < h; y++) {
    const row = y * (1 + w * 3);
    for (let x = 0; x < w; x++) raw[row + 1 + x * 3] = 255;
  }
  return Buffer.concat([
    Buffer.from("89504e470d0a1a0a", "hex"),
    chunk("IHDR", ihdr),
    chunk("IDAT", deflateSync(raw)),
    chunk("IEND", Buffer.alloc(0)),
  ]).toString("base64");
}

const PNG_64X64_B64 = makeSolidRedPng64();

async function main() {
  const keys = resolveKeys();
  if (keys.length === 0) {
    console.error("No API keys found in env or secret.env");
    process.exit(1);
  }

  console.log(`Checking ${keys.length} credential(s) via GET /v1/models...`);
  for (const { label, key } of keys) {
    const probe = await probeWandbKey(key, DEFAULT_BASE_URL);
    assert.equal(probe.ok, true, `${label} failed probe: HTTP ${probe.status} ${probe.detail ?? ""}`);
    console.log(`  [ok] ${label}: HTTP ${probe.status}, ${probe.count} models`);
  }

  const primary = keys[0];

  // 1. Live /v1/models catalog diff + discovery overlay
  const res = await fetch(`${DEFAULT_BASE_URL}/models`, {
    headers: { Authorization: `Bearer ${primary.key}` },
  });
  assert.equal(res.status, 200);
  const listed = parseListedModelIds(await res.json());
  const listedSet = new Set(listed);
  const missingFromLive = [...CATALOG_BY_ID.keys()].filter((id) => !listedSet.has(id));
  const unseenLive = listed.filter((id) => !CATALOG_BY_ID.has(id));
  console.log(
    `Catalog sync: ${listed.length} live, ${CATALOG_BY_ID.size} curated, unseen=${unseenLive.length}, missing=${missingFromLive.length}`,
  );
  if (unseenLive.length) console.log(`  unseen: ${unseenLive.join(", ")}`);
  if (missingFromLive.length) console.log(`  missing: ${missingFromLive.join(", ")}`);

  const overlay = await fetchWandbModels(DEFAULT_BASE_URL, {
    allowNetwork: true,
    signal: new AbortController().signal,
    credential: { type: "api_key", key: primary.key },
    publish: async () => true,
  });
  assert.equal(overlay.length, unseenLive.length);

  const respApi = withOverflowRemediation(openAIResponsesApi());
  const chatApi = withOverflowRemediation(openAICompletionsApi());

  // 2. Non-reasoning model on /v1/responses
  {
    const model = entryToModel(
      CATALOG_BY_ID.get("meta-llama/Llama-3.1-8B-Instruct")!,
      DEFAULT_BASE_URL,
      "openai-responses",
    ) as Model<"openai-responses">;
    const out = await respApi
      .streamSimple(
        model,
        normalizeContext({ messages: [{ role: "user", content: "Reply with OK.", timestamp: Date.now() }] }),
        { apiKey: primary.key, maxTokens: 32 },
      )
      .result();
    assert.notEqual(out.stopReason, "error", out.errorMessage);
    console.log(`  [ok] Llama-3.1-8B /responses (${out.stopReason})`);
  }

  // 3. Toggle model on BOTH /responses and /chat/completions (off vs low)
  const qwenEntry = CATALOG_BY_ID.get("Qwen/Qwen3.6-35B-A3B")!;
  {
    const respModel = entryToModel(qwenEntry, DEFAULT_BASE_URL, "openai-responses") as Model<"openai-responses">;
    const offOut = await respApi
      .streamSimple(
        respModel,
        normalizeContext({ messages: [{ role: "user", content: "Say hi.", timestamp: Date.now() }] }),
        { apiKey: primary.key, maxTokens: 32 },
      )
      .result();
    assert.notEqual(offOut.stopReason, "error", offOut.errorMessage);
    assert.equal(offOut.content.some((c) => c.type === "thinking"), false);

    const lowOut = await respApi
      .streamSimple(
        respModel,
        normalizeContext({ messages: [{ role: "user", content: "What is 17*19?", timestamp: Date.now() }] }),
        { apiKey: primary.key, maxTokens: 256, reasoning: "low" },
      )
      .result();
    assert.notEqual(lowOut.stopReason, "error", lowOut.errorMessage);
    assert.equal(lowOut.content.some((c) => c.type === "thinking"), true);
    console.log("  [ok] Qwen3.6-35B /responses toggle (off=no-thinking, low=thinking)");
  }

  {
    const chatModel = entryToModel(qwenEntry, DEFAULT_BASE_URL, "openai-completions") as Model<"openai-completions">;
    const offOut = await chatApi
      .streamSimple(
        chatModel,
        normalizeContext({ messages: [{ role: "user", content: "Say hi.", timestamp: Date.now() }] }),
        { apiKey: primary.key, maxTokens: 32 },
      )
      .result();
    assert.notEqual(offOut.stopReason, "error", offOut.errorMessage);
    assert.equal(offOut.content.some((c) => c.type === "thinking"), false);
    console.log("  [ok] Qwen3.6-35B /chat/completions toggle (off=no-thinking)");
  }

  // 4. Always-on reasoning + tool call on /responses
  {
    const ossModel = entryToModel(
      CATALOG_BY_ID.get("openai/gpt-oss-20b")!,
      DEFAULT_BASE_URL,
      "openai-responses",
    ) as Model<"openai-responses">;
    const pingTool: Tool = {
      name: "echo_ping",
      description: "Return pong for a tag.",
      parameters: Type.Object({ tag: Type.String() }),
    };
    const out = await respApi
      .streamSimple(
        ossModel,
        normalizeContext({
          messages: [{ role: "user", content: "Call echo_ping with tag='live'.", timestamp: Date.now() }],
          tools: [pingTool],
        }),
        { apiKey: primary.key, maxTokens: 256, reasoning: "low" },
      )
      .result();
    assert.notEqual(out.stopReason, "error", out.errorMessage);
    assert.equal(out.content.some((c) => c.type === "toolCall" && c.name === "echo_ping"), true);
    console.log("  [ok] gpt-oss-20b /responses toolCall");
  }

  // 5. Vision input on /responses
  {
    const gemma = entryToModel(
      CATALOG_BY_ID.get("google/gemma-4-26B-A4B-it")!,
      DEFAULT_BASE_URL,
      "openai-responses",
    ) as Model<"openai-responses">;
    const out = await respApi
      .streamSimple(
        gemma,
        normalizeContext({
          messages: [
            {
              role: "user",
              content: [
                { type: "text", text: "Name the solid color of this square in one word." },
                { type: "image", data: PNG_64X64_B64, mimeType: "image/png" },
              ],
              timestamp: Date.now(),
            },
          ],
        }),
        { apiKey: primary.key, maxTokens: 64 },
      )
      .result();
    assert.notEqual(out.stopReason, "error", out.errorMessage);
    console.log("  [ok] gemma-4-26B-A4B-it /responses vision");
  }

  // 6. Negative live check: invalid key -> non-retryable clarified error
  {
    const model = entryToModel(
      CATALOG_BY_ID.get("meta-llama/Llama-3.1-8B-Instruct")!,
      DEFAULT_BASE_URL,
      "openai-responses",
    ) as Model<"openai-responses">;
    const bad = await respApi
      .streamSimple(
        model,
        normalizeContext({ messages: [{ role: "user", content: "hi", timestamp: Date.now() }] }),
        { apiKey: "invalid-token-live-check", maxTokens: 16 },
      )
      .result();
    assert.equal(bad.stopReason, "error");
    const rewritten = clarifyWandbError(bad.errorMessage ?? "");
    assert.ok(rewritten?.includes("[wandb-auth]"));
    assert.equal(isRetryableAssistantError({ ...bad, errorMessage: rewritten! }), false);
    console.log("  [ok] invalid-key 401 clarified + non-retryable");
  }

  console.log("All live checks passed.");
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
