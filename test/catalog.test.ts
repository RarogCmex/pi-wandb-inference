import assert from "node:assert/strict";
import { readFileSync, readdirSync } from "node:fs";
import { join } from "node:path";
import test, { describe } from "node:test";
import { CATALOG, CATALOG_BY_ID } from "../catalog.ts";

describe("catalog invariants", () => {
  test("contains 24 unique valid models", () => {
    assert.equal(CATALOG.length, 24);
    assert.equal(CATALOG_BY_ID.size, CATALOG.length);
    for (const entry of CATALOG) {
      assert.match(entry.id, /^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/);
      assert.ok(entry.name.trim().length > 0, entry.id);
      assert.ok(entry.input.includes("text"), entry.id);
      assert.ok(entry.contextWindow >= 128_000, `${entry.id} contextWindow`);
      assert.ok(entry.maxTokens > 0 && entry.maxTokens <= entry.contextWindow, `${entry.id} maxTokens`);
      assert.ok(entry.cost.input > 0, `${entry.id} input cost`);
      assert.ok(entry.cost.output >= entry.cost.input, `${entry.id} output >= input`);
      assert.ok(entry.cost.cacheRead >= 0 && entry.cost.cacheRead <= entry.cost.input, `${entry.id} cacheRead`);
      assert.equal(entry.cost.cacheWrite, 0, `${entry.id} cacheWrite`);
    }
  });

  test("thinking level maps match ThinkingControl kind", () => {
    const levels = ["off", "minimal", "low", "medium", "high", "xhigh", "max"] as const;
    for (const entry of CATALOG) {
      if (entry.thinking.kind === "none") continue;
      for (const lvl of levels) {
        assert.ok(lvl in entry.thinking.levels, `${entry.id} missing level ${lvl}`);
      }
      if (entry.thinking.kind === "always") {
        assert.equal(entry.thinking.levels.off, null, `${entry.id} always-on must set off: null`);
      } else {
        assert.equal(entry.thinking.levels.off, "none", `${entry.id} toggle must set off: "none"`);
      }
    }
  });

  test("spot-checks key catalog entries against CoreWeave docs & probes", () => {
    const llama8b = CATALOG_BY_ID.get("meta-llama/Llama-3.1-8B-Instruct");
    assert.equal(llama8b?.contextWindow, 131_072);
    assert.equal(llama8b?.thinking.kind, "none");
    assert.deepEqual(llama8b?.cost, { input: 0.22, output: 0.22, cacheRead: 0.22, cacheWrite: 0 });

    const ds31 = CATALOG_BY_ID.get("deepseek-ai/DeepSeek-V3.1");
    assert.equal(ds31?.thinking.kind, "toggle");
    assert.equal(ds31?.contextWindow, 161_000);

    const gemma = CATALOG_BY_ID.get("google/gemma-4-26B-A4B-it");
    assert.deepEqual(gemma?.input, ["text", "image"]);
    assert.equal(gemma?.thinking.kind, "toggle");

    const gptOss20b = CATALOG_BY_ID.get("openai/gpt-oss-20b");
    assert.equal(gptOss20b?.thinking.kind, "always");
    assert.equal(gptOss20b?.cost.input, 0.03);
  });
});

describe("package & secret hygiene invariants", () => {
  test("package.json declares pi.extensions cleanly without extra pi internals deps", () => {
    const pkg = JSON.parse(readFileSync(new URL("../package.json", import.meta.url), "utf8"));
    assert.deepEqual(pkg.pi?.extensions, ["./index.ts"]);
    assert.equal(pkg.type, "module");
    const allDeps = { ...pkg.dependencies, ...pkg.devDependencies, ...pkg.peerDependencies };
    assert.equal("pi-tui" in allDeps, false);
    assert.equal("typebox" in allDeps, false);
  });

  test("source and test files contain no real W&B API key literals", () => {
    const root = new URL("../", import.meta.url).pathname;
    const files: string[] = [];
    for (const entry of readdirSync(root, { withFileTypes: true })) {
      if (entry.isFile() && /\.(ts|json|md)$/.test(entry.name)) {
        files.push(join(root, entry.name));
      } else if (entry.isDirectory() && (entry.name === "test" || entry.name === "live")) {
        for (const sub of readdirSync(join(root, entry.name))) {
          if (/\.(ts|json)$/.test(sub)) files.push(join(root, entry.name, sub));
        }
      }
    }
    // wandb_v1_ keys are ~85+ chars; fake test keys must stay short/concatenated
    const realKeyRe = /wandb_v1_[A-Za-z0-9_]{30,}/;
    for (const file of files) {
      const content = readFileSync(file, "utf8");
      assert.equal(realKeyRe.test(content), false, `Potential secret leaked in ${file}`);
    }
  });
});
