import assert from "node:assert/strict";
import test from "node:test";

test("global fetch throws in offline suite", async () => {
  await assert.rejects(() => fetch("https://api.inference.wandb.ai/v1/models"), /network blocked/);
});
