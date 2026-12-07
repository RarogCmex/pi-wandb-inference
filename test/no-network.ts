/**
 * Offline-suite guard and loader alias.
 *
 * 1. Replaces `globalThis.fetch` with a throwing stub so offline tests can
 *    never accidentally dial out.
 * 2. Aliases `@earendil-works/pi-ai` to `@earendil-works/pi-ai/compat`, matching
 *    pi's runtime extension loader so `index.ts` can be imported in `entry.test.ts`.
 */

import { registerHooks } from "node:module";

registerHooks({
  resolve(specifier, context, next) {
    if (specifier === "@earendil-works/pi-ai") {
      return next("@earendil-works/pi-ai/compat", context);
    }
    return next(specifier, context);
  },
});

const blocked = (): Promise<never> =>
  Promise.reject(new Error("network blocked: the offline test suite must not dial out"));

globalThis.fetch = blocked as unknown as typeof fetch;

// Ambient-switch isolation. The provider must honour WANDB_INFERENCE_BASE_URL / _SURFACE / _PROJECT at
// runtime — that is its override/switch contract — so the default arguments of
// the resolvers keep reading process.env. The consequence is that a developer
// who exports one of them cannot run the suite: the assertions on the default
// endpoint, surface or FX rate then fail for a correct plugin. Cleared before
// any source module is imported. Keep in sync with the *_ENV_VAR constants in
// the source; spelled out because a preload must not import the tree it is
// isolating. Tests that need a switch pass it explicitly.
for (const name of ["WANDB_INFERENCE_BASE_URL", "WANDB_INFERENCE_SURFACE", "WANDB_INFERENCE_PROJECT"]) {
  delete process.env[name];
}
