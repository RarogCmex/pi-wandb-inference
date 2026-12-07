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
