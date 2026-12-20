// Vitest: unit tests of the TypeScript ports (src/core, parity with the Python fixture) and
// of the browser-mode model handling (src/browser, with a fake worker and a fake fetch).
// Node environment by default; tests that render React set their own (jsdom) per file.
import { defineConfig } from "vitest/config";

export default defineConfig({
  test: {
    include: ["src/**/*.test.ts", "src/**/*.test.tsx"],
    environment: "node",
  },
  define: { __APP_VERSION__: JSON.stringify("0.0.0-test") },
});
