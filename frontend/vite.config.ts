// Vite config. In development the Vite server (port 5173) serves the UI and forwards /api
// to the FastAPI app started with `clause-xray serve` (port 8000), so the browser talks to
// one origin, as in production where FastAPI serves the built files itself.
//
// The browser build (VITE_CLAUSE_XRAY_DEPLOYMENT=browser, deployed as a static site, see
// docs/deploy-vercel.md) uses the same config: the mode is read in src/browser/config.ts.
import { readFileSync } from "node:fs";

import react from "@vitejs/plugin-react";
import { defineConfig, loadEnv, type Plugin } from "vite";

// The app version from pyproject.toml, the one version number of the project. The server
// builds get it from /api/health; the browser build has no backend, so it is baked in.
const pyproject = readFileSync(new URL("../pyproject.toml", import.meta.url), "utf-8");
const version = /^version\s*=\s*"([^"]+)"/m.exec(pyproject)?.[1] ?? "0.0.0";

// Server builds (local, hosted) leave out the in-browser model's worker and pdf.js:
// src/browser/runtime.ts is swapped for its stub, so ~17 MB of wasm and workers are not
// emitted into a dist that FastAPI serves (and the Docker image and desktop app ship).
function serverRuntimeStub(): Plugin {
  return {
      name: "clause-xray-server-runtime-stub",
      enforce: "pre",
      async resolveId(source, importer) {
        if (source === "./runtime" && importer && /[\\/]src[\\/]browser[\\/]/.test(importer)) {
          return this.resolve("./runtime.server", importer, { skipSelf: true });
        }
        return null;
      },
  };
}

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd(), "VITE_");
  const browser = (process.env.VITE_CLAUSE_XRAY_DEPLOYMENT ?? env.VITE_CLAUSE_XRAY_DEPLOYMENT) === "browser";
  return {
  plugins: browser ? [react()] : [react(), serverRuntimeStub()],
  define: { __APP_VERSION__: JSON.stringify(version) },
  server: {
    host: "127.0.0.1",
    proxy: { "/api": "http://127.0.0.1:8000" },
  },
  // The model worker imports onnxruntime-web and the tokenizer as ES modules.
  worker: { format: "es" },
  build: { outDir: "dist", emptyOutDir: true },
  };
});
