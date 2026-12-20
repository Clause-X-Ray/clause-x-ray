// Vite config. In development the Vite server (port 5173) serves the UI and forwards /api
// to the FastAPI app started with `clause-xray serve` (port 8000), so the browser talks to
// one origin, as in production where FastAPI serves the built files itself.
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

export default defineConfig({
  plugins: [react()],
  server: {
    host: "127.0.0.1",
    proxy: { "/api": "http://127.0.0.1:8000" },
  },
  build: { outDir: "dist", emptyOutDir: true },
});
