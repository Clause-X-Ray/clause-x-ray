// Build-time settings read through import.meta.env (see src/browser/config.ts and
// docs/deploy-vercel.md). All optional: without them the build is the server build.
interface ImportMetaEnv {
  readonly VITE_CLAUSE_XRAY_DEPLOYMENT?: string;
  readonly VITE_CLAUSE_XRAY_MODEL_REPO?: string;
  readonly VITE_CLAUSE_XRAY_MODEL_REVISION?: string;
  readonly VITE_CLAUSE_XRAY_MODEL_SIZE_MB?: string;
}

interface ImportMeta {
  readonly env: ImportMetaEnv;
}

// The app version, from pyproject.toml at build time (vite.config.ts): the browser build has
// no /api/health to ask for it.
declare const __APP_VERSION__: string;
