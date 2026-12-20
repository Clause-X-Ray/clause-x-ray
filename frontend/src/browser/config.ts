// Build-time settings of the browser version (docs/app-plan.md step 5b, docs/deploy-vercel.md).
//
// The deployment mode is chosen when the frontend is built, not at run time: the browser
// build has no backend to ask (/api/health), so `VITE_CLAUSE_XRAY_DEPLOYMENT=browser` is baked
// into the bundle. Any other value (or none) gives the existing server build, which reads its
// mode from /api/health as before.
//
// The model is the int8 ONNX export of the fine-tuned gbert-base (clause-xray export-onnx),
// published on the Hugging Face Hub with `clause-xray publish-onnx` to the same repo the
// desktop release build uses (packaging/windows/model-source.json), in the export folder's
// layout. Repo and revision are build settings too, so a release can pin an exact Hub
// commit and a fork can point at its own copy.

export const IS_BROWSER_BUILD = import.meta.env.VITE_CLAUSE_XRAY_DEPLOYMENT === "browser";

export const MODEL_REPO: string = import.meta.env.VITE_CLAUSE_XRAY_MODEL_REPO || "clause-x-ray/gbert-base-agb-onnx";
// A branch name or, better for a release, a commit hash of the model repo: files under a
// commit hash never change, so a cached model always matches the code that expects it.
export const MODEL_REVISION: string = import.meta.env.VITE_CLAUSE_XRAY_MODEL_REVISION || "main";
// Shown on the download button before anything is fetched (no request may go to the Hub
// before the user clicks). The exact size comes from export.json once the download starts.
export const MODEL_SIZE_MB: number = Number(import.meta.env.VITE_CLAUSE_XRAY_MODEL_SIZE_MB) || 110;

export const HUB_HOST = "https://huggingface.co";

/** Download URL of a file in the model repo at the configured revision. */
export function modelFileUrl(name: string, repo = MODEL_REPO, revision = MODEL_REVISION): string {
  return `${HUB_HOST}/${repo}/resolve/${encodeURIComponent(revision)}/${name}`;
}

// Files written by `clause-xray export-onnx` (onnx_export.py) that the browser needs.
// export.json is the manifest (sizes, SHA-256); it is stored last, so its presence in the
// cache means the download finished.
export const MANIFEST_FILE = "export.json";
export const MODEL_FILE = "model.int8.onnx";
export const REQUIRED_FILES = ["config.json", "tokenizer.json", MODEL_FILE] as const;
// Copied by the export when the source model had it; the tokenizer works without it.
export const OPTIONAL_FILES = ["tokenizer_config.json"] as const;

// Same as the Python classifier (app/classifier.py): MAX_LENGTH 512 as in training,
// batches of 16 length-sorted clauses.
export const MAX_LENGTH = 512;
export const BATCH_SIZE = 16;
