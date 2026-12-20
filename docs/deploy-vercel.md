# Deploying the browser version to Vercel

The browser version (app plan step 5b) is a static site: the document is read, split and
classified in the visitor's browser, and nothing is sent anywhere. The only download is the
model (about 110 MB), from the Hugging Face Hub, after the visitor clicks "Modell
herunterladen"; it is then kept in the browser's Cache Storage.

What is involved:

- **Model repo** `clause-x-ray/gbert-base-agb-onnx`: the int8 ONNX export (`model.int8.onnx`,
  `config.json`, `tokenizer.json`, `tokenizer_config.json`, `export.json`) plus a model card.
  The same repo the Windows release build reads (`packaging/windows/model-source.json`).
- **Vercel project** `clause-x-ray`: serves `frontend/dist` of the browser build with the
  headers in `vercel.json` (strict Content-Security-Policy, no analytics).
- **CI/CD** `.github/workflows/ci.yml`: on every push and pull request ruff, pytest, the
  frontend typecheck, Vitest, both builds and the commit signature check run. Afterwards a
  push to `main` deploys to production and a pull request from a branch of this repository
  gets a preview deploy. Forks never deploy.

## One-time setup

1. **Export and publish the model.** In the main checkout, where `models/gbert-base-seed43/`
   is:

       uv run --group app --group encoder --group export --group desktop clause-xray export-onnx
       uv run --group app --group encoder clause-xray publish-onnx

   The second command is a dry run: it checks every file against `export.json` and stages
   the upload in `runs/hf-onnx/` (files plus model card, no fp32 model). Look at it, then
   upload (needs a Hugging Face write token for the `clause-x-ray` org, from `HF_TOKEN` or
   `hf auth login`):

       uv run --group app --group encoder clause-xray publish-onnx --upload

   The log prints the commit URL. Note the 40-character commit hash: it is the revision to
   pin below (and in `packaging/windows/model-source.json` for the desktop build).

2. **Create the Vercel project.** On vercel.com, Add New, Project, name it `clause-x-ray`,
   but do not import the Git repository (deploys come from GitHub Actions, and `vercel.json`
   switches Vercel's own Git deploys off anyway). With the CLI instead:

       npx vercel@68.6.0 login
       npx vercel@68.6.0 link        # in the repo root; creates .vercel/ (gitignored)

   Framework preset: Other. Build settings come from `vercel.json`; leave the project's own
   build and output settings empty. Do not enable Web Analytics or Speed Insights.

3. **Project environment variables** (Vercel, Settings, Environment Variables; for
   Production and Preview):

   | Variable | Value | Needed |
   |---|---|---|
   | `VITE_CLAUSE_XRAY_MODEL_REVISION` | the commit hash from step 1 | recommended: without it the build uses `main`, and a new upload would change the model under a running release |
   | `VITE_CLAUSE_XRAY_MODEL_REPO` | `clause-x-ray/gbert-base-agb-onnx` | only to use another repo |
   | `VITE_CLAUSE_XRAY_MODEL_SIZE_MB` | e.g. `110` | only if the size on the button should differ from 110 |

   `VITE_CLAUSE_XRAY_DEPLOYMENT=browser` is set by the build command in `vercel.json`.

4. **GitHub secrets.** In the GitHub repository: Settings, Environments, create `vercel`,
   and add three secrets:

   | Secret | Where to find it |
   |---|---|
   | `VERCEL_TOKEN` | vercel.com, Account Settings, Tokens: create one with the scope of the team that owns the project |
   | `VERCEL_ORG_ID` | `.vercel/project.json` after `vercel link` (`orgId`), or Team Settings, General, Team ID |
   | `VERCEL_PROJECT_ID` | `.vercel/project.json` (`projectId`), or Project Settings, General, Project ID |

   Without them the deploy job only prints a notice; the checks still run.

5. **First deploy.** Push to `main` (or merge the pull request). The job summary of the
   "deploy" job shows the URL. Open it, click "Modell herunterladen", and in the browser's
   developer tools (Network) check that the model files come from `huggingface.co` and the
   host it redirects to, with no error from the Content-Security-Policy. `connect-src`
   (vercel.json) allows `huggingface.co` and the subdomains of `huggingface.co` and `hf.co`,
   because the CDN host of the redirect changes by region and over time (on 2026-12-20:
   `us.aws.cdn.hf.co`).

## Changing the model

Export and `publish-onnx --upload` again, then set `VITE_CLAUSE_XRAY_MODEL_REVISION` to the new
commit and redeploy (push, or re-run the workflow). Visitors with the old model in their
browser download the new one after clicking the button again: the cache key is the file URL,
which contains the revision.

## Testing locally

Checks, as in CI:

    uv run --group app ruff check src tests scripts
    uv run --group app pytest -q
    cd frontend
    npm ci
    npm run typecheck
    npm test
    VITE_CLAUSE_XRAY_DEPLOYMENT=browser npm run build

(PowerShell: `$env:VITE_CLAUSE_XRAY_DEPLOYMENT = "browser"; npm run build`.)

Try the browser build: `VITE_CLAUSE_XRAY_DEPLOYMENT=browser npm run dev` in `frontend/`
serves it on http://127.0.0.1:5173 with hot reload, or `npm run preview` after the build
above serves `dist/`. Neither applies the headers of `vercel.json`; `npx vercel@68.6.0 dev`
in the repo root does. The model download needs the model on the Hub (step 1); to test with
an unpublished export, upload it to a test repo of your own and set
`VITE_CLAUSE_XRAY_MODEL_REPO` to it (it must be public: the browser sends no Hugging Face
login), or check the export with the local app (`clause-xray serve --backend onnx`).

After a change to the Python text pipeline (clause splitting, cleaning, decoding, PDF
cleaning, language or scope rules, topic tables), rebuild the parity fixture and run the
frontend tests; the TypeScript ports in `frontend/src/core/` must follow:

    uv run --group app python scripts/write_parity_fixture.py
    cd frontend && npm test

## Notes

- **Speed.** The model runs on one CPU thread in WebAssembly. Several threads need a
  cross-origin-isolated page (COOP/COEP headers); not enabled yet, because it also constrains
  every cross-origin request.
- **Storage.** About 110 MB in Cache Storage. Private windows often allow no storage; the
  start screen then says so. "Modell aus dem Browser entfernen" deletes it.
- **Privacy text.** The page says that the document stays in the browser and that Hugging
  Face sees the IP address when the model is downloaded (`frontend/src/privacy.tsx`,
  `frontend/src/ModelPanel.tsx`).
