# The local app

Upload the AGB of an online shop, see every clause tagged with its topic and jump to the parts that matter. Everything runs on your computer: the model is loaded from disk, the page loads nothing from the internet, and uploaded text is never saved or logged. Plan and later steps: [app-plan.md](app-plan.md).

The UI is German (formal "Sie"), and so are the topic names and every message the API returns to the user. An English interface is in progress ([app-plan.md](app-plan.md), step 11): a DE / EN switch in the header, German by default and as the fallback for anything not translated yet; Impressum and Datenschutzerklärung stay German. The design follows the Stitch design system ("Radiograph Legal Reader"): flat, system fonts, light and dark following the system setting. Pages: start, result (overview, the "Röntgenbild" document map, the clauses), "So funktioniert es", "Geplante Funktionen", "App herunterladen".

**Disclaimer.** The results come from a machine-learning model and can be wrong. A short form ("KI-Ergebnis, kann Fehler enthalten. Keine Rechtsberatung, ohne Gewähr.") stands under the start button, above the clauses of a result and in the footer (linked to "So funktioniert es"); the full text ("ohne Gewähr", no liability as far as legally permitted) is in the section "Grenzen und Haftung" there. Both live in `frontend/src/privacy.tsx`; the footer already takes its copy (German and English) from `frontend/src/i18n/`. The wording has not been checked by a lawyer.

## Run the app with Docker

The easiest way: one command, no Python or Node setup on the host. You need Docker and the fine-tuned model folder (see below). The image contains the app and the built frontend; the model is mounted read-only from `models/`.

```bash
docker compose up --build        # first time, or after a dependency change
docker compose up                # later starts reuse the image
```

Then open http://localhost:8000 (published on this computer only). Stop with Ctrl+C or `docker compose down`.

- **From a git worktree**, where `models/` does not exist, point to the main checkout's models: `CLAUSE_XRAY_MODELS=../../models docker compose up` (PowerShell: `$env:CLAUSE_XRAY_MODELS="../../models"; docker compose up`).
- **Daily development without rebuilding**: `docker compose -f compose.yaml -f compose.dev.yaml up`. It mounts `src/` and `frontend/dist` from your disk. After a Python change: `docker compose restart app` (about 5 s, the model reloads). After a frontend change: `cd frontend && npm run build` and reload the page.
- **When to rebuild** (`docker compose build`): only after changing `pyproject.toml` / `uv.lock` or `frontend/package-lock.json`. Rebuilds are fast: dependencies sit in their own image layers, and npm and uv keep their download caches between builds.
- **PyTorch is the CPU build** (about 200 MB instead of several GB of CUDA libraries); the app does not use a GPU.
- **One app container at most:** the compose project name is fixed (`clause-xray`), so `up` from the main checkout or any worktree replaces the running app container instead of starting a second one.
- **Offline:** the container runs with `HF_HUB_OFFLINE=1` / `TRANSFORMERS_OFFLINE=1`, so the model is never fetched from the internet.

## Run the app without Docker

You need the fine-tuned model folder (`config.json`, tokenizer files, `model.safetensors`), by default `models/gbert-base-seed43/` in the repo (gitignored, produced by notebook 03).

```bash
uv sync --group app --group encoder
cd frontend && npm ci && npm run build && cd ..
uv run --group app --group encoder clause-xray serve
```

Then open http://localhost:8000.

If the model is somewhere else (e.g. you work in a git worktree and the model is in the main checkout), point to it:

```bash
uv run --group app --group encoder clause-xray serve --model-dir ../../models/gbert-base-seed43
# or
export CLAUSE_XRAY_MODEL_DIR=/path/to/models/gbert-base-seed43
```

Options: `--port` (default 8000), `--host` (default `127.0.0.1`, this computer only). Without a built frontend, `serve` runs the API only and says so in the log.

**Deployment mode.** `CLAUSE_XRAY_DEPLOYMENT` = `local` (default) or `hosted` tells the UI which privacy statement it may show. `local`: the app runs on the user's own computer, the document stays there. `hosted`: a public web version (plan step 5a), the document is sent to that server, and the UI says so instead of "stays on this computer". Any other value stops `serve` before the model loads. The statements live in one module, `frontend/src/privacy.tsx`; if `/api/health` fails or sends no mode, the UI makes no privacy promise at all.

**Consent in the hosted version.** In `hosted` mode (the planned Hugging Face Space) the start screen first shows a dialog (`frontend/src/ConsentDialog.tsx`): running the app locally is faster and fully private (today via the GitHub instructions, later as a desktop app), and this web version sends the document to a Hugging Face server, so continuing means agreeing to Hugging Face's [terms of service](https://huggingface.co/terms-of-service) and [privacy policy](https://huggingface.co/privacy). Buttons: "Zustimmen und fortfahren" and "Lokal ausführen" (to the download page). Until the user agrees, upload and paste are disabled and a line offers to open the dialog again; Escape or a click outside only closes it. Consent is stored per browser in `localStorage` under a versioned key (`frontend/src/consent.ts`): raise `CONSENT_VERSION` when the text changes in a way users must see again. If storage is blocked, the dialog asks again on the next visit. Local mode never shows it.

## Desktop app (Windows)

The same app in its own window, without Docker, Python or a browser: a folder with `Clause X-ray.exe`, the model and the built frontend. Plan step 4 ([app-plan.md](app-plan.md)). **Not released yet:** the Windows app is published only once it can be code-signed (SignPath Foundation, see [code-signing-policy.md](code-signing-policy.md)).

**How it works.** `Clause X-ray.exe` starts the FastAPI backend in its own process (uvicorn in a thread, on `127.0.0.1` and a random free port) and shows it in a native window (pywebview, drawn by Microsoft Edge WebView2). The model runs with onnxruntime as an int8 ONNX export of the fine-tuned gbert (no PyTorch in the app). Closing the window stops the server. The deployment mode is always `local`. Code: `src/clause_xray/desktop.py`, `src/clause_xray/netguard.py`, `src/clause_xray/onnx_export.py`, `packaging/windows/`, `scripts/build_desktop.py`.

**System requirements.**

- Windows 10 or 11, 64-bit (x64). Windows on ARM is not built.
- Microsoft Edge WebView2 Runtime. It is part of Windows 11 and of current Windows 10 installations. If it is missing, the app opens the same local page in the default browser instead and shows a small dialog; closing the dialog stops the app. Installing the WebView2 Runtime from Microsoft brings back the app window.
- About 1 GB of free RAM while a document is classified (estimate for the int8 model; to be measured with the real model, see the release checklist), and about 300 MB of disk space (estimate, see below).
- No internet connection, no administrator rights (the installer installs per user).

**Offline, with one exception.** The app makes no requests to other computers except one update check per start (below):

- a network guard (`netguard.py`) is installed first in the app's process; it allows loopback (`127.0.0.1`, `::1`, `localhost`) only, blocks every other connection and DNS lookup, and logs and counts any attempt;
- **update check** (`updates.py`): at start, a background thread asks `https://api.github.com/repos/clause-x-ray/clause-x-ray/releases` once (no proxy, 10 s timeout, generic User-Agent `clause-x-ray-desktop`, no cookies or tokens, never any document content). The guard lets exactly this thread reach exactly `api.github.com` (and the addresses it resolved to) for the length of the request (`NetworkGuard.allow`); everything else stays blocked. Only published, non-pre-release releases with a Windows asset count (version tags also mark web-only releases). If one is newer, `GET /api/update` reports it and the header shows "Update auf vX", a link to the release page that opens in the browser; the link is built from the tag, not taken from GitHub's answer. The app never downloads or installs anything itself. Any failure (offline, proxy, rate limit) shows nothing. **Off unless asked for:** the app reads `[updates] check` from `settings.ini` next to the exe; a missing or broken file means off. The installer shows `packaging/windows/PRIVACY.txt` as a page before installing and has the option "Automatisch nach Updates suchen" (ticked by default), which writes `check=true`/`false`; the portable zip ships `check=false`. `--no-update-check` / `--update-check` override the file for one start; `--self-test` never runs it. (SignPath Foundation's terms require exactly this for software that contacts a host the user did not choose: describe it, show the policy during installation, offer an option to turn it off.) In the desktop app the header has no "App herunterladen" (`/api/health` sends `desktop: true`), and the Datenschutz page gets a section on the check;
- no telemetry, no crash reporter; onnxruntime's telemetry events are switched off; `HF_HUB_OFFLINE`, `TRANSFORMERS_OFFLINE` and `HF_HUB_DISABLE_TELEMETRY` are set;
- the page is limited to the local server by the Content-Security-Policy (no fonts, scripts or images from elsewhere), and the WebView2 browser process is started with Chromium's switches against background networking;
- `tests/test_desktop.py` starts the app as packaged (ONNX model, in-process server, real HTTP) with the guard on and an independent spy on every connection attempt, classifies a sample and checks that no external connection was attempted; `Clause X-ray.exe --self-test` does the same in the built app and logs the measured number ("external connection attempts: 0").

Limits of the guard: it covers the app's Python process. The WebView2 runtime runs in separate Microsoft processes and is kept up to date by Windows itself, outside the app. A library that connected through asyncio's Windows event loop to a literal IP address would bypass the `socket` patch; nothing in the app does that, and the test would show it as a failed classification only if it were needed for the result.

**Privacy in the wrapper.** Logs go to `%LOCALAPPDATA%\Clause X-ray\logs\` (the last 10 starts) and contain counts, timings and error types only, never document text or file names; uncaught errors are logged by type and place, never by message. The WebView runs in private mode (no cookies, cache or storage kept between sessions; its profile folder is `%LOCALAPPDATA%\Clause X-ray\webview\`), and API answers carry `Cache-Control: no-store`. Uninstalling removes that folder.

### Run from source

```bash
uv sync --group app --group encoder --group export --group desktop
uv run --group app --group encoder --group export --group desktop clause-xray export-onnx   # once, writes models/gbert-base-seed43-onnx/
cd frontend && npm ci && npm run build && cd ..
uv run --group app --group desktop clause-xray desktop --model-dir models/gbert-base-seed43-onnx
```

`clause-xray desktop --self-test` classifies a sample without a window and exits (0 = passed). `--browser` opens the default browser instead of the window. `clause-xray serve --backend onnx --model-dir models/gbert-base-seed43-onnx` serves the ONNX model in the normal browser setup.

### Build

On Windows x64, with Node.js installed:

```bash
uv run --no-default-groups --group app --group desktop --group build python scripts/build_desktop.py
```

It builds the frontend (`npm ci`, `npm run build`), the app folder with PyInstaller (one-folder, `packaging/windows/clause_x_ray.spec`), collects the licence files, runs the packaged app's `--self-test` (the build fails if it fails), zips the folder and, if Inno Setup 6 is installed, builds the installer; otherwise that step is skipped with a message. Output:

| File | What |
|---|---|
| `build/desktop/clause-x-ray-<version>-windows-x64/` | the app folder (`Clause X-ray.exe`, `_internal/` with Python, libraries, `model/`, `frontend/`, licence files) |
| `dist/clause-x-ray-<version>-windows-x64.zip` | portable release: unzip anywhere, start `Clause X-ray.exe` |
| `dist/clause-x-ray-<version>-windows-x64-setup.exe` | installer (only with Inno Setup 6), per user, no administrator rights |
| `dist/SHA256SUMS.txt` | SHA-256 of the files above |

`--stage app|package|checksums` runs one part (CI signs the exe between `app` and `package`); `--skip-frontend` uses an existing `frontend/dist`; `--model-dir` points to another export. Build outputs are gitignored. The GitHub Actions workflow `.github/workflows/release-windows.yml` runs the same steps on a clean runner, with the model downloaded from a pinned Hugging Face Hub revision (`packaging/windows/model-source.json`, SHA-256 checked).

**Why one folder, not one exe:** a one-file build unpacks itself to a temp folder on every start (slow) and that pattern is a frequent antivirus false positive. UPX compression is off for the same reason.

**Size and start time** (measured 2026-12-20 on the development laptop, Intel U300, with a tiny test model; the real model adds its own size):

| | Tiny test model (measured) | Real int8 gbert (estimate) |
|---|---|---|
| App folder | 142 MB | about 250 MB (142 MB + the int8 model, about 110 MB) |
| Zip | 57 MB | about 150 MB (int8 weights compress poorly) |
| Start until the window loads the app (3 starts) | 2.2 s, 3.0 s, 6.9 s | a little longer: loading the int8 model takes about 1-2 s more (estimate) |
| RAM of the app process (without the WebView2 processes) | 193 MB | about 500-700 MB (estimate) |
| `--self-test` (start, load, classify, stop) | 6.5 s | measure |

The model loads and the server starts in a background thread while the window and WebView2 come up, so a cold start is mostly WebView2's own start-up. "Ready" is logged when the window is told to load the app; the first paint follows a moment later.

### Release checklist (Windows)

v0.1.0 was the browser version only. **v0.2.0 is the first desktop release, as an unsigned pre-release** (user decision 2026-12-21, replacing "signed only" of 2026-12-20): SignPath Foundation signs only projects that are already released in the form to be signed. It is built and attached to a draft pre-release by `release-windows.yml` (input `publish`, main only) and published by hand. Pre-releases are never offered by the update check, so the first signed release must be **0.2.1 or later** (a re-signed 0.2.0 would never be offered to 0.2.0 installs). Before re-running with `publish` for the same version, delete the old draft. Silent installs (`/SILENT`) skip the privacy page and keep the update check on; admins can add `/MERGETASKS="!updatecheck"`. An update via the installer rewrites `settings.ini` from the installer option, so a manual edit of the file lasts until the next update.

Prerequisites for signing: the repository is public; the code has an OSI-approved licence (Apache-2.0, `LICENSE`); the build is fully automated on GitHub-hosted runners (the workflow above); MFA on GitHub and SignPath for every team member; the application to the SignPath Foundation; [code-signing-policy.md](code-signing-policy.md) linked as "Code signing policy" from the README and the download page.

1. **Export:** `uv run --group app --group encoder --group export --group desktop clause-xray export-onnx` (fp32 + int8 into `models/gbert-base-seed43-onnx/`, with `export.json`).
2. **Evaluate:** `uv run --group app --group encoder --group export --group desktop clause-xray eval-onnx` on the AGB-DE test split; check the table in `reports/onnx_comparison.csv` (accuracy, macro-F1, agreement with PyTorch, max. probability difference, ms per clause, model size). Record it in `docs/results.md`. Release only if int8 stays close to PyTorch (agreement and macro-F1); otherwise ship fp32 and note why.
3. **Publish the model** (int8 folder) on the Hugging Face Hub with a model card (CC BY-SA 4.0, AGB-DE attribution); pin repo, commit hash and the SHA-256 of each file in `packaging/windows/model-source.json`.
4. **Build** with the workflow (started by hand for now; the tag trigger comes back with signed releases), or locally with `scripts/build_desktop.py`. The packaged self-test must pass.
5. **Sign** (once approved): enable the SignPath steps in the workflow; approve the signing requests in SignPath (exe, then installer). Windows will show SignPath Foundation as the publisher.
6. **Smoke test on a clean Windows user account** (a new local user or a fresh VM, no Python, no Node): unzip and start; install and start; classify a real shop AGB (paste and PDF upload); check the window title shows the version; check no firewall prompt appears; `Clause X-ray.exe --self-test` and the log in `%LOCALAPPDATA%\Clause X-ray\logs\` say "external connection attempts: 0"; uninstall removes the app and its app-data folder. Also start once without network (flight mode). Measure start time and RAM with the real model and update the table above.
7. **SmartScreen:** until the signature has built up reputation, Windows SmartScreen may still warn on first start ("Windows protected your PC"). Unsigned builds always get this warning; this is why no unsigned build is published.
8. **Checksums:** publish `SHA256SUMS.txt` with the release (computed after signing, over the final files) and mention how to check it (`Get-FileHash <file> -Algorithm SHA256`).
9. **Licences in the release:** `LICENSE.txt` (code, Apache-2.0), `MODEL-AND-DATA-LICENSE.txt` (model and data, CC BY-SA 4.0 because of AGB-DE), `THIRD-PARTY-NOTICES.txt` and `licenses/third-party/` (generated by the build from the bundled Python packages, the frontend's npm packages and the Python runtime). Review the components the build lists without a licence file and add their licence texts by hand.
10. **Download page:** set `WINDOWS_RELEASE_URL` in `frontend/src/links.ts` to the release asset; link "Code signing policy".

## Development setup

Two terminals: the API with the real model, and the Vite dev server with hot reload, which forwards `/api` to port 8000.

```bash
# terminal 1
uv run --group app --group encoder clause-xray serve

# terminal 2
cd frontend
npm ci
npm run dev        # http://127.0.0.1:5173
```

Checks:

```bash
uv run --group app pytest -q      # backend tests use a fake classifier, no model needed
uv run --group app --group encoder --group export --group desktop pytest -q   # plus ONNX/desktop tests (tiny model)
uv run ruff check src tests
cd frontend && npm run build      # type-check (tsc) and production build
```

## API

- `POST /api/classify`: JSON `{"text": "..."}` or a multipart upload with a `file` field (`.txt` in UTF-8, UTF-16 or Windows-1252, or `.pdf` with a text layer). Limits: 200,000 characters of text, 10 MB per file. Returns the clauses in document order (`id`, `title`, `text`, `topic`, `group`, `confidence`, `topic_2`, `confidence_2`, `unsure`), the topic groups with counts, unsure counts and first clause, the expected topics that were not found (each with `unsure_match_clause_id`: the first clause given that topic below 50%, or `null`), German topic labels, timings, the model name, `language_warning` and `scope_warning`. Errors come back as `{"detail": "..."}` with a German message meant for the user; an unexpected server error gives status 500 with a generic message, and the log names only the error type.
- **Language check:** `language_warning` is a German message when the text is probably not German, else `null`. The text is still classified (the user may want the result anyway); the UI shows the warning above the result. The check reuses the collector's stop-word shares (`collect.extract.language_scores`): fewer than 12% German stop words, or more English than German ones, on texts of 40+ words. AGB-DE contracts score 28-36%. A purely English text has no clauses left after splitting (the splitter drops English paragraphs as page furniture), so it gets a 422 whose message says the text does not look German.
- PDF text is cleaned before splitting: running headers and footers (lines repeated at the top or bottom of most pages) and page numbers are dropped, pages are joined so a sentence over a page break stays one clause, and words hyphenated at a line end are rejoined. Encrypted PDFs are not supported yet.
- **Scope check ("does this look like shop AGB?"):** the model knows AGB of online shops selling goods. The result view always says so in one line at the top ("Ausgewertet als AGB eines Online-Shops (Waren) ..."). On other contracts (gyms, streaming, SaaS, courses, travel) the model is unsure far more often, so `scope_warning` is `{"unsure_share": <0-1>}` when at least 20% of the clauses are unsure (top-1 below 50%, the same "unsure" as in the UI) and the document has at least 10 clauses; else `null`. Then the UI shows a warning with the percentage in place of the scope line. Not combined with `language_warning`. The threshold comes from saved predictions of the app's model (gbert-base seed 43), no extra model run: `uv run python scripts/scope_threshold.py` (needs `data/merged/`, gitignored). Share of documents flagged, by threshold (documents with at least 10 clauses):

  | Threshold | Goods shops (23) | AGB-DE test contracts (17) | Services / subscriptions (20) | Marketplaces (2) |
  |---|---|---|---|---|
  | 15% | 2 (9%) | 0 | 17 (85%) | 2 |
  | 17.5% | 1 (4%) | 0 | 16 (80%) | 0 |
  | **20%** | **1 (4%)** | **0** | **15 (75%)** | **0** |
  | 22.5% | 0 | 0 | 15 (75%) | 0 |
  | 25% | 0 | 0 | 10 (50%) | 0 |

  Goods shops are the 23 of the 45 collected AGB of the merged set in the sectors furniture, fashion, photo and print, sports, small webshops, pets, electronics, pharmacy, groceries and delivery; the model never trained on them. Their unsure share is 0-15% except Zalando (21%, the one false alarm at 20%). AGB-DE test contracts reach at most 8.8%. Services and subscriptions (gyms, SaaS, streaming, education, travel, dating, car sharing, rail, tickets, energy, insurance) mostly sit at 23-43%; the ones not flagged are tickets (6%), energy (8%), insurance (13%), a gym (16%) and a hosting provider (18%), whose AGB read much like shop AGB. 22.5% would avoid the Zalando alarm, but it lies 0.1 points under the next service document (23%), a cut fitted to this sample; 20% is the round value with the same hit rate. 62 documents is a small sample: re-run the script when more data is collected.
- `GET /api/health`: model name, device, version, deployment mode (`local` / `hosted`), limits. The UI shows the version in header and footer from here; it is never hard-coded in the frontend.

## Where things are

| Part | Path |
|---|---|
| Topic groups, "Read first", completeness list | `src/clause_xray/app/topics.py` |
| Model loaded once, inference (PyTorch or ONNX) | `src/clause_xray/app/classifier.py` (PyTorch path reuses `finetune.load_model` and `_predict_proba`) |
| ONNX export, int8 quantization, comparison | `src/clause_xray/onnx_export.py` |
| Desktop app, network guard | `src/clause_xray/desktop.py`, `src/clause_xray/netguard.py` |
| Desktop build, installer script | `scripts/build_desktop.py`, `packaging/windows/`, `.github/workflows/release-windows.yml` |
| File to text, clauses, result | `src/clause_xray/app/analyse.py` |
| Language check | `src/clause_xray/app/language.py` |
| Scope check (threshold derivation) | `src/clause_xray/app/analyse.py` (`scope_warning`), `scripts/scope_threshold.py` |
| Hosted consent dialog | `frontend/src/ConsentDialog.tsx`, `frontend/src/consent.ts` |
| FastAPI app, deployment mode | `src/clause_xray/app/server.py` |
| `serve` command | `src/clause_xray/cli.py` |
| Frontend (React, Mantine) | `frontend/src/` |
| Design tokens and Mantine theme | `frontend/src/theme.ts`, `frontend/src/styles.css` |
| Privacy statements per deployment mode, and the disclaimer | `frontend/src/privacy.tsx` |
| External links (GitHub, contributing guide, omartra.de, AGB-DE) | `frontend/src/links.ts` |
| Planned features list | `frontend/src/PlannedPage.tsx` (from app-plan.md and new-topics-plan.md) |
| Interface texts (German, English), language switch | `frontend/src/i18n/`, `frontend/src/LanguageSwitch.tsx`; how to translate: CONTRIBUTING.md, "Translating" |
| Tests | `tests/test_app.py`, `tests/test_desktop.py` |
