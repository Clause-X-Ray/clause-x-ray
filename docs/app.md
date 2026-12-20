# The local app

Upload the AGB of an online shop, see every clause tagged with its topic and jump to the parts that matter. Everything runs on your computer: the model is loaded from disk, the page loads nothing from the internet, and uploaded text is never saved or logged. Plan and later steps: [app-plan.md](app-plan.md).

The UI is German (formal "Sie"), and so are the topic names and every message the API returns to the user. The design follows the Stitch design system ("Radiograph Legal Reader"): flat, system fonts, light and dark following the system setting. Pages: start, result (overview, the "Röntgenbild" document map, the clauses), "So funktioniert es", "Geplante Funktionen", "App herunterladen".

**Disclaimer.** The results come from a machine-learning model and can be wrong. A short form ("KI-Ergebnis, kann Fehler enthalten. Keine Rechtsberatung, ohne Gewähr.") stands under the start button, above the clauses of a result and in the footer (linked to "So funktioniert es"); the full text ("ohne Gewähr", no liability as far as legally permitted) is in the section "Grenzen und Haftung" there. Both live in `frontend/src/privacy.tsx`. The wording has not been checked by a lawyer.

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
uv run ruff check src tests
cd frontend && npm run build      # type-check (tsc) and production build
```

## API

- `POST /api/classify`: JSON `{"text": "..."}` or a multipart upload with a `file` field (`.txt` in UTF-8, UTF-16 or Windows-1252, or `.pdf` with a text layer). Limits: 200,000 characters of text, 10 MB per file. Returns the clauses in document order (`id`, `title`, `text`, `topic`, `group`, `confidence`, `topic_2`, `confidence_2`, `unsure`), the topic groups with counts, unsure counts and first clause, the expected topics that were not found (each with `unsure_match_clause_id`: the first clause given that topic below 50%, or `null`), German topic labels, timings, the model name and `language_warning`. Errors come back as `{"detail": "..."}` with a German message meant for the user; an unexpected server error gives status 500 with a generic message, and the log names only the error type.
- **Language check:** `language_warning` is a German message when the text is probably not German, else `null`. The text is still classified (the user may want the result anyway); the UI shows the warning above the result. The check reuses the collector's stop-word shares (`collect.extract.language_scores`): fewer than 12% German stop words, or more English than German ones, on texts of 40+ words. AGB-DE contracts score 28-36%. A purely English text has no clauses left after splitting (the splitter drops English paragraphs as page furniture), so it gets a 422 whose message says the text does not look German.
- PDF text is cleaned before splitting: running headers and footers (lines repeated at the top or bottom of most pages) and page numbers are dropped, pages are joined so a sentence over a page break stays one clause, and words hyphenated at a line end are rejoined. Encrypted PDFs are not supported yet.
- `GET /api/health`: model name, device, version, deployment mode (`local` / `hosted`), limits. The UI shows the version in header and footer from here; it is never hard-coded in the frontend.

## Where things are

| Part | Path |
|---|---|
| Topic groups, "Read first", completeness list | `src/clause_xray/app/topics.py` |
| Model loaded once, inference | `src/clause_xray/app/classifier.py` (reuses `finetune.load_model` and `_predict_proba`) |
| File to text, clauses, result | `src/clause_xray/app/analyse.py` |
| Language check | `src/clause_xray/app/language.py` |
| FastAPI app, deployment mode | `src/clause_xray/app/server.py` |
| `serve` command | `src/clause_xray/cli.py` |
| Frontend (React, Mantine) | `frontend/src/` |
| Design tokens and Mantine theme | `frontend/src/theme.ts`, `frontend/src/styles.css` |
| Privacy statements per deployment mode, and the disclaimer | `frontend/src/privacy.tsx` |
| External links (GitHub, contributing guide, omartra.de, AGB-DE) | `frontend/src/links.ts` |
| Planned features list | `frontend/src/PlannedPage.tsx` (from app-plan.md and new-topics-plan.md) |
| Tests | `tests/test_app.py` |
