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

**Consent in the hosted version.** In `hosted` mode (the planned Hugging Face Space) the start screen first shows a dialog (`frontend/src/ConsentDialog.tsx`): running the app locally is faster and fully private (today via the GitHub instructions, later as a desktop app), and this web version sends the document to a Hugging Face server, so continuing means agreeing to Hugging Face's [terms of service](https://huggingface.co/terms-of-service) and [privacy policy](https://huggingface.co/privacy). Buttons: "Zustimmen und fortfahren" and "Lokal ausführen" (to the download page). Until the user agrees, upload and paste are disabled and a line offers to open the dialog again; Escape or a click outside only closes it. Consent is stored per browser in `localStorage` under a versioned key (`frontend/src/consent.ts`): raise `CONSENT_VERSION` when the text changes in a way users must see again. If storage is blocked, the dialog asks again on the next visit. Local mode never shows it.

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
| Model loaded once, inference | `src/clause_xray/app/classifier.py` (reuses `finetune.load_model` and `_predict_proba`) |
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
| Tests | `tests/test_app.py` |
