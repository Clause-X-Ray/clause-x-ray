# The local app

Upload the AGB of an online shop, see every clause tagged with its topic and jump to the parts that matter. Everything runs on your computer: the model is loaded from disk, the page loads nothing from the internet, and uploaded text is never saved or logged. Plan and later steps: [app-plan.md](app-plan.md).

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

- `POST /api/classify`: JSON `{"text": "..."}` or a multipart upload with a `file` field (`.txt` in UTF-8, UTF-16 or Windows-1252, or `.pdf` with a text layer). Limits: 200,000 characters of text, 10 MB per file. Returns the clauses in document order (`id`, `title`, `text`, `topic`, `group`, `confidence`, `topic_2`, `confidence_2`, `unsure`), the topic groups with counts, unsure counts and first clause, the expected topics that were not found (each with `unsure_match_clause_id`: the first clause given that topic below 50%, or `null`), topic labels, timings and the model name. Errors come back as `{"detail": "..."}` with a message meant for the user; an unexpected server error gives status 500 with a generic message, and the log names only the error type.
- PDF text is cleaned before splitting: running headers and footers (lines repeated at the top or bottom of most pages) and page numbers are dropped, pages are joined so a sentence over a page break stays one clause, and words hyphenated at a line end are rejoined. Encrypted PDFs are not supported yet.
- `GET /api/health`: model name, device, version, limits.

## Where things are

| Part | Path |
|---|---|
| Topic groups, "Read first", completeness list | `src/clause_xray/app/topics.py` |
| Model loaded once, inference | `src/clause_xray/app/classifier.py` (reuses `finetune.load_model` and `_predict_proba`) |
| File to text, clauses, result | `src/clause_xray/app/analyse.py` |
| FastAPI app | `src/clause_xray/app/server.py` |
| `serve` command | `src/clause_xray/cli.py` |
| Frontend (React, Mantine) | `frontend/src/` |
| Tests | `tests/test_app.py` |
