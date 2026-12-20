# The local app

Upload the AGB of an online shop, see every clause tagged with its topic and jump to the parts that matter. Everything runs on your computer: the model is loaded from disk, the page loads nothing from the internet, and uploaded text is never saved or logged. Plan and later steps: [app-plan.md](app-plan.md).

## Run the app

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

- `POST /api/classify`: JSON `{"text": "..."}` or a multipart upload with a `file` field (`.txt` or `.pdf` with a text layer). Limits: 200,000 characters of text, 10 MB per file. Returns the clauses in document order (`id`, `title`, `text`, `topic`, `group`, `confidence`, `topic_2`, `confidence_2`, `unsure`), the topic groups with counts and first clause, the expected topics that were not found, topic labels, timings and the model name. Errors come back as `{"detail": "..."}` with a message meant for the user.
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
