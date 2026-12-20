# Contributing to Clause X-ray

Thanks for helping. Issues and pull requests in English or German are both fine.

## What is welcome

- **Training data in any language, for any kind of document where labelling helps.** Terms
  and conditions are where the project started, but labelled data for other texts is just as
  welcome: other contracts, privacy policies, licences, policies, forms, letters, any document
  whose parts are easier to read once they are labelled. Our pipeline (`clause-xray collect`,
  the labeller, the codebook in [docs/codebook.md](docs/codebook.md)) is one way to make it,
  but any method is fine as long as the data meets the rules below.
- **Model weights.** Fine-tuned with our training code or anything else, any base model, any
  language. A model switcher in the app is planned ([docs/app-plan.md](docs/app-plan.md),
  step 8), so several models can be offered side by side.
- **Code, bug reports and fixes**, especially to the clause splitter, the PDF cleaning and the
  app. For bugs, use the bug report form (New issue, Bug report): it asks how to reproduce the
  problem and for screenshots where they help.

### Requests for other document types

Want the app to classify a different kind of document, such as rental contracts, employment
contracts, software licences, insurance terms or something else entirely? Then the request
must come **with data you have already labelled**:

- the documents' parts (clauses, paragraphs or sections) with one label each;
- a description of every label (what belongs to it and what does not, with an example), so
  others can label the same way;
- the source and licence of every document.

The maintainer then trains and evaluates a model on it and, if it is good enough, adds it to the
app as a feature with its **own separate model**. The existing shop model is never retrained on
other document types, because it would get worse at shop AGB.

## Rules for data

- **Only texts you may share.** Publicly available documents (such as published terms and
  conditions) or your own, with the source (URL and date) for each. No documents you received
  under a confidentiality obligation.
- **No personal data.** Remove names, addresses, email addresses and customer numbers of private
  people.
- **Licence.** Data is accepted under CC BY-SA 4.0 (the licence of AGB-DE and of this project's
  model and data), or a licence compatible with it. Say which licence applies.
- **Format.** CSV or JSON Lines, UTF-8, one labelled part per row: document id, document type,
  text, label, and the language. Keep the document id, so data can be split by document, never
  by part (documents reuse templates; a split by part overstates the scores).
- **Labels.** For terms and conditions, use the 22 AGB-DE topics where they fit (see the
  codebook). Every other label comes with a description, as above.

## Rules for models

- **Format:** safetensors or ONNX. No pickle files (`.bin`, `.pt`, `.pkl`): loading them can run
  arbitrary code.
- **Model card** with: base model, training data (with licences), languages, the label list,
  training settings, and the licence of the weights. A model trained on AGB-DE must be
  CC BY-SA 4.0.
- **Evaluation:** for German shop AGB, report accuracy and macro-F1 on the AGB-DE test split in
  `data/splits/` (by contract). For other languages or document types, a held-out test set split
  by document, described in the model card.
- Host the weights on the Hugging Face Hub (your own account is fine) and link them in the pull
  request; don't commit weights to this repo.

## No AI agent signatures

Commits and pull requests must not carry AI agent signatures, such as `Co-Authored-By:` trailers
naming an AI assistant or a bot, or "Generated with ..." lines in commit messages or pull request
descriptions. A CI check rejects pull requests whose commits contain them. Using tools is your
business; you are the author of what you submit and responsible for it.

## Code

### Recommended: run the app with Docker

For working on the app, use Docker with the development override. You need no local PyTorch,
everyone runs the same versions, and a code change does not need a rebuild:

```bash
# once: the model (see the README) and the frontend build
uv run --group encoder hf download clause-x-ray/gbert-base-agb --local-dir models/gbert-base-seed43
cd frontend && npm ci && npm run build && cd ..

docker compose -f compose.yaml -f compose.dev.yaml up --build   # first time
docker compose -f compose.yaml -f compose.dev.yaml up           # later
```

Open http://localhost:8000. The override mounts `src/` and `frontend/dist` from your disk:

- after a Python change: `docker compose restart app` (about 5 s, the model reloads);
- after a frontend change: `cd frontend && npm run build`, then reload the page. For instant
  hot reload, run `npm run dev` in `frontend/` (http://127.0.0.1:5173); it sends API calls to
  the container;
- rebuild the image (`docker compose build`) only after changing `pyproject.toml`, `uv.lock`
  or `frontend/package-lock.json`.

More in [docs/app.md](docs/app.md).

### Tests and lint

Tests and lint run on your machine with [uv](https://docs.astral.sh/uv/) (Python 3.12), not in
the container. The tests use a fake model, so they do not need PyTorch:

```bash
uv sync --group app
```

Without Docker, the app itself also runs directly: `uv sync --group app --group encoder`,
then `uv run --group app --group encoder clause-xray serve`.

Before a pull request:

```bash
uv run ruff check src tests scripts
uv run pytest
cd frontend && npm run typecheck && npm run build
```

Conventions:

- **Logging, not print.** Progress goes through Python `logging` (`clause_xray.log`). Never log
  document text: only counts, ids and timings.
- **Comment the why.** Every module starts with a docstring saying what it does and where it
  fits. Comments explain why a choice was made, not just what the code does.
- **Tests** for new behaviour, offline: no network, no real model, no API keys in tests (use
  fakes; `tests/tiny_bert.py` builds a tiny random model where one is needed).
- **Errors and fixes.** If you hit a non-obvious problem, add an entry to
  [docs/errors-and-fixes.md](docs/errors-and-fixes.md) (symptom, cause, fix, lesson).
- **Privacy rules of the app.** The local app makes no outgoing requests and stores no
  document text; the page loads nothing from other sites. Changes must keep that.
- **UI.** German, formal "Sie". Simple and flat: no emojis, no glow effects.
- Never commit secrets (`.env`), collected AGB texts, or model files.

## Licence of contributions

By contributing you agree that your contribution is licensed under the project's licences:
code under the [Apache License 2.0](LICENSE), data and model weights under CC BY-SA 4.0.
