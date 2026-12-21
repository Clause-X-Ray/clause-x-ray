<p align="center">
  <img src="frontend/public/favicon.svg" width="96" height="96" alt="Clause X-ray logo">
</p>

<h1 align="center">Clause X-ray</h1>

<p align="center">
  Shows which topics the clauses of German online-shop terms and conditions (AGB) cover,
  clause by clause.<br>
  <a href="https://clause-xray.omartra.de"><b>Try it in the browser: clause-xray.omartra.de</b></a>
</p>

Upload or paste the AGB of an online shop. Clause X-ray splits them into clauses and gives each
clause one of 22 topics: payment, prices, delivery, withdrawal, warranty, liability, personal
data, place of jurisdiction and more. The result is a map of the document. You can see what it
covers and jump straight to the parts that matter to you. The app is in German; an English
interface is in progress (switch DE / EN in the header).

<p align="center">
  <img src="docs/images/result-view.png" width="800"
       alt="Result view of Clause X-ray with the topic Widerruf selected: on the left the topics with clause counts (Widerruf 18, Zahlung und Preise 17, Lieferung 7 and more), in the middle a map of the document with the 18 withdrawal clauses highlighted, on the right those clauses with their topic label">
  <br>
  <sub>Example: an anonymised contract from <a href="https://github.com/DaBr01/AGB-DE">AGB-DE</a>
  (Braun &amp; Matthes, 2024, CC BY-SA 4.0) from the test set, which the model never saw in training.
  Processed in the browser version.</sub>
</p>

**Not legal advice.** The topics come from a machine-learning model and can be wrong. Read the
clauses yourself; the app only helps you find them.

**Scope.** The model was trained on the AGB of online shops selling goods. For other documents
(services, software, rental contracts) the results are less reliable, and the app warns when a
document does not look like shop AGB.

## Versions

| Version | Where your text goes | Status |
|---|---|---|
| In the browser: **[clause-xray.omartra.de](https://clause-xray.omartra.de)** | Stays in your browser. The model (about 110 MB) is downloaded once from Hugging Face when you click the download button, then kept in the browser | Available (v0.1.0) |
| Run it locally (Docker or Python) | Stays on your computer | Available, see below |
| Windows desktop app | Stays on your computer. Optional update check (one request to GitHub per start, can be turned off in the installer) | v0.2.0: unsigned test pre-release on the [Releases](https://github.com/clause-x-ray/clause-x-ray/releases) page; signed releases follow ([code signing policy](docs/code-signing-policy.md)) |

## Run it locally

Locally the app makes no outgoing requests: the model is read from disk, the page loads nothing
from the internet, and uploaded text is never saved or logged.

You need the fine-tuned model (about 440 MB). Download it from the Hugging Face Hub into
`models/` (you need [uv](https://docs.astral.sh/uv/)):

```bash
git clone https://github.com/clause-x-ray/clause-x-ray.git
cd clause-x-ray
uv run --group encoder hf download clause-x-ray/gbert-base-agb --local-dir models/gbert-base-seed43
```

**With Docker** (nothing else to install):

```bash
docker compose up --build
```

**Without Docker** (Python 3.12 via uv, and Node.js for the frontend):

```bash
uv sync --group app --group encoder
cd frontend && npm ci && npm run build && cd ..
uv run --group app --group encoder clause-xray serve
```

Then open http://localhost:8000. The app listens on this computer only. More options, the API
and the development setup: [docs/app.md](docs/app.md).

## How it works

1. **Data.** [AGB-DE](https://github.com/DaBr01/AGB-DE): 3,764 clauses from 93 German consumer
   contracts, labelled by experts with 22 topics. Cleaned in `clause_xray.clean` (notebook 01).
2. **Split by contract, not by clause.** Shops reuse legal templates, so a random clause split
   would test the model on text it has already seen. 17 contracts are held out as the test set
   and never used for training or model selection.
3. **Model.** [gbert-base](https://huggingface.co/deepset/gbert-base) fine-tuned for topic
   classification (notebook 03), chosen by validation score.
4. **App.** FastAPI backend and React frontend. The backend splits a document into clauses,
   checks the language and classifies each clause.

| Model (AGB-DE test, 767 clauses) | Accuracy | Macro-F1 |
|---|---|---|
| TF-IDF + logistic regression (baseline) | 82.1% | 78.6% |
| gbert-base, fine-tuned, the released model (seed 43) | 84.6% | 80.0% |

Details, error analysis and what the numbers mean: [docs/results.md](docs/results.md). Every
problem we hit and how it was fixed: [docs/errors-and-fixes.md](docs/errors-and-fixes.md).
Plans: [docs/app-plan.md](docs/app-plan.md).

## Planned

- **Topics overview:** after an analysis, all 22 topics in one list, each either with its
  number of clauses and a link to them, or marked "not found".
- **Data and sources page:** the datasets with source and licence, the labels with a short
  description each, clauses per topic, and which sectors the data covers (the model is trained
  on shops selling goods; services, software and rental contracts are not covered), so data
  contributors know what exists.
- **English interface** (in progress): the translation setup is in place, and the remaining
  pages are translated one at a time, a good first contribution: see
  [CONTRIBUTING.md](CONTRIBUTING.md#translating).

More, with the reasons and what "done" means: [docs/app-plan.md](docs/app-plan.md) and
[docs/new-topics-plan.md](docs/new-topics-plan.md). The app lists them under "Geplante
Funktionen" (Planned features).

## Repository layout

| Path | What is there |
|---|---|
| `src/clause_xray/` | Python package: data, cleaning, splits, training, evaluation, CLI (`clause-xray`) |
| `src/clause_xray/app/` | The app backend (FastAPI) |
| `frontend/` | The app frontend (React, Vite, Mantine) |
| `notebooks/` | Data exploration, training on Colab, results |
| `data/splits/` | The contract-level split (committed); datasets are downloaded, not committed |
| `docs/` | Results, app docs, plans, codebook, errors and fixes |
| `tests/` | `uv run pytest` |
| `packaging/`, `scripts/` | Desktop build, deployment helpers |

## Contributing

Labelled data in any language and for any kind of document where labelling helps, model
weights, code and bug reports are welcome. Requests for other document types need labelled
data. Please read [CONTRIBUTING.md](CONTRIBUTING.md) first.

## Code signing policy

Windows releases are to be signed with a free certificate from SignPath Foundation: [Code signing policy](docs/code-signing-policy.md).

## Licence

- **Code:** [Apache License 2.0](LICENSE).
- **Model and data:** [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The model
  is trained on AGB-DE, which is licensed CC BY-SA 4.0, so the model and any data derived from
  AGB-DE are shared under the same licence.

AGB-DE: Daniel Braun and Florian Matthes. *AGB-DE: A Corpus for the Automated Legal
Assessment of Clauses in German Consumer Contracts.* ACL 2024.
[github.com/DaBr01/AGB-DE](https://github.com/DaBr01/AGB-DE)

The base model [deepset/gbert-base](https://huggingface.co/deepset/gbert-base) is licensed MIT.
