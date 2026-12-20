"""Local web app: upload a shop AGB, see its clauses classified by topic (``clause-xray serve``).

Where this fits: the last stage of the pipeline. The model trained in notebook 03
(``finetune.py``) is loaded once and used to classify the clauses of a document the user
uploads. Nothing here trains or evaluates; see ``docs/app-plan.md`` for the plan and the
later steps.

Modules:
- :mod:`topics`     - topic groups, "Read first" groups, the completeness list (the one place
  they are defined; the frontend receives them from the API).
- :mod:`classifier` - the classifier interface and the gbert implementation (model loaded once).
- :mod:`analyse`    - file to text, text to clauses, clauses to the result the UI shows.
- :mod:`server`     - the FastAPI app: ``/api/classify``, ``/api/health`` and the built frontend.

Privacy rule for the whole package: uploaded text is held in memory only, never written to
disk and never logged. Logs carry counts and timings.

Needs the dependency group ``app`` (FastAPI, uvicorn, pypdf); the real model also needs the
group ``encoder`` (torch, transformers). Tests use a fake classifier and need neither model
files nor torch.
"""
