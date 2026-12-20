"""Publish to the Hugging Face Hub: the fine-tuned model, and the app as a Docker Space.

Where this fits: release step for the public web version (docs/deploy-hf-space.md, app plan
step 5a). Two commands, both in cli.py:

    clause-xray publish-model [--upload]   model folder + model card -> model repo
    clause-xray publish-onnx  [--upload]   int8 ONNX export + card -> ONNX model repo
    clause-xray deploy-space  [--upload]   this commit's app sources + Space card -> Space

The ONNX repo serves two clients with the same files: the desktop release build
(scripts/fetch_release_model.py, pinned in packaging/windows/model-source.json) and the
browser version (frontend/src/browser, docs/deploy-vercel.md), which downloads the model into
the visitor's browser after a click. Both read the export folder's layout as is, at the repo
root: model.int8.onnx, config.json, tokenizer.json, tokenizer_config.json, export.json.

Both stage everything into a folder first and only upload with ``--upload``. Without it they
are a dry run: the staged folder can be inspected, nothing leaves the computer. In CI the
Space deploy runs with ``--upload`` after the tests (.github/workflows/deploy-space.yml).

Why ``git archive HEAD`` for the Space: it uploads exactly the committed files. A local
working copy also holds private notes, collected texts, ``.env`` and models (all gitignored);
copying folders from disk could pick them up, the archive of a commit cannot.
"""

from __future__ import annotations

import io
import logging
import shutil
import subprocess
import tarfile
from pathlib import Path

from clause_xray.data import REPO_ROOT

log = logging.getLogger(__name__)

MODEL_REPO = "clause-x-ray/gbert-base-agb"
ONNX_REPO = "clause-x-ray/gbert-base-agb-onnx"
# From an `export-onnx` folder: what the desktop app and the browser load. The fp32 export
# (a check of the export itself, four times larger) stays local.
ONNX_FILES = ("model.int8.onnx", "config.json", "tokenizer.json", "tokenizer_config.json", "export.json")
SPACE_REPO = "clause-x-ray/clause-x-ray"
# The files the app's classifier loads; nothing else from the training folder is uploaded
# (no optimizer state, checkpoints or training logs).
MODEL_FILES = ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json")
# What the Docker build of the Space needs (see the Dockerfile): no docs, tests, notebooks.
SPACE_PATHS = ("Dockerfile", ".dockerignore", "pyproject.toml", "uv.lock", "src", "frontend")
SPACE_CARD = REPO_ROOT / "deploy" / "hf-space" / "README.md"
# Remote files the Space deploy may replace or delete: everything it owns. .gitattributes
# (created with the Space) is left alone.
SPACE_DELETE_PATTERNS = ["Dockerfile", ".dockerignore", "pyproject.toml", "uv.lock",
                         "README.md", "src/**", "frontend/**"]

# Scores from docs/results.md (AGB-DE test split, 17 held-out contracts, 767 clauses).
MODEL_CARD = """\
---
license: cc-by-sa-4.0
language:
- de
library_name: transformers
pipeline_tag: text-classification
base_model: deepset/gbert-base
tags:
- legal
- german
- terms-and-conditions
- agb
---

# Clause X-ray topic classifier (gbert-base)

Gives each clause of German consumer terms and conditions (AGB, online shops selling goods)
one of 22 topics, such as payment, delivery, withdrawal or liability. It is the model behind
the Clause X-ray app.

## Training data and licence

Fine-tuned from [deepset/gbert-base](https://huggingface.co/deepset/gbert-base) on
[AGB-DE](https://github.com/DaBr01/AGB-DE) (Daniel Braun and Florian Matthes, "AGB-DE: A
Corpus for the Automated Legal Assessment of Clauses in German Consumer Contracts", ACL 2024),
which is licensed CC-BY-SA 4.0. This model is shared under the same licence, CC-BY-SA 4.0.

## Results

On the AGB-DE test split (17 contracts held out by contract, 767 clauses):

| Metric | Score |
|---|---|
| Accuracy | 84.6% |
| Macro-F1 (21 topics with test clauses) | 80.0% |

The model always picks one of the 22 topics, also for clauses that fit none of them, and it
was trained on shop AGB only: on other documents (services, software, rental) the results
are less reliable.

## Use

Input: one clause, up to 512 tokens. Output: logits over the 22 topics in `id2label`.

This is not legal advice. The model makes mistakes; check the clauses yourself.
"""


ONNX_MODEL_CARD = """\
---
license: cc-by-sa-4.0
language:
- de
library_name: onnx
pipeline_tag: text-classification
base_model: clause-x-ray/gbert-base-agb
tags:
- legal
- german
- terms-and-conditions
- agb
- onnx
---

# Clause X-ray topic classifier (gbert-base, ONNX int8)

The [Clause X-ray topic classifier](https://huggingface.co/clause-x-ray/gbert-base-agb)
exported to ONNX (opset 17) and quantized to int8 (dynamic quantization of the weights).
It is the model the Clause X-ray desktop app ships and the browser version downloads; both
run it with onnxruntime. `export.json` lists the size and SHA-256 of every file, and the
versions used for the export.

Input: `input_ids`, `attention_mask`, `token_type_ids` (int64, batch x sequence, up to 512
tokens, tokenized with `tokenizer.json`). Output: `logits` over the 22 topics in `id2label`
of `config.json`.

Training data, licence (CC-BY-SA 4.0, as AGB-DE) and scores: see the
[original model](https://huggingface.co/clause-x-ray/gbert-base-agb). The int8 model can
differ from it on a few clauses.

This is not legal advice. The model makes mistakes; check the clauses yourself.
"""


def stage_onnx(onnx_dir: Path, out_dir: Path) -> Path:
    """Copy the ONNX files the apps load and write the ONNX model card into ``out_dir``.

    Every file is checked against ``export.json`` (size and SHA-256) before anything is
    staged: the browser checks the same hashes after its download, so a file changed after
    the export would make every visitor's download fail. Raises ``FileNotFoundError`` for
    missing files and ``ValueError`` for a mismatch, naming the files.
    """
    import json

    from clause_xray.onnx_export import sha256

    missing = [f for f in ONNX_FILES if not (onnx_dir / f).is_file()]
    if missing:
        raise FileNotFoundError(f"{onnx_dir} is missing: {', '.join(missing)} (run clause-xray export-onnx)")
    manifest = json.loads((onnx_dir / "export.json").read_text(encoding="utf-8"))["files"]
    bad = [
        f for f in ONNX_FILES
        if f != "export.json"
        and (f not in manifest
             or manifest[f]["bytes"] != (onnx_dir / f).stat().st_size
             or manifest[f]["sha256"] != sha256(onnx_dir / f))
    ]
    if bad:
        raise ValueError(f"{onnx_dir}: {', '.join(bad)} do not match export.json; export again")
    _fresh_dir(out_dir)
    for name in ONNX_FILES:
        shutil.copy2(onnx_dir / name, out_dir / name)
    (out_dir / "README.md").write_text(ONNX_MODEL_CARD, encoding="utf-8")
    size = sum((out_dir / f).stat().st_size for f in ONNX_FILES) / 1e6
    log.info("Staged ONNX model from %s in %s (%d files, %.1f MB, + model card)", onnx_dir, out_dir,
             len(ONNX_FILES), size)
    return out_dir


def stage_model(model_dir: Path, out_dir: Path) -> Path:
    """Copy the model files and write the model card into a fresh ``out_dir``.

    Raises ``FileNotFoundError`` naming every missing file, before anything is written.
    """
    missing = [f for f in MODEL_FILES if not (model_dir / f).is_file()]
    if missing:
        raise FileNotFoundError(f"{model_dir} is missing: {', '.join(missing)}")
    _fresh_dir(out_dir)
    for name in MODEL_FILES:
        shutil.copy2(model_dir / name, out_dir / name)
    (out_dir / "README.md").write_text(MODEL_CARD, encoding="utf-8")
    log.info("Staged model from %s in %s (%d files + model card)", model_dir, out_dir,
             len(MODEL_FILES))
    return out_dir


def stage_space(out_dir: Path, ref: str = "HEAD", repo_root: Path = REPO_ROOT) -> Path:
    """Write the Space sources of commit ``ref`` into a fresh ``out_dir``.

    The repo's README.md is replaced by the Space card (deploy/hf-space/README.md, read from
    the same commit), because Hugging Face reads the Space settings from README.md.
    """
    data = subprocess.run(
        ["git", "archive", "--format=tar", ref, "--", *_existing(ref, repo_root)],
        cwd=repo_root, check=True, capture_output=True,
    ).stdout
    card = subprocess.run(
        ["git", "show", f"{ref}:deploy/hf-space/README.md"],
        cwd=repo_root, check=True, capture_output=True,
    ).stdout
    _fresh_dir(out_dir)
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        tar.extractall(out_dir, filter="data")
    (out_dir / "README.md").write_bytes(card)
    files = sum(1 for p in out_dir.rglob("*") if p.is_file())
    log.info("Staged Space sources of %s in %s (%d files)", ref, out_dir, files)
    return out_dir


def commit_id(ref: str = "HEAD", repo_root: Path = REPO_ROOT) -> str:
    return subprocess.run(
        ["git", "rev-parse", "--short", ref], cwd=repo_root, check=True,
        capture_output=True, text=True,
    ).stdout.strip()


def upload_model(staged: Path, repo_id: str = MODEL_REPO, api=None) -> str:
    """Create the model repo if needed and upload ``staged``; returns the commit URL.

    Also used for the ONNX repo (``publish-onnx``): the commit hash in the URL is the
    revision to pin in packaging/windows/model-source.json and VITE_CLAUSE_XRAY_MODEL_REVISION.
    """
    api = api or _api()
    api.create_repo(repo_id, repo_type="model", exist_ok=True)
    info = api.upload_folder(repo_id=repo_id, repo_type="model", folder_path=str(staged),
                             commit_message="Upload model and model card")
    return info.commit_url


def upload_space(staged: Path, commit: str, repo_id: str = SPACE_REPO, api=None) -> str:
    """Create the Docker Space if needed and replace its sources; returns the commit URL.

    A new Space gets the free CPU hardware. The Space rebuilds itself after the upload.
    """
    api = api or _api()
    api.create_repo(repo_id, repo_type="space", space_sdk="docker", exist_ok=True)
    info = api.upload_folder(
        repo_id=repo_id, repo_type="space", folder_path=str(staged),
        delete_patterns=SPACE_DELETE_PATTERNS,
        commit_message=f"Deploy {commit}",
    )
    return info.commit_url


def _api():
    # Imported here: huggingface_hub comes with the encoder group, and the token is read from
    # HF_TOKEN or the `hf auth login` cache. It is never passed around or logged here.
    from huggingface_hub import HfApi

    return HfApi()


def _existing(ref: str, repo_root: Path) -> list[str]:
    """The SPACE_PATHS that exist in ``ref`` (git archive fails on a missing path)."""
    listed = subprocess.run(
        ["git", "ls-tree", "--name-only", ref], cwd=repo_root, check=True,
        capture_output=True, text=True,
    ).stdout.split()
    return [p for p in SPACE_PATHS if p in listed]


def _fresh_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True)
