"""The classifier the app uses: an interface, and the fine-tuned gbert behind it.

Where this fits: ``clause-xray serve`` builds a :class:`GbertClassifier` once and hands it to
``server.create_app``; :mod:`analyse` only talks to the :class:`Classifier` interface. Tests
pass a fake classifier with the same interface, so they need neither the model files nor
torch.

Why a class that loads once: ``finetune.predict_texts`` loads the model on every call
(~4 s on the laptop), fine for a notebook, far too slow per upload. The class keeps
tokenizer and model in memory and reuses ``finetune._predict_proba``, the same batched,
length-sorted inference the test predictions were made with, so the app's numbers match
the notebooks'.
"""

from __future__ import annotations

import logging
import os
import threading
from pathlib import Path
from typing import Protocol

import numpy as np

from clause_xray.data import REPO_ROOT

log = logging.getLogger(__name__)

# The model chosen by validation in notebook 03. It lives in models/ (gitignored), so a fresh
# checkout or worktree does not have it: --model-dir or CLAUSE_XRAY_MODEL_DIR point elsewhere.
DEFAULT_MODEL_DIR = REPO_ROOT / "models" / "gbert-base-seed43"
MODEL_DIR_ENV = "CLAUSE_XRAY_MODEL_DIR"


class Classifier(Protocol):
    """What the app needs from a model.

    ``labels`` is the topic of each probability column; ``predict_proba`` returns one row
    per input text, in input order, each row summing to 1.
    """

    name: str
    device: str
    labels: list[str]

    def predict_proba(self, texts: list[str]) -> np.ndarray: ...


def resolve_model_dir(cli_value: Path | str | None = None) -> Path:
    """Model folder from the CLI option, else ``CLAUSE_XRAY_MODEL_DIR``, else the default.

    Raises ``FileNotFoundError`` with a message that says what to do when the folder or its
    files are missing, instead of a transformers traceback about a missing config.
    """
    raw = cli_value or os.environ.get(MODEL_DIR_ENV) or DEFAULT_MODEL_DIR
    path = Path(raw).expanduser().resolve()
    hint = (
        f"Pass --model-dir or set {MODEL_DIR_ENV} to the folder with config.json, the "
        "tokenizer files and model.safetensors (the fine-tuned gbert-base, e.g. "
        "models/gbert-base-seed43 of the main checkout)."
    )
    if not path.is_dir():
        raise FileNotFoundError(f"Model folder not found: {path}. {hint}")
    weights = ("model.safetensors", "pytorch_model.bin")
    if not (path / "config.json").is_file() or not any((path / w).is_file() for w in weights):
        raise FileNotFoundError(
            f"{path} has no config.json or no model weights ({' / '.join(weights)}). {hint}"
        )
    return path


class GbertClassifier:
    """The fine-tuned encoder, loaded once, predicting on CPU (or GPU if present).

    ``max_length`` 512 matches training (``FinetuneConfig.max_length``): a longer clause is
    cut at the same point the model saw during training. ``batch_size`` 16 keeps the memory
    of one batch of long clauses small on a laptop.
    """

    def __init__(self, model_dir: Path | str, max_length: int = 512, batch_size: int = 16):
        # Imported here so the app module (and its tests) import without torch installed.
        from clause_xray.finetune import FinetuneConfig, load_model

        model_dir = Path(model_dir)
        self._tok, self._model, self._device = load_model(model_dir)
        self._cfg = FinetuneConfig(
            model_name=str(model_dir), eval_batch_size=batch_size, max_length=max_length
        )
        self.name = model_dir.name
        self.device = self._device.type
        self.labels = [self._model.config.id2label[i] for i in range(self._model.config.num_labels)]
        # FastAPI runs sync work in a thread pool, so two uploads can arrive at once. One
        # model forward at a time: torch already uses all CPU cores per call, and parallel
        # calls on one model would only compete for them (and double the peak memory).
        self._lock = threading.Lock()

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        from clause_xray.finetune import _predict_proba

        if not texts:
            return np.empty((0, len(self.labels)), dtype=np.float32)
        with self._lock:
            enc = self._tok(texts, truncation=True, max_length=self._cfg.max_length)
            encodings = [{k: enc[k][i] for k in enc} for i in range(len(texts))]
            return _predict_proba(self._model, encodings, self._tok, self._cfg, self._device)
