"""The classifier the app uses: an interface, and two ways to run the fine-tuned gbert.

Where this fits: ``clause-xray serve`` (and the desktop app, ``clause_xray.desktop``) builds a
classifier once with :func:`load_classifier` and hands it to ``server.create_app``;
:mod:`analyse` only talks to the :class:`Classifier` interface. Tests pass a fake classifier
with the same interface, so they need neither the model files nor torch.

Two backends, same inputs and outputs:

- ``torch`` (:class:`GbertClassifier`): the saved transformers model with PyTorch. Used by
  Docker and ``clause-xray serve``; it is what the notebooks evaluated.
- ``onnx`` (:class:`OnnxClassifier`): the same model exported to ONNX by ``clause-xray
  export-onnx`` (``clause_xray.onnx_export``), usually int8-quantized, run with onnxruntime
  and the ``tokenizers`` library. No PyTorch and no transformers: this is what makes the
  desktop build small (~100 MB of model and runtime instead of ~1 GB). Accuracy against the
  torch path is checked with ``clause-xray eval-onnx`` before a release.

Why a class that loads once: ``finetune.predict_texts`` loads the model on every call
(~4 s on the laptop), fine for a notebook, far too slow per upload. The class keeps
tokenizer and model in memory and reuses ``finetune._predict_proba``, the same batched,
length-sorted inference the test predictions were made with, so the app's numbers match
the notebooks'.
"""

from __future__ import annotations

import json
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
# Which backend `serve` uses when --backend is not given. Default torch: Docker and the
# existing setup keep working unchanged; the desktop app always uses onnx.
BACKEND_ENV = "CLAUSE_XRAY_BACKEND"
BACKENDS = ("torch", "onnx")
# File names written by onnx_export and read here; one place, so they cannot drift apart.
ONNX_FP32 = "model.fp32.onnx"
ONNX_INT8 = "model.int8.onnx"
# Same cut-off as training (FinetuneConfig.max_length) and the torch path.
MAX_LENGTH = 512


class Classifier(Protocol):
    """What the app needs from a model.

    ``labels`` is the topic of each probability column; ``predict_proba`` returns one row
    per input text, in input order, each row summing to 1.
    """

    name: str
    device: str
    labels: list[str]

    def predict_proba(self, texts: list[str]) -> np.ndarray: ...


def resolve_backend(value: str | None = None) -> str:
    """The backend from ``value``, else ``CLAUSE_XRAY_BACKEND``, else "torch".

    Raises ``ValueError`` for anything else, so a typo stops the start instead of silently
    running a different model than intended.
    """
    raw = value if value is not None else os.environ.get(BACKEND_ENV, "")
    backend = raw.strip().lower() or "torch"
    if backend not in BACKENDS:
        raise ValueError(f"{BACKEND_ENV}={raw!r} is not a backend; use one of: " + ", ".join(BACKENDS))
    return backend


def resolve_model_dir(cli_value: Path | str | None = None, backend: str = "torch") -> Path:
    """Model folder from the CLI option, else ``CLAUSE_XRAY_MODEL_DIR``, else the default.

    ``backend`` decides which files must be there: the transformers weights for "torch",
    an exported ``model.int8.onnx`` or ``model.fp32.onnx`` plus ``tokenizer.json`` for "onnx".
    Raises ``FileNotFoundError`` with a message that says what to do when the folder or its
    files are missing, instead of a library traceback about a missing file.
    """
    raw = cli_value or os.environ.get(MODEL_DIR_ENV) or DEFAULT_MODEL_DIR
    path = Path(raw).expanduser().resolve()
    if backend == "onnx":
        hint = (
            f"Pass --model-dir or set {MODEL_DIR_ENV} to the folder written by "
            "`clause-xray export-onnx` (config.json, tokenizer.json, model.int8.onnx)."
        )
        weights: tuple[str, ...] = (ONNX_INT8, ONNX_FP32)
        needed = ("config.json", "tokenizer.json")
    else:
        hint = (
            f"Pass --model-dir or set {MODEL_DIR_ENV} to the folder with config.json, the "
            "tokenizer files and model.safetensors (the fine-tuned gbert-base, e.g. "
            "models/gbert-base-seed43 of the main checkout)."
        )
        weights = ("model.safetensors", "pytorch_model.bin")
        needed = ("config.json",)
    if not path.is_dir():
        raise FileNotFoundError(f"Model folder not found: {path}. {hint}")
    if not all((path / f).is_file() for f in needed) or not any((path / w).is_file() for w in weights):
        raise FileNotFoundError(
            f"{path} has no {' / '.join(needed)} or no model weights ({' / '.join(weights)}). {hint}"
        )
    return path


def load_classifier(model_dir: Path | str, backend: str = "torch") -> Classifier:
    """Build the classifier for ``backend`` ("torch" or "onnx") from ``model_dir``.

    For "onnx" the int8 model is preferred when both files are there: it is the one shipped
    in the desktop app, so a local `serve --backend onnx` shows the same results.
    """
    if backend == "onnx":
        model_dir = Path(model_dir)
        name = ONNX_INT8 if (model_dir / ONNX_INT8).is_file() else ONNX_FP32
        return OnnxClassifier(model_dir, model_file=name)
    if backend == "torch":
        return GbertClassifier(model_dir)
    raise ValueError(f"Unknown backend {backend!r}; use one of: " + ", ".join(BACKENDS))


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


def softmax(logits: np.ndarray) -> np.ndarray:
    """Row-wise softmax in float32, shifted by the row maximum so large logits cannot overflow."""
    z = logits.astype(np.float32) - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


class OnnxClassifier:
    """The exported model (``clause-xray export-onnx``), run with onnxruntime on the CPU.

    Same preprocessing as :class:`GbertClassifier`: the tokenizer from the same
    ``tokenizer.json`` that transformers' fast tokenizer wraps, truncation at ``max_length``
    (512, as in training) including [CLS]/[SEP], length-sorted batches padded to the longest
    clause of each batch. Padding is masked by ``attention_mask``, so the batch layout does not
    change a clause's result (up to float rounding).

    Why not transformers' tokenizer here: it pulls in transformers (and with it, in practice,
    torch), which is exactly what the desktop build leaves out. ``tokenizers`` is the Rust
    library underneath it and reads the same file; ``tests/test_desktop.py`` checks that both
    give the same token ids.
    """

    def __init__(
        self,
        model_dir: Path | str,
        model_file: str = ONNX_INT8,
        max_length: int = MAX_LENGTH,
        batch_size: int = 16,
    ):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        model_dir = Path(model_dir)
        # onnxruntime's Windows build can emit usage events through Windows' own telemetry
        # (ETW). The app sends nothing anywhere, so switch them off before the first session.
        ort.disable_telemetry_events()
        config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        id2label = config["id2label"]
        self.labels = [id2label[str(i)] for i in range(len(id2label))]
        self._pad_id = int(config.get("pad_token_id") or 0)
        self._max_length = max_length
        self._batch_size = batch_size

        self._tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        # tokenizer.json may carry padding/truncation settings from when it was saved; set
        # them explicitly so the result does not depend on that. Padding is done per batch below.
        self._tok.no_padding()
        self._tok.enable_truncation(max_length=max_length)

        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        # Quiet: onnxruntime warns about graph details that are expected for exported BERTs.
        options.log_severity_level = 3
        self._session = ort.InferenceSession(
            str(model_dir / model_file), options, providers=["CPUExecutionProvider"]
        )
        self._inputs = {i.name for i in self._session.get_inputs()}
        variant = "int8" if "int8" in model_file else "fp32"
        # The name shown in the UI status line and /api/health: the source model plus the
        # variant, so a screenshot says which model produced it.
        source = config.get("_clause_xray_source") or model_dir.name
        self.name = f"{source} (ONNX {variant})"
        self.device = "cpu"
        self.model_file = model_dir / model_file
        # One forward at a time, as in GbertClassifier: onnxruntime already uses all cores
        # per call; parallel calls would compete for them and double the peak memory.
        self._lock = threading.Lock()

    def encode(self, texts: list[str]) -> list[tuple[list[int], list[int]]]:
        """Token ids and token type ids per text, truncated, unpadded (exposed for tests)."""
        return [(e.ids, e.type_ids) for e in self._tok.encode_batch(texts)]

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, len(self.labels)), dtype=np.float32)
        with self._lock:
            enc = self.encode(texts)
            # Short clauses together: each batch pads only to its own longest clause.
            order = np.argsort([len(ids) for ids, _ in enc], kind="stable")
            probs = np.empty((len(texts), len(self.labels)), dtype=np.float32)
            for start in range(0, len(order), self._batch_size):
                idx = order[start : start + self._batch_size]
                width = max(len(enc[j][0]) for j in idx)
                ids = np.full((len(idx), width), self._pad_id, dtype=np.int64)
                types = np.zeros((len(idx), width), dtype=np.int64)
                mask = np.zeros((len(idx), width), dtype=np.int64)
                for row, j in enumerate(idx):
                    n = len(enc[j][0])
                    ids[row, :n] = enc[j][0]
                    types[row, :n] = enc[j][1]
                    mask[row, :n] = 1
                feed = {"input_ids": ids, "attention_mask": mask, "token_type_ids": types}
                feed = {k: v for k, v in feed.items() if k in self._inputs}
                (logits,) = self._session.run(["logits"], feed)
                probs[idx] = softmax(logits)
            return probs
