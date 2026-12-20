"""Export the fine-tuned encoder to ONNX, quantize it to int8, and compare it with PyTorch.

Where this fits: step 4 of docs/app-plan.md (the desktop app). The desktop build runs the
model with onnxruntime instead of PyTorch (``app.classifier.OnnxClassifier``), which keeps
the download small and the start fast. Before a release:

    uv run --group app --group encoder --group export --group desktop clause-xray export-onnx
    uv run --group app --group encoder --group export --group desktop clause-xray eval-onnx

``export-onnx`` writes ``model.fp32.onnx`` (a faithful copy, for checking the export itself)
and ``model.int8.onnx`` (dynamic int8 quantization, what the app ships), plus the tokenizer
and config files and ``export.json`` (versions, sizes, SHA-256 of every file). ``eval-onnx``
runs PyTorch, ONNX fp32 and ONNX int8 on the AGB-DE test split and writes one table:
accuracy, macro-F1, agreement with PyTorch, ms per clause and model size.

Why dynamic int8 quantization: weights are stored as int8 (about 4x smaller) and activations
are quantized on the fly per batch, so no calibration data is needed and the result depends
only on the model. For BERT-style encoders on CPU it is the usual trade: much smaller and
faster, a small accuracy cost that ``eval-onnx`` measures instead of assuming.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from clause_xray.app.classifier import MAX_LENGTH, ONNX_FP32, ONNX_INT8
from clause_xray.data import REPO_ROOT

log = logging.getLogger(__name__)

DEFAULT_ONNX_DIR = REPO_ROOT / "models" / "gbert-base-seed43-onnx"
MANIFEST = "export.json"
# 17 is supported by every onnxruntime of the last years and has all ops a BERT needs.
OPSET = 17
# Copied next to the ONNX files: the classifier needs config.json (labels) and tokenizer.json;
# tokenizer_config.json is kept so the folder is complete for transformers too.
SIDE_FILES = ("config.json", "tokenizer.json", "tokenizer_config.json")
INPUT_NAMES = ["input_ids", "attention_mask", "token_type_ids"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _dummy_batch(tok) -> dict:
    """Two inputs of different length: the exporter then sees real padding, and the dynamic
    axes (batch, sequence) are exercised instead of baked in as constants."""
    enc = tok(
        ["Die Zahlung erfolgt per Rechnung.", "Sie haben das Recht, binnen vierzehn Tagen zu widerrufen."],
        padding=True,
        return_tensors="pt",
    )
    return {k: enc[k] for k in INPUT_NAMES}


def export_fp32(model_dir: Path, out_path: Path, opset: int = OPSET) -> None:
    """Export the transformers model in ``model_dir`` to an fp32 ONNX graph with one output, ``logits``."""
    import torch

    from clause_xray.finetune import load_model

    tok, model, _ = load_model(model_dir)
    model.to("cpu").eval()

    class Logits(torch.nn.Module):
        """Only the logits: the app computes the softmax itself, and a plain tensor output
        keeps the graph's interface independent of transformers' output classes."""

        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, input_ids, attention_mask, token_type_ids):
            return self.m(
                input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids
            ).logits

    batch = _dummy_batch(tok)
    axes = {name: {0: "batch", 1: "sequence"} for name in INPUT_NAMES}
    axes["logits"] = {0: "batch"}
    with torch.no_grad():
        # The TorchScript-based exporter (dynamo=False): it handles BERT with dynamic batch and
        # sequence axes reliably and writes a single self-contained file. The newer dynamo
        # exporter may store weights as external data next to the file, which the desktop
        # packaging would then have to track as well.
        torch.onnx.export(
            Logits(model),
            (batch["input_ids"], batch["attention_mask"], batch["token_type_ids"]),
            str(out_path),
            input_names=INPUT_NAMES,
            output_names=["logits"],
            dynamic_axes=axes,
            opset_version=opset,
            do_constant_folding=True,
            dynamo=False,
        )


def quantize_int8(fp32_path: Path, out_path: Path) -> None:
    """Dynamic int8 quantization of the weights (MatMul/Gemm and the embedding lookups).

    ``quant_pre_process`` first runs shape inference and graph optimizations, which onnxruntime
    recommends before quantizing; its output is a temporary file, removed afterwards.
    """
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from onnxruntime.quantization.shape_inference import quant_pre_process

    fp32_path, out_path = Path(fp32_path).resolve(), Path(out_path).resolve()
    # Both steps run inside a temporary working directory: when pre-processing fails half
    # way, onnxruntime leaves intermediate weight files ("<uuid>.data", as large as the
    # model) in the current directory. Seen once in the repo root (docs/errors-and-fixes.md).
    with (
        tempfile.TemporaryDirectory(prefix="clause-xray-quant-", ignore_cleanup_errors=True) as tmp,
        contextlib.chdir(tmp),
    ):
        pre = Path(tmp) / "model.pre.onnx"
        try:
            # Symbolic shape inference does not complete on exported BERTs (dynamic sequence
            # axis through the attention reshapes); ONNX shape inference and the graph
            # optimizations still run.
            quant_pre_process(str(fp32_path), str(pre), skip_symbolic_shape=True)
            source = pre
        except Exception as e:  # noqa: BLE001 - pre-processing is an optimization, not required
            log.warning("Pre-processing before quantization failed (%s: %s); quantizing the raw graph",
                        type(e).__name__, e)
            source = fp32_path
        # QInt8 weights: the fast path for onnxruntime's CPU kernels on x64 (VNNI).
        quantize_dynamic(str(source), str(out_path), weight_type=QuantType.QInt8)


def export(model_dir: Path | str, out_dir: Path | str, quantize: bool = True, opset: int = OPSET) -> dict:
    """Export ``model_dir`` to ``out_dir`` (fp32, and int8 unless ``quantize`` is False).

    Returns the manifest that is also written to ``out_dir/export.json``. ``config.json`` gets
    one extra key, ``_clause_xray_source``, the source model's folder name, so the app can show
    which fine-tuned model an ONNX folder came from.
    """
    import onnx
    import onnxruntime
    import torch

    from clause_xray import __version__
    from clause_xray.log import step

    model_dir, out_dir = Path(model_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with step(f"Export {model_dir.name} to ONNX fp32 (opset {opset})"):
        export_fp32(model_dir, out_dir / ONNX_FP32, opset)
        onnx.checker.check_model(str(out_dir / ONNX_FP32))
    if quantize:
        with step("Quantize to int8 (dynamic)"):
            quantize_int8(out_dir / ONNX_FP32, out_dir / ONNX_INT8)
    for name in SIDE_FILES:
        if (model_dir / name).is_file():
            shutil.copy2(model_dir / name, out_dir / name)
    config = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    config["_clause_xray_source"] = model_dir.name
    (out_dir / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")

    files = sorted(p for p in out_dir.iterdir() if p.is_file() and p.name != MANIFEST)
    manifest = {
        "source_model": model_dir.name,
        "clause_xray_version": __version__,
        "opset": opset,
        "max_length": MAX_LENGTH,
        "quantization": "dynamic int8 (QInt8 weights)" if quantize else None,
        "versions": {"torch": torch.__version__, "onnx": onnx.__version__, "onnxruntime": onnxruntime.__version__},
        "files": {p.name: {"bytes": p.stat().st_size, "sha256": sha256(p)} for p in files},
    }
    (out_dir / MANIFEST).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    for name, info in manifest["files"].items():
        log.info("  %-24s %8.1f MB  sha256 %s", name, info["bytes"] / 1e6, info["sha256"][:16])
    return manifest


def _timed_predict(clf, texts: list[str], warmup: int = 8) -> tuple[np.ndarray, float]:
    """Probabilities and milliseconds per clause; a few clauses first so lazy init is not timed."""
    clf.predict_proba(texts[:warmup])
    start = time.perf_counter()
    probs = clf.predict_proba(texts)
    return probs, 1000 * (time.perf_counter() - start) / max(len(texts), 1)


def compare_backends(
    torch_dir: Path | str, onnx_dir: Path | str, texts: list[str], labels: list[str]
) -> pd.DataFrame:
    """PyTorch, ONNX fp32 and ONNX int8 on the same texts, one row each.

    Columns: accuracy and macro-F1 against ``labels``; agreement with the PyTorch prediction
    (the export should change as few decisions as possible, also where the model is wrong);
    the largest probability difference to PyTorch; ms per clause on this machine (the app's
    batch size 16, length-sorted batches); model file size in MB. Macro-F1 covers the topics
    present in ``labels`` (as in the notebooks' held-out test numbers).
    """
    from sklearn.metrics import accuracy_score, f1_score

    from clause_xray.app.classifier import GbertClassifier, OnnxClassifier
    from clause_xray.log import step

    torch_dir, onnx_dir = Path(torch_dir), Path(onnx_dir)
    weights = next(p for p in (torch_dir / "model.safetensors", torch_dir / "pytorch_model.bin") if p.is_file())
    runs = [("PyTorch fp32", lambda: GbertClassifier(torch_dir), weights)]
    for name, file in (("ONNX fp32", ONNX_FP32), ("ONNX int8", ONNX_INT8)):
        if (onnx_dir / file).is_file():
            runs.append((name, lambda file=file: OnnxClassifier(onnx_dir, model_file=file), onnx_dir / file))

    rows, reference = [], None
    present = sorted(set(labels))
    for name, build, path in runs:
        with step(f"Predict {len(texts)} clauses with {name}"):
            clf = build()
            probs, ms = _timed_predict(clf, texts)
        pred = [clf.labels[i] for i in probs.argmax(axis=1)]
        if reference is None:
            reference = (pred, probs)
        rows.append(
            {
                "Model": name,
                "Accuracy": accuracy_score(labels, pred),
                "Macro-F1": f1_score(labels, pred, labels=present, average="macro", zero_division=0),
                "Agreement with PyTorch (%)": 100 * np.mean(np.array(pred) == np.array(reference[0])),
                "Max. probability difference": float(np.abs(probs - reference[1]).max()),
                "ms per clause": ms,
                "Model size (MB)": path.stat().st_size / 1e6,
            }
        )
    return pd.DataFrame(rows).set_index("Model").round(
        {"Accuracy": 3, "Macro-F1": 3, "Agreement with PyTorch (%)": 1,
         "Max. probability difference": 3, "ms per clause": 1, "Model size (MB)": 1}
    )
