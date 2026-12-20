"""Fine-tune a pretrained encoder for topic classification, for any Hugging Face model.

Where this fits: data.py, splits.py and clean.py give the same cleaned corpus and contract
split the TF-IDF baseline (experiments.py) uses, so the numbers compare directly. This module
trains an encoder on it and reads the results back. It is driven by
``notebooks/03_finetune_encoder.ipynb`` on a Colab GPU.

Model-agnostic: any checkpoint that loads with ``AutoModelForSequenceClassification`` works
(BERT, ELECTRA, RoBERTa, DeBERTa, ...). Only :attr:`FinetuneConfig.model_name` changes between
runs. Results of every model land under the same runs folder, so the notebook can compare
them all.

torch and transformers are imported inside the training functions only. Colab ships both, and
the laptop environment stays small: the result-reading part (:func:`load_results` and the
table functions) runs locally without them, straight from the Drive folder.

Protocol:
- Train on the dev contracts except CV fold ``val_fold``. That fold picks the best epoch
  (early stopping on its macro-F1). Test contracts are predicted once, with the best epoch.
  The baseline trains on all dev contracts, so the encoder sees ~80% of its training data.
  That is a small handicap against the encoder, accepted to avoid a second run per seed.
- Several seeds per model: fine-tuning on ~3k clauses is noisy (a spread of 1-2 macro-F1
  points between seeds is normal), so results are reported as mean and standard deviation.
- Test metrics are recomputed from the saved predictions when results are loaded, with
  ``evaluate.classification_metrics``. A change to the metric code then applies to old runs too,
  without retraining.
- A second test score leaves out test clauses with a near-copy in the dev contracts
  (``add_no_near_dups``, same definition as the baseline report): shops copy templates, and
  that score shows how much of a model's result is recognising copied text.

Output per seed in ``<runs_dir>/<run_name>/seed<k>/``:
``result.json`` (config, training history, test metrics), ``test_predictions.csv``
(prediction and class probabilities per test clause), ``best/`` (model and tokenizer of the
best epoch) and, while training, ``checkpoint.pt`` so a disconnected Colab session resumes
at the last finished epoch.
"""

from __future__ import annotations

import json
import logging
import math
import os
import random
import re
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from clause_xray import clean, data, splits
from clause_xray.data import REPO_ROOT
from clause_xray.evaluate import classification_metrics, near_duplicate_mask

log = logging.getLogger(__name__)

# Colab mounts the Drive of the account that authorizes drive.mount under /content/drive.
# Locally, Drive for desktop mounts it at some drive letter; CLAUSE_XRAY_DRIVE_ROOT names that
# folder (same variable as scripts/sync_to_drive.py). No default: the laptop also mounts a
# work account, and its Drive must not receive project files.
COLAB_DRIVE_ROOT = Path("/content/drive/MyDrive/clause-x-ray")


def local_drive_root() -> Path | None:
    root = os.environ.get("CLAUSE_XRAY_DRIVE_ROOT")
    return Path(root) if root else None


def in_colab() -> bool:
    # COLAB_RELEASE_TAG is set on every Colab runtime, also when the kernel is driven from
    # VS Code, where google.colab may not be imported yet.
    return "COLAB_RELEASE_TAG" in os.environ


def default_runs_dir() -> Path:
    """Where runs are written and read: Drive if reachable, else ``runs/`` in the repo.

    Not inside the synced code folder: ``scripts/sync_to_drive.py`` mirrors the repo there
    and would delete anything the repo does not contain.
    """
    if in_colab():
        return COLAB_DRIVE_ROOT / "runs"
    root = local_drive_root()
    if root is not None and root.exists():
        return root / "runs"
    return REPO_ROOT / "runs"


@dataclass
class FinetuneConfig:
    """Everything that defines a run. Saved in result.json, so a run is reproducible."""

    model_name: str = "deepset/gbert-base"
    # Optional suffix to keep variants of one model apart (e.g. "lr5e-5"). Part of run_name.
    tag: str = ""
    # 512 is the limit of BERT-style encoders. The notebook reports how many clauses get cut.
    max_length: int = 512
    batch_size: int = 16
    eval_batch_size: int = 64
    learning_rate: float = 3e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    epochs: int = 6
    # Stop when val macro-F1 has not improved for this many epochs.
    patience: int = 2
    val_fold: int = 0
    # "balanced" (as the baseline's class_weight), "sqrt" (gentler) or None. Rare topics like
    # "age" have a few dozen clauses against hundreds for "payment"; without weights the
    # model can ignore them and still have low loss.
    class_weights: str | None = "balanced"
    grad_clip: float = 1.0
    # fp16/bf16 autocast on GPU: about twice as fast on a T4, same quality for fine-tuning.
    mixed_precision: bool = True
    # Keep best/ after the run. Needed later for export; ~0.4 GB per seed for a base model.
    keep_best_model: bool = True
    # Smoke test: cap the rows per split to check the pipeline end to end in a minute.
    max_rows: int | None = None

    @property
    def run_name(self) -> str:
        slug = re.sub(r"[^a-z0-9]+", "-", self.model_name.lower()).strip("-")
        return f"{slug}-{self.tag}" if self.tag else slug


def seed_dir(runs_dir: Path, cfg: FinetuneConfig, seed: int) -> Path:
    return Path(runs_dir) / cfg.run_name / f"seed{seed}"


# ---------------------------------------------------------------------------------------
# Data (no torch needed)
# ---------------------------------------------------------------------------------------


def prepare_data(csv_path: Path | None = None) -> pd.DataFrame:
    """Download (if needed), load, split and clean the corpus: the baseline's input exactly.

    ``csv_path`` lets Colab keep the CSV on the runtime disk instead of the synced code folder.
    """
    csv = data.download(Path(csv_path) if csv_path else data.DEFAULT_CSV)
    df = splits.attach_splits(data.load(csv), splits.load_splits())
    return clean.clean_corpus(df)


def split_frames(
    df: pd.DataFrame, val_fold: int
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (train, val, test): dev minus ``val_fold``, the ``val_fold`` contracts, test."""
    dev = df[~df["is_test"]]
    if val_fold not in set(dev["fold"]):
        raise ValueError(f"val_fold {val_fold} not in folds {sorted(set(dev['fold']))}")
    train = dev[dev["fold"] != val_fold].reset_index(drop=True)
    val = dev[dev["fold"] == val_fold].reset_index(drop=True)
    test = df[df["is_test"]].reset_index(drop=True)
    return train, val, test


def split_overview(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """One row per split: clauses, contracts, topics present."""
    rows = {
        "Train (dev minus val fold)": train,
        "Validation (one CV fold, picks the epoch)": val,
        "Held-out test": test,
    }
    return pd.DataFrame(
        {
            "Clauses": [len(f) for f in rows.values()],
            "Contracts": [f["contract"].nunique() for f in rows.values()],
            "Topics present": [f["label"].nunique() for f in rows.values()],
        },
        index=pd.Index(list(rows), name="Split"),
    )


def class_weight_vector(
    train_labels: pd.Series, labels: list[str], mode: str | None
) -> np.ndarray:
    """Loss weight per label, in the order of ``labels``.

    "balanced" is scikit-learn's formula, n_samples / (n_classes * count), as the baseline
    uses. "sqrt" takes its square root: rare topics still count more, but a topic with 20
    clauses no longer weighs ~15x a frequent one, which can make fine-tuning unstable.
    Labels missing from training get weight 1 (they are never a target, so it does not matter).
    """
    if mode is None:
        return np.ones(len(labels))
    counts = pd.Series(train_labels).value_counts().reindex(labels, fill_value=0)
    counts = counts.to_numpy(dtype=float)
    present = counts > 0
    w = np.ones(len(labels))
    w[present] = counts[present].sum() / (present.sum() * counts[present])
    if mode == "sqrt":
        w = np.sqrt(w)
    elif mode != "balanced":
        raise ValueError(f"class_weights must be 'balanced', 'sqrt' or None, got {mode!r}")
    return w


def _cap(df: pd.DataFrame, n: int | None, seed: int) -> pd.DataFrame:
    if n is None or len(df) <= n:
        return df
    return df.sample(n=n, random_state=seed).reset_index(drop=True)


# ---------------------------------------------------------------------------------------
# Training (torch + transformers, imported lazily)
# ---------------------------------------------------------------------------------------


def _seed_everything(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def quiet_hf() -> None:
    """Silence transformers and huggingface_hub: load reports, download and loading bars.

    The notebook output should be training progress only. The load report (pretraining
    heads "UNEXPECTED", new classifier "MISSING") is the same expected text for every run.
    Errors still show. Called by the loading functions, so it also covers notebook use.
    """
    import huggingface_hub
    import transformers

    transformers.logging.set_verbosity_error()
    transformers.logging.disable_progress_bar()
    huggingface_hub.utils.disable_progress_bars()


def load_config(model_name: str):
    """``AutoConfig`` for ``model_name``, also for old checkpoints without ``model_type``.

    Some 2020-era checkpoints (e.g. deepset/gbert-base) have a config.json without
    ``model_type``. transformers 4 guessed it from the model name; transformers 5 (Colab)
    refuses. We then infer it from ``architectures`` ("BertForMaskedLM" -> "bert", taking
    the longest model type that prefixes the class name) and build the config ourselves.
    """
    from transformers import AutoConfig
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING_NAMES

    quiet_hf()
    try:
        return AutoConfig.from_pretrained(model_name)
    except ValueError as e:
        if "model_type" not in str(e):
            raise
    if Path(model_name).is_dir():
        path = Path(model_name) / "config.json"
    else:
        from huggingface_hub import hf_hub_download

        path = Path(hf_hub_download(model_name, "config.json"))
    raw = json.loads(path.read_text(encoding="utf-8"))
    arch = (raw.get("architectures") or [""])[0]
    candidates = [
        k for k in CONFIG_MAPPING_NAMES
        if arch.lower().startswith(k.replace("-", "").replace("_", ""))
    ]
    if not candidates:
        raise ValueError(f"{model_name}: config.json has no model_type and {arch!r} is unknown")
    model_type = max(candidates, key=len)
    # Expected for gbert and handled, so DEBUG: the notebook output stays training progress.
    log.debug(
        "%s: config.json has no model_type, using %r (from %s)", model_name, model_type, arch
    )
    raw.pop("architectures", None)
    return AutoConfig.for_model(model_type, **raw)


def load_tokenizer(model_name: str, config=None):
    """``AutoTokenizer`` that also works for old checkpoints with only a vocab.txt.

    Passing the config lets transformers pick the tokenizer class from ``model_type`` when
    tokenizer_config.json does not name one (gbert, gelectra); without it, transformers 5
    tries a generic converter that needs sentencepiece and fails.
    """
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_name, config=config or load_config(model_name))


def token_length_table(model_name: str, texts: pd.Series, max_length: int) -> pd.DataFrame:
    """How long the clauses are in this model's tokens, and how many get truncated.

    Different tokenizers split German differently, so this is per model. Truncation cuts the
    end of a clause; a high share would mean the model often decides without the full text.
    """
    tok = load_tokenizer(model_name)
    lengths = pd.Series([len(ids) for ids in tok(list(texts), truncation=False)["input_ids"]])
    return pd.DataFrame(
        {
            "Value": [
                f"{lengths.median():.0f}",
                f"{lengths.quantile(0.9):.0f}",
                f"{lengths.quantile(0.99):.0f}",
                f"{lengths.max():.0f}",
                f"{(lengths > max_length).mean():.1%}",
            ]
        },
        index=pd.Index(
            [
                "Median length (tokens)",
                "90th percentile (tokens)",
                "99th percentile (tokens)",
                "Longest clause (tokens)",
                f"Clauses longer than {max_length} tokens (truncated)",
            ],
            name=model_name,
        ),
    )


def _predict_proba(
    model, encodings: list[dict], tok, cfg: FinetuneConfig, device, log_every: int = 0
) -> np.ndarray:
    """Class probabilities for every example, in input order.

    Batches are built from length-sorted examples, so each batch pads to similar lengths:
    much less wasted compute than padding random batches to their longest clause.
    With ``log_every`` > 0, logs progress every that many batches: on a laptop CPU a few
    thousand clauses take minutes, and a silent cell looks hung. Off by default because the
    per-epoch validation during training is fast on a GPU and would only add noise. Batches
    go from short to long clauses, so later batches are slower and the ETA is optimistic early.
    """
    import torch

    model.eval()
    order = np.argsort([len(e["input_ids"]) for e in encodings])
    probs = np.empty((len(encodings), model.config.num_labels), dtype=np.float32)
    amp = cfg.mixed_precision and device.type == "cuda"
    n_batches = -(-len(order) // cfg.eval_batch_size)
    start = time.time()
    with torch.no_grad():
        for b, i in enumerate(range(0, len(order), cfg.eval_batch_size), start=1):
            idx = order[i : i + cfg.eval_batch_size]
            batch = tok.pad([encodings[j] for j in idx], return_tensors="pt").to(device)
            with torch.autocast(device_type=device.type, dtype=_amp_dtype(), enabled=amp):
                logits = model(**batch).logits
            probs[idx] = torch.softmax(logits.float(), dim=-1).cpu().numpy()
            if log_every and (b % log_every == 0 or b == n_batches):
                elapsed = time.time() - start
                eta = elapsed / b * (n_batches - b)
                log.info(
                    "  batch %d/%d (%d/%d texts, %.0f%%), %.0fs elapsed, ~%.0fs left, %d tokens/text",
                    b, n_batches, min(i + len(idx), len(order)), len(order), 100 * b / n_batches,
                    elapsed, eta, batch["input_ids"].shape[1],
                )
    return probs


def load_model(model_dir: Path | str):
    """Load a saved ``best/`` model and its tokenizer, on the GPU if there is one.

    Returns ``(tokenizer, model, device)`` with the model in eval mode. Shared by
    :func:`predict_texts` (one call, one load) and the app (``app/classifier.py``), which
    loads once at startup and predicts many times.
    """
    import torch
    from transformers import AutoModelForSequenceClassification

    quiet_hf()
    model_dir = str(model_dir)
    start = time.time()
    config = load_config(model_dir)
    tok = load_tokenizer(model_dir, config)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir, config=config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    log.info("loaded model from %s on %s in %.0fs", model_dir, device.type, time.time() - start)
    return tok, model, device


def predict_texts(
    model_dir: Path | str,
    texts: pd.Series | list[str],
    max_length: int = 512,
    batch_size: int = 32,
    log_every: int = 10,
) -> pd.DataFrame:
    """Predict topics for new texts with a saved ``best/`` model; works on CPU.

    Logs progress every ``log_every`` batches (0 = silent until done).

    ``texts`` must be built like the training input (``title + "\\n" + text``, see
    ``clean.clean_corpus``), or the model sees a different input than it was trained on.
    Returns one row per text, in input order, with ``pred`` (top topic), ``confidence`` (its
    probability), ``pred_2`` / ``confidence_2`` (runner-up) and one ``p_<topic>`` column per
    topic. The runner-up matters for review: a small gap between the two means the clause sits
    on a topic boundary.
    """
    model_dir = str(model_dir)
    tok, model, device = load_model(model_dir)
    texts = list(texts)
    enc = tok(texts, truncation=True, max_length=max_length)
    encodings = [{k: enc[k][i] for k in enc} for i in range(len(texts))]
    n_batches = -(-len(texts) // batch_size)
    log.info("predicting %d texts in %d batches of %d", len(texts), n_batches, batch_size)
    # Same batched, length-sorted inference as the test predictions during training.
    cfg = FinetuneConfig(model_name=model_dir, eval_batch_size=batch_size, max_length=max_length)
    start = time.time()
    probs = _predict_proba(model, encodings, tok, cfg, device, log_every=log_every)
    log.info("predicted %d texts on %s in %.0fs", len(texts), device.type, time.time() - start)
    labels = [model.config.id2label[i] for i in range(probs.shape[1])]
    top2 = np.argsort(-probs, axis=1)[:, :2]
    rows = np.arange(len(probs))
    out = pd.DataFrame(
        {
            "pred": [labels[i] for i in top2[:, 0]],
            "confidence": probs[rows, top2[:, 0]],
            "pred_2": [labels[i] for i in top2[:, 1]],
            "confidence_2": probs[rows, top2[:, 1]],
        }
    )
    return pd.concat([out, pd.DataFrame(probs, columns=[f"p_{lab}" for lab in labels])], axis=1)


def _amp_dtype():
    import torch

    # bf16 where the GPU supports it (A100, L4): no loss scaling needed. T4 only has fp16.
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def train_seed(
    df: pd.DataFrame,
    cfg: FinetuneConfig,
    seed: int,
    runs_dir: Path | None = None,
    rerun: bool = False,
) -> dict:
    """Fine-tune ``cfg.model_name`` with ``seed`` and evaluate on the held-out test contracts.

    Returns the result dict (also written to ``result.json``). If the seed is already done and
    ``rerun`` is False, loads it instead of training. If a ``checkpoint.pt`` exists (an
    interrupted run), continues from the epoch after it.
    """
    import torch
    import transformers
    from transformers import (
        AutoModelForSequenceClassification,
        get_linear_schedule_with_warmup,
    )

    runs_dir = Path(runs_dir) if runs_dir else default_runs_dir()
    out = seed_dir(runs_dir, cfg, seed)
    result_path, ckpt_path, best_dir = out / "result.json", out / "checkpoint.pt", out / "best"
    if rerun and out.exists():
        log.info("rerun=True: removing %s", out)
        shutil.rmtree(out)
    if result_path.exists():
        log.info("%s seed %d already done, loading %s", cfg.run_name, seed, result_path)
        return _load_result(out)
    out.mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()
    labels = sorted(df["label"].unique())  # all topics, as the baseline scores them
    lab2id = {lab: i for i, lab in enumerate(labels)}
    train, val, test = split_frames(df, cfg.val_fold)
    train, val, test = (_cap(f, cfg.max_rows, seed) for f in (train, val, test))
    log.info(
        "%s seed %d: train %d, val %d, test %d clauses, %d labels",
        cfg.run_name, seed, len(train), len(val), len(test), len(labels),
    )

    _seed_everything(seed)  # before loading: the new classification head is random-initialized
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        log.warning("No GPU: training on CPU will be very slow (fine only for a smoke test)")
    model_config = load_config(cfg.model_name)
    tok = load_tokenizer(cfg.model_name, model_config)
    # Labels go on the config: with an explicit config, from_pretrained does not apply
    # config keyword arguments. Setting id2label also sets num_labels.
    model_config.id2label = dict(enumerate(labels))
    model_config.label2id = lab2id
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg.model_name,
        config=model_config,
        # A checkpoint that already has a classification head (fine-tuned for another task)
        # has the wrong number of outputs; replace it with a fresh 22-way head instead of
        # failing. Plain pretrained encoders have no head, so this changes nothing for them.
        ignore_mismatched_sizes=True,
    ).to(device)

    def encode(frame: pd.DataFrame) -> list[dict]:
        enc = tok(list(frame["input_text"]), truncation=True, max_length=cfg.max_length)
        return [{k: enc[k][i] for k in enc} for i in range(len(frame))]

    train_enc, val_enc, test_enc = encode(train), encode(val), encode(test)
    train_y = np.array([lab2id[lab] for lab in train["label"]])

    weights = class_weight_vector(train["label"], labels, cfg.class_weights)
    loss_fn = torch.nn.CrossEntropyLoss(
        weight=torch.tensor(weights, dtype=torch.float32, device=device)
    )
    # No weight decay on biases and LayerNorm weights: the usual BERT fine-tuning recipe.
    no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight")
    params = [
        {"params": [p for n, p in model.named_parameters() if not n.endswith(no_decay)],
         "weight_decay": cfg.weight_decay},
        {"params": [p for n, p in model.named_parameters() if n.endswith(no_decay)],
         "weight_decay": 0.0},
    ]
    opt = torch.optim.AdamW(params, lr=cfg.learning_rate)
    steps_per_epoch = math.ceil(len(train_enc) / cfg.batch_size)
    # Progress line every ~20% of an epoch: enough to see it is moving, not a wall of text.
    report_every = max(1, steps_per_epoch // 5)
    total_steps = steps_per_epoch * cfg.epochs
    sched = get_linear_schedule_with_warmup(opt, int(cfg.warmup_ratio * total_steps), total_steps)
    amp = cfg.mixed_precision and device.type == "cuda"
    # Loss scaling is only needed for fp16; bf16 has the range of fp32.
    scaler = torch.amp.GradScaler("cuda", enabled=amp and _amp_dtype() == torch.float16)

    start_epoch, history, best_f1, best_epoch = 0, [], -1.0, -1
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        if ck["config"] != asdict(cfg):
            raise ValueError(
                f"{ckpt_path} was written with a different config; use rerun=True to start over"
            )
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        scaler.load_state_dict(ck["scaler"])
        start_epoch, history = ck["epoch"] + 1, ck["history"]
        best_f1, best_epoch = ck["best_val_macro_f1"], ck["best_epoch"]
        log.info("Resuming from %s after epoch %d", ckpt_path, ck["epoch"] + 1)

    for epoch in range(start_epoch, cfg.epochs):
        if epoch - best_epoch > cfg.patience and best_epoch >= 0:
            break  # only reachable after a resume; the check at the end of an epoch stops it otherwise
        model.train()
        t0 = time.perf_counter()
        # Shuffle seeded per epoch, so a resumed run sees the same order as an unbroken one.
        order = np.random.default_rng(seed * 1000 + epoch).permutation(len(train_enc))
        losses = []
        for step_i in range(steps_per_epoch):
            idx = order[step_i * cfg.batch_size : (step_i + 1) * cfg.batch_size]
            batch = tok.pad([train_enc[j] for j in idx], return_tensors="pt").to(device)
            y = torch.tensor(train_y[idx], device=device)
            with torch.autocast(device_type=device.type, dtype=_amp_dtype(), enabled=amp):
                logits = model(**batch).logits
            loss = loss_fn(logits.float(), y)  # loss in fp32 for stability
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)  # clip the real gradients, not the scaled ones
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(opt)
            scaler.update()
            sched.step()
            losses.append(loss.item())
            if (step_i + 1) % report_every == 0 and step_i + 1 < steps_per_epoch:
                elapsed = time.perf_counter() - t0
                log.info(
                    "    epoch %d  %3.0f%%  step %d/%d  loss %.4f  (%.0fs, ~%.0fs left)",
                    epoch + 1, 100 * (step_i + 1) / steps_per_epoch, step_i + 1,
                    steps_per_epoch, np.mean(losses[-report_every:]), elapsed,
                    elapsed / (step_i + 1) * (steps_per_epoch - step_i - 1),
                )

        val_pred = np.array(labels)[_predict_proba(model, val_enc, tok, cfg, device).argmax(1)]
        # Val macro-F1 over the topics present in the val fold: a topic without val clauses
        # would score 0 whatever the model does and only add noise to the epoch choice.
        vm = classification_metrics(val["label"], val_pred, sorted(set(val["label"])))
        history.append({
            "epoch": epoch + 1,
            "train_loss": float(np.mean(losses)),
            "val_accuracy": vm["accuracy"],
            "val_macro_f1": vm["macro_f1"],
            "seconds": round(time.perf_counter() - t0, 1),
        })
        improved = vm["macro_f1"] > best_f1
        log.info(
            "  epoch %d/%d  loss %.4f  val acc %.3f  val macro-F1 %.3f%s  (%.0fs)",
            epoch + 1, cfg.epochs, history[-1]["train_loss"], vm["accuracy"], vm["macro_f1"],
            "  best" if improved else "", history[-1]["seconds"],
        )
        if improved:
            best_f1, best_epoch = vm["macro_f1"], epoch
            model.save_pretrained(best_dir)
            tok.save_pretrained(best_dir)
        torch.save(
            {
                "config": asdict(cfg),
                "model": model.state_dict(),
                "optimizer": opt.state_dict(),
                "scheduler": sched.state_dict(),
                "scaler": scaler.state_dict(),
                "epoch": epoch,
                "history": history,
                "best_val_macro_f1": best_f1,
                "best_epoch": best_epoch,
            },
            ckpt_path,
        )
        if epoch - best_epoch >= cfg.patience:
            log.info("  no improvement for %d epochs, stopping", cfg.patience)
            break

    # Evaluate the best epoch, not the last one.
    model = AutoModelForSequenceClassification.from_pretrained(best_dir).to(device)
    probs = _predict_proba(model, test_enc, tok, cfg, device)
    pred = np.array(labels)[probs.argmax(1)]
    preds = pd.DataFrame(
        {"id": test["id"], "contract": test["contract"], "label": test["label"], "pred": pred}
    )
    preds = pd.concat([preds, pd.DataFrame(probs, columns=[f"p_{lab}" for lab in labels])], axis=1)
    preds.to_csv(out / "test_predictions.csv", index=False)
    held_out = classification_metrics(test["label"], pred, labels)

    result = {
        "run_name": cfg.run_name,
        "model_name": cfg.model_name,
        "seed": seed,
        "config": asdict(cfg),
        "labels": labels,
        "data": {"train": len(train), "val": len(val), "test": len(test)},
        "history": history,
        "best_epoch": best_epoch + 1,
        "best_val_macro_f1": best_f1,
        "held_out_test": held_out,
        "runtime_minutes": round((time.perf_counter() - t_start) / 60, 1),
        "env": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        },
    }
    result_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    ckpt_path.unlink(missing_ok=True)  # the optimizer state is ~2x the model: free the space
    if not cfg.keep_best_model:
        shutil.rmtree(best_dir, ignore_errors=True)
    log.info(
        "%s seed %d: test acc %.3f macro-F1 %.3f (best epoch %d, %.1f min)",
        cfg.run_name, seed, held_out["accuracy"], held_out["macro_f1"],
        result["best_epoch"], result["runtime_minutes"],
    )
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


# ---------------------------------------------------------------------------------------
# Reading results (no torch needed; works locally from the Drive folder)
# ---------------------------------------------------------------------------------------


def _load_result(seed_path: Path) -> dict:
    """Read result.json and recompute test metrics from test_predictions.csv (see module doc)."""
    r = json.loads((seed_path / "result.json").read_text(encoding="utf-8"))
    preds = pd.read_csv(seed_path / "test_predictions.csv")
    # No warning per seed about topics without test clauses (`changes`): the per-topic table
    # leaves them out, and the same message for every seed would bury the training log.
    r["held_out_test"] = classification_metrics(
        preds["label"], preds["pred"], r["labels"], warn_excluded=False
    )
    r["seed_dir"] = str(seed_path)
    return r


def add_no_near_dups(results: list[dict], df: pd.DataFrame) -> list[dict]:
    """Add ``held_out_test_no_near_dups`` to each result: test scores without near-copies.

    ``df`` is the cleaned corpus from :func:`prepare_data`. A test clause is left out when its
    text has a near-copy among the dev clauses (``evaluate.near_duplicate_mask``, compared on
    the clause text as in the baseline report). The mask is computed once and applied to the
    saved predictions, so this needs no GPU and no retraining. Returns ``results`` (changed
    in place).
    """
    test, dev = df[df["is_test"]], df[~df["is_test"]]
    near_dup = pd.Series(near_duplicate_mask(test["text"], dev["text"]), index=test["id"])
    log.info(
        "Test clauses with a near-copy in dev: %d of %d (%.0f%%), scored a second time without",
        near_dup.sum(), len(near_dup), 100 * near_dup.mean(),
    )
    for r in results:
        preds = pd.read_csv(Path(r["seed_dir"]) / "test_predictions.csv")
        keep = ~preds["id"].map(near_dup).fillna(False).astype(bool).to_numpy()
        m = classification_metrics(
            preds["label"][keep], preds["pred"][keep], r["labels"], warn_excluded=False
        )
        m["excluded_rows"] = int((~keep).sum())
        r["held_out_test_no_near_dups"] = m
    return results


def load_results(runs_dir: Path | None = None, run_name: str | None = None) -> list[dict]:
    """All finished seeds under ``runs_dir`` (optionally of one run), sorted by run and seed."""
    runs_dir = Path(runs_dir) if runs_dir else default_runs_dir()
    pattern = f"{run_name or '*'}/seed*/result.json"
    results = [_load_result(p.parent) for p in sorted(runs_dir.glob(pattern))]
    return sorted(results, key=lambda r: (r["run_name"], r["seed"]))


def seed_table(results: list[dict]) -> pd.DataFrame:
    """One row per (run, seed): best epoch, val and test scores, runtime."""
    rows = [
        {
            "Run": r["run_name"],
            "Seed": r["seed"],
            "Best epoch": r["best_epoch"],
            "Val macro-F1": r["best_val_macro_f1"],
            "Test accuracy": r["held_out_test"]["accuracy"],
            "Test macro-F1": r["held_out_test"]["macro_f1"],
            "Test macro-F1, no near-copies": r.get("held_out_test_no_near_dups", {}).get(
                "macro_f1", np.nan
            ),
            "Minutes": r["runtime_minutes"],
            "GPU": r["env"]["gpu"],
        }
        for r in results
    ]
    return pd.DataFrame(rows).set_index(["Run", "Seed"])


def run_table(results: list[dict], baseline: dict | None = None) -> pd.DataFrame:
    """One row per run: held-out test scores as mean and std over seeds, best first.

    ``baseline`` is the cleaned TF-IDF report (``experiments.load_report("baseline")``). It
    is a single deterministic run, so its std is empty. The "no near-copies" columns are
    empty unless :func:`add_no_near_dups` ran on ``results``.
    """
    rows = []
    for run, group in pd.DataFrame(
        [
            {
                "Run": r["run_name"],
                "acc": r["held_out_test"]["accuracy"],
                "f1": r["held_out_test"]["macro_f1"],
                "acc_nd": r.get("held_out_test_no_near_dups", {}).get("accuracy", np.nan),
                "f1_nd": r.get("held_out_test_no_near_dups", {}).get("macro_f1", np.nan),
                "min": r["runtime_minutes"],
            }
            for r in results
        ]
    ).groupby("Run"):
        rows.append({
            "Run": run,
            "Seeds": len(group),
            "Test accuracy (mean)": group["acc"].mean(),
            "Test accuracy (std)": group["acc"].std(ddof=0),
            "Test macro-F1 (mean)": group["f1"].mean(),
            "Test macro-F1 (std)": group["f1"].std(ddof=0),
            "Test accuracy, no near-copies (mean)": group["acc_nd"].mean(),
            "Test macro-F1, no near-copies (mean)": group["f1_nd"].mean(),
            "Test macro-F1, no near-copies (std)": group["f1_nd"].std(ddof=0),
            "Minutes per seed": group["min"].mean(),
        })
    if baseline is not None:
        ho = baseline["held_out_test"]
        nd = baseline.get("held_out_test_no_near_dups", {})
        rows.append({
            "Run": "TF-IDF + LR baseline",
            "Seeds": 1,
            "Test accuracy (mean)": ho["accuracy"],
            "Test accuracy (std)": np.nan,
            "Test macro-F1 (mean)": ho["macro_f1"],
            "Test macro-F1 (std)": np.nan,
            "Test accuracy, no near-copies (mean)": nd.get("accuracy", np.nan),
            "Test macro-F1, no near-copies (mean)": nd.get("macro_f1", np.nan),
            "Test macro-F1, no near-copies (std)": np.nan,
            "Minutes per seed": np.nan,
        })
    return (
        pd.DataFrame(rows)
        .set_index("Run")
        .sort_values("Test macro-F1 (mean)", ascending=False)
    )


def per_topic_table(results: list[dict], baseline: dict | None = None) -> pd.DataFrame:
    """Test F1 per topic: one column per run (mean over seeds), plus the baseline.

    Sorted by test support, largest topic first. Topics without test clauses are left out:
    their F1 is 0 by convention and says nothing about the model.
    """
    cols: dict[str, pd.Series] = {}
    if baseline is not None:
        cols["Baseline F1"] = pd.Series(
            {t: v["f1"] for t, v in baseline["held_out_test"]["per_label"].items()}
        )
    by_run: dict[str, list[pd.Series]] = {}
    support: dict[str, int] = {}
    for r in results:
        pl = r["held_out_test"]["per_label"]
        by_run.setdefault(r["run_name"], []).append(pd.Series({t: v["f1"] for t, v in pl.items()}))
        support.update({t: v["support"] for t, v in pl.items()})
    for run, series in by_run.items():
        cols[f"{run} F1"] = pd.concat(series, axis=1).mean(axis=1)
    if not support and baseline is not None:
        support = {t: v["support"] for t, v in baseline["held_out_test"]["per_label"].items()}
    out = pd.DataFrame(cols)
    out.insert(0, "Clauses (test)", pd.Series(support))
    out = out[out["Clauses (test)"] > 0].sort_values("Clauses (test)", ascending=False)
    out.index.name = "Topic"
    return out


def history_frame(results: list[dict]) -> pd.DataFrame:
    """Long frame of the training history: run, seed, epoch, train loss, val scores."""
    return pd.DataFrame(
        [{"Run": r["run_name"], "Seed": r["seed"], **h} for r in results for h in r["history"]]
    )
