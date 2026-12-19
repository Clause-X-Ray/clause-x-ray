"""Milestone 1 experiment: the TF-IDF baseline evaluated three ways.

Where this fits: data.py loads the corpus, splits.py assigns every contract to the held-out
test set or one of 5 cross-validation folds, clean.py cleans it, baseline.py defines the
model. This module runs the evaluation and writes ``reports/<name>.{json,md}``.

Data variants (:data:`REPORT_NAMES`, :func:`baseline_variant`): the main run uses the
cleaned data (``reports/baseline.*``); ``raw`` and ``cleaned, no vote`` exist only to
measure what cleaning gains. :func:`baseline_variant` loads saved results or trains and
saves them; the CLI and ``notebooks/02_cleaning_effect.ipynb`` both use it.

The three evaluations:
1. Contract-split CV: the honest number. Folds come from the committed split file, so no
   contract has clauses on both sides.
2. Random-split CV: same model and data, but folds built from shuffled clauses, as the
   upstream repo does. The gap to (1) shows how much a random split overstates quality.
3. Held-out test: train on all dev contracts once, score on the untouched test contracts.
   This is the number to compare later models on (fine-tuned encoders, LLM zero-shot).
   It is reported twice: on all test clauses, and without the test clauses that have a
   near-copy in the dev contracts (``held_out_test_no_near_dups``). Shops copy templates, so
   ~19% of test clauses are near-copies of training clauses that the contract split cannot
   separate; the second number shows how well the model does on text it has not seen.

Macro-F1 everywhere averages only over topics present in the evaluated rows (see
:func:`evaluate.classification_metrics`).
"""

from __future__ import annotations

import json
import logging
import platform
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import StratifiedKFold

from clause_xray import clean, data, splits
from clause_xray.baseline import build_pipeline
from clause_xray.data import REPO_ROOT
from clause_xray.evaluate import (
    NEAR_DUP_SIMILARITY,
    classification_metrics,
    near_duplicate_mask,
)
from clause_xray.log import step

log = logging.getLogger(__name__)

REPORTS_DIR = REPO_ROOT / "reports"  # committed: results are part of the write-up
MODELS_DIR = REPO_ROOT / "models"  # gitignored: models are rebuilt, not versioned


def _leak_rate(train_texts: pd.Series, val_texts: pd.Series) -> float:
    """Share of validation clauses whose exact text also appears in the training fold.

    Shops copy AGB templates, so identical clauses occur in different contracts. A model can
    "memorize" these, which inflates scores. Measuring the overlap makes the effect visible.
    """
    seen = set(train_texts)
    return float(val_texts.isin(seen).mean())


def _cross_validate(
    dev: pd.DataFrame, folds: np.ndarray, labels: list[str], seed: int
) -> dict:
    """Train one model per fold and score the predictions on the left-out fold.

    Scores are computed once on the pooled out-of-fold predictions (every dev clause is
    predicted exactly once, by a model that did not see it). Averaging per-fold macro-F1
    instead would be noisy: rare topics (e.g. ``changes``, 9 clauses) are missing from some
    folds entirely. Per-fold scores are still kept to show the spread between folds; each
    fold's macro-F1 follows the same rule as the pooled one and averages only over the topics
    present in that fold's validation rows, so a missing rare topic does not count as F1 = 0.
    """
    oof = np.empty(
        len(dev), dtype=object
    )  # out-of-fold prediction for every dev clause
    fold_scores, leak = [], []
    ks = sorted(set(folds))
    for k in ks:
        tr, va = folds != k, folds == k
        t0 = time.perf_counter()
        model = build_pipeline(seed=seed).fit(dev["input_text"][tr], dev["label"][tr])
        oof[va] = model.predict(dev["input_text"][va])
        # warn_excluded=False: rare topics missing from one fold are expected (DEBUG below).
        m = classification_metrics(dev["label"][va], oof[va], labels, warn_excluded=False)
        fold_scores.append(m["macro_f1"])
        leak.append(_leak_rate(dev["input_text"][tr], dev["input_text"][va]))
        missing = sorted(set(labels) - set(dev["label"][va]))
        log.info(
            "  fold %d/%d  train=%4d val=%4d  acc=%.3f macro_f1=%.3f  text_leak=%5.1f%%  (%.1fs)",
            k + 1,
            len(ks),
            tr.sum(),
            va.sum(),
            m["accuracy"],
            m["macro_f1"],
            100 * leak[-1],
            time.perf_counter() - t0,
        )
        if missing:
            # Expected for rare topics; it is why we pool predictions (see docstring).
            log.debug(
                "  fold %d has no validation clauses for (left out of its macro-F1): %s",
                k + 1,
                ", ".join(missing),
            )
    metrics = classification_metrics(dev["label"], oof, labels)
    metrics["fold_macro_f1"] = fold_scores
    metrics["fold_macro_f1_std"] = float(np.std(fold_scores))
    metrics["exact_text_leak_rate"] = float(np.mean(leak))
    return metrics


def run_baseline(df: pd.DataFrame, seed: int = 42, save_model: bool = True) -> dict:
    """Run all three evaluations. ``df`` must have ``is_test`` and ``fold`` (splits.attach_splits).

    ``save_model=False`` skips writing the final model (used for the raw-data comparison run).
    """
    # Per-label scores cover every topic in the corpus. Macro-F1 averages over the topics that
    # occur in the evaluated rows: a topic that occurs but is never predicted still counts as
    # F1 = 0, while a topic with no clause there (e.g. 'changes' in test) is left out.
    labels = sorted(df["label"].unique())
    dev = df[~df["is_test"]].reset_index(drop=True)
    test = df[df["is_test"]].reset_index(drop=True)
    log.info(
        "Dev: %d clauses / %d contracts. Test: %d clauses / %d contracts. %d labels.",
        len(dev),
        dev["contract"].nunique(),
        len(test),
        test["contract"].nunique(),
        len(labels),
    )

    t0 = time.perf_counter()
    with step("Cross-validation, contract split"):
        contract_cv = _cross_validate(dev, dev["fold"].to_numpy(), labels, seed)

    # Random clause folds with the same number of folds, stratified by label so the only
    # difference from the contract split is that contracts are cut apart.
    skf = StratifiedKFold(
        n_splits=int(dev["fold"].nunique()), shuffle=True, random_state=seed
    )
    random_folds = np.empty(len(dev), dtype=int)
    for k, (_, va) in enumerate(skf.split(dev, dev["label"])):
        random_folds[va] = k
    with step("Cross-validation, random clause split (for the leakage comparison)"):
        random_cv = _cross_validate(dev, random_folds, labels, seed)

    with step("Final fit on all dev contracts, evaluate on held-out test"):
        final = build_pipeline(seed=seed).fit(dev["input_text"], dev["label"])
        test_pred = final.predict(test["input_text"])
        # Warns about topics without test clauses (left out of macro-F1; report shows n/a).
        held_out = classification_metrics(test["label"], test_pred, labels)
        held_out["exact_text_leak_rate"] = _leak_rate(
            dev["input_text"], test["input_text"]
        )

    with step("Held-out test without near-copies of dev clauses"):
        # Same model, same predictions, scored on a subset: no retraining. Compared on the
        # clause text (not title + text): the question is whether the clause was copied.
        near_dup = near_duplicate_mask(test["text"], dev["text"])
        keep = ~near_dup
        held_out_clean = classification_metrics(
            test["label"][keep], test_pred[keep], labels
        )
        held_out_clean["exact_text_leak_rate"] = _leak_rate(
            dev["input_text"], test["input_text"][keep]
        )
        held_out_clean["excluded_rows"] = int(near_dup.sum())
        held_out_clean["excluded_share"] = float(near_dup.mean())
        held_out_clean["near_dup_min_similarity"] = NEAR_DUP_SIMILARITY
        log.info(
            "  %d of %d test clauses (%.1f%%) have a near-copy in dev (similarity >= %.2f) "
            "and are left out: acc %.3f -> %.3f, macro-F1 %.3f -> %.3f",
            near_dup.sum(),
            len(test),
            100 * near_dup.mean(),
            NEAR_DUP_SIMILARITY,
            held_out["accuracy"],
            held_out_clean["accuracy"],
            held_out["macro_f1"],
            held_out_clean["macro_f1"],
        )
        if near_dup.mean() > 0.3:
            log.warning(
                "Over 30% of test clauses are near-copies of dev clauses; the split may be leaky"
            )
    elapsed = time.perf_counter() - t0

    # Keep the final model: the CLI analyzer (milestone 4) can use it before the encoder exists.
    if save_model:
        MODELS_DIR.mkdir(exist_ok=True)
        model_path = MODELS_DIR / "baseline_tfidf_lr.joblib"
        joblib.dump(final, model_path)
        log.info(
            "Saved model to %s (%.1f MB)", model_path, model_path.stat().st_size / 1e6
        )

    weakest = sorted(contract_cv["per_label"].items(), key=lambda kv: kv[1]["f1"])[:5]
    log.info(
        "Weakest topics (contract CV F1): %s",
        ", ".join(f"{k} {v['f1']:.2f} (n={v['support']})" for k, v in weakest),
    )

    return {
        "model": "tfidf(word 1-2 + char_wb 3-5) + logistic regression (class_weight=balanced, alpha=0.1 i.e. C=10)",
        "label": "first topic (single-label)",
        "data": {
            "n_clauses": len(df),
            "n_contracts": int(df["contract"].nunique()),
            "dev": {"clauses": len(dev), "contracts": int(dev["contract"].nunique())},
            "test": {
                "clauses": len(test),
                "contracts": int(test["contract"].nunique()),
            },
        },
        "random_split_cv": random_cv,
        "contract_split_cv": contract_cv,
        "held_out_test": held_out,
        "held_out_test_no_near_dups": held_out_clean,
        "runtime_seconds": round(elapsed, 1),
        "env": {
            "python": platform.python_version(),
            "sklearn": sklearn.__version__,
            "cpu": platform.processor(),
        },
        "seed": seed,
    }


def _md_report(r: dict) -> str:
    """Render the result dict as a Markdown report for humans (the JSON is for code)."""
    rc, cc, ho = r["random_split_cv"], r["contract_split_cv"], r["held_out_test"]
    hn = r["held_out_test_no_near_dups"]
    d = r["data"]

    def excluded_note(m: dict) -> str:
        # Name the topics left out of macro-F1, so a reader knows what the average covers.
        ex = m.get("macro_f1_excluded_labels") or []
        return ", ".join(f"`{t}`" for t in ex) if ex else "none"

    lines = [
        "# Baseline: TF-IDF + logistic regression",
        "",
        f"Model: {r['model']}. Label: {r['label']}.",
        "",
        f"Cleaning: {r.get('cleaning', 'none (raw CSV)')}.",
        "",
        (
            f"Data: {d['n_clauses']} clauses from {d['n_contracts']} contracts. "
            f"Dev (cross-validation): {d['dev']['clauses']} clauses / {d['dev']['contracts']} contracts. "
            f"Held-out test: {d['test']['clauses']} clauses / {d['test']['contracts']} contracts."
        ),
        "",
        "## Random clause split vs contract split",
        "",
        (
            "Same model, same dev data, 5-fold cross-validation; only the way folds are built differs. "
            "Scores are computed on pooled out-of-fold predictions. "
            '"Exact-text leak" is the share of validation clauses whose text appears word for word '
            "in the training folds. "
            "Macro-F1 averages over the topics that have at least one clause in the evaluated rows "
            "(in each fold for the fold std); a topic with no clause there would count as F1 = 0 "
            "without saying anything about the model."
        ),
        "",
        "| Evaluation | Clauses | Accuracy | Macro-F1 | Fold macro-F1 std | Exact-text leak |",
        "|---|---|---|---|---|---|",
        f"| Random clause split (CV) | {rc['n']} | {rc['accuracy']:.3f} | {rc['macro_f1']:.3f} | {rc['fold_macro_f1_std']:.3f} | {rc['exact_text_leak_rate']:.1%} |",
        f"| Contract split (CV) | {cc['n']} | {cc['accuracy']:.3f} | {cc['macro_f1']:.3f} | {cc['fold_macro_f1_std']:.3f} | {cc['exact_text_leak_rate']:.1%} |",
        f"| Contract split (held-out test) | {ho['n']} | {ho['accuracy']:.3f} | {ho['macro_f1']:.3f} | | {ho['exact_text_leak_rate']:.1%} |",
        f"| Held-out test without near-copies of dev | {hn['n']} | {hn['accuracy']:.3f} | {hn['macro_f1']:.3f} | | {hn['exact_text_leak_rate']:.1%} |",
        "",
        (f"Topics left out of held-out macro-F1 (no test clause): {excluded_note(ho)}. "
        f"Without near-copies: {excluded_note(hn)}."),
        "",
        "## Held-out test without near-copies of training clauses",
        "",
        (
            "Shops copy legal templates, so some test clauses have a near-copy in the dev "
            "(training) contracts even though no contract is on both sides. "
            f"{hn['excluded_rows']} of {ho['n']} test clauses ({hn['excluded_share']:.1%}) have one "
            f"(cosine similarity >= {hn['near_dup_min_similarity']} of character 3-5-gram TF-IDF "
            "on `clean.dedup_key(text)`, the definition of notebook 01 section 7). "
            "The second held-out row scores the same model's predictions without them: "
            "the gap to the first row is the part of the test score that comes from "
            "recognizing copied templates."
        ),
        "",
        "## Per-topic F1 (contract split)",
        "",
        "Sorted by support in the dev set.",
        "",
        ("| Topic | Support (dev) | F1 (CV) | Precision (CV) | Recall (CV) | F1 (test) | Support (test) "
        "| F1 (test, no near-copies) | Support (test, no near-copies) | F1 random split (CV) |"),
        "|---|---|---|---|---|---|---|---|---|---|",
    ]

    def f1_or_na(m: dict) -> str:
        # No support: F1 is undefined there (and left out of macro-F1), so show n/a, not 0.
        return f"{m['f1']:.2f}" if m["support"] else "n/a"

    for lab, m in sorted(cc["per_label"].items(), key=lambda kv: -kv[1]["support"]):
        t, tn = ho["per_label"][lab], hn["per_label"][lab]
        lines.append(
            f"| {lab} | {m['support']} | {m['f1']:.2f} | {m['precision']:.2f} | {m['recall']:.2f} "
            f"| {f1_or_na(t)} | {t['support']} | {f1_or_na(tn)} | {tn['support']} "
            f"| {rc['per_label'][lab]['f1']:.2f} |"
        )
    lines += [
        "",
        (
            f"Runtime: {r['runtime_seconds']} s for all fits on {r['env']['cpu'] or 'local CPU'} "
            f"(Python {r['env']['python']}, scikit-learn {r['env']['sklearn']})."
        ),
        "",
    ]
    return "\n".join(lines)


def write_reports(r: dict, name: str = "baseline") -> tuple[Path, Path]:
    REPORTS_DIR.mkdir(exist_ok=True)
    jp, mp = REPORTS_DIR / f"{name}.json", REPORTS_DIR / f"{name}.md"
    jp.write_text(json.dumps(r, indent=2) + "\n", encoding="utf-8")
    mp.write_text(_md_report(r), encoding="utf-8")
    return jp, mp


# ---------------------------------------------------------------------------
# Raw vs cleaned comparison
# ---------------------------------------------------------------------------

# Report names under reports/: the cleaned run is the main baseline. The other two exist
# only to measure what cleaning gains: raw data, and cleaned data without the majority
# vote (step 5), which separates the label-noise effect from the text fixes.
REPORT_NAMES = {
    "raw": "baseline_raw",
    "cleaned, no vote": "baseline_no_vote",
    "cleaned": "baseline",
}


def baseline_variant(variant: str, rerun: bool = False) -> dict:
    """Return the baseline results for ``variant`` (a key of :data:`REPORT_NAMES`).

    Loads ``reports/<name>.json`` if it exists (fast: lets the notebook just display
    saved results); otherwise, or with ``rerun=True``, trains and evaluates the baseline
    (a few minutes on the laptop CPU) and writes the JSON and Markdown reports.

    A saved report from an older version of the code (without every evaluation in
    :data:`_EVALS` or without the current macro-F1 rule) is not reused: it is retrained,
    so tables never mix metric definitions.

    Only the cleaned run saves its model, so ``models/`` always holds the model trained
    on cleaned data. The data is attached to the split *before* cleaning because the
    label-noise step lets only dev rows vote.
    """
    if variant not in REPORT_NAMES:
        raise ValueError(f"variant must be one of {list(REPORT_NAMES)}, got {variant!r}")
    name = REPORT_NAMES[variant]
    path = REPORTS_DIR / f"{name}.json"
    if path.exists() and not rerun:
        saved = load_report(name)
        if _is_current(saved):
            log.info("Loading saved %s results from %s", variant, path)
            return saved
        log.warning(
            "Saved %s results in %s use an older metric format; retraining", variant, path
        )

    log.info("Running the baseline on %s data (writes %s)", variant, path)
    with step("Load data and split"):
        df = splits.attach_splits(data.load(data.download()), splits.load_splits())
    if variant != "raw":
        with step("Clean data"):
            df = clean.clean_corpus(df, majority_vote=variant == "cleaned")
    r = run_baseline(df, save_model=variant == "cleaned")
    r["cleaning"] = {
        "raw": "none (raw CSV)",
        "cleaned, no vote": "clean.clean_corpus without step 5 (6 steps)",
        "cleaned": "clean.clean_corpus (7 steps)",
    }[variant]
    jp, mp = write_reports(r, name=name)
    log.info("Wrote %s and %s", jp, mp)
    return r


_EVALS = {
    "random_split_cv": "Random clause split (CV)",
    "contract_split_cv": "Contract split (CV)",
    "held_out_test": "Held-out test contracts",
    "held_out_test_no_near_dups": "Held-out test, without near-copies of dev",
}


def _is_current(r: dict) -> bool:
    # Reports written before the macro-F1 rule (topics present only) lack
    # 'macro_f1_excluded_labels'; reports before the near-copy evaluation lack its key.
    return all(k in r and "macro_f1_excluded_labels" in r[k] for k in _EVALS)


def load_report(name: str) -> dict:
    """Read ``reports/<name>.json`` as written by :func:`write_reports`."""
    return json.loads((REPORTS_DIR / f"{name}.json").read_text(encoding="utf-8"))


def cleaning_comparison(
    raw: dict, cleaned: dict
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare two baseline reports (raw data vs cleaned data).

    Returns ``(summary, per_topic)``:
    - ``summary``: one row per evaluation, with clauses, accuracy and macro-F1 for raw and
      cleaned, and the change. Scores in %. Macro-F1 is the report's own (topics present
      in the evaluated rows only, see :func:`evaluate.classification_metrics`).
    - ``per_topic``: held-out test F1 per topic for raw and cleaned, the change and the
      test support, sorted by change (biggest gain first).
    """
    rows = []
    for key, name in _EVALS.items():
        a, b = raw[key], cleaned[key]
        rows.append(
            {
                "Evaluation": name,
                "Clauses (raw)": a["n"],
                "Clauses (cleaned)": b["n"],
                "Accuracy raw (%)": 100 * a["accuracy"],
                "Accuracy cleaned (%)": 100 * b["accuracy"],
                "Accuracy change (pts)": 100 * (b["accuracy"] - a["accuracy"]),
                "Macro-F1 raw (%)": 100 * a["macro_f1"],
                "Macro-F1 cleaned (%)": 100 * b["macro_f1"],
                "Macro-F1 change (pts)": 100 * (b["macro_f1"] - a["macro_f1"]),
            }
        )
    summary = pd.DataFrame(rows).set_index("Evaluation")

    a, b = raw["held_out_test"]["per_label"], cleaned["held_out_test"]["per_label"]
    per_topic = pd.DataFrame(
        {
            "Clauses in test": {t: b[t]["support"] for t in b},
            "Test F1 raw (%)": {t: 100 * a[t]["f1"] for t in a},
            "Test F1 cleaned (%)": {t: 100 * b[t]["f1"] for t in b},
        }
    )
    per_topic = per_topic[per_topic["Clauses in test"] > 0]
    per_topic["Change (pts)"] = (
        per_topic["Test F1 cleaned (%)"] - per_topic["Test F1 raw (%)"]
    )
    per_topic.index.name = "Topic"
    per_topic = per_topic.sort_values("Change (pts)", ascending=False)
    return summary.round(1), per_topic.round(1)


def scores_by_variant(results: dict[str, dict]) -> pd.DataFrame:
    """Accuracy and macro-F1 (in %) for each evaluation (rows) and variant (columns).

    ``results`` maps a variant name to its report, in the order the columns should have.
    """
    rows = {}
    for key, name in _EVALS.items():
        for metric, label in (("accuracy", "Accuracy"), ("macro_f1", "Macro-F1")):
            rows[(name, label)] = {v: 100 * r[key][metric] for v, r in results.items()}
    out = pd.DataFrame(rows).T
    out.index.names = ["Evaluation", "Metric"]
    return out.round(1)
