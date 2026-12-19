"""Tests for the torch-free parts of finetune.py: config, data splits, weights, result tables."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from clause_xray import finetune
from clause_xray.finetune import FinetuneConfig


def frame() -> pd.DataFrame:
    # Two dev folds and a test part; "c" occurs only in test, "d" only in dev.
    return pd.DataFrame(
        {
            "id": range(8),
            "contract": [1, 1, 2, 2, 3, 3, 4, 4],
            "label": ["a", "b", "a", "d", "a", "b", "a", "c"],
            "input_text": [f"text {i}" for i in range(8)],
            "is_test": [False] * 6 + [True] * 2,
            "fold": [0, 0, 1, 1, 1, 1, -1, -1],
        }
    )


def test_run_name_is_a_safe_slug_with_optional_tag():
    assert FinetuneConfig(model_name="deepset/gbert-base").run_name == "deepset-gbert-base"
    assert FinetuneConfig(model_name="x/Y_z", tag="lr5e-5").run_name == "x-y-z-lr5e-5"


def test_split_frames_holds_out_the_val_fold_and_test():
    train, val, test = finetune.split_frames(frame(), val_fold=0)
    assert list(train["id"]) == [2, 3, 4, 5]
    assert list(val["id"]) == [0, 1]
    assert list(test["id"]) == [6, 7]


def test_split_frames_rejects_unknown_fold():
    with pytest.raises(ValueError):
        finetune.split_frames(frame(), val_fold=7)


def test_class_weights_balanced_matches_sklearn_formula():
    w = finetune.class_weight_vector(pd.Series(["a", "a", "a", "b"]), ["a", "b", "c"], "balanced")
    # n / (n_present_classes * count): 4/(2*3) and 4/(2*1); "c" is absent -> 1.
    np.testing.assert_allclose(w, [4 / 6, 2.0, 1.0])


def test_class_weights_sqrt_and_none():
    y = pd.Series(["a", "a", "a", "b"])
    np.testing.assert_allclose(
        finetune.class_weight_vector(y, ["a", "b"], "sqrt"), np.sqrt([4 / 6, 2.0])
    )
    np.testing.assert_allclose(finetune.class_weight_vector(y, ["a", "b"], None), [1.0, 1.0])
    with pytest.raises(ValueError):
        finetune.class_weight_vector(y, ["a", "b"], "inverse")


def write_run(root, run, seed, preds, labels, val_f1=0.5):
    d = root / run / f"seed{seed}"
    d.mkdir(parents=True)
    pd.DataFrame(preds, columns=["label", "pred"]).to_csv(d / "test_predictions.csv", index=False)
    # held_out_test is deliberately wrong: loading must recompute it from the predictions.
    result = {
        "run_name": run, "seed": seed, "labels": labels, "best_epoch": 2,
        "best_val_macro_f1": val_f1, "runtime_minutes": 3.0, "env": {"gpu": "T4"},
        "history": [{"epoch": 1, "val_macro_f1": 0.4}, {"epoch": 2, "val_macro_f1": val_f1}],
        "held_out_test": {"accuracy": -1.0},
    }
    (d / "result.json").write_text(json.dumps(result), encoding="utf-8")


def test_load_results_recomputes_metrics_and_tables_aggregate(tmp_path):
    labels = ["a", "b"]
    write_run(tmp_path, "m1", 1, [("a", "a"), ("b", "b")], labels)
    write_run(tmp_path, "m1", 2, [("a", "a"), ("b", "a")], labels)
    write_run(tmp_path, "m2", 1, [("a", "b"), ("b", "b")], labels)

    results = finetune.load_results(tmp_path)
    assert [(r["run_name"], r["seed"]) for r in results] == [("m1", 1), ("m1", 2), ("m2", 1)]
    assert results[0]["held_out_test"]["accuracy"] == 1.0
    assert len(finetune.load_results(tmp_path, run_name="m2")) == 1

    runs = finetune.run_table(results)
    assert runs.loc["m1", "Seeds"] == 2
    assert runs.loc["m1", "Test accuracy (mean)"] == pytest.approx(0.75)
    assert runs.index[0] == "m1"  # sorted by macro-F1, best first

    assert finetune.seed_table(results).shape[0] == 3
    assert len(finetune.history_frame(results)) == 6


def test_per_topic_table_drops_topics_without_test_clauses(tmp_path):
    write_run(tmp_path, "m1", 1, [("a", "a"), ("a", "b")], ["a", "b", "c"])
    baseline = {"held_out_test": {"per_label": {
        "a": {"f1": 0.5, "support": 2}, "b": {"f1": 0.0, "support": 0},
        "c": {"f1": 0.0, "support": 0},
    }}}
    t = finetune.per_topic_table(finetune.load_results(tmp_path), baseline)
    assert list(t.index) == ["a"]
    assert list(t.columns) == ["Clauses (test)", "Baseline F1", "m1 F1"]
