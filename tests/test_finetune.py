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


def test_add_no_near_dups_rescores_without_copied_test_clauses(tmp_path):
    # Test clause 10 copies a dev clause and is predicted right; clause 11 is new and wrong.
    # Without the copy, accuracy must drop from 0.5 to 0.
    df = pd.DataFrame({
        "id": [1, 2, 10, 11],
        "text": [
            "Der Kaufvertrag kommt mit der Annahme der Bestellung zustande.",
            "Gerichtsstand ist der Sitz des Verkäufers.",
            "Der Kaufvertrag kommt mit der Annahme der Bestellung zustande.",
            "Die Ware bleibt bis zur vollständigen Bezahlung unser Eigentum.",
        ],
        "is_test": [False, False, True, True],
    })
    d = tmp_path / "m1" / "seed1"
    d.mkdir(parents=True)
    pd.DataFrame({"id": [10, 11], "label": ["a", "b"], "pred": ["a", "a"]}).to_csv(
        d / "test_predictions.csv", index=False
    )
    (d / "result.json").write_text(json.dumps({
        "run_name": "m1", "seed": 1, "labels": ["a", "b"], "best_epoch": 1,
        "best_val_macro_f1": 0.5, "runtime_minutes": 1.0, "env": {"gpu": "T4"}, "history": [],
    }), encoding="utf-8")

    results = finetune.add_no_near_dups(finetune.load_results(tmp_path), df)
    nd = results[0]["held_out_test_no_near_dups"]
    assert results[0]["held_out_test"]["accuracy"] == 0.5
    assert nd["excluded_rows"] == 1
    assert nd["accuracy"] == 0.0

    baseline = {
        "held_out_test": {"accuracy": 0.6, "macro_f1": 0.5},
        "held_out_test_no_near_dups": {"accuracy": 0.4, "macro_f1": 0.3},
    }
    runs = finetune.run_table(results, baseline)
    assert runs.loc["m1", "Test accuracy, no near-copies (mean)"] == 0.0
    assert runs.loc["TF-IDF + LR baseline", "Test macro-F1, no near-copies (mean)"] == 0.3
    assert "Test macro-F1, no near-copies" in finetune.seed_table(results).columns


def test_predict_texts_returns_ordered_top_two_and_probabilities(tmp_path):
    # A tiny random BERT built offline: checks the plumbing (labels, order, columns), not quality.
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "die", "ware", "zahlung", "lieferung"]
    (tmp_path / "vocab.txt").write_text("\n".join(vocab), encoding="utf-8")
    transformers.BertTokenizerFast(vocab_file=str(tmp_path / "vocab.txt")).save_pretrained(tmp_path)
    labels = ["delivery", "payment", "warranty"]
    config = transformers.BertConfig(
        vocab_size=len(vocab), hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
        intermediate_size=32, max_position_embeddings=64,
        id2label=dict(enumerate(labels)), label2id={lab: i for i, lab in enumerate(labels)},
    )
    torch.manual_seed(0)
    transformers.BertForSequenceClassification(config).save_pretrained(tmp_path)

    texts = ["die ware", "zahlung", "lieferung die ware zahlung"]
    out = finetune.predict_texts(tmp_path, texts, max_length=16, batch_size=2)

    assert len(out) == len(texts)
    assert set(out["pred"]) <= set(labels) and set(out["pred_2"]) <= set(labels)
    assert (out["pred"] != out["pred_2"]).all()
    probs = out[[f"p_{lab}" for lab in labels]].to_numpy()
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, rtol=1e-5)
    assert (out["confidence"] >= out["confidence_2"]).all()
    # Same order as the input: predicting one text alone gives the same row.
    alone = finetune.predict_texts(tmp_path, texts[2:], max_length=16)
    np.testing.assert_allclose(alone["confidence"].iloc[0], out["confidence"].iloc[2], rtol=1e-5)
