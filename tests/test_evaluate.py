import logging

import numpy as np
import pandas as pd
import pytest

from clause_xray.evaluate import classification_metrics, near_duplicate_mask

LABELS = ["a", "b", "changes"]


def test_macro_f1_leaves_out_labels_without_support(caplog):
    # 'changes' never occurs in y_true: its F1 is 0 by convention and must not be averaged in.
    y_true = ["a", "a", "b", "b"]
    y_pred = ["a", "a", "b", "a"]
    with caplog.at_level(logging.WARNING, logger="clause_xray.evaluate"):
        m = classification_metrics(y_true, y_pred, LABELS)

    f1_a, f1_b = 2 * 2 / (2 * 2 + 1), 2 * 1 / (2 * 1 + 1)  # 2TP/(2TP+FP+FN)
    assert m["macro_f1"] == pytest.approx((f1_a + f1_b) / 2)
    assert m["macro_f1_excluded_labels"] == ["changes"]
    # Per-label output stays complete, including the label without support.
    assert set(m["per_label"]) == set(LABELS)
    assert m["per_label"]["changes"]["support"] == 0
    assert "changes" in caplog.text


def test_macro_f1_counts_present_label_that_is_never_predicted():
    # 'b' occurs but is never predicted: F1 0, and it *does* count (the model is blind on it).
    m = classification_metrics(["a", "b"], ["a", "a"], ["a", "b"])
    assert m["macro_f1"] == pytest.approx((2 / 3 + 0) / 2)
    assert m["macro_f1_excluded_labels"] == []


def test_wrong_predictions_of_absent_label_still_cost_score():
    # Predicting the absent label 'changes' is an error: it lowers recall of the true label.
    m = classification_metrics(["a", "a"], ["a", "changes"], LABELS)
    assert m["per_label"]["a"]["recall"] == pytest.approx(0.5)
    assert m["per_label"]["changes"]["precision"] == 0
    assert m["macro_f1"] == pytest.approx(2 / 3)  # only 'a' is present


def test_warning_can_be_silenced_for_cv_folds(caplog):
    with caplog.at_level(logging.WARNING, logger="clause_xray.evaluate"):
        classification_metrics(["a"], ["a"], LABELS, warn_excluded=False)
    assert caplog.text == ""


def test_empty_input_raises():
    with pytest.raises(ValueError, match="no rows"):
        classification_metrics([], [], LABELS)


def test_near_duplicate_mask():
    train = pd.Series(
        [
            "§ 3 Der Kaufpreis ist sofort nach Erhalt der Rechnung ohne Abzug zur Zahlung fällig.",
            "Die Lieferung erfolgt innerhalb von 5 Werktagen an die angegebene Lieferadresse.",
            "",  # empty text: never a near-duplicate of anything
        ]
    )
    test = pd.Series(
        [
            # exact copy
            "§ 3 Der Kaufpreis ist sofort nach Erhalt der Rechnung ohne Abzug zur Zahlung fällig.",
            # renumbered copy with different punctuation and case: dedup_key makes it equal
            "(7) der Kaufpreis ist sofort nach Erhalt der Rechnung ohne Abzug zur Zahlung fällig",
            # unrelated clause
            "Sie haben das Recht, binnen vierzehn Tagen ohne Angabe von Gründen diesen Vertrag zu widerrufen.",
            # empty text
            "",
        ]
    )
    mask = near_duplicate_mask(test, train)
    assert isinstance(mask, np.ndarray) and mask.dtype == bool
    assert mask.tolist() == [True, True, False, False]


def test_near_duplicate_threshold_is_applied():
    a = "Die Lieferung erfolgt innerhalb von 5 Werktagen an die angegebene Lieferadresse."
    b = "Die Lieferung erfolgt innerhalb von 3 bis 7 Werktagen per Spedition an die Adresse."
    # Similar wording, but well below 0.99 similarity; above a lax threshold.
    assert near_duplicate_mask([b], [a], min_similarity=0.99).tolist() == [False]
    assert near_duplicate_mask([b], [a], min_similarity=0.3).tolist() == [True]


def test_near_duplicate_mask_without_reference():
    assert near_duplicate_mask(["x y z"], []).tolist() == [False]
