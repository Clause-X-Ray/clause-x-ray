"""Metrics shared by every model (baseline, fine-tuned encoders, LLM zero-shot).

One function for all models, so numbers in the write-up are computed the same way.
Macro-F1 is the headline metric: it weights every topic equally, so a model that is good on
"payment" but blind on rare topics like "age" is not rewarded. Accuracy is reported too, but it
is dominated by the 4-5 large topics.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support


def classification_metrics(
    y_true: ArrayLike, y_pred: ArrayLike, labels: Sequence[str]
) -> dict:
    """Accuracy, macro-F1 over ``labels`` and per-label precision/recall/F1/support.

    ``y_true``/``y_pred`` are ArrayLike (lists, numpy arrays, pandas Series all work), the same
    as scikit-learn accepts. ``Sequence[str]`` was too narrow: numpy arrays are not Sequences.
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    labels = list(labels)
    p, r, f, s = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    return {
        "n": len(y_true),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(
            f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
        ),
        "per_label": {
            lab: {
                "precision": float(p[i]),
                "recall": float(r[i]),
                "f1": float(f[i]),
                "support": int(s[i]),
            }
            for i, lab in enumerate(labels)
        },
    }
