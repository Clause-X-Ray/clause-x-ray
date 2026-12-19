"""Metrics shared by every model (baseline, fine-tuned encoders, LLM zero-shot).

One function for all models, so numbers in the write-up are computed the same way.
Macro-F1 is the headline metric: it weights every topic equally, so a model that is good on
"payment" but blind on rare topics like "age" is not rewarded. Accuracy is reported too, but it
is dominated by the 4-5 large topics.

Two rules keep the held-out number honest:
- Macro-F1 averages only over topics that occur in the evaluated rows
  (:func:`classification_metrics`). A topic with no clause there has F1 = 0 by convention,
  which says nothing about the model (``changes`` has no clause in the test contracts).
- Shops copy legal templates, so some test clauses have a near-copy in the training
  contracts even under a contract split. :func:`near_duplicate_mask` finds them, so the test
  score can also be reported without them (memorization vs generalization).
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.neighbors import NearestNeighbors

from clause_xray.clean import dedup_key

log = logging.getLogger(__name__)

# Near-duplicate definition, the same as notebook 01 section 7 so the numbers compare:
# cosine similarity >= 0.9 between character 3-5-gram TF-IDF vectors of clean.dedup_key(text).
NEAR_DUP_SIMILARITY = 0.9


def classification_metrics(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    labels: Sequence[str],
    warn_excluded: bool = True,
) -> dict:
    """Accuracy, macro-F1 and per-label precision/recall/F1/support.

    ``y_true``/``y_pred`` are ArrayLike (lists, numpy arrays, pandas Series all work), the same
    as scikit-learn accepts. ``Sequence[str]`` was too narrow: numpy arrays are not Sequences.

    ``per_label`` covers every label in ``labels``, also those with no support: a label that
    does not occur can still be predicted, and those wrong predictions show up as lower
    recall of the true labels (and as precision 0 of the absent label).

    ``macro_f1`` is the mean F1 over labels with support > 0 in ``y_true`` only. Labels left
    out are listed in ``macro_f1_excluded_labels``. A warning names them when
    ``warn_excluded`` is True; cross-validation folds pass False because rare topics missing
    from a single fold is expected there (logged at DEBUG instead).

    Raises ``ValueError`` on empty input (e.g. a subset with every row filtered out): there is
    nothing to score, and a silent NaN would end up in the report.
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if len(y_true) == 0:
        raise ValueError("classification_metrics got no rows to evaluate")
    labels = list(labels)
    p, r, f, s = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    present = s > 0
    excluded = [lab for lab, ok in zip(labels, present) if not ok]
    if excluded:
        log.log(
            logging.WARNING if warn_excluded else logging.DEBUG,
            "Macro-F1 leaves out %d topic(s) with no clause in the evaluated rows: %s",
            len(excluded),
            ", ".join(excluded),
        )
    return {
        "n": len(y_true),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        # NaN only if no row's true label is in ``labels`` (a caller bug, not a real case).
        "macro_f1": float(np.mean(f[present])) if present.any() else float("nan"),
        "macro_f1_excluded_labels": excluded,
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


def near_duplicate_mask(
    query_texts: Sequence[str] | ArrayLike,
    reference_texts: Sequence[str] | ArrayLike,
    min_similarity: float = NEAR_DUP_SIMILARITY,
) -> np.ndarray:
    """For each query text, whether a near-copy of it exists among the reference texts.

    Used with query = held-out test clauses, reference = dev (training) clauses. Texts are
    compared by :func:`clean.dedup_key` (lowercased, placeholders masked, leading numbering and
    punctuation removed, so a renumbered template copy still matches) as character 3-5-gram
    TF-IDF vectors (``char_wb``); a pair is a near-duplicate at cosine similarity
    >= ``min_similarity``. This is the definition of notebook 01 section 7: the vectorizer is
    fitted on query + reference together (the notebook fits on the whole corpus, i.e. dev +
    test), and the radius search is the same.

    One deliberate difference: a text whose dedup key is empty (no words) is never a
    near-duplicate. The notebook replaced empty keys by a placeholder symbol, so all empty
    texts matched each other; that is an artefact, not a copied clause. On AGB-DE no test
    clause has an empty key, so the counts are the same.

    Returns a boolean numpy array aligned with ``query_texts``.
    """
    q_keys = [dedup_key(t) for t in query_texts]
    r_keys = [dedup_key(t) for t in reference_texts]
    mask = np.zeros(len(q_keys), dtype=bool)
    q_idx = [i for i, k in enumerate(q_keys) if k]
    r_keep = [k for k in r_keys if k]
    if not q_idx or not r_keep:
        return mask

    q_keep = [q_keys[i] for i in q_idx]
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1)
    vec.fit(q_keep + r_keep)
    # Brute-force cosine search: a few thousand sparse rows, fast and exact.
    nn = NearestNeighbors(metric="cosine", algorithm="brute").fit(vec.transform(r_keep))
    # Cosine distance = 1 - similarity, so similarity >= 0.9 is distance <= 0.1 (the radius
    # the notebook uses; radius_neighbors includes points at exactly the radius). round()
    # turns 1.0 - 0.9 = 0.09999999999999998 back into 0.1.
    dist, _ = nn.radius_neighbors(vec.transform(q_keep), radius=round(1.0 - min_similarity, 12))
    mask[q_idx] = [len(d) > 0 for d in dist]
    return mask
