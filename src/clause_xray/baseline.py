"""Baseline model: TF-IDF features + logistic regression.

Where this fits: the cheap, fast reference model. Every later model (fine-tuned encoder,
LLM zero-shot) has to beat it on the same contract split to be worth its cost. It trains in
seconds on a laptop CPU and is a fallback for the offline app.
"""

from __future__ import annotations

from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline


def build_pipeline(alpha: float = 0.1, seed: int = 42) -> Pipeline:
    """Return an unfitted pipeline: raw clause text in, topic label out.

    ``alpha`` is the regularization strength (alpha = 1/C). 0.1 equals the old C=10:
    fairly weak regularization, which suits a few thousand short, keyword-heavy texts.
    """
    # Typed as Any on purpose: TfidfVectorizer does not inherit TransformerMixin (it defines
    # fit_transform itself), so Pylance's sklearn stubs reject it for FeatureUnion. At runtime
    # FeatureUnion only needs fit/transform, which TfidfVectorizer has. See docs/errors-and-fixes.md.
    transformers: list[tuple[str, Any]] = [
        # Word 1-2 grams catch key terms and phrases ("Widerrufsrecht", "Eigentum vorbehalten").
        # min_df=2 drops terms seen only once (mostly names and typos); sublinear_tf dampens
        # long clauses that repeat a word many times.
        (
            "word",
            TfidfVectorizer(
                analyzer="word",
                ngram_range=(1, 2),
                min_df=2,
                sublinear_tf=True,
                lowercase=True,
            ),
        ),
        # Character 3-5 grams inside word boundaries ("char_wb"): German compounds and
        # inflections ("Gewährleistungsrechte", "Gewährleistung") share pieces, so the model
        # generalizes across word forms it has not seen whole.
        (
            "char",
            TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(3, 5),
                min_df=2,
                sublinear_tf=True,
                lowercase=True,
            ),
        ),
    ]
    features = FeatureUnion(transformers)
    # class_weight="balanced": topics range from 642 clauses (payment) to 9 (changes).
    # Without weights the model would mostly ignore the rare topics, which hurts macro-F1.
    clf = LogisticRegression(class_weight="balanced", max_iter=3000, random_state=seed)
    # scikit-learn >= 1.10 deprecates C in favour of alpha = 1/C. Colab may ship an older
    # version without alpha, so set whichever this version supports.
    if "alpha" in clf.get_params():
        clf.set_params(alpha=alpha)
    else:
        clf.set_params(C=1.0 / alpha)
    return Pipeline([("features", features), ("clf", clf)])
