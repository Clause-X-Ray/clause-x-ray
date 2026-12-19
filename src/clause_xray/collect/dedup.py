"""Template detection across collected documents and overlap with AGB-DE.

Where this fits: after collection, :mod:`pipeline` calls :func:`cross_document_copies` and
:func:`template_clusters` on all collected clauses, and :func:`evaluate.near_duplicate_mask`
against AGB-DE (all clauses, and test clauses only).

Why: many shops use generator templates (Händlerbund, Trusted Shops, IT-Recht Kanzlei,
eRecht24, Shopify defaults) and the statutory model withdrawal notice. Fifty copies of one
template add little diversity, so we measure how much of each document is template text and
group documents that share most of their clauses. Clauses copied from an AGB-DE *test*
contract must never be trained on: the test set is the only gold standard.

The near-duplicate definition is the project's one (:mod:`clause_xray.evaluate`):
:func:`clean.dedup_key`, character 3-5-gram TF-IDF (``char_wb``), cosine similarity >= 0.9.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

from clause_xray.clean import dedup_key
from clause_xray.evaluate import NEAR_DUP_SIMILARITY

# Two documents are one template cluster when at least this share of the smaller
# document's clauses has a near-copy in the other. 0.5, not lower: nearly every shop
# carries the statutory withdrawal notice (~10 paragraphs), which alone must not merge
# two otherwise independent AGB.
CLUSTER_MIN_SHARED = 0.5
# A document is "mostly template" when more than this share of its clauses has a near-copy
# in another collected document or in AGB-DE.
MOSTLY_TEMPLATE = 0.5


def near_copy_neighbours(
    texts: Sequence[str], min_similarity: float = NEAR_DUP_SIMILARITY
) -> list[np.ndarray]:
    """For each text, the indices of the *other* texts that are near-copies of it.

    Same definition as :func:`evaluate.near_duplicate_mask`, but within one collection
    (every text against every other), which needs the neighbour indices, not just a flag.
    Texts with an empty dedup key have no neighbours.
    """
    keys = [dedup_key(t) for t in texts]
    idx = [i for i, k in enumerate(keys) if k]
    out = [np.array([], dtype=int) for _ in keys]
    if len(idx) < 2:
        return out
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1)
    x = vec.fit_transform([keys[i] for i in idx])
    nn = NearestNeighbors(metric="cosine", algorithm="brute").fit(x)
    _, nbrs = nn.radius_neighbors(x, radius=round(1.0 - min_similarity, 12))
    idx_arr = np.array(idx)
    for pos, nb in enumerate(nbrs):
        me = idx[pos]
        out[me] = np.array([j for j in idx_arr[nb] if j != me], dtype=int)
    return out


def cross_document_copies(
    texts: Sequence[str],
    doc_ids: Sequence[str],
    min_similarity: float = NEAR_DUP_SIMILARITY,
) -> tuple[np.ndarray, dict[tuple[str, str], int]]:
    """Which clauses have a near-copy in a *different* document, and how many per doc pair.

    Returns ``(mask, shared)``: ``mask[i]`` is True if clause i has a near-copy in another
    document; ``shared[(a, b)]`` is the number of clauses of document ``a`` that have a
    near-copy in document ``b``. Copies inside the same document (repeated paragraphs) do
    not count: they say nothing about templates.
    """
    doc_ids = list(doc_ids)
    nbrs = near_copy_neighbours(texts, min_similarity)
    mask = np.zeros(len(doc_ids), dtype=bool)
    shared: dict[tuple[str, str], int] = {}
    for i, nb in enumerate(nbrs):
        others = {doc_ids[j] for j in nb} - {doc_ids[i]}
        mask[i] = bool(others)
        for d in others:
            shared[(doc_ids[i], d)] = shared.get((doc_ids[i], d), 0) + 1
    return mask, shared


def template_clusters(
    clause_counts: dict[str, int],
    shared: dict[tuple[str, str], int],
    min_shared: float = CLUSTER_MIN_SHARED,
) -> dict[str, int]:
    """Group documents into template clusters (connected components); returns doc -> cluster id.

    Documents ``a`` and ``b`` are linked when ``shared`` clauses make up at least
    ``min_shared`` of the smaller document. Cluster ids are numbered by size (largest
    cluster 0), singletons last, so the id is readable in a table.
    """
    parent = {d: d for d in clause_counts}

    def root(d: str) -> str:
        while parent[d] != d:
            parent[d] = parent[parent[d]]
            d = parent[d]
        return d

    for (a, b), n in shared.items():
        if a not in parent or b not in parent:
            continue
        n_ab = max(n, shared.get((b, a), 0))
        if n_ab >= min_shared * max(1, min(clause_counts[a], clause_counts[b])):
            parent[root(a)] = root(b)

    groups: dict[str, list[str]] = {}
    for d in clause_counts:
        groups.setdefault(root(d), []).append(d)
    ordered = sorted(groups.values(), key=lambda g: (-len(g), min(g)))
    return {d: cid for cid, g in enumerate(ordered) for d in g}


def document_template_table(
    clauses: pd.DataFrame, doc_col: str = "doc_id"
) -> pd.DataFrame:
    """Per document: clauses, share copied from other collected docs / AGB-DE, template flag.

    Expects the boolean columns ``copy_in_collected`` and ``copy_in_agbde`` on ``clauses``.
    """
    g = clauses.assign(
        any_copy=clauses["copy_in_collected"] | clauses["copy_in_agbde"]
    ).groupby(doc_col)
    t = pd.DataFrame(
        {
            "clauses": g.size(),
            "share_copy_collected": g["copy_in_collected"].mean(),
            "share_copy_agbde": g["copy_in_agbde"].mean(),
            "share_template": g["any_copy"].mean(),
        }
    )
    t["mostly_template"] = t["share_template"] > MOSTLY_TEMPLATE
    return t
