"""Turn collected clauses into a training-ready set, and report the data quality.

Where this fits: after ``clause-xray collect`` has written ``data/collected/clauses.csv``
(with the overlap flags ``near_copy_of_test``, ``copy_in_agbde``, ``copy_in_collected`` from
:mod:`pipeline`), ``clause-xray collect-filter`` calls :func:`filter_clauses`. It gives every
clause one ``drop_reason`` (or none) and writes ``data/collected/clauses_filtered.csv``.
Nothing here labels clauses; it only decides which rows are worth labelling and training on.

Each clause gets the *first* reason that applies, in the order of :data:`REASONS`, so the
step table adds up to the number of collected clauses. The order is deliberate:

1. Test leakage goes first and always: the test set is the only gold standard and must never
   leak into training, whatever else is wrong with the row. Three rules, strictest first:
   near-copies of AGB-DE test clauses (similarity >= 0.9); every clause of a document that
   is a newer version of an AGB-DE test contract (in the pilot, mediamarkt.de and
   rosebikes.de: 18-21% of their clauses were near-copies, and much of the rest were reworded
   versions of the same test clauses); and, when the test texts are given, clauses close to
   a test clause (similarity >= 0.8: reworded copies that the 0.9 rule misses).
1b. Dev-fold leakage next, when the AGB-DE dev clauses are given (``dev``). Collected rows
   are train-only, but once labelled they are trained on in every CV fold. A collected
   document that is a version of AGB-DE dev contract C (fold k) would put reworded copies of
   C into the training data of the fold that validates on C, and inflate that fold's score
   (pilot: alternate.de, home24.de, hoeffner.de, porta.de). So:

   - **Linking.** The test document rule, per dev contract: a document is a version of dev
     contract C when at least :data:`TEST_DOC_MIN_COPIES` and at least
     :data:`TEST_DOC_SHARE` of its clauses are near-copies (>= 0.9) of C's clauses. Only
     near-copies that match at most :data:`DEV_SPECIFIC_MAX_CONTRACTS` dev contracts count:
     text found in many contracts (the statutory withdrawal notice, generator templates)
     says nothing about which contract this is. A linked document keeps its rows; they get
     ``linked_contract`` = C and ``linked_fold`` = k, and training code must leave them out
     whenever fold k is the validation fold.
   - **Ambiguous versions are dropped.** If a document is a version of dev contracts in
     *different* folds (AGB-DE has near-identical sister contracts in different folds,
     e.g. two furniture shops of one group), no single fold can be excluded, so the whole
     document is dropped.
   - **Row rule.** A row >= 0.8 similar (:data:`DEV_CLOSE_SIMILARITY`) to a dev clause of
     any fold other than its own linked fold (for unlinked rows: of any fold) is dropped,
     the dev analogue of the "close to test" rule. :func:`merged.sanity_checks` re-checks
     exactly this on the built dataset.
2. Row-level problems (fragments, contact lines, form lines, headings) next: they are not
   clauses, so it does not matter whether they are duplicated.
3. Duplicates last: among real clauses, keep one copy of each text. A near-copy of an AGB-DE
   *dev* clause adds nothing the model has not seen (and would double its weight); after
   rule 1b only near-copies of a clause of the row's own linked contract fold reach this step.
4. Finally a cap per document, so one very long AGB (ebay.de) cannot dominate the set.

All rules are text heuristics, tuned on the 50-document pilot crawl; they are cheap and
explainable, not perfect. The thresholds are module constants so the report can name them.

The similarity rules here (close to test, dev linking, close to dev) use
:func:`similarity_by_group`: the same character n-gram TF-IDF as the project's near-duplicate
definition, but with the IDF weights taken from the *reference* texts only. A clause's score
then depends only on the clause and the reference, not on which other clauses are in the
batch, so the filter and the sanity checks in :mod:`clause_xray.merged` (which see different
batches: all collected rows vs. the kept ones) give every clause the same score.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer

from clause_xray.clean import dedup_key
from clause_xray.collect.dedup import near_copy_neighbours
from clause_xray.evaluate import NEAR_DUP_SIMILARITY

log = logging.getLogger(__name__)

# Fewer words than this: a fragment, not a clause. 5, not more: AGB-DE has real short
# clauses like "Es gilt deutsches Recht." (4 words would cut those; 5 keeps most of them).
MIN_WORDS = 5
# Contact and form rules only look at short rows. A withdrawal instruction or a
# "contract partner" clause that names an address or "[TELEFON]" is a real clause (AGB-DE has
# them as contractParties/withdrawal) and must not be dropped. 15 words: in the pilot, longer
# rows with an address were nearly all full sentences; shorter ones were imprint lines.
CONTACT_MAX_WORDS = 15
SHORT_ROW_WORDS = 25
HEADING_MAX_WORDS = 12
# Largest AGB-DE contract has 159 clauses; a collected document keeps at most this many,
# so the collected set has the same "one contract, one voice among many" shape.
MAX_PER_DOC = 160
# A document with at least this share of near-copies of AGB-DE test clauses is treated as a
# version of a test contract and dropped whole. 10%: in the pilot the two such documents had
# 18% and 21%; every other document was at 7% or below (template text shared with a test shop).
TEST_DOC_SHARE = 0.10
# ... and at least this many of them, so a short document that shares one statutory clause
# (e.g. the model withdrawal text) with a test contract is not dropped whole.
TEST_DOC_MIN_COPIES = 5
# Looser similarity for "reworded copy of a test clause" (the near-copy rule uses 0.9).
TEST_CLOSE_SIMILARITY = 0.8
# The same threshold for "reworded copy of a dev clause of another fold".
DEV_CLOSE_SIMILARITY = TEST_CLOSE_SIMILARITY
# A near-copy only counts as evidence for "this document is a version of dev contract C" if
# it matches clauses of at most this many dev contracts. 2, not 1: AGB-DE has pairs of
# near-identical sister contracts, and a clause of a version of one matches both. Text that
# 3+ contracts share is statutory or template text (pilot: the withdrawal notice matched up
# to 17 contracts) and would link nearly every shop to some contract.
DEV_SPECIFIC_MAX_CONTRACTS = 2

# The two dev-fold drop reasons (rule 1b), named so other modules can refer to them.
DROP_DEV_AMBIGUOUS = "document is a version of AGB-DE dev contracts in different folds"
DROP_DEV_CLOSE = "close to AGB-DE dev outside its linked fold (similarity >= 0.8)"

# Drop reasons, in the order they are checked (and shown in the step table).
REASONS = (
    "near-copy of AGB-DE test",
    "document is a version of an AGB-DE test contract",
    "close to AGB-DE test (similarity >= 0.8)",
    DROP_DEV_AMBIGUOUS,
    DROP_DEV_CLOSE,
    "too short / fragment",
    "address / contact line",
    "form line / navigation",
    "heading only",
    "exact duplicate in collection",
    "near-copy of AGB-DE dev",
    "near-copy in collection (template)",
    "over per-document cap",
)

# Contact details and company register data (imprint text copied into the AGB page).
_CONTACT = re.compile(
    r"\[(?:TELEFON|EMAIL|PLZ|ORT|STRASSE)\]"
    r"|\b(?:Tel(?:efon)?|Fax|Telefax|E-?Mail|Hotline)\s*\.?:"
    r"|\b(?:HRB|HRA)\s*\d|Handelsregister|Registergericht|USt\.?-?Id|Umsatzsteuer-?Id"
    # Officers only as an imprint label ("Geschäftsführer: ...", "Vorstand: ..."): a short
    # clause such as "Der Vorstand kann die Beiträge anpassen." is real contract text.
    r"|\b(?:Geschäftsführ\w*|Vorstand|Aufsichtsrat\w*)\s*:|vertreten durch\b"
    r"|Sitz der Gesellschaft"
    # Postcode + city: case-sensitive (a capitalised city name) and not an amount or a count,
    # so "10000 Euro" or "50000 Kilometer" in a clause is not an address.
    r"|(?-i:\b\d{5}\s+(?!(?:Euro|EUR|Stück|Tage|Kilometer|Punkte|Meilen)\b)[A-ZÄÖÜ][a-zäöüß]+)"
    r"|(?:str\.|straße|strasse|weg|platz|allee|damm|ring|gasse)\s*\d+",  # street + number
    re.IGNORECASE,
)
# Fill-in lines of the statutory model withdrawal form, and page furniture.
_FORM_NAV = re.compile(
    r"bestellt am|erhalten am|name des/der|anschrift des/der|unterschrift des/der"
    r"|unzutreffendes streichen|nur bei mitteilung auf papier|^\W*datum\W*$|^[\s_.\-–—()♦]*$"
    # Navigation only at the start of a row: "drucken" or "zurück zu" inside a sentence is
    # legal text ("Sie können den Vertragstext ausdrucken", "vom Vertrag zurück zu treten").
    r"|^\W*(?:nach oben|zum seitenanfang|zurück zur? (?:übersicht|startseite)|drucken"
    r"|pdf herunterladen|seite \d+ von|zum hauptinhalt)",
    re.IGNORECASE,
)
# Leading list marker: "c.", "a)", "(5)", "4.1", "-", "•". Stripped before checking case.
_LIST_MARKER = re.compile(
    r"^\s*(?:[-–—•*]|\(?[a-zA-Z]\)|[a-z]\.|\(?\d+(?:\.\d+)*\.?\)?)\s+"
)
_SENTENCE_END = re.compile(r"[.!?;:»“\"]\s*$")


def n_words(text: str) -> int:
    return len(str(text).split())


def is_fragment(text: str) -> bool:
    """Too short to be a clause, or the piece of a sentence or list.

    A piece: under 12 words and either ends in "," or ";" (a list item torn from its list)
    or starts with a lowercase word after the list marker (a sentence continued from the
    previous row). Longer rows are kept even then: they carry a whole thought.
    """
    t = str(text).strip()
    if n_words(t) < MIN_WORDS or not re.search(r"[A-Za-zÄÖÜäöüß]{3}", t):
        return True
    if n_words(t) >= 12:
        return False
    body = _LIST_MARKER.sub("", t)
    return t.endswith((",", ";")) or (body[:1].islower())


def is_contact(text: str) -> bool:
    """A short row with an address, phone/e-mail or company register details."""
    return n_words(text) < CONTACT_MAX_WORDS and bool(_CONTACT.search(str(text)))


def is_form_or_nav(text: str) -> bool:
    """A short fill-in line of the withdrawal form, or page navigation."""
    return n_words(text) < SHORT_ROW_WORDS and bool(_FORM_NAV.search(str(text)))


def is_heading(text: str, title: object = None) -> bool:
    """The row is a heading, not a clause: it repeats the title, or it is a short line that
    does not end like a sentence ("(5) Sonderbedingungen für Geschäftskunden")."""
    t = str(text).strip()
    if isinstance(title, str) and dedup_key(t) and dedup_key(t) == dedup_key(title):
        return True
    return n_words(t) <= HEADING_MAX_WORDS and not _SENTENCE_END.search(t)


# ---------------------------------------------------------------------------
# Similarity to reference clauses (AGB-DE test / dev)
# ---------------------------------------------------------------------------


def similarity_by_group(
    query_texts: Sequence[str],
    reference_texts: Sequence[str],
    groups: Sequence[object] | None = None,
    chunk: int = 2000,
) -> pd.DataFrame:
    """Highest cosine similarity of each query text to the reference texts of each group.

    Same text representation as the project's near-duplicate definition
    (:func:`evaluate.near_duplicate_mask`): :func:`clean.dedup_key`, character 3-5-grams
    (``char_wb``), TF-IDF, cosine. The difference is where the IDF weights come from: here
    from the reference texts only (n-grams via a hashing vectorizer, so n-grams that only
    occur in a query still count, with the highest IDF). A query's score therefore does not
    depend on the other queries, and the filter (all collected rows) and the sanity checks
    (only the kept rows) agree on every clause; with an IDF fitted on query + reference, a
    borderline clause could pass the filter and then fail the build.

    Returns a frame with one row per query text (positional index) and one column per group
    (one column ``"all"`` when ``groups`` is None). Empty texts score 0.
    """
    q_keys = [dedup_key(t) for t in query_texts]
    r_keys = [dedup_key(t) for t in reference_texts]
    labels = np.asarray(["all"] * len(r_keys) if groups is None else list(groups), dtype=object)
    if len(labels) != len(r_keys):
        raise ValueError("groups must have one entry per reference text")
    keep = np.array([bool(k) for k in r_keys], dtype=bool)
    uniq = list(pd.unique(labels))
    out = np.zeros((len(q_keys), len(uniq)), dtype=float)
    if not len(q_keys) or not keep.any():
        return pd.DataFrame(out, columns=uniq)
    hv = HashingVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        n_features=2**20,
        alternate_sign=False,
        norm=None,
    )
    r_counts = hv.transform([k for k, ok in zip(r_keys, keep) if ok])
    tfidf = TfidfTransformer().fit(r_counts)
    ref = tfidf.transform(r_counts)
    ref_labels = labels[keep]
    cols = [np.flatnonzero(ref_labels == g) for g in uniq]
    for lo in range(0, len(q_keys), chunk):
        q = tfidf.transform(hv.transform(q_keys[lo : lo + chunk]))
        sim = (q @ ref.T).toarray()
        for j, c in enumerate(cols):
            if len(c):
                out[lo : lo + chunk, j] = sim[:, c].max(axis=1)
    # Rounding guards the >= thresholds against float noise (0.8 vs 0.7999999999).
    return pd.DataFrame(out.round(12), columns=uniq)


def link_dev_versions(
    doc_ids: Sequence[str], by_contract: pd.DataFrame, fold_of: pd.Series
) -> tuple[dict[str, tuple[object, int]], dict[str, list[tuple[object, int]]]]:
    """Find collected documents that are versions of AGB-DE dev contracts (rule 1b).

    ``by_contract``: :func:`similarity_by_group` of every collected row against the dev
    clauses grouped by contract (rows aligned with ``doc_ids``). ``fold_of``: CV fold per dev
    contract. Returns ``(linked, ambiguous)``: ``linked[doc] = (contract, fold)`` for a
    document that is a version of contracts in one fold only (the contract with the most
    near-copies is named); ``ambiguous[doc]`` lists the ``(contract, fold)`` pairs of a
    document that is a version of contracts in several folds.
    """
    copies = by_contract.to_numpy() >= NEAR_DUP_SIMILARITY
    specific = copies.sum(axis=1) <= DEV_SPECIFIC_MAX_CONTRACTS
    counted = pd.DataFrame(copies & specific[:, None], columns=by_contract.columns)
    docs = pd.Series(list(doc_ids), name="doc")
    counts = counted.groupby(docs.to_numpy()).sum()
    size = docs.value_counts().reindex(counts.index)
    qualifies = (counts >= TEST_DOC_MIN_COPIES) & counts.ge(TEST_DOC_SHARE * size, axis=0)
    linked: dict[str, tuple[object, int]] = {}
    ambiguous: dict[str, list[tuple[object, int]]] = {}
    for doc, row in qualifies.iterrows():
        hits = [c for c in row.index[row.to_numpy()]]
        if not hits:
            continue
        hits.sort(key=lambda c: -int(counts.loc[doc, c]))
        folds = {int(fold_of[c]) for c in hits}
        if len(folds) == 1:
            linked[doc] = (hits[0], folds.pop())
        else:
            ambiguous[doc] = [(c, int(fold_of[c])) for c in hits]
    return linked, ambiguous


def fold_similarity(by_contract: pd.DataFrame, fold_of: pd.Series) -> pd.DataFrame:
    """Per row, the highest similarity to a dev clause of each fold (columns: folds)."""
    return by_contract.T.groupby(fold_of.reindex(by_contract.columns).to_numpy()).max().T


def close_outside_fold(
    fold_sim: pd.DataFrame, own_fold: pd.Series, threshold: float = DEV_CLOSE_SIMILARITY
) -> np.ndarray:
    """True for rows >= ``threshold`` similar to a dev clause of a fold other than their own.

    ``own_fold`` (aligned with ``fold_sim`` rows, NA = not linked): an unlinked row has no
    fold of its own, so being close to a dev clause of *any* fold counts.
    """
    own = pd.Series(own_fold).reset_index(drop=True)
    bad = np.zeros(len(fold_sim), dtype=bool)
    for f in fold_sim.columns:
        other = (own != f).fillna(True).to_numpy(dtype=bool)
        bad |= (fold_sim[f].to_numpy() >= threshold) & other
    return bad


def _first_kept_copies(texts: list[str], candidates: np.ndarray) -> np.ndarray:
    """Greedy: walk the candidate rows in order and drop a row if a near-copy of it was
    already kept. Returns a mask over ``texts`` of rows to drop."""
    idx = np.flatnonzero(candidates)
    nbrs = near_copy_neighbours([texts[i] for i in idx])
    kept: set[int] = set()
    drop = np.zeros(len(texts), dtype=bool)
    for pos, nb in enumerate(nbrs):
        if any(int(j) in kept for j in nb):
            drop[idx[pos]] = True
        else:
            kept.add(pos)
    return drop


def filter_clauses(
    clauses: pd.DataFrame,
    test_texts: list[str] | None = None,
    max_per_doc: int = MAX_PER_DOC,
    seed: int = 42,
    dev: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Add ``drop_reason`` (None = keep), ``n_words``, ``linked_contract`` and ``linked_fold``
    to a copy of ``clauses``.

    Needs the collector columns ``contract``, ``title``, ``text``, ``near_copy_of_test`` and
    ``copy_in_agbde`` (see :func:`pipeline.annotate_duplicates`). ``copy_in_agbde`` covers
    dev *and* test; rows that copy a test clause are already gone by then, so what is left
    of it means "copy of a dev clause".

    ``test_texts`` (the cleaned AGB-DE test clause texts) enables the looser "close to AGB-DE
    test" rule; without them that step drops nothing.

    ``dev`` (the cleaned AGB-DE dev clauses, columns ``text``, ``contract``, ``fold``) enables
    rule 1b (module docstring): documents that are versions of a dev contract are linked to
    its fold (``linked_contract``, ``linked_fold``; NA otherwise) or dropped if the fold is
    ambiguous, and rows close to a dev clause of another fold are dropped. Without ``dev``
    both link columns stay empty and only ``copy_in_agbde`` marks dev near-copies.

    Rows over the per-document cap are chosen at random (``seed``), not cut from the end:
    AGB end with law, jurisdiction and severability clauses that a tail cut would always remove.
    """
    need = {"contract", "title", "text", "near_copy_of_test", "copy_in_agbde"}
    missing = need - set(clauses.columns)
    if missing:
        raise ValueError(f"clauses lack columns: {', '.join(sorted(missing))}")
    out = clauses.copy().reset_index(drop=True)
    out["text"] = out["text"].fillna("").astype(str)
    out["n_words"] = out["text"].map(n_words)
    reason = pd.Series([None] * len(out), index=out.index, dtype=object)

    def mark(mask, name: str) -> None:
        assert name in REASONS, name
        mask = pd.Series(np.asarray(mask, dtype=bool), index=out.index)
        reason[mask & reason.isna()] = name

    def alive() -> np.ndarray:
        return reason.isna().to_numpy()

    # --- Test leakage -------------------------------------------------------------------
    test_copy = out["near_copy_of_test"].astype(bool)
    mark(test_copy, "near-copy of AGB-DE test")
    share = test_copy.groupby(out["contract"]).mean()
    n_copies = test_copy.groupby(out["contract"]).sum()
    share = share.where(n_copies >= TEST_DOC_MIN_COPIES, 0.0)
    for doc, sh in share[share >= TEST_DOC_SHARE].items():
        log.warning(
            "Filter: %s looks like a version of an AGB-DE test contract (%.0f%% of its "
            "clauses are near-copies of test clauses); dropping the whole document",
            doc,
            100 * sh,
        )
    mark(
        out["contract"].map(share) >= TEST_DOC_SHARE,
        "document is a version of an AGB-DE test contract",
    )
    if test_texts is not None and len(test_texts):
        sim = similarity_by_group(out["text"], list(test_texts))["all"]
        mark(sim >= TEST_CLOSE_SIMILARITY, "close to AGB-DE test (similarity >= 0.8)")

    # --- Dev-fold leakage (rule 1b) -----------------------------------------------------
    out["linked_contract"] = pd.array([pd.NA] * len(out), dtype="Int64")
    out["linked_fold"] = pd.array([pd.NA] * len(out), dtype="Int64")
    dev_copy = out["copy_in_agbde"].astype(bool).to_numpy().copy()
    if dev is not None and len(dev):
        missing_dev = {"text", "contract", "fold"} - set(dev.columns)
        if missing_dev:
            raise ValueError(f"dev lacks columns: {', '.join(sorted(missing_dev))}")
        dev = dev.reset_index(drop=True)
        by_contract = similarity_by_group(out["text"], dev["text"], dev["contract"])
        fold_of = dev.groupby("contract")["fold"].first().astype(int)
        linked, ambiguous = link_dev_versions(out["contract"], by_contract, fold_of)
        for doc, (c, f) in linked.items():
            rows = out["contract"] == doc
            out.loc[rows, "linked_contract"] = int(c)
            out.loc[rows, "linked_fold"] = f
            log.warning(
                "Filter: %s looks like a version of AGB-DE dev contract %s (fold %d); its "
                "rows are linked to fold %d (leave them out of training when it validates)",
                doc,
                c,
                f,
                f,
            )
        for doc, hits in ambiguous.items():
            log.warning(
                "Filter: %s looks like a version of AGB-DE dev contracts in different folds "
                "(%s); dropping the whole document",
                doc,
                ", ".join(f"contract {c} fold {f}" for c, f in hits),
            )
        mark(out["contract"].isin(list(ambiguous)), DROP_DEV_AMBIGUOUS)
        mark(
            close_outside_fold(fold_similarity(by_contract, fold_of), out["linked_fold"]),
            DROP_DEV_CLOSE,
        )
        dev_copy |= by_contract.max(axis=1).to_numpy() >= NEAR_DUP_SIMILARITY

    # --- Rows that are not clauses ------------------------------------------------------
    mark(out["text"].map(is_fragment), "too short / fragment")
    mark(out["text"].map(is_contact), "address / contact line")
    mark(out["text"].map(is_form_or_nav), "form line / navigation")
    mark([is_heading(t, h) for t, h in zip(out["text"], out["title"])], "heading only")

    # --- Duplicates ---------------------------------------------------------------------
    # Exact duplicates (same dedup key, so renumbered copies count too): keep the first.
    # Only live rows count: if the first copy was dropped as a heading, the next copy is
    # the one to keep.
    keys = out["text"].map(dedup_key)
    live_keys = keys[alive()]
    mark(
        out.index.isin(live_keys.index[live_keys.duplicated()]),
        "exact duplicate in collection",
    )
    mark(dev_copy, "near-copy of AGB-DE dev")
    if alive().sum() > 1:
        mark(
            _first_kept_copies(out["text"].tolist(), alive()),
            "near-copy in collection (template)",
        )

    # --- Per-document cap on what is left -----------------------------------------------
    rng = np.random.default_rng(seed)
    over = np.zeros(len(out), dtype=bool)
    for rows in out[reason.isna()].groupby("contract").groups.values():
        if len(rows) > max_per_doc:
            over[
                rng.choice(np.asarray(rows), len(rows) - max_per_doc, replace=False)
            ] = True
    mark(over, "over per-document cap")

    out["drop_reason"] = reason
    log.info(
        "Filter: %d of %d collected clauses kept (%.1f%%)",
        int(reason.isna().sum()),
        len(out),
        100 * reason.isna().mean() if len(out) else 0.0,
    )
    for name, n in out["drop_reason"].value_counts().reindex(REASONS).dropna().items():
        log.info("  dropped %5d  %s", int(n), name)
    return out


# ---------------------------------------------------------------------------
# Report tables (readable column names, as in the notebooks)
# ---------------------------------------------------------------------------


def step_table(filtered: pd.DataFrame) -> pd.DataFrame:
    """One row per filter step: rows dropped, rows left, share of all collected rows."""
    total = len(filtered)
    left = total
    rows = [{"Step": "collected", "Clauses dropped": 0, "Clauses left": total}]
    counts = filtered["drop_reason"].value_counts()
    for name in REASONS:
        n = int(counts.get(name, 0))
        left -= n
        rows.append({"Step": name, "Clauses dropped": n, "Clauses left": left})
    t = pd.DataFrame(rows).set_index("Step")
    t["Dropped (% of collected)"] = (100 * t["Clauses dropped"] / max(total, 1)).round(
        1
    )
    t["Left (% of collected)"] = (100 * t["Clauses left"] / max(total, 1)).round(1)
    return t


def document_table(filtered: pd.DataFrame) -> pd.DataFrame:
    """Per document: clauses collected, kept, and dropped per reason; sorted by kept share."""
    t = pd.crosstab(filtered["contract"], filtered["drop_reason"].fillna("kept"))
    t = t.reindex(columns=["kept", *REASONS], fill_value=0)
    t.insert(0, "Clauses", t.sum(axis=1))
    t["Kept (%)"] = (100 * t["kept"] / t["Clauses"]).round(1)
    # A title that covers most rows of a document means the splitter missed the headings.
    top_title = filtered.groupby("contract")["title"].agg(
        lambda s: s.value_counts(normalize=True).iloc[0] if s.notna().any() else np.nan
    )
    t["Most common title (% of rows)"] = (100 * top_title).round(1)
    t = t.rename(columns={"kept": "Kept"})
    t.index.name = "Document"
    return t.sort_values("Kept (%)")


def length_table(frames: dict[str, pd.Series]) -> pd.DataFrame:
    """Word-count percentiles per named text column (e.g. AGB-DE vs collected, kept)."""
    rows = {}
    for name, texts in frames.items():
        w = texts.fillna("").astype(str).map(n_words)
        rows[name] = {
            "Clauses": len(w),
            "Median (words)": w.median(),
            "10th pct (words)": w.quantile(0.1),
            "90th pct (words)": w.quantile(0.9),
            "99th pct (words)": w.quantile(0.99),
            "Under 5 words (%)": 100 * (w < MIN_WORDS).mean(),
            "Over 300 words (%)": 100 * (w > 300).mean(),
        }
    return pd.DataFrame(rows).T.round(1)
