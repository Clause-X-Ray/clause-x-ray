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
2. Row-level problems (fragments, contact lines, form lines, headings) next: they are not
   clauses, so it does not matter whether they are duplicated.
3. Duplicates last: among real clauses, keep one copy of each text. A near-copy of an AGB-DE
   *dev* clause adds nothing the model has not seen (and would double its weight).
4. Finally a cap per document, so one very long AGB (ebay.de) cannot dominate the set.

All rules are text heuristics, tuned on the 50-document pilot crawl; they are cheap and
explainable, not perfect. The thresholds are module constants so the report can name them.
"""

from __future__ import annotations

import logging
import re

import numpy as np
import pandas as pd

from clause_xray.clean import dedup_key
from clause_xray.collect.dedup import near_copy_neighbours
from clause_xray.evaluate import near_duplicate_mask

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

# Drop reasons, in the order they are checked (and shown in the step table).
REASONS = (
    "near-copy of AGB-DE test",
    "document is a version of an AGB-DE test contract",
    "close to AGB-DE test (similarity >= 0.8)",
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
    r"|Geschäftsführ|Vorstand\b|Aufsichtsrat|Sitz der Gesellschaft"
    r"|\b\d{5}\s+[A-ZÄÖÜ][a-zäöüß]+"  # postcode + city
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
) -> pd.DataFrame:
    """Add ``drop_reason`` (None = keep) and ``n_words`` to a copy of ``clauses``.

    Needs the collector columns ``contract``, ``title``, ``text``, ``near_copy_of_test`` and
    ``copy_in_agbde`` (see :func:`pipeline.annotate_duplicates`). ``copy_in_agbde`` covers
    dev *and* test; rows that copy a test clause are already gone by then, so what is left
    of it means "copy of a dev clause".

    ``test_texts`` (the cleaned AGB-DE test clause texts) enables the looser "close to AGB-DE
    test" rule; without them that step drops nothing.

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
        live = alive()
        close = np.zeros(len(out), dtype=bool)
        close[live] = near_duplicate_mask(
            out.loc[live, "text"].tolist(), list(test_texts), TEST_CLOSE_SIMILARITY
        )
        mark(close, "close to AGB-DE test (similarity >= 0.8)")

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
    mark(out["copy_in_agbde"].astype(bool), "near-copy of AGB-DE dev")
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
