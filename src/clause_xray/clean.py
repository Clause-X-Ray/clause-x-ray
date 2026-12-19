"""Text cleaning helpers for AGB-DE clauses.

Where this fits: ``notebooks/01_data_exploration.ipynb`` inspects the raw corpus and shows
the before/after effect of each function here. The pipeline applies only the steps that
were adopted, through :func:`clean_corpus` (called after ``data.load()``), so every change
to the data stays a visible, deliberate decision.

All text functions are pure: ``str`` in, ``str`` out, no pandas and no global state, so the
same code can run on the training CSV and later on user-uploaded AGB at inference time.
The few DataFrame helpers at the bottom only read their input and return new objects.

Design rule: the cleaning steps (:func:`clean_text`) fix things that are *wrong* in the data
(encoding damage, control characters, messy whitespace). Masking (:func:`mask_entities`) and
the duplicate key (:func:`dedup_key`) change *meaning-free* surface details and are separate,
opt-in steps.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from typing import overload

import pandas as pd

log = logging.getLogger(__name__)

# Missing values as pandas gives them (NaN for a missing title) or as Python code may pass
# them. The column-level entry points return these unchanged.
_Missing = float | None

# ---------------------------------------------------------------------------
# 1. Unicode and invisible characters
# ---------------------------------------------------------------------------

# Characters that are invisible or layout-only. NBSP and the narrow spaces become a normal
# space (they separate words); soft hyphen, zero-width chars and the BOM are removed because
# they sit *inside* words and would split "Gewähr\u00adleistung" into two tokens.
_SPACE_LIKE = dict.fromkeys(map(ord, "\u00a0\u2007\u202f\u2009\u200a\u3000"), " ")
_INVISIBLE = dict.fromkeys(map(ord, "\u00ad\u200b\u200c\u200d\u2060\ufeff"), None)


def normalize_unicode(text: str, form: str = "NFC") -> str:
    """Return ``text`` in Unicode normal form ``form`` (default NFC).

    Why: "ü" can be stored as one code point (NFC) or as "u" + combining diaeresis (NFD).
    They look identical but tokenize differently and break exact-match deduplication.
    AGB-DE is already NFC, but text extracted from PDFs/HTML at inference time often is not.
    """
    return unicodedata.normalize(form, text)


def remove_control_chars(text: str) -> str:
    """Replace control and invisible characters; keep newlines and tabs.

    - C0/C1 control characters (e.g. ``\\x02`` from a broken copy-paste) become a space,
      so the words on either side stay separate.
    - NBSP and other fixed-width spaces become a normal space.
    - Soft hyphen, zero-width space/joiners and BOM are dropped.
    """
    text = text.translate(_SPACE_LIKE).translate(_INVISIBLE)
    # \n and \t carry structure (lists, tables); normalize_whitespace handles them later.
    return "".join(
        " " if unicodedata.category(c) == "Cc" and c not in "\n\t" else c for c in text
    )


# ---------------------------------------------------------------------------
# 2. Encoding damage: characters that were replaced by "?" upstream
# ---------------------------------------------------------------------------

# Seen in AGB-DE: two contracts have "1.1?Diese ..." where the separator after the section
# number (probably a tab or NBSP) was lost in a charset conversion and became "?".
_SECTION_NUMBER_QMARK = re.compile(r"(?<=\d)\?(?=[A-Za-zÄÖÜäöüß])")
# Also seen: decomposed umlauts (u + U+0308) where the combining mark became "?":
# "fu?llen", "zuru?ck", "gema?ß". A vowel a/o/u followed by "?" and a lowercase letter is
# almost never valid German, but it is valid inside URLs ("invoice?fee=0"), so URLs are
# skipped. Known limit: a question mark typed without a space after a word ending in a/o/u
# ("Wo?und") is "repaired" too ("Wöund"); AGB-DE has no such case.
_LOST_UMLAUT = re.compile(r"([aouAOU])\?(?=[a-zäöüß])")
_UMLAUT = {"a": "ä", "o": "ö", "u": "ü", "A": "Ä", "O": "Ö", "U": "Ü"}

# Domain names: labels are bounded ({1,63}, at most 10 dots, as in DNS) on purpose. With an
# unbounded "[\w.-]+\." the regex engine retries from every position of a long space-free
# token ("a.a.a.a..."), which is quadratic: 40k characters took ~30 s. Bounded, it is linear.
_DOMAIN = r"\b(?:[\w-]{1,63}\.){0,10}[\w-]{2,63}\.(?:com|de|net|org|eu|info)\b"
_URL = re.compile(rf"(?:https?://|www\.)\S+|{_DOMAIN}/\S*", re.IGNORECASE)


def repair_lost_chars(text: str) -> str:
    """Undo two known "?"-for-lost-character patterns, leaving URLs untouched.

    ``"1.1?Diese"`` -> ``"1.1 Diese"`` and ``"zuru?ck"`` -> ``"zurück"``.
    """

    def fix(chunk: str) -> str:
        chunk = _SECTION_NUMBER_QMARK.sub(" ", chunk)
        return _LOST_UMLAUT.sub(lambda m: _UMLAUT[m.group(1)], chunk)

    # Split on URLs and only repair the parts in between: "?country=DE" must stay.
    out, pos = [], 0
    for m in _URL.finditer(text):
        out.append(fix(text[pos : m.start()]))
        out.append(m.group(0))
        pos = m.end()
    out.append(fix(text[pos:]))
    return "".join(out)


# ---------------------------------------------------------------------------
# 3. Layout noise: fill-in lines and whitespace
# ---------------------------------------------------------------------------

# Withdrawal forms ("Muster-Widerrufsformular") contain blanks to fill in by hand:
# "Datum ______________" or "……………………". They carry no meaning but cost many subword
# tokens (one row has 150 "…" in a row), which matters under BERT's 512-token limit.
_FILL_LINE = re.compile(r"[_…]{3,}|\.{4,}")


def collapse_fill_lines(text: str, replacement: str = "___") -> str:
    """Replace runs of underscores, ellipsis characters or 4+ dots with ``replacement``."""
    return _FILL_LINE.sub(replacement, text)


def normalize_whitespace(text: str, keep_newlines: bool = True) -> str:
    """Collapse whitespace while (optionally) keeping line structure.

    - tabs and repeated spaces -> one space
    - spaces at line starts/ends removed
    - blank lines collapsed, so at most one ``\\n`` separates lines
    - leading/trailing whitespace stripped

    Newlines are kept by default because they mark list items and paragraphs, which a
    future segmenter or a long-text chunker can use. ``keep_newlines=False`` gives one line.
    """
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r" ?\n ?", "\n", text)
    text = re.sub(r"\n{2,}", "\n", text)
    if not keep_newlines:
        text = text.replace("\n", " ")
    return text.strip()


@overload
def clean_text(text: str) -> str: ...
@overload
def clean_text(text: _Missing) -> _Missing: ...
def clean_text(text):
    """Apply all *fixing* steps in a safe order. Does not mask or lowercase.

    Order matters: Unicode first (so later regexes see composed characters), control chars
    before whitespace (they become spaces that must then be collapsed), repairs before
    whitespace (the repair inserts a space).

    Missing values (None/NaN, e.g. the 12 missing titles) are returned unchanged, so the
    function can be mapped over a column directly. The single steps above are str-only.
    """
    if not isinstance(text, str):
        return text
    text = normalize_unicode(text)
    text = remove_control_chars(text)
    text = repair_lost_chars(text)
    text = collapse_fill_lines(text)
    return normalize_whitespace(text)


# ---------------------------------------------------------------------------
# 4. Anonymization placeholders and contact details
# ---------------------------------------------------------------------------

# URLs of public services are the same in every shop's AGB and are a strong topic signal
# (the EU online dispute resolution link -> arbitration; paypal.com -> payment). Only
# shop-specific URLs are masked.
KEEP_URL_DOMAINS = (
    "europa.eu",
    "paypal.",
    "klarna.",
    "amazon.",
    "trustedshops.",
    "verbraucher-schlichter.de",
)
# The last label before the TLD needs 2+ characters so that "z.B.de" is not a URL.
# Known limit: abbreviations glued to a TLD-like word ("bzw.com") are still masked.
_URL_ANY = re.compile(
    rf"(?:https?://|www\.)\S+[\w/]|{_DOMAIN}(?:/\S*[\w/])?", re.IGNORECASE
)


def _mask_url(m: re.Match[str]) -> str:
    url = m.group(0)
    return url if any(d in url.lower() for d in KEEP_URL_DOMAINS) else "[URL]"


# Order matters: e-mail before URL (hello@example.com contains a domain), ID before
# phone (an IBAN contains a phone-like digit run).
_MASKS: list[tuple[str, re.Pattern[str]]] = [
    ("[NAME]", re.compile(r"<<\s*name\s*>>", re.IGNORECASE)),
    ("[ORT]", re.compile(r"<<\s*stadt\s*>>", re.IGNORECASE)),
    ("[STRASSE]", re.compile(r"<<\s*strasse\s*>>", re.IGNORECASE)),
    # Bounded like _DOMAIN (local part max 64 chars) to stay linear on long tokens.
    ("[EMAIL]", re.compile(r"\b[\w.+-]{1,64}@(?:[\w-]{1,63}\.){1,10}[\w-]{2,63}\b")),
    ("[URL]", _URL_ANY),
    # Country code + 2 digits + digit groups: IBANs, but also VAT IDs ("DE398517849" with
    # spaces) and SEPA creditor IDs. All are identifiers without topic meaning, hence "[ID]".
    ("[ID]", re.compile(r"\b[A-Z]{2}\d{2}(?: ?[\dA-Z]{2,4}){3,8}\b")),
    # Phone/fax: German numbers start with 0 or +; at least 9 characters so that years,
    # regulation numbers ("2016/679"), prices and section numbers are not hit. At most 25
    # characters, which also keeps the regex linear on long digit runs.
    # Known limit: any 9+ digit number starting with 0 is masked, e.g. an invoice number
    # "Rechnungsnr. 0123456789"; without context it looks exactly like a phone number.
    ("[TELEFON]", re.compile(r"(?<![\w.,])(?:\+\d{1,3}|0)[\d /()-]{7,25}\d(?!\w|,\d)")),
    # Postcode only right before a city placeholder: a bare 5-digit number is too ambiguous.
    # (AGB-DE anonymized postcodes as "000000", six digits, hence \d{5,6}.)
    ("[PLZ]", re.compile(r"\b\d{5,6}(?=\s+\[ORT\])")),
]


@overload
def mask_entities(text: str) -> str: ...
@overload
def mask_entities(text: _Missing) -> _Missing: ...
def mask_entities(text):
    """Replace placeholders and contact details with neutral bracket tokens.

    Why: AGB-DE was anonymized with ``<<NAME>>``, ``<<STADT>>``, ``example.com``,
    ``hello@example.com`` and fake numbers like ``00 00 12345678``. Real AGB contain real
    names, URLs and phone numbers instead. Mapping *both* the dataset placeholders and real
    contact details to the same tokens (``[NAME]``, ``[EMAIL]``, ...) means a model trained
    on masked AGB-DE sees the same kind of input at inference time. Real shop names cannot
    be found by regex; that part of the domain shift remains. URLs of public services
    (see ``KEEP_URL_DOMAINS``) are kept because they carry topic information.
    Missing values are returned unchanged.
    """
    if not isinstance(text, str):
        return text
    for token, pattern in _MASKS:
        text = pattern.sub(_mask_url if token == "[URL]" else token, text)
    return text


# ---------------------------------------------------------------------------
# 5. Duplicates and artifacts
# ---------------------------------------------------------------------------

# Leading enumeration: "(1)", "2.1", "4.2.", "§ 3", "a)", "IV." - shops renumber copied
# template clauses, so the number must not make two otherwise identical clauses differ.
# Applied *before* lowercasing: the Roman-numeral branch relies on capitals, otherwise a
# lowercased "i." or "v." could not be told apart from a word.
_LEADING_ENUM = re.compile(
    r"^\s*(?:§\s*)?(?:\(?\d+(?:\.\d+)*\.?\)?|\(?[a-zA-Z]\)|[IVX]+\.)\s*"
)


def dedup_key(text: str | None | float) -> str:
    """Return an aggressive normalization of ``text`` for finding near-duplicates.

    clean_text + mask_entities + leading enumeration removed + lowercase + punctuation
    removed + whitespace collapsed. Only for *comparing* texts, never as model input.
    Missing values and texts without words give ``""``, which means "no key": the
    duplicate helpers below never group rows on an empty key.
    """
    if not isinstance(text, str):
        return ""
    text = _LEADING_ENUM.sub("", mask_entities(clean_text(text))).lower()
    text = re.sub(r"[^\w\[\]]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


_EXCEL_ERRORS = {"#NAME?", "#VALUE!", "#REF!", "#DIV/0!", "#N/A", "#NUM!", "#NULL!"}
_LABEL_LIKE = re.compile(r"^[a-z]+[A-Za-z]*:[a-z]+[A-Za-z]*$")


def is_label_string(text: str | None | float) -> bool:
    """True if ``text`` is a topic:subtopic label such as ``"payment:methods"``.

    Such strings appear in AGB-DE in place of a clause text (1 row) and of a title (9 rows).
    A label in the title is worse than noise: the title is part of the model input, so the
    annotation would leak into the features.
    """
    return isinstance(text, str) and bool(_LABEL_LIKE.match(text.strip()))


def artifact_reason(text: str | None | float) -> str | None:
    """Return why ``text`` is not a real clause, or None if it looks fine.

    Catches the three broken rows found in AGB-DE: an empty text, a spreadsheet error value
    (``#NAME?``: the cell started with "=" or "-" and a spreadsheet tried to evaluate it)
    and a subtopic label pasted into the text column (``withdrawal:effects``).
    """
    if not isinstance(text, str):
        return "missing"
    # Control characters count as empty: "\x00" alone is not a clause either.
    s = remove_control_chars(text).strip()
    if not s:
        return "empty"
    if s in _EXCEL_ERRORS:
        return "spreadsheet error value"
    if is_label_string(s):
        return "label instead of text"
    return None


# Typos in the ``subtopics`` column (not used by the model yet, but would split classes).
# Checked against the full vocabulary on 2026-12-19: these two are the only misspellings
# (13 + 1 rows); the remaining rare subtopics are real, correctly spelt labels.
SUBTOPIC_TYPOS = {
    "payment:mtehods": "payment:methods",
    "withrdrawal:effects": "withdrawal:effects",
}


def fix_subtopics(subtopics: str | float) -> str | float:
    """Fix known typos in a comma-separated subtopics string; pass NaN through."""
    if not isinstance(subtopics, str):
        return subtopics
    return ",".join(
        SUBTOPIC_TYPOS.get(s.strip(), s.strip()) for s in subtopics.split(",")
    )


def _has_key(df: pd.DataFrame, key: str) -> pd.Series:
    # NaN and "" mean "no key" (see dedup_key): such rows are never grouped together,
    # otherwise every empty or missing text would look like one big duplicate group.
    return df[key].notna() & (df[key].astype(str) != "")


def label_conflicts(df: pd.DataFrame, key: str, label: str = "topics") -> pd.DataFrame:
    """Rows whose ``key`` value occurs with more than one distinct ``label``.

    With ``key`` = a dedup key this lists (near-)identical texts annotated differently,
    i.e. label noise. Returned sorted by key so each group sits together. Rows without a
    key are ignored; ``df`` is not modified.
    """
    keyed = df[_has_key(df, key)]
    n_labels = keyed.groupby(key)[label].transform("nunique")
    return keyed[n_labels > 1].sort_values([key, "contract"])


def majority_label(
    df: pd.DataFrame,
    key: str,
    label: str = "label",
    voters: pd.Series | None = None,
) -> pd.Series:
    """For each row, the most frequent ``label`` among rows with the same ``key``.

    ``voters`` is a boolean mask of the rows allowed to vote (default: all). To relabel
    training data, pass the dev/train rows only (e.g. ``~df["is_test"]``): if test rows
    voted, their gold labels would flow into the training labels, a leak.

    Returns NaN where the voters tie (no evidence for either label: review or drop the row
    rather than relabel it silently), where no voter shares the key, and for rows without
    a key. The result is aligned with ``df``.
    """

    def vote(s: pd.Series) -> object:
        counts = s.value_counts()
        if len(counts) > 1 and counts.iloc[0] == counts.iloc[1]:
            return float("nan")
        return counts.index[0]

    mask = _has_key(df, key) if voters is None else _has_key(df, key) & voters
    votes = df[mask].groupby(key)[label].agg(vote)
    return df[key].map(votes).where(_has_key(df, key))


def merge_within_contract_duplicates(df: pd.DataFrame, key: str) -> pd.DataFrame:
    """Collapse rows with the same ``key`` inside one contract into a single row.

    Why merge instead of drop: in AGB-DE some annotators gave a clause a second topic by
    duplicating the row (same text, one topic per copy) instead of writing "a,b". Dropping
    the copies would lose that topic; keeping them over-weights the contract.

    The merged row keeps the first copy's columns, except:
    - ``topic_list``: union of all copies' topics in order of appearance (so ``label``, the
      first topic, is the first copy's); ``topics`` and ``label`` are rebuilt from it.
    - ``void``: 1 if any copy is void.
    - ``merged_ids``: list of the ``id`` of every copy, so each merge is traceable.
    - ``merged_titles``: distinct titles of the copies (copies can sit under different
      headings; only the first title stays in ``title``).

    Rows without a key (NaN or "") are passed through unmerged. Row order follows ``df``.
    Expects the columns added by ``data.load``; ``df`` is not modified.
    """

    def union(lists: pd.Series) -> list[str]:
        seen: list[str] = []
        for topics in lists:
            seen.extend(t for t in topics if t not in seen)
        return seen

    def distinct(s: pd.Series) -> list:
        return list(dict.fromkeys(s.tolist()))

    has_key = _has_key(df, key)
    keyed, unkeyed = df[has_key], df[~has_key].copy()
    groups = keyed.groupby(["contract", key], sort=False)
    out = keyed.drop_duplicates(["contract", key]).copy()
    pos = pd.MultiIndex.from_frame(out[["contract", key]])

    def per_group(series: pd.Series) -> list:
        # Align a per-group aggregate with the first-copy rows in ``out``.
        return list(series.reindex(pos))

    out["topic_list"] = per_group(groups["topic_list"].agg(union))
    out["topics"] = out["topic_list"].str.join(",")
    out["label"] = out["topic_list"].str[0]
    if "void" in out:
        out["void"] = per_group(groups["void"].max())
    out["merged_ids"] = per_group(groups["id"].agg(list))
    unkeyed["merged_ids"] = [[i] for i in unkeyed["id"]]
    if "title" in out:
        out["merged_titles"] = per_group(groups["title"].agg(distinct))
        unkeyed["merged_titles"] = [[t] for t in unkeyed["title"]]

    result = pd.concat([out, unkeyed])
    return result.loc[df.index[df.index.isin(result.index)]]


# ---------------------------------------------------------------------------
# Pipeline entry point
# ---------------------------------------------------------------------------




def clean_corpus(df: pd.DataFrame, majority_vote: bool = True) -> pd.DataFrame:
    """Apply the adopted cleaning steps to the corpus, in a fixed order.

    This is the one place where the pipeline cleans the data. ``data.load`` keeps returning
    the raw corpus, so the exploration notebook can still show the defects. The pipeline
    calls ``clean_corpus(splits.attach_splits(data.load(...), ...))``: the split is
    attached first because step 5 must know which rows are test rows. The split assigns
    whole contracts, so dropping or merging rows afterwards cannot break it.

    Every step logs how many rows it changed, so each change to the data shows up in the
    run log. Steps (in order, as decided in notebooks/01_data_exploration.ipynb):

    1. Drop broken rows (:func:`artifact_reason`): empty text, ``#NAME?``, label string.
    2. Blank titles that are label strings (:func:`is_label_string`), a label leak.
    3. :func:`clean_text` on text and title (encoding damage, control chars, fill-in
       lines, whitespace).
    4. Merge within-contract duplicates (:func:`merge_within_contract_duplicates`).
    5. Resolve conflicting labels by majority vote of dev rows (:func:`majority_label`).
    6. Mask placeholders and contact details (:func:`mask_entities`) in text and title.
    7. Fix subtopic typos (:data:`SUBTOPIC_TYPOS`).

    Afterwards ``input_text`` is rebuilt from the cleaned title and text, exactly as
    ``data.load`` builds it. Inference must apply the text steps 3 and 6 to user input as
    well, otherwise the model sees a different kind of text than it was trained on.

    ``majority_vote=False`` skips step 5 (used for the ablation in notebook 02, which
    separates the effect of relabelling from the text fixes).

    Needs ``is_test`` (from ``splits.attach_splits``). Returns a new frame; ``df`` is not
    modified. Rows keep their original index and ``id`` (traceable to the raw CSV); step 4
    adds ``merged_ids`` and ``merged_titles``.
    """
    if "is_test" not in df:
        raise ValueError("clean_corpus needs is_test: call splits.attach_splits first")
    out = df.copy()

    # 1. Broken rows. They are not clauses: there is nothing for the model to learn from
    # them (the label string even states the answer), and they would distort length stats.
    reasons = out["text"].map(artifact_reason)
    broken = reasons.notna()
    for row_id, reason in zip(out.loc[broken, "id"], reasons[broken]):
        log.info("Clean 1: dropping row id %s (%s)", row_id, reason)
    out = out[~broken].copy()
    log.info("Clean 1: dropped %d broken rows, %d remain", int(broken.sum()), len(out))

    # 2. Label strings as titles ("payment:methods"). The title is part of the model input,
    # so these would hand the annotation to the model. Blank them (NaN, like the titles that
    # are missing anyway) rather than drop the rows, whose texts are fine.
    label_title = out["title"].map(is_label_string).astype(bool)
    for row_id, title in zip(out.loc[label_title, "id"], out.loc[label_title, "title"]):
        log.debug("Clean 2: blanking label title of row id %s (%r)", row_id, title)
    out["title"] = out["title"].astype(object).mask(label_title)
    log.info("Clean 2: blanked %d titles that were label strings", int(label_title.sum()))

    # 3. Text repair. Fixes defects only (no lowercasing), so the wording the model sees
    # is the wording of the contract.
    for col in ("text", "title"):
        n = _apply_to_column(out, col, clean_text)
        log.info("Clean 3: clean_text changed %d %ss", n, col)

    # 4. Within-contract duplicates. Some annotators gave a clause a second topic by copying
    # the row; merging keeps both topics in one row and stops the copy from counting twice.
    out["key_dedup"] = out["text"].map(dedup_key)
    n_before = len(out)
    out = merge_within_contract_duplicates(out, "key_dedup")
    log.info(
        "Clean 4: merged %d within-contract duplicate copies into %d rows, %d remain",
        n_before - len(out),
        int((out["merged_ids"].str.len() > 1).sum()),
        len(out),
    )

    # 5. Label noise across contracts: the same template or statutory clause carries
    # different topics in different contracts. Rows with the same dedup key get the
    # majority label. Only dev rows vote and only dev rows change: if test rows voted,
    # test labels would leak into training labels, and relabelling test rows would make
    # our scores incomparable to the dataset paper. Ties keep their labels.
    # Known side effect: a CV validation row can be relabelled to agree with its copy in
    # the training folds, so CV scores get a bit optimistic. Held-out test is unaffected.
    majority = majority_label(out, "key_dedup", voters=~out["is_test"])
    ties = ~out["is_test"] & majority.isna() & label_conflict_mask(out, "key_dedup")
    change = ~out["is_test"] & majority.notna() & majority.ne(out["label"])
    if not majority_vote:
        log.info("Clean 5: skipped (majority_vote=False), would relabel %d dev rows", int(change.sum()))
        change[:] = False
    for idx in out.index[change]:
        old, new = out.at[idx, "topic_list"], majority[idx]
        log.debug("Clean 5: row id %s %s -> %s", out.at[idx, "id"], old[0], new)
        # Replace the wrong first topic; keep any further topics the row had.
        out.at[idx, "topic_list"] = [new] + [t for t in old[1:] if t != new]
    out["topics"] = out["topic_list"].str.join(",")
    out["label"] = out["topic_list"].str[0]
    log.info(
        "Clean 5: relabelled %d dev rows to their group's majority; %d dev rows in tied groups kept",
        int(change.sum()),
        int(ties.sum()),
    )
    out = out.drop(columns="key_dedup")

    # 6. Masking. AGB-DE uses placeholders (<<NAME>>, example.com, fake phone numbers);
    # real AGB have real names, URLs and numbers. Mapping both to the same tokens makes
    # training text and real input look alike.
    for col in ("text", "title"):
        n = _apply_to_column(out, col, mask_entities)
        log.info("Clean 6: masked entities in %d %ss", n, col)

    # The model input was built by data.load from the raw columns: rebuild it.
    out["input_text"] = (out["title"].astype(object).fillna("") + "\n" + out["text"]).str.strip()

    # 7. Subtopic typos. The model does not read subtopics, but a misspelt subtopic would
    # become a class of its own if they are ever used (finer labels, UI).
    n = _apply_to_column(out, "subtopics", fix_subtopics)
    log.info("Clean 7: fixed subtopic typos in %d rows", n)

    log.info(
        "Clean: done, %d rows (%d test), %d multi-topic",
        len(out),
        int(out["is_test"].sum()),
        int((out["topic_list"].str.len() > 1).sum()),
    )
    return out


def label_conflict_mask(df: pd.DataFrame, key: str, label: str = "topics") -> pd.Series:
    """Boolean mask of the rows that :func:`label_conflicts` would return."""
    return pd.Series(df.index.isin(label_conflicts(df, key, label).index), index=df.index)


def _apply_to_column(df: pd.DataFrame, col: str, func) -> int:
    """Map ``func`` over ``df[col]`` in place and return how many values changed.

    Missing values are passed to ``func`` too (the cleaning functions return them
    unchanged) and never count as changed.
    """
    new = df[col].astype(object).map(func)
    changed = int((new.ne(df[col]) & df[col].notna()).sum())
    df[col] = new
    return changed
