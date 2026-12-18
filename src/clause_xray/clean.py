"""Text cleaning helpers for AGB-DE clauses.

Where this fits: ``notebooks/01_data_exploration.ipynb`` inspects the raw corpus and shows
the before/after effect of each function here. Nothing in the training pipeline calls this
module yet; adopting a step means calling it explicitly (e.g. on ``df["text"]`` after
``data.load()``), so every change to model inputs stays a visible, deliberate decision.

All text functions are pure: ``str`` in, ``str`` out, no pandas and no global state, so the
same code can run on the training CSV and later on user-uploaded AGB at inference time.
The few DataFrame helpers at the bottom only read their input and return new objects.

Design rule: the cleaning steps (:func:`clean_text`) fix things that are *wrong* in the data
(encoding damage, control characters, messy whitespace). Masking (:func:`mask_entities`) and
the duplicate key (:func:`dedup_key`) change *meaning-free* surface details and are separate,
opt-in steps.
"""

from __future__ import annotations

import re
import unicodedata

import pandas as pd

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
# never valid German, but it is valid inside URLs ("invoice?fee=0"), so URLs are skipped.
_LOST_UMLAUT = re.compile(r"([aouAOU])\?(?=[a-zäöüß])")
_UMLAUT = {"a": "ä", "o": "ö", "u": "ü", "A": "Ä", "O": "Ö", "U": "Ü"}
_URL = re.compile(
    r"(?:https?://|www\.)\S+|\b[\w.-]+\.(?:com|de|net|org|eu)/\S*", re.IGNORECASE
)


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


def clean_text(text: str) -> str:
    """Apply all *fixing* steps in a safe order. Does not mask or lowercase.

    Order matters: Unicode first (so later regexes see composed characters), control chars
    before whitespace (they become spaces that must then be collapsed), repairs before
    whitespace (the repair inserts a space).
    """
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
_URL_ANY = re.compile(
    r"(?:https?://|www\.)\S+[\w/]"
    r"|\b[\w-]+(?:\.[\w-]+)*\.(?:com|de|net|org|eu|info)\b(?:/\S*[\w/])?",
    re.IGNORECASE,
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
    ("[EMAIL]", re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")),
    ("[URL]", _URL_ANY),
    # Country code + 2 digits + digit groups: IBANs, but also VAT IDs ("DE398517849" with
    # spaces) and SEPA creditor IDs. All are identifiers without topic meaning, hence "[ID]".
    ("[ID]", re.compile(r"\b[A-Z]{2}\d{2}(?: ?[\dA-Z]{2,4}){3,8}\b")),
    # Phone/fax: German numbers start with 0 or +; at least 9 characters so that years,
    # regulation numbers ("2016/679"), prices and section numbers are not hit.
    ("[TELEFON]", re.compile(r"(?<![\w.,])(?:\+\d{1,3}|0)[\d /()-]{7,}\d(?!\w|,\d)")),
    # Postcode only right before a city placeholder: a bare 5-digit number is too ambiguous.
    # (AGB-DE anonymized postcodes as "000000", six digits, hence \d{5,6}.)
    ("[PLZ]", re.compile(r"\b\d{5,6}(?=\s+\[ORT\])")),
]


def mask_entities(text: str) -> str:
    """Replace placeholders and contact details with neutral bracket tokens.

    Why: AGB-DE was anonymized with ``<<NAME>>``, ``<<STADT>>``, ``example.com``,
    ``hello@example.com`` and fake numbers like ``00 00 12345678``. Real AGB contain real
    names, URLs and phone numbers instead. Mapping *both* the dataset placeholders and real
    contact details to the same tokens (``[NAME]``, ``[EMAIL]``, ...) means a model trained
    on masked AGB-DE sees the same kind of input at inference time. Real shop names cannot
    be found by regex; that part of the domain shift remains. URLs of public services
    (see ``KEEP_URL_DOMAINS``) are kept because they carry topic information.
    """
    for token, pattern in _MASKS:
        text = pattern.sub(_mask_url if token == "[URL]" else token, text)
    return text


# ---------------------------------------------------------------------------
# 5. Duplicates and artifacts
# ---------------------------------------------------------------------------

# Leading enumeration: "(1)", "2.1", "4.2.", "§ 3", "a)", "IV." - shops renumber copied
# template clauses, so the number must not make two otherwise identical clauses differ.
_LEADING_ENUM = re.compile(
    r"^\s*(?:§\s*)?(?:\(?\d+(?:\.\d+)*\.?\)?|\(?[a-zA-Z]\)|[IVX]+\.)\s*"
)


def dedup_key(text: str) -> str:
    """Return an aggressive normalization of ``text`` for finding near-duplicates.

    clean_text + mask_entities + lowercase + leading enumeration removed + punctuation
    removed + whitespace collapsed. Only for *comparing* texts, never as model input.
    """
    text = mask_entities(clean_text(text)).lower()
    text = _LEADING_ENUM.sub("", text)
    text = re.sub(r"[^\w\[\]]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


_EXCEL_ERRORS = {"#NAME?", "#VALUE!", "#REF!", "#DIV/0!", "#N/A", "#NUM!", "#NULL!"}
_LABEL_LIKE = re.compile(r"^[a-z]+[A-Za-z]*:[a-z]+[A-Za-z]*$")


def artifact_reason(text: str) -> str | None:
    """Return why ``text`` is not a real clause, or None if it looks fine.

    Catches the three broken rows found in AGB-DE: an empty text, a spreadsheet error value
    (``#NAME?``: the cell started with "=" or "-" and a spreadsheet tried to evaluate it)
    and a subtopic label pasted into the text column (``withdrawal:effects``).
    """
    s = text.strip()
    if not s:
        return "empty"
    if s in _EXCEL_ERRORS:
        return "spreadsheet error value"
    if _LABEL_LIKE.match(s):
        return "label instead of text"
    return None


# Typos in the ``subtopics`` column (not used by the pipeline yet, but would split classes).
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


def label_conflicts(df: pd.DataFrame, key: str, label: str = "topics") -> pd.DataFrame:
    """Rows whose ``key`` value occurs with more than one distinct ``label``.

    With ``key`` = a dedup key this lists (near-)identical texts annotated differently,
    i.e. label noise. Returned sorted by key so each group sits together.
    """
    n_labels = df.groupby(key)[label].transform("nunique")
    return df[n_labels > 1].sort_values([key, "contract"])


def majority_label(df: pd.DataFrame, key: str, label: str = "label") -> pd.Series:
    """For each row, the most frequent ``label`` among rows with the same ``key``.

    Returns NaN where the group has a tie, because then there is no evidence for either
    label and the row should be reviewed (or dropped) rather than silently relabelled.
    """

    def vote(s: pd.Series) -> object:
        counts = s.value_counts()
        if len(counts) > 1 and counts.iloc[0] == counts.iloc[1]:
            return float("nan")
        return counts.index[0]

    return df.groupby(key)[label].transform(vote)


def merge_within_contract_duplicates(df: pd.DataFrame, key: str) -> pd.DataFrame:
    """Collapse rows with the same ``key`` inside one contract into a single row.

    Why merge instead of drop: in AGB-DE some annotators gave a clause a second topic by
    duplicating the row (same text, one topic per copy) instead of writing "a,b". Dropping
    the copies would lose that topic; keeping them over-weights the contract. The merged row
    keeps the first copy's columns, ``topic_list`` becomes the union of all copies' topics in
    order of appearance (so ``label``, the first topic, is the first copy's), and ``void`` is
    1 if any copy is void. Expects the columns added by ``data.load``.
    """

    def union(lists: pd.Series) -> list[str]:
        seen: list[str] = []
        for topics in lists:
            seen.extend(t for t in topics if t not in seen)
        return seen

    groups = df.groupby(["contract", key], sort=False)
    out = df.drop_duplicates(["contract", key]).copy()
    pos = pd.MultiIndex.from_frame(out[["contract", key]])
    out["topic_list"] = groups["topic_list"].agg(union).reindex(pos).to_numpy()
    out["topics"] = out["topic_list"].str.join(",")
    out["label"] = out["topic_list"].str[0]
    if "void" in out:
        out["void"] = groups["void"].max().reindex(pos).to_numpy()
    return out
