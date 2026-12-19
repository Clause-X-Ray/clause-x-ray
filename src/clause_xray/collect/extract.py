"""Turn a fetched AGB page into clean text, check it is a German AGB, split it into clauses.

Where this fits: :mod:`pipeline` calls, per fetched candidate page,
:func:`html_to_text` -> :func:`agb_reason` / :func:`personal_data_reason` ->
:func:`split_clauses`. Only :func:`html_to_text` needs trafilatura (imported lazily); the
rest is pure string processing and unit-tested offline.

Clause granularity follows AGB-DE: ``title`` is the section heading ("2. Widerrufsbelehrung"),
``text`` one paragraph of that section. AGB-DE splits sections into paragraphs, not into
sentences, and keeps list items with the sentence that introduces them; we do the same.
"""

from __future__ import annotations

import re

from clause_xray.clean import clean_text

MIN_AGB_CHARS = (
    1500  # a real AGB is several pages; shorter pages are stubs or link lists
)
MIN_CLAUSE_CHARS = (
    20  # AGB-DE's shortest real clauses are sub-headings like "Widerrufsrecht"
)

# ---------------------------------------------------------------------------
# HTML -> text
# ---------------------------------------------------------------------------


def html_to_text(html: str, url: str | None = None) -> str:
    """Main content of the page as markdown-like text (headings ``#``, bold ``**``, lists ``-``).

    trafilatura removes navigation, cookie banners and footers. Markdown output keeps the
    headings, which :func:`split_clauses` needs; ``favor_recall`` because AGB pages are long
    and uniform, and the precision mode sometimes drops whole sections of them.
    """
    import trafilatura  # lazy: only the collector needs it (dependency group "collect")

    text = trafilatura.extract(
        html,
        url=url,
        output_format="markdown",
        include_formatting=True,
        include_tables=True,
        include_links=False,
        include_comments=False,
        favor_recall=True,
    )
    return text or ""


def visible_text(html: str) -> str:
    """All visible text of a page (scripts, styles and templates removed), whitespace collapsed.

    Used for the TDM statement check: trafilatura drops footers, but a reservation
    ("Text und Data Mining ... vorbehalten") usually sits in the footer or imprint block.
    """
    import lxml.html

    try:
        doc = lxml.html.fromstring(html)
    except (ValueError, lxml.etree.ParserError):
        return ""
    for bad in doc.xpath("//script|//style|//noscript|//template"):
        bad.drop_tree()
    return re.sub(r"\s+", " ", doc.text_content()).strip()


# ---------------------------------------------------------------------------
# Is it a German AGB?
# ---------------------------------------------------------------------------

_DE_STOP = {
    "der",
    "die",
    "das",
    "und",
    "oder",
    "nicht",
    "ist",
    "zu",
    "von",
    "mit",
    "den",
    "des",
    "für",
    "auf",
    "im",
    "ein",
    "eine",
    "einer",
    "wird",
    "werden",
    "sie",
    "wir",
    "sich",
    "bei",
    "nach",
    "als",
    "auch",
    "dem",
    "durch",
    "vom",
    "zur",
    "zum",
    "über",
    "unter",
    "kann",
    "können",
    "sind",
    "haben",
}
_EN_STOP = {
    "the",
    "and",
    "or",
    "not",
    "is",
    "to",
    "of",
    "with",
    "for",
    "on",
    "in",
    "a",
    "an",
    "will",
    "be",
    "you",
    "we",
    "by",
    "at",
    "as",
    "from",
    "this",
    "that",
    "are",
    "have",
    "may",
    "can",
    "any",
    "such",
}
_WORD = re.compile(r"[A-Za-zÄÖÜäöüß]+")


def language_scores(text: str) -> tuple[float, float]:
    """Share of German and of English stop words among all words.

    A stop-word count instead of a language-ID library: AGB are long, so the signal is
    strong, and it keeps the dependency list short. German prose scores ~0.25-0.35 on
    German stop words and < 0.03 on English ones.
    """
    words = [w.lower() for w in _WORD.findall(text)]
    if not words:
        return 0.0, 0.0
    de = sum(w in _DE_STOP for w in words) / len(words)
    en = sum(w in _EN_STOP for w in words) / len(words)
    return de, en


# Words typical for consumer AGB. A privacy policy or an imprint has at most one or two.
AGB_KEYWORDS = (
    "geltungsbereich",
    "vertragsschluss",
    "vertragsabschluss",
    "zustandekommen",
    "widerruf",
    "gewährleistung",
    "mängelhaftung",
    "haftung",
    "zahlung",
    "lieferung",
    "eigentumsvorbehalt",
    "kündigung",
    "laufzeit",
    "gerichtsstand",
    "streitbeilegung",
    "vertragspartner",
)
# At least one of these must occur: they mark contract terms, while e.g. "Haftung" and
# "Zahlung" also show up in privacy policies and FAQ pages.
AGB_CORE = (
    "geltungsbereich",
    "vertragsschluss",
    "vertragsabschluss",
    "zustandekommen",
    "vertragspartner",
    "gewährleistung",
    "mängelhaftung",
    "eigentumsvorbehalt",
    "laufzeit",
)
MIN_KEYWORDS = 4
# Words that dominate a privacy policy (which also mentions "Zahlung", "Haftung", ...).
PRIVACY_TERMS = ("personenbezogen", "datenschutz", "dsgvo", "einwilligung", "cookie")


def agb_reason(text: str) -> tuple[str, str] | None:
    """Return ``(kind, reason)`` if ``text`` is *not* a German consumer AGB, else None.

    ``kind`` is "not German" or "not an AGB" (used for the skip summary).
    """
    if len(text) < MIN_AGB_CHARS:
        return "not an AGB", f"too short ({len(text)} characters, need {MIN_AGB_CHARS})"
    de, en = language_scores(text)
    if en > de:
        return (
            "not German",
            f"not German (German stop words {de:.0%}, English {en:.0%})",
        )
    if de < 0.12:
        # Few stop words in either language: a link list or a page of headings, not prose.
        # (Pilot run: vodafone.de/agb, an index of product-specific AGB, scored 8% German.)
        return (
            "not an AGB",
            f"little running text (German stop words {de:.0%}): a link list or index page?",
        )
    low = text.lower()
    found = [k for k in AGB_KEYWORDS if k in low]
    if len(found) < MIN_KEYWORDS or not any(k in low for k in AGB_CORE):
        return (
            "not an AGB",
            f"not an AGB (keywords found: {', '.join(found) or 'none'})",
        )
    # A privacy policy that mentions contracts still talks mostly about data processing.
    privacy = sum(low.count(k) for k in PRIVACY_TERMS)
    contract = sum(low.count(k) for k in AGB_KEYWORDS)
    if privacy > contract:
        return (
            "not an AGB",
            f"looks like a privacy policy ({privacy} privacy vs {contract} contract terms)",
        )
    return None


# ---------------------------------------------------------------------------
# Personal data
# ---------------------------------------------------------------------------

_EMAIL = re.compile(r"\b[\w.+-]{1,64}@(?:[\w-]{1,63}\.){1,10}[\w-]{2,63}\b")
_PHONE = re.compile(r"(?<![\w.,])(?:\+\d{1,3}|0)[\d /()-]{7,25}\d(?!\w)")
MAX_EMAILS = 8
MAX_PHONES = 10


def personal_data_reason(text: str) -> str | None:
    """Reason to skip a page that holds more contact data than an imprint block, else None.

    An AGB names the seller (company, address, managing directors, one or two contact
    addresses), which is fine. Many distinct e-mail addresses or phone numbers mean a staff
    or branch directory, i.e. personal data beyond the legal representatives: we skip
    those pages instead of trying to cut the directory out. Stored clause texts are
    additionally masked with :func:`clean.mask_entities`.
    """
    emails = {e.lower() for e in _EMAIL.findall(text)}
    phones = {re.sub(r"\D", "", p) for p in _PHONE.findall(text)}
    if len(emails) > MAX_EMAILS or len(phones) > MAX_PHONES:
        return f"personal data: {len(emails)} e-mail addresses, {len(phones)} phone numbers"
    return None


# ---------------------------------------------------------------------------
# Clause splitting
# ---------------------------------------------------------------------------

_MD_HEADING = re.compile(r"^#{1,6}\s+(.*)$")
_BOLD_LINE = re.compile(r"^\*\*(.+?)\*\*:?$")
# "§ 3 Haftung", "3. Haftung", "3) Haftung", "3.2 Lieferzeiten", "IV. Haftung"
_NUMBERED_HEADING = re.compile(
    # The space after "20." is sometimes missing ("20.Salvatorische Klausel", dazn.com).
    r"^(?:§\s*\d+[a-z]?\.?\s+|\d{1,2}(?:\.\d{1,2})*(?:[.)]\s*|\s+)|[IVX]{1,5}\.\s*)(\S.*)$"
)
_TERMINAL = re.compile(r"[.!?:;][\"'“”‘’)]*$")
_LIST_ITEM = re.compile(r"^(?:[-*•]|[a-z]\))\s+")
_EMPHASIS = re.compile(r"\*\*|__|(?<!\w)\*(?!\s)|(?<!\s)\*(?!\w)")


# trafilatura's markdown escapes punctuation ("3\\." for "3.") and lets a few inline tags
# through ("<u>...</u>").
_MD_ESCAPE = re.compile(r"\\(?=[^\w\s])")
_INLINE_TAG = re.compile(
    r"</?(?:u|b|i|em|strong|span|sup|sub|small)\b[^>]*>", re.IGNORECASE
)
# Page furniture that survives extraction: skip links, print buttons, language banners.
# Only short clauses are checked, so a real clause mentioning "drucken" is never dropped.
_UI_NOISE = re.compile(
    r"zum (?:haupt)?inhalt|inhalt überspringen|zum (?:footer|seitenende)|springen$"
    r"|drucken|als pdf|adobe reader|herunterladen|browser|cookie|^nach oben$",
    re.IGNORECASE,
)
UI_NOISE_MAX_CHARS = 150


def _strip_md(line: str) -> str:
    line = _INLINE_TAG.sub("", _MD_ESCAPE.sub("", line))
    return _EMPHASIS.sub("", line).strip()


def is_noise(text: str) -> bool:
    """True for page furniture and English UI text that is not part of the AGB."""
    if len(text) <= UI_NOISE_MAX_CHARS and _UI_NOISE.search(text):
        return True
    de, en = language_scores(text)
    return en > 0.1 and en > de


def heading_text(line: str) -> str | None:
    """Return the heading if ``line`` is a section heading, else None.

    Headings: markdown ``#`` lines, lines that are bold as a whole, and short numbered lines
    without a sentence ending ("3. Haftung" yes, "3.1 Der Vertrag kommt ... zustande." no).
    """
    line = line.strip()
    m = _MD_HEADING.match(line)
    if m:
        return _strip_md(m.group(1)) or None
    m = _BOLD_LINE.match(line)
    if m and len(m.group(1)) <= 120:
        return _strip_md(m.group(1)) or None
    plain = _strip_md(line)
    m = _NUMBERED_HEADING.match(plain)
    if m:
        rest = m.group(1)
        if (
            len(rest) <= 120
            and len(rest.split()) <= 15
            and not re.search(r"[.;:,]$", rest)
            and rest[:1].isupper()
        ):
            return plain
    return None


def split_clauses(text: str) -> list[dict[str, str]]:
    """Split AGB text into ``[{"title": section heading, "text": paragraph}, ...]``.

    Rules (chosen to match AGB-DE's granularity, see the module docstring):
    - a heading line starts a new section; headings with no paragraph before the next
      heading (tables of contents, the document title) produce no clauses;
    - every other line is a paragraph = one clause;
    - a line right below an unfinished line (no blank line, no final punctuation) continues it;
    - list items are appended to the paragraph before them when that paragraph exists in
      the same section (they complete its sentence: "... indem wir: - ... - ..."),
    - markdown markup is removed and :func:`clean.clean_text` applied; fragments shorter
      than :data:`MIN_CLAUSE_CHARS` are dropped (stray labels, "Stand: 01/2026" stays), and so
      is page furniture (:func:`is_noise`: skip links, print buttons, English banners).
    """
    clauses: list[dict[str, str]] = []
    title = ""
    last_in_section: dict[str, str] | None = None
    blank_before = True
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            blank_before = True
            continue
        # Hard-wrapped paragraphs (some pages break lines inside a sentence, e.g. ebay.de):
        # a line directly below an unfinished line continues it. Checked before heading
        # detection, because a wrapped "14 Tagen nach Erhalt ..." looks like "14 Heading".
        if (
            not blank_before
            and last_in_section is not None
            and not _TERMINAL.search(last_in_section["text"])
            and not _MD_HEADING.match(line)
            and not _LIST_ITEM.match(line)
        ):
            last_in_section["text"] += " " + _strip_md(line)
            continue
        blank_before = False
        h = heading_text(line)
        if h is not None:
            title, last_in_section = h, None
            continue
        is_item = bool(_LIST_ITEM.match(line))
        body = _strip_md(line)
        if is_item and last_in_section is not None:
            last_in_section["text"] += "\n" + body
            continue
        clause = {"title": title, "text": body}
        clauses.append(clause)
        last_in_section = clause
    out = []
    for c in clauses:
        t = clean_text(c["text"])
        if len(t) >= MIN_CLAUSE_CHARS and not is_noise(t):
            out.append({"title": clean_text(c["title"]), "text": t})
    return out
