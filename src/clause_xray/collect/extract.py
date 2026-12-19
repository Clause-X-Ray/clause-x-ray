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
        promote_section_headings(html),
        url=url,
        output_format="markdown",
        include_formatting=True,
        include_tables=True,
        include_links=False,
        include_comments=False,
        favor_recall=True,
    )
    return text or ""


# A "§ 3 Haftung" line: the strongest heading signal German AGB have.
_PARAGRAPH_HEADING = re.compile(r"^§\s*\d+[a-z]?\.?\s+\S.{0,120}$")
# Elements that may hold such a heading. Links are left out: a table of contents of links
# would otherwise turn into headings (harmless, but noise in the text).
_PROMOTE_TAGS = ("span", "div", "button", "summary", "dt", "strong", "b", "p", "label")
_INLINE = {"span", "b", "strong", "i", "em", "u", "small", "br"}


def promote_section_headings(html: str) -> str:
    """Turn elements whose whole text is a "§ N Title" heading into ``<h3>`` elements.

    Why: some shops render section headings as accordion buttons or styled ``<span>``s
    (hellofresh.de). trafilatura drops those as UI, so every clause of the document ended up
    under the first heading it did keep (84% of the rows had one title). A short element whose
    entire text is "§ N Title" is a heading in any German AGB, so promoting it is safe; only
    elements without block children are touched, so a ``<div>`` that wraps the whole section
    is never renamed. Returns the HTML unchanged if it cannot be parsed or nothing matches.
    """
    import lxml.html

    try:
        doc = lxml.html.fromstring(html)
    except (ValueError, lxml.etree.ParserError):
        return html
    n = 0
    for el in doc.iter(*_PROMOTE_TAGS):
        if any(child.tag not in _INLINE for child in el):
            continue
        text = " ".join(el.text_content().split())
        if not _PARAGRAPH_HEADING.match(text) or _TERMINAL.search(text):
            continue
        if any(a.tag in ("h1", "h2", "h3", "h4", "h5", "h6", "a") for a in el.iterancestors()):
            continue
        el.tag = "h3"
        n += 1
    return lxml.html.tostring(doc, encoding="unicode") if n else html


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
# English stop words that are not also German words: "in", "an" and "will" are German too,
# and "a" is a list marker ("a) ..."); counting them made short German clauses look English.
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
# "_" counts as a word character, so it is listed explicitly ("\\_\\_\\_" fill-in lines).
_MD_ESCAPE = re.compile(r"\\(?=[^\w\s]|_)")
# Cloudflare replaces e-mail addresses with this text when the page is saved without
# JavaScript; it is an e-mail address, so it gets the same token mask_entities uses.
_CF_EMAIL = re.compile(r"\[email(?:&#160;|\s)protected\]", re.IGNORECASE)
# Code fences that trafilatura emits around <pre> blocks; no text of their own.
_CODE_FENCE = re.compile(r"^`{3,}\w*$")
_INLINE_TAG = re.compile(
    r"</?(?:u|b|i|em|strong|span|sup|sub|small)\b[^>]*>", re.IGNORECASE
)
# Page furniture that survives extraction: skip links, print buttons, language banners.
# Only short rows are checked, and only at the *start* of the row (like filter._FORM_NAV):
# "drucken" inside "Sie können den Vertragstext ausdrucken" or "Cookies" in a consent clause
# is contract text, while a row that *begins* with "Drucken" or "Cookie-Einstellungen" is a
# button. "... springen" (skip links) is the one pattern anchored at the end.
_UI_NOISE = re.compile(
    r"^\W*(?:(?:direkt )?zum (?:haupt)?inhalt|inhalt überspringen|zum (?:footer|seitenende)"
    r"|drucken|als pdf|pdf herunterladen|herunterladen|adobe reader|browser|cookie"
    r"|nach oben\W*$)"
    r"|\bspringen\W*$",
    re.IGNORECASE,
)
UI_NOISE_MAX_CHARS = 150
# The language test needs enough words: with 3-7 words one English-looking word decides it.
NOISE_LANGUAGE_MIN_WORDS = 8


def _strip_md(line: str) -> str:
    line = _INLINE_TAG.sub("", _MD_ESCAPE.sub("", line))
    line = _CF_EMAIL.sub("[EMAIL]", line)
    return _EMPHASIS.sub("", line).strip()


def is_noise(text: str) -> bool:
    """True for page furniture and English UI text that is not part of the AGB.

    Must not drop real clauses: tests check it drops none of AGB-DE's clauses.
    """
    if len(text) <= UI_NOISE_MAX_CHARS and _UI_NOISE.search(text):
        return True
    if len(_WORD.findall(text)) < NOISE_LANGUAGE_MIN_WORDS:
        return False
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
        # "## ### 6. Widerrufsrecht" (a heading inside a heading in the HTML): drop every marker.
        return _strip_md(m.group(1)).lstrip("# ").strip() or None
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


# "1.2Verträge" / "20.Salvatorische Klausel" / "§3Haftung": the space after the number is
# missing (the HTML had the number and the text in separate elements). Only before a
# capitalised word, so "1.1.2024" or "3.5x" are left alone.
_NUMBER_NO_SPACE = re.compile(
    r"^(§\s*\d+[a-z]?\.?|\(\d{1,2}\)|\d{1,2}(?:\.\d{1,2})*\.?)(?=[A-ZÄÖÜ][a-zäöüß])"
)
# Page furniture at the start of a line ("nach oben" back-to-top links). A line that is
# nothing but furniture is treated like a blank line; otherwise the hard-wrap rule would
# glue it to the next paragraph ("nach oben Zur Nutzung unseres Angebots ...", sofatutor).
_LEADING_FURNITURE = re.compile(
    r"^(?:nach oben|zurück nach oben|zum seitenanfang|seitenanfang|top|↑|▲)(?:\s+|$)",
    re.IGNORECASE,
)
# The statutory model withdrawal form (Anlage 2 zu Art. 246a EGBGB). Its fill-in lines
# ("Bestellt am (*)", "Name des/der Verbraucher(s)", "Datum", the seller's address) would
# each become a fragment "clause". AGB-DE keeps the form as one row (topic withdrawal), so
# the block becomes one clause here too.
# The intro line is anchored on "... widerrufen wollen/möchten": the statutory paragraph
# "Folgen des Widerrufs" begins "Wenn Sie diesen Vertrag widerrufen, haben wir ..." and is a
# normal clause, not a form (it used to start a form block that swallowed the next headings).
_FORM_START = re.compile(
    r"^(?:[\d.]+\s*)?(?:muster[-\s]?widerrufsformular|widerrufsformular(?:[-\s]?muster)?"
    r"|muster für das widerrufsformular)\b\W*$"
    r"|^\(?wenn (?:sie|du|der verbraucher) (?:den|diesen) vertrag widerrufen (?:wollen|möchten)"
    r"|^hiermit widerrufe",
    re.IGNORECASE,
)
_FORM_END = re.compile(r"unzutreffendes\s+(?:bitte\s+)?streichen", re.IGNORECASE)
# Lines the form is made of. Used to find the end of a form that has no "(*) Unzutreffendes
# streichen" line: the first line that is none of these (and not short) ends the form.
_FORM_LINE = re.compile(
    r"widerruf|formular|^an\b|bestellt am|erhalten am|name des|anschrift des|unterschrift"
    r"|folgenden (?:waren|dienstleistung)|verbraucher\(s\)|\(\s*[*♦]?\s*\)"
    r"|^datum|^\W*$|\[(?:EMAIL|TELEFON|URL|PLZ|ORT|STRASSE|NAME)\]|@|\d{5}\s|str\.|straße",
    re.IGNORECASE,
)
FORM_MAX_LINES = 25
# A form line is short (the longest, "Hiermit widerrufe(n) ich/wir ...", has about 25 words);
# a longer line is prose that follows the form. A page that puts the whole form into one
# line (dazn.com, a table row) is not affected: that line is the form's first line.
FORM_LINE_MAX_WORDS = 40
_FORM_SHORT_WORDS = 8  # short lines inside the form (company name, city) are part of it

# Paragraph numbers inside a section: "(1)", "1.", "1)" (one level only).
_PARA_NUMBER = re.compile(r"^\((\d{1,2})\)\s|^(\d{1,2})[.)]\s")
# A heading "N. Title" (not "N.k Title": the lookahead keeps sub-sections out) and a
# sub-numbered paragraph "M.k ..." below it.
_HEADING_NUMBER = re.compile(r"^(\d{1,2})[.)]\s*(?!\d)\S")
# Not a date: "15.03.2024 ..." or "1.1.2027" has a third number group and is no section.
_SUB_NUMBER = re.compile(r"^(\d{1,2})\.\d{1,2}\b(?!\.\d)")


def _clean_line(line: str) -> str:
    """Strip a raw text line, drop leading page furniture and insert a missing number space."""
    line = line.strip()
    plain = _strip_md(line)
    if _CODE_FENCE.match(plain):
        return ""
    if _LEADING_FURNITURE.match(plain):
        rest = _LEADING_FURNITURE.sub("", plain, count=1).strip()
        if not rest:
            return ""
        line = plain = rest
    # Checked on the text without markup ("**1.1**Mit" is "1.1Mit" once the bold is gone);
    # the line is then continued without its markup, which only the heading rules read,
    # and a numbered line is recognised as a heading by its number, not its bold.
    if _NUMBER_NO_SPACE.match(plain):
        line = _NUMBER_NO_SPACE.sub(r"\1 ", plain, count=1)
    return line


def _form_line_text(line: str) -> str:
    """A form line without markdown (also heading ``#``s), table pipes and list markers."""
    return _LIST_ITEM.sub("", _strip_md(line.replace("|", " ")).lstrip("\\-•*# ")).strip()


def _fix_titles(sections: list[dict]) -> None:
    """Repair section titles in place (numbering drift and repeated "1.").

    Two problems seen in the pilot crawl (home24.de, hellogetsafe.com): every heading is its
    own one-item ordered list in the HTML, so the markdown numbers them all "1.", while the
    paragraphs below say "3.1", "3.2". The text numbering is the one the shop wrote, so it wins:

    1. a heading "N. Title" whose first sub-numbered paragraph is "M.k" with M != N becomes
       "M. Title";
    2. if at least three headings in the document say "1." (the one-item-list pattern),
       the remaining unconfirmed "1." headings after the first are numbered on from the
       previous heading.
    """
    ones = sum(1 for s in sections if (m := _HEADING_NUMBER.match(s["title"])) and m.group(1) == "1")
    prev: int | None = None
    for sec in sections:
        m = _HEADING_NUMBER.match(sec["title"])
        if not m:
            continue
        n = old = int(m.group(1))
        sub = next(
            (int(sm.group(1)) for c in sec["clauses"] if (sm := _SUB_NUMBER.match(c["text"]))),
            None,
        )
        if sub is not None and sub != n:
            n = sub
        elif sub is None and n == 1 and ones >= 3 and prev is not None:
            n = prev + 1
        if n != old:  # only the number changes; the rest of the title stays as written
            sec["title"] = str(n) + sec["title"][len(m.group(1)) :]
        prev = n


def split_clauses(text: str) -> list[dict[str, str]]:
    """Split AGB text into ``[{"title": section heading, "text": paragraph}, ...]``.

    Rules (chosen to match AGB-DE's granularity, see the module docstring):
    - a heading line starts a new section; headings with no paragraph before the next
      heading (tables of contents, the document title) produce no clauses;
    - every other line is a paragraph = one clause;
    - a line right below an unfinished line (no blank line, no final punctuation) continues it;
    - list items are appended to the paragraph before them when that paragraph exists in
      the same section (they complete its sentence: "... indem wir: - ... - ..."),
    - the model withdrawal form (Muster-Widerrufsformular) is kept as one clause, as in
      AGB-DE, instead of one fragment per fill-in line;
    - leading page furniture ("nach oben") is removed and a missing space after a number
      ("1.2Verträge") inserted;
    - if paragraph numbering restarts at (1) inside a section, a heading was missed: the
      stale title is blanked rather than wrongly given to the next section's clauses;
    - section numbers in titles are repaired from the text (:func:`_fix_titles`);
    - markdown markup is removed and :func:`clean.clean_text` applied; fragments shorter
      than :data:`MIN_CLAUSE_CHARS` are dropped (stray labels, "Stand: 01/2026" stays), and so
      is page furniture (:func:`is_noise`: skip links, print buttons, English banners).
    """
    sections: list[dict] = [{"title": "", "clauses": []}]
    last_in_section: dict[str, str] | None = None
    last_para_no = 0  # last paragraph number seen in the current section
    blank_before = True
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        line = _clean_line(lines[i])
        i += 1
        if not line:
            blank_before = True
            continue
        # Model withdrawal form: collect the whole block into one clause. Checked first, so
        # its lines are neither joined to the paragraph above nor taken as headings.
        if _FORM_START.search(_form_line_text(line)):
            parts = [_form_line_text(line)]
            ended = bool(_FORM_END.search(line))
            while not ended and i < len(lines) and len(parts) < FORM_MAX_LINES:
                nxt = _clean_line(lines[i])
                if not nxt:
                    i += 1
                    continue
                body = _form_line_text(nxt)
                n_words = len(body.split())
                is_form = n_words <= _FORM_SHORT_WORDS or (
                    bool(_FORM_LINE.search(body)) and n_words <= FORM_LINE_MAX_WORDS
                )
                # A section heading always ends the form, even one that mentions "Widerruf"
                # ("## 7. Ausschluss des Widerrufsrechts"): the form never contains one, and
                # swallowing it gives every later clause the wrong title. Section heading =
                # markdown "#" line or numbered heading. A line that is merely bold is not:
                # some shops print every line of the form in bold ("**– An:**",
                # "**– Datum**"; blinkist.com, sofatutor.com, mediamarkt.de), and those
                # lines must stay in the form; they pass the form-line test above or not.
                if not is_form or _MD_HEADING.match(nxt) or heading_text(_strip_md(nxt)):
                    break
                parts.append(body)
                i += 1
                ended = bool(_FORM_END.search(body))
            clause = {"title": sections[-1]["title"], "text": " ".join(p for p in parts if p)}
            sections[-1]["clauses"].append(clause)
            last_in_section, blank_before = None, True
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
            sections.append({"title": h, "clauses": []})
            last_in_section, last_para_no = None, 0
            continue
        is_item = bool(_LIST_ITEM.match(line))
        body = _strip_md(line)
        if is_item and last_in_section is not None:
            last_in_section["text"] += "\n" + body
            continue
        # Numbering restarts at (1) after (2) or more: a heading between them was not
        # recognised (it was dropped with the page markup). The current title belongs to the
        # previous paragraphs only; the new ones get an empty title instead of a wrong one.
        pm = _PARA_NUMBER.match(body)
        if pm:
            no = int(pm.group(1) or pm.group(2))
            if no == 1 and last_para_no >= 2:
                sections.append({"title": "", "clauses": []})
            last_para_no = no
        clause = {"title": sections[-1]["title"], "text": body}
        sections[-1]["clauses"].append(clause)
        last_in_section = clause
    _fix_titles(sections)
    out = []
    for sec in sections:
        title = clean_text(sec["title"])
        for c in sec["clauses"]:
            t = clean_text(c["text"])
            if len(t) >= MIN_CLAUSE_CHARS and not is_noise(t):
                out.append({"title": title, "text": t})
    return out
