"""From an uploaded document to the result the UI shows: text, clauses, topics, overview.

Where this fits: :mod:`server` calls :func:`extract_text` for a file upload, then
:func:`analyse` with the text and the loaded classifier. The steps are

    file bytes -> text (.txt decoded, .pdf via pypdf without headers, footers, page breaks)
    text -> clauses (``collect.extract.split_clauses``, AGB-DE granularity)
    clauses -> model input (same text steps as training, see :func:`model_input`)
    probabilities -> clauses with topic, runner-up and "unsure" flag
    clauses -> group counts, "Read first" jump targets, completeness list

Everything happens in memory; nothing is written to disk or logged except counts and
timings (privacy rule of the app, see ``docs/app-plan.md``).
"""

from __future__ import annotations

import codecs
import io
import logging
import re
import time
from collections import Counter
from typing import Any

import numpy as np

from clause_xray import clean
from clause_xray.app import topics
from clause_xray.app.classifier import Classifier
from clause_xray.app.language import is_probably_german, language_warning
from clause_xray.collect.extract import language_scores, split_clauses

log = logging.getLogger(__name__)

# An AGB is typically 10k-60k characters; 200k leaves room for long ones and keeps one
# request to about a minute of CPU time. Larger inputs are almost surely not one AGB.
MAX_TEXT_CHARS = 200_000
# PDF files carry fonts and images besides the text, so the byte limit is looser.
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
ALLOWED_SUFFIXES = (".txt", ".pdf")

# "This does not look like shop AGB": the model was trained on AGB of online shops selling
# goods (AGB-DE). On other contracts (gyms, streaming, SaaS, courses, travel) it is unsure much
# more often, so the share of unsure clauses (top-1 below topics.UNSURE_THRESHOLD, the same
# flag the result view shows) is a cheap out-of-scope signal that needs no second model.
# Derived offline by scripts/scope_threshold.py from saved gbert-base-seed43 predictions on 45
# collected AGB the model never trained on, plus the AGB-DE test contracts (numbers in
# docs/app.md): at >= 20% it flagged 15 of 20 service/subscription AGB, 1 of 23 goods shops
# (Zalando, 21%) and none of the 17 AGB-DE test contracts (max 8.8%).
SCOPE_UNSURE_SHARE = 0.20
# Below this many clauses one or two unsure clauses swing the share too much to say anything.
SCOPE_MIN_CLAUSES = 10


class InputError(Exception):
    """The input cannot be classified; ``message`` is shown to the user as is.

    Messages are German, formal "Sie", like the whole UI: the frontend shows them unchanged
    near the upload form, so they are written for the user, not for a developer.
    """

    def __init__(self, message: str, status_code: int = 422):
        super().__init__(message)
        self.message = message
        self.status_code = status_code


def de_int(n: int) -> str:
    """``n`` with German thousands separators ("200.000"), for messages shown to the user."""
    return f"{n:,}".replace(",", ".")


def check_text(text: str) -> str:
    """Return ``text`` if it is non-empty and within :data:`MAX_TEXT_CHARS`, else raise."""
    if not text or not text.strip():
        raise InputError(
            "Das Dokument ist leer. Fügen Sie den AGB-Text ein oder laden Sie eine .txt- oder "
            ".pdf-Datei hoch."
        )
    if len(text) > MAX_TEXT_CHARS:
        raise InputError(
            f"Das Dokument hat {de_int(len(text))} Zeichen; die Grenze liegt bei "
            f"{de_int(MAX_TEXT_CHARS)}. Laden Sie bitte nur eine AGB auf einmal hoch.",
            status_code=413,
        )
    return text


# Share of U+0000 / U+FFFD characters above which a decoded .txt is taken as wrongly decoded
# or binary: a real text file has none or a stray one, a misread file has them everywhere.
MAX_BAD_CHAR_SHARE = 0.01
# Share of NUL bytes that marks UTF-16 without a BOM: ASCII-range text in UTF-16 has a NUL in
# every second byte (50%); umlauts and other letters lower that, so the bar is well below.
UTF16_NUL_SHARE = 0.2


def decode_txt(data: bytes) -> str:
    """Text of a ``.txt`` upload: UTF-16 (BOM or NUL pattern), UTF-8, else Windows-1252.

    Why UTF-16 first: Windows PowerShell 5.1 writes UTF-16 LE with ``Out-File`` and ``>``, and
    Notepad's "Unicode" is the same. Decoded as Windows-1252 such a file is every letter
    followed by NUL ("G e l t u n g ..."), which would be classified as garbage clauses
    without any error. A file that still decodes to many NUL / replacement characters is
    rejected with a message instead of being classified.
    """
    if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        text = data.decode("utf-16", errors="replace")  # the BOM tells the byte order
    elif data.count(0) >= UTF16_NUL_SHARE * len(data):
        # No BOM: the NULs are the high bytes of Latin letters. In little endian they sit
        # at odd positions ("G\0e\0"), in big endian at even ones.
        odd = data[1::2].count(0)
        even = data[0::2].count(0)
        text = data.decode("utf-16-le" if odd >= even else "utf-16-be", errors="replace")
    else:
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            # The usual encoding of German text files saved on Windows.
            text = data.decode("cp1252", errors="replace")
    bad = text.count("\x00") + text.count("\ufffd")
    if bad > max(5, MAX_BAD_CHAR_SHARE * len(text)):
        raise InputError(
            "Die Textdatei konnte nicht gelesen werden: Sie enthält keinen reinen Text in einer "
            "bekannten Kodierung (UTF-8, UTF-16 oder Windows-1252). Speichern Sie die Datei als "
            "UTF-8-Text oder fügen Sie den Text ein."
        )
    return text


# Page furniture in PDFs. Only dashes and spaces may surround the number: "(1)" or "3." on
# a line of its own is a paragraph or section number, not a page number.
_PAGE_LABEL = re.compile(
    r"^[-–—\s]*(?:seite|page|s\.)\s*\d+(?:\s*(?:von|of|/)\s*\d+)?[-–—\s]*$", re.IGNORECASE
)
# "2", "- 2 -", "2 / 5": dropped only at the top or bottom of a page (a bare number inside a
# page can be part of a table or a wrapped line), while "Seite 2 von 5" goes anywhere.
_BARE_PAGE_NUMBER = re.compile(r"^[-–—\s]*\d{1,3}(?:\s*/\s*\d{1,3})?[-–—\s]*$")
# Header and footer lines are looked for among the first and last lines of each page only, so
# a body line that happens to repeat (a short paragraph number, "Widerrufsbelehrung") stays.
EDGE_LINES = 3
# A line on at least this share of pages (and at least 3 pages) is a running header/footer.
REPEAT_PAGE_SHARE = 0.5
REPEAT_MIN_PAGES = 3
REPEAT_MAX_CHARS = 150  # headers and footers are short; long lines are body text
# Line-end hyphenation: "zumut-" + "bar ..." -> "zumutbar ...". Only before a lowercase
# letter: "Online-" + "Shop" or "E-" + "Mail" keep their hyphen (an uppercase start means a
# real compound or a list), and "Bild-" + "und Tonträger" is a word pair, not a split word.
_HYPHEN_BREAK = re.compile(
    r"(?<=[a-zäöüß])[-\u00ad]\n(?=[a-zäöüß])(?!(?:und|oder|bzw|sowie|als|bis)\b)"
)


def _furniture_key(line: str) -> str:
    """Comparison key for header/footer lines: digits ignored, so "Seite 2 von 5" on page 2
    and "Seite 3 von 5" on page 3 count as the same line."""
    return re.sub(r"\d+", "#", " ".join(line.split())).lower()


def pdf_pages_to_text(pages: list[str]) -> str:
    """Join the text of PDF pages into one text that looks like the training text.

    The model was trained on AGB-DE, whose text comes from web pages: no running headers or
    footers, no page numbers, no hyphenation at line ends, no page breaks inside a sentence.
    PDF text has all of these, and each one becomes a wrong clause or a broken word:

    - lines that repeat at the top or bottom of most pages (running header/footer, compared
      without digits) are dropped, and so are page-number lines;
    - pages are joined with a single line break, not a blank line, so the clause splitter's
      continuation rule (a line below an unfinished line continues it) merges a sentence
      that runs over a page break;
    - a word hyphenated at a line end is rejoined ("zumut-" + "bar" -> "zumutbar").
    """
    page_lines = [[ln.rstrip() for ln in page.splitlines()] for page in pages]

    def edges(lines: list[str]) -> list[int]:
        idx = [i for i, ln in enumerate(lines) if ln.strip()]
        return sorted(set(idx[:EDGE_LINES] + idx[-EDGE_LINES:]))

    repeated: set[str] = set()
    if len(pages) >= REPEAT_MIN_PAGES:
        counts: Counter[str] = Counter()
        for lines in page_lines:
            counts.update(
                {_furniture_key(lines[i]) for i in edges(lines) if len(lines[i].strip()) <= REPEAT_MAX_CHARS}
            )
        need = max(REPEAT_MIN_PAGES, REPEAT_PAGE_SHARE * len(pages))
        repeated = {k for k, n in counts.items() if n >= need}

    kept_pages = []
    dropped = 0
    for lines in page_lines:
        edge = set(edges(lines))
        kept = []
        for i, ln in enumerate(lines):
            at_edge = i in edge
            if (at_edge and (_furniture_key(ln) in repeated or _BARE_PAGE_NUMBER.match(ln))) or (
                _PAGE_LABEL.match(ln.strip())
            ):
                dropped += 1
                continue
            kept.append(ln)
        kept_pages.append("\n".join(kept).strip("\n"))
    if dropped:
        log.debug("Dropped %d header/footer/page-number lines from %d PDF pages", dropped, len(pages))
    text = "\n".join(p for p in kept_pages if p.strip())
    return _HYPHEN_BREAK.sub("", text)


def extract_text(filename: str, data: bytes) -> str:
    """Text of an uploaded ``.txt`` or ``.pdf`` file, decided by the file name's suffix.

    ``.txt``: see :func:`decode_txt`. ``.pdf``: the text layer of every page via pypdf,
    cleaned of page furniture by :func:`pdf_pages_to_text`. Scanned PDFs have no text layer
    and are rejected with a message instead of an empty result.
    """
    suffix = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if suffix not in ALLOWED_SUFFIXES:
        raise InputError("Nur .txt- und .pdf-Dateien werden unterstützt.", status_code=415)
    if not data:
        raise InputError("Die Datei ist leer.")
    if suffix == ".txt":
        return decode_txt(data)
    from pypdf import PdfReader
    from pypdf.errors import DependencyError, PyPdfError

    try:
        reader = PdfReader(io.BytesIO(data))
        # Many published PDFs are "encrypted" only with an owner password (no editing) and
        # open with an empty user password; only a real user password stops us.
        if reader.is_encrypted and not reader.decrypt(""):
            raise InputError(
                "Die PDF-Datei ist passwortgeschützt. Speichern Sie sie zuerst ohne Passwort."
            )
        pages = [page.extract_text() or "" for page in reader.pages]
    except DependencyError as e:
        # AES-encrypted PDFs need the optional `cryptography` package, which we do not ship,
        # even when they open without a password.
        log.warning("Could not read an uploaded PDF (%s)", type(e).__name__)
        raise InputError(
            "Diese PDF-Datei ist verschlüsselt, und verschlüsselte PDF-Dateien werden noch nicht "
            "unterstützt. Fügen Sie den Text in das Textfeld ein oder speichern Sie die PDF-Datei "
            "ohne Verschlüsselung."
        ) from e
    except (PyPdfError, ValueError, KeyError, TypeError, NotImplementedError, RecursionError) as e:
        # Damaged or unusual files: pypdf raises PdfReadError, ParseError, LimitReachedError
        # (all PyPdfError), NotImplementedError for unsupported stream filters, and deeply
        # nested objects can hit the recursion limit. The type is enough for the log; the
        # message may quote the file's content.
        log.warning("Could not read an uploaded PDF (%s)", type(e).__name__)
        raise InputError(
            "Die PDF-Datei konnte nicht gelesen werden. Ist es eine gültige PDF-Datei?"
        ) from e
    text = pdf_pages_to_text(pages)
    if not text.strip():
        raise InputError(
            "Die PDF-Datei enthält keine Textebene (vermutlich ein Scan). Fügen Sie den Text in "
            "das Textfeld ein oder verwenden Sie eine PDF-Datei mit markierbarem Text."
        )
    return text


def model_input(title: str, text: str) -> str:
    """Build the model input for one clause exactly as training built it.

    Training text went through ``clean.clean_corpus`` steps 2, 3 and 6, then
    ``title + "\\n" + text``, stripped. Here:
    - step 3 (``clean_text``) is already applied by ``split_clauses`` to title and text;
    - step 2: a title that is a label string ("payment:methods") is blanked;
    - step 6 (``mask_entities``): e-mails, URLs, phone numbers, IBANs become [EMAIL], [URL],
      ... as in the masked training data. Without it the model would see real contact
      details where it was trained on placeholders.
    The steps that change rows or labels (drop, merge, majority vote) do not apply to a
    single new clause. Masking is for the model only: the UI shows the unmasked text.
    """
    if clean.is_label_string(title):
        title = ""
    return (clean.mask_entities(title) + "\n" + clean.mask_entities(text)).strip()


def analyse(text: str, classifier: Classifier) -> dict[str, Any]:
    """Split ``text`` into clauses, classify them and build the overview.

    Returns a JSON-ready dict: ``clauses`` (document order), ``groups`` (overview order, with
    counts, unsure counts and the first clause of each), ``missing_topics`` (completeness
    list; each with the first unsure clause of that topic, or None),
    ``topic_labels``, ``unsure_threshold``, ``stats``, ``model``, ``language_warning``
    (a German message when the text is probably not German, else None) and ``scope_warning``
    (see :func:`scope_warning`; ``{"unsure_share": ...}`` or None). Raises
    :class:`InputError` for empty or oversized text or text without clauses.
    """
    t0 = time.perf_counter()
    check_text(text)
    parts = split_clauses(text)
    if not parts:
        # The splitter drops English paragraphs as page furniture (see app.language), so an
        # English AGB ends here: say why, instead of the generic message below.
        if not is_probably_german(text):
            raise InputError(
                "Keine Klauseln gefunden: Der Text scheint nicht auf Deutsch zu sein. Derzeit "
                "werden nur deutschsprachige AGB von Online-Shops unterstützt."
            )
        raise InputError(
            "Keine Klauseln gefunden. Der Text sollte die Allgemeinen Geschäftsbedingungen (AGB) "
            "eines Online-Shops sein, mit Überschriften und Absätzen."
        )
    t_split = time.perf_counter() - t0

    t1 = time.perf_counter()
    probs = np.asarray(classifier.predict_proba([model_input(p["title"], p["text"]) for p in parts]))
    t_model = time.perf_counter() - t1
    if probs.shape != (len(parts), len(classifier.labels)):
        raise RuntimeError(f"classifier returned shape {probs.shape} for {len(parts)} clauses")

    labels = classifier.labels
    top2 = np.argsort(-probs, axis=1)[:, :2]
    clauses = []
    for i, (part, (a, b)) in enumerate(zip(parts, top2)):
        topic, conf = labels[a], float(probs[i, a])
        clauses.append(
            {
                "id": i,
                "title": part["title"],
                "text": part["text"],
                "topic": topic,
                "group": topics.TOPIC_TO_GROUP[topic],
                "confidence": round(conf, 4),
                "topic_2": labels[b],
                "confidence_2": round(float(probs[i, b]), 4),
                "unsure": conf < topics.UNSURE_THRESHOLD,
            }
        )

    groups = []
    for g in topics.GROUPS:
        members = [c for c in clauses if c["group"] == g.id]
        groups.append(
            {
                "id": g.id,
                "name": g.name,
                "topics": list(g.topics),
                "read_first": g.read_first,
                "count": len(members),
                # Counts and jump targets include unsure clauses (they are in the document
                # and may well be about the topic); the UI says so when all of them are.
                "unsure_count": sum(c["unsure"] for c in members),
                "first_clause_id": members[0]["id"] if members else None,
            }
        )

    # Found = at least one clause with this topic at >= the threshold: an unsure guess is
    # not evidence that the AGB covers the topic. But it is not nothing either: the UI would
    # otherwise list "Withdrawal (1 clause)" under Read first and "No clause about withdrawal
    # found" under Not found for the same clause. So a missing topic names its first unsure
    # match, and the UI says "only an unsure match found" with a link to it.
    found = {c["topic"] for c in clauses if not c["unsure"]}
    first_unsure: dict[str, int] = {}
    for c in clauses:
        if c["unsure"]:
            first_unsure.setdefault(c["topic"], c["id"])
    missing = [
        {
            "topic": t,
            "label": topics.TOPIC_LABELS[t],
            "group": topics.TOPIC_TO_GROUP[t],
            "unsure_match_clause_id": first_unsure.get(t),
        }
        for t in topics.EXPECTED_TOPICS
        if t not in found
    ]

    n_unsure = sum(c["unsure"] for c in clauses)
    # The model only knows German AGB. A text in another language is still classified (the
    # user may want the result anyway), but the result says the topics are unreliable.
    warning = language_warning(text)
    if warning:
        # The share is a number about the text, not text from it: safe to log.
        de, en = language_scores(text)
        log.warning("Text is probably not German (German stop words %.2f, English %.2f)", de, en)
    scope = scope_warning(n_unsure, len(clauses), language_flagged=warning is not None)
    if scope:
        log.info("Many unsure clauses (%.0f%%): document probably not shop AGB", 100 * scope["unsure_share"])
    total = time.perf_counter() - t0
    # Counts and timings only: no clause text, no title, no file name.
    log.info(
        "Classified %d clauses (%d unsure, %d expected topics not found) from %d characters "
        "in %.2fs (split %.2fs, model %.2fs)",
        len(clauses), n_unsure, len(missing), len(text), total, t_split, t_model,
    )
    return {
        "clauses": clauses,
        "groups": groups,
        "missing_topics": missing,
        "expected_topics": list(topics.EXPECTED_TOPICS),
        "topic_labels": topics.TOPIC_LABELS,
        "unsure_threshold": topics.UNSURE_THRESHOLD,
        "stats": {
            "clauses": len(clauses),
            "unsure": n_unsure,
            "characters": len(text),
            "seconds": round(total, 3),
        },
        "model": {"name": classifier.name, "device": classifier.device},
        "language_warning": warning,
        "scope_warning": scope,
    }


def scope_warning(n_unsure: int, n_clauses: int, language_flagged: bool = False) -> dict[str, float] | None:
    """``{"unsure_share": share}`` when the document probably is not shop AGB, else None.

    Fires when at least ``SCOPE_MIN_CLAUSES`` clauses and at least ``SCOPE_UNSURE_SHARE`` of
    them are unsure. The UI words the message (it shows the share as a percentage). Not raised
    on top of the language warning: a non-German text is unsure everywhere for another reason,
    and that warning already says the result is unreliable.
    """
    if language_flagged or n_clauses < SCOPE_MIN_CLAUSES:
        return None
    share = n_unsure / n_clauses
    if share < SCOPE_UNSURE_SHARE:
        return None
    return {"unsure_share": round(share, 4)}
