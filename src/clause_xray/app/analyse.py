"""From an uploaded document to the result the UI shows: text, clauses, topics, overview.

Where this fits: :mod:`server` calls :func:`extract_text` for a file upload, then
:func:`analyse` with the text and the loaded classifier. The steps are

    file bytes -> text (.txt decoded, .pdf via pypdf)
    text -> clauses (``collect.extract.split_clauses``, AGB-DE granularity)
    clauses -> model input (same text steps as training, see :func:`model_input`)
    probabilities -> clauses with topic, runner-up and "unsure" flag
    clauses -> group counts, "Read first" jump targets, completeness list

Everything happens in memory; nothing is written to disk or logged except counts and
timings (privacy rule of the app, see ``docs/app-plan.md``).
"""

from __future__ import annotations

import io
import logging
import time
from typing import Any

import numpy as np

from clause_xray import clean
from clause_xray.app import topics
from clause_xray.app.classifier import Classifier
from clause_xray.collect.extract import split_clauses

log = logging.getLogger(__name__)

# An AGB is typically 10k-60k characters; 200k leaves room for long ones and keeps one
# request to about a minute of CPU time. Larger inputs are almost surely not one AGB.
MAX_TEXT_CHARS = 200_000
# PDF files carry fonts and images besides the text, so the byte limit is looser.
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
ALLOWED_SUFFIXES = (".txt", ".pdf")


class InputError(Exception):
    """The input cannot be classified; ``message`` is shown to the user as is."""

    def __init__(self, message: str, status_code: int = 422):
        super().__init__(message)
        self.message = message
        self.status_code = status_code


def check_text(text: str) -> str:
    """Return ``text`` if it is non-empty and within :data:`MAX_TEXT_CHARS`, else raise."""
    if not text or not text.strip():
        raise InputError("The document is empty. Paste the AGB text or upload a .txt or .pdf file.")
    if len(text) > MAX_TEXT_CHARS:
        raise InputError(
            f"The document has {len(text):,} characters; the limit is {MAX_TEXT_CHARS:,}. "
            "Upload one AGB at a time.",
            status_code=413,
        )
    return text


def extract_text(filename: str, data: bytes) -> str:
    """Text of an uploaded ``.txt`` or ``.pdf`` file, decided by the file name's suffix.

    ``.txt``: UTF-8 (with or without BOM), else Windows-1252, the usual encoding of German
    text files saved on Windows. ``.pdf``: the text layer of every page, via pypdf. Scanned
    PDFs have no text layer and are rejected with a message instead of an empty result.
    """
    suffix = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if suffix not in ALLOWED_SUFFIXES:
        raise InputError("Only .txt and .pdf files are supported.", status_code=415)
    if not data:
        raise InputError("The file is empty.")
    if suffix == ".txt":
        try:
            return data.decode("utf-8-sig")
        except UnicodeDecodeError:
            return data.decode("cp1252", errors="replace")
    from pypdf import PdfReader
    from pypdf.errors import DependencyError, PdfReadError

    locked = InputError("The PDF is password-protected. Save it without a password first.")
    try:
        reader = PdfReader(io.BytesIO(data))
        # Many published PDFs are "encrypted" only with an owner password (no editing) and
        # open with an empty user password; only a real user password stops us.
        if reader.is_encrypted and not reader.decrypt(""):
            raise locked
        pages = [page.extract_text() or "" for page in reader.pages]
    except DependencyError as e:
        # AES-encrypted PDFs need the optional `cryptography` package, which we do not ship.
        raise locked from e
    except (PdfReadError, ValueError, KeyError, TypeError) as e:
        # pypdf raises several error types on damaged files; the type is enough for the log.
        log.warning("Could not read an uploaded PDF (%s)", type(e).__name__)
        raise InputError("The PDF could not be read. Is it a valid PDF file?") from e
    text = "\n\n".join(pages)
    if not text.strip():
        raise InputError(
            "The PDF has no text layer (probably a scan). Copy the text into the text field "
            "or use a PDF with selectable text."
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
    counts and the first clause of each), ``missing_topics`` (completeness list),
    ``topic_labels``, ``unsure_threshold``, ``stats`` and ``model``. Raises
    :class:`InputError` for empty or oversized text or text without clauses.
    """
    t0 = time.perf_counter()
    check_text(text)
    parts = split_clauses(text)
    if not parts:
        raise InputError(
            "No clauses found. The text should be the terms and conditions (AGB) of a shop, "
            "with headings and paragraphs."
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
                "first_clause_id": members[0]["id"] if members else None,
            }
        )

    # Found = at least one clause with this topic at >= the threshold: an unsure guess is
    # not evidence that the AGB covers the topic.
    found = {c["topic"] for c in clauses if not c["unsure"]}
    missing = [
        {
            "topic": t,
            "label": topics.TOPIC_LABELS[t],
            "group": topics.TOPIC_TO_GROUP[t],
        }
        for t in topics.EXPECTED_TOPICS
        if t not in found
    ]

    n_unsure = sum(c["unsure"] for c in clauses)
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
    }
