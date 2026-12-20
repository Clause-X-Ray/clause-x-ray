"""Reference cases for the browser version: Python input -> output, written to a JSON fixture.

Where this fits: the browser build (``docs/app-plan.md`` step 5b, ``frontend/src/core/``)
runs ports of the text pipeline in TypeScript: clause splitting, text cleaning and masking,
.txt decoding, PDF page cleaning, the language check, the scope warning and the result
overview. The Python functions stay the reference. This module runs them on a fixed set of
inputs and writes ``frontend/src/core/__fixtures__/parity.json``; the Vitest suite
(``frontend/src/core/parity.test.ts``) runs the TypeScript ports on the same inputs and
expects the same outputs. ``tests/test_parity.py`` rebuilds the cases and fails when the
committed fixture is out of date, so a change to the Python side cannot silently drift from
the browser side.

Where the inputs come from (no collected shop texts, which must stay out of the repo):

- every string literal in the existing test modules (``tests/test_collect.py``,
  ``tests/test_clean.py``, ``tests/test_app.py``), including concatenations of module
  constants such as ``"## Widerruf\\n\\n" + FORM``: they were written to exercise exactly
  the rules that need porting;
- a few random strings from the alphabet ``test_clean.py`` uses for its property test, with
  a fixed seed, which reach the regex corner cases (control characters, NBSP, "?" repairs);
- small hand-written cases for what the tests only cover through the HTTP API (encodings,
  error messages, the result overview with a deterministic fake classifier).

Run: ``uv run --group app python scripts/write_parity_fixture.py`` (offline, no model).
"""

from __future__ import annotations

import ast
import base64
import codecs
import json
import logging
import random
from pathlib import Path
from typing import Any

from clause_xray import clean
from clause_xray.app import analyse, language, topics
from clause_xray.collect import extract
from clause_xray.data import REPO_ROOT

log = logging.getLogger(__name__)

FIXTURE_PATH = REPO_ROOT / "frontend" / "src" / "core" / "__fixtures__" / "parity.json"
TEST_MODULES = ("test_collect.py", "test_clean.py", "test_app.py")
# Literals shorter than this are labels and ids ("a", "text"), not texts worth comparing.
MIN_LITERAL_CHARS = 4
# Long generated strings ("a." * 20000 in the regex-speed test) would bloat the fixture;
# the TypeScript side has its own speed test.
MAX_LITERAL_CHARS = 5000
RANDOM_SEED = 0
RANDOM_CASES = 60
# Same alphabet as tests/test_clean.py's property test, plus a few heading/list characters.
RANDOM_ALPHABET = "abcuoAOUäöüßxyzÄ019 .,;:-()/§%&!?'\"\n\t_…<>@#*" + "\x02\u00a0\u00ad"


# ---------------------------------------------------------------------------
# Collecting the test strings
# ---------------------------------------------------------------------------


class _Unknown(Exception):
    """An expression that is not a plain string built from literals and constants."""


def _eval_str(node: ast.AST, names: dict[str, str]) -> str:
    """Value of ``node`` if it is a string built from literals, module constants, ``+``,
    ``* int`` and ``.replace(str, str)``; raises :class:`_Unknown` otherwise.

    A tiny evaluator instead of ``eval``: test modules are code, and only these few,
    side-effect-free forms are needed to rebuild texts like ``"## Widerruf\\n\\n" + FORM``.
    """
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.Name) and node.id in names:
        return names[node.id]
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _eval_str(node.left, names) + _eval_str(node.right, names)
    if (
        isinstance(node, ast.BinOp)
        and isinstance(node.op, ast.Mult)
        and isinstance(node.right, ast.Constant)
        and isinstance(node.right.value, int)
    ):
        return _eval_str(node.left, names) * node.right.value
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "replace"
        and len(node.args) == 2
        and not node.keywords
    ):
        return _eval_str(node.func.value, names).replace(
            _eval_str(node.args[0], names), _eval_str(node.args[1], names)
        )
    raise _Unknown


def test_strings(tests_dir: Path = REPO_ROOT / "tests") -> list[str]:
    """All strings the test modules build from literals, in file order, without duplicates.

    Module-level constants are resolved first (in order), so an expression inside a test
    function that uses them (``"## Widerruf\\n\\n" + form``) is rebuilt where possible.
    Expressions that need runtime values (f-strings, function calls) are skipped.
    """
    found: dict[str, None] = {}
    for name in TEST_MODULES:
        tree = ast.parse((tests_dir / name).read_text(encoding="utf-8"))
        names: dict[str, str] = {}
        for stmt in tree.body:
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                try:
                    names[stmt.targets[0].id] = _eval_str(stmt.value, names)
                except _Unknown:
                    pass
        for node in ast.walk(tree):
            # Only maximal expressions: the parts of "a" + B are visited too, which is fine
            # (each part is a test string on its own), but f-string pieces are not texts.
            if isinstance(node, ast.JoinedStr):
                continue
            try:
                value = _eval_str(node, names)
            except _Unknown:
                continue
            if MIN_LITERAL_CHARS <= len(value) <= MAX_LITERAL_CHARS:
                found.setdefault(value, None)
    return list(found)


def random_strings(n: int = RANDOM_CASES, seed: int = RANDOM_SEED) -> list[str]:
    """``n`` random strings from :data:`RANDOM_ALPHABET`, reproducible through ``seed``."""
    rng = random.Random(seed)
    return ["".join(rng.choice(RANDOM_ALPHABET) for _ in range(rng.randint(0, 80))) for _ in range(n)]


# ---------------------------------------------------------------------------
# Cases per ported function
# ---------------------------------------------------------------------------

# .txt uploads: the encodings decode_txt handles (UTF-8 with and without BOM, UTF-16 with
# and without BOM in both byte orders, Windows-1252 with its undefined bytes) and the two
# rejections (binary data, a misread file).
_TXT_SAMPLE = "§ 1 Geltungsbereich\nDie Gewährleistung für Mängel richtet sich nach dem Gesetz. Preise in €.\n"
TXT_CASES: list[tuple[str, bytes]] = [
    ("utf-8", _TXT_SAMPLE.encode("utf-8")),
    ("utf-8 with BOM", codecs.BOM_UTF8 + _TXT_SAMPLE.encode("utf-8")),
    ("utf-16 LE with BOM", codecs.BOM_UTF16_LE + _TXT_SAMPLE.encode("utf-16-le")),
    ("utf-16 BE with BOM", codecs.BOM_UTF16_BE + _TXT_SAMPLE.encode("utf-16-be")),
    ("utf-16 LE without BOM", _TXT_SAMPLE.encode("utf-16-le")),
    ("utf-16 BE without BOM", _TXT_SAMPLE.encode("utf-16-be")),
    ("utf-16 LE odd length", codecs.BOM_UTF16_LE + _TXT_SAMPLE.encode("utf-16-le") + b"A"),
    ("windows-1252", _TXT_SAMPLE.encode("cp1252")),
    ("windows-1252 undefined bytes", "Preis: 5 €, Größe".encode("cp1252") + b" \x81\x8d\x8f\x90\x9d ok"),
    ("binary", bytes(range(256)) * 2),
    ("nul padded", b"\x00\x00\x00abc\x00\x00\x00" * 20),
    ("cp1252 with a few NULs", ("Gültig " * 100).encode("cp1252") + b"\x00\x00"),
]

PDF_PAGE_CASES: list[list[str]] = [
    ["1. Geltungsbereich\nDiese Bedingungen gelten.\n- 1 -", "Seite 2\n(1) Der Vertrag kommt zustande.\n2"],
    ["Bestellung im Online-\nShop per E-\nMail und zumut-\nbar"],
    [
        f"Shop GmbH - AGB - Seite {i} von 4\n{i}. Abschnitt\nText des Abschnitts {i} mit Inhalt.\n"
        f"Zeile mit Trenn-\nung und Bild-\nund Ton.\n   \n{i}"
        for i in range(1, 5)
    ],
    ["", "   \n\n", "Nur eine Zeile"],
    ["Kopf\nA\nB\nC\nD\nFuß", "Kopf\nE\nF\nG\nH\nFuß", "Kopf\nI\nJ\nK\nL\nFuß"],
    ["Page 1 of 3\nText (1)\n3.\n– 7 –", "S. 4/9\nweiter-\nhin gilt\n12 / 40"],
]

def make_pdf(pages: list[list[str]], footers: list[str] | None = None) -> bytes:
    """A minimal PDF, one text line per string (ASCII, Helvetica), like tests/test_app.py's
    builder: real PDF syntax, so pypdf here and pdf.js in the browser both read it."""

    def esc(s: str) -> str:
        return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    n = len(pages)
    kids = " ".join(f"{4 + 2 * i} 0 R" for i in range(n))
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kids}] /Count {n} >>",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    for i, lines in enumerate(pages):
        content = "BT /F1 10 Tf 14 TL 50 780 Td " + " ".join(f"({esc(line)}) Tj T*" for line in lines) + " ET"
        if footers:
            content += f" BT /F1 8 Tf 50 30 Td ({esc(footers[i])}) Tj ET"
        objects.append(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {5 + 2 * i} 0 R >>"
        )
        objects.append(f"<< /Length {len(content)} >>\nstream\n{content}\nendstream")
    out = b"%PDF-1.4\n"
    offsets = []
    for i, obj in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n{obj}\nendobj\n".encode("latin-1")
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    out += "".join(f"{o:010d} 00000 n \n" for o in offsets).encode()
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return out


# Whole PDF files: pypdf's text (here) and pdf.js's text (frontend) both go through
# pdf_pages_to_text; these cases check that the two extractors give the same lines for
# simple PDFs. Real PDFs can differ in spacing; the cleaning steps are what must match.
PDF_FILE_CASES: list[tuple[list[list[str]], list[str] | None]] = [
    (
        [
            ["1. Geltungsbereich", "Diese Bedingungen gelten fuer alle Bestellungen im Shop.", "",
             "2. Lieferung", "Die Lieferung erfolgt innerhalb von drei Werktagen, sofern dies dem Kunden"],
            ["zumut-", "bar ist und die Ware vorraetig ist.", "", "3. Zahlung",
             "Die Zahlung erfolgt per Rechnung oder Bild-", "und Tonkassette."],
            ["4. Haftung", "Wir haften nach den gesetzlichen Vorschriften."],
        ],
        [f"Shop GmbH - AGB - Seite {i} von 3" for i in (1, 2, 3)],
    ),
    ([["Widerrufsrecht (Verbraucher)", "Sie koennen binnen 14 Tagen widerrufen."]], None),
]

FILE_NAME_CASES = ["agb.txt", "AGB.PDF", "agb.doc", "agb", "agb.tar.gz", ".txt", "agb.txt.pdf"]

SCOPE_CASES = [
    (0, 0, False), (2, 9, False), (9, 9, False), (1, 10, False), (2, 10, False),
    (20, 100, False), (19, 100, False), (199, 1000, False), (50, 60, True), (3, 12, False),
]


def fake_probs(n: int, labels: list[str]) -> list[list[float]]:
    """Deterministic probability rows for the overview cases (no model).

    Row ``i`` puts ``p`` on label ``(7 i) % L``, 60% of the rest on ``(7 i + 3) % L`` and
    spreads the remainder evenly, with ``p`` cycling through values on both sides of the
    unsure threshold. Top-1 and top-2 never tie, so the argsort order is well defined.
    """
    cycle = (0.91, 0.45, 0.62, 0.3, 0.5, 0.77)
    rows = []
    n_labels = len(labels)
    for i in range(n):
        p = cycle[i % len(cycle)]
        q = 0.6 * (1 - p)
        rest = (1 - p - q) / (n_labels - 2)
        row = [rest] * n_labels
        row[(7 * i) % n_labels] = p
        row[(7 * i + 3) % n_labels] = q
        rows.append(row)
    return rows


class _FixedClassifier:
    """Fake classifier returning :func:`fake_probs`; ``labels`` in AGB-DE topic order."""

    name = "parity-fake"
    device = "none"

    def __init__(self) -> None:
        self.labels = sorted(topics.ALL_TOPICS)

    def predict_proba(self, texts: list[str]):
        import numpy as np

        return np.asarray(fake_probs(len(texts), self.labels))


def _same_or(before: str, after: str) -> str | None:
    return None if after == before else after


def _error_or(fn, *args) -> dict[str, Any]:
    try:
        return {"value": fn(*args)}
    except analyse.InputError as e:
        return {"error": e.message, "status": e.status_code}


def build_fixture() -> dict[str, Any]:
    """All reference cases as one JSON-ready dict (see the module docstring)."""
    texts = test_strings() + random_strings()
    log.info("Parity: %d test strings and %d random strings", len(texts) - RANDOM_CASES, RANDOM_CASES)
    lines = list(dict.fromkeys(ln for t in texts for ln in t.splitlines() if ln.strip()))
    clf = _FixedClassifier()

    analyse_cases = []
    # The overview logs one line per document; the cases are not runs worth logging.
    quiet = logging.getLogger(analyse.__name__)
    level = quiet.level
    quiet.setLevel(logging.ERROR)  # also the expected language warnings
    try:
        for i, t in enumerate(texts):
            try:
                result = analyse.analyse(t, clf)
            except analyse.InputError as e:
                # Errors are cases too (empty text, English text, no clauses).
                analyse_cases.append({"text": i, "error": e.message})
                continue
            # Model, timing and the constant tables are not per-document results; the
            # constants are compared once, below.
            for key in ("model", "topic_labels", "expected_topics", "unsure_threshold"):
                result.pop(key)
            result["stats"].pop("seconds")
            analyse_cases.append({"text": i, "result": result})
    finally:
        quiet.setLevel(level)
    # Keep documents with a few clauses and the errors: the per-function cases cover the rest.
    analyse_cases = [c for c in analyse_cases if "error" in c or c["result"]["stats"]["clauses"] >= 3][:40]

    return {
        "_comment": (
            "Generated by scripts/write_parity_fixture.py from the Python implementation; "
            "do not edit by hand. Checked by tests/test_parity.py (up to date) and "
            "frontend/src/core/parity.test.ts (TypeScript ports agree)."
        ),
        "constants": {
            "MAX_TEXT_CHARS": analyse.MAX_TEXT_CHARS,
            "MAX_UPLOAD_BYTES": analyse.MAX_UPLOAD_BYTES,
            "ALLOWED_SUFFIXES": list(analyse.ALLOWED_SUFFIXES),
            "SCOPE_UNSURE_SHARE": analyse.SCOPE_UNSURE_SHARE,
            "SCOPE_MIN_CLAUSES": analyse.SCOPE_MIN_CLAUSES,
            "UNSURE_THRESHOLD": topics.UNSURE_THRESHOLD,
            "MIN_WORDS": language.MIN_WORDS,
            "MIN_GERMAN_SHARE": language.MIN_GERMAN_SHARE,
            "LANGUAGE_WARNING": language.LANGUAGE_WARNING,
            "MIN_CLAUSE_CHARS": extract.MIN_CLAUSE_CHARS,
            "GROUPS": [
                {"id": g.id, "name": g.name, "topics": list(g.topics), "read_first": g.read_first}
                for g in topics.GROUPS
            ],
            "TOPIC_LABELS": topics.TOPIC_LABELS,
            "EXPECTED_TOPICS": list(topics.EXPECTED_TOPICS),
        },
        # Inputs once, outputs by position: keeps the fixture small. A text function's output
        # is null where it equals the input (most strings need no cleaning).
        "texts": texts,
        "lines": lines,
        "clean_text": [_same_or(t, clean.clean_text(t)) for t in texts],
        "mask_entities": [_same_or(t, clean.mask_entities(t)) for t in texts],
        "language_scores": [list(extract.language_scores(t)) for t in texts],
        "is_probably_german": [language.is_probably_german(t) for t in texts],
        "split_clauses": [extract.split_clauses(t) for t in texts],
        "heading_text": [extract.heading_text(ln) for ln in lines],
        "is_noise": [extract.is_noise(ln) for ln in lines],
        "is_label_string": [
            [t, clean.is_label_string(t)]
            for t in ["payment:methods", " withdrawal:effects ", "payment:Methods", "Payment:methods",
                      "payment: methods", "a:b", "payment:methods\n", "x"]
        ],
        "model_input": [
            [title, text, analyse.model_input(title, text)]
            for title, text in [
                ("payment:methods", "Zahlung per Rechnung an info@shop.de."),
                ("§ 2 Kontakt", "Tel. 030 1234567, www.shop-beispiel.de/agb, https://ec.europa.eu/consumers/odr"),
                ("", "IBAN DE89 3704 0044 0532 0130 00, <<NAME>>, 12345 <<STADT>>"),
                ("Titel", ""),
            ]
        ],
        "decode_txt": [
            {"name": name, "bytes_b64": base64.b64encode(data).decode("ascii"), **_error_or(analyse.decode_txt, data)}
            for name, data in TXT_CASES
        ],
        "pdf_pages_to_text": [[pages, analyse.pdf_pages_to_text(pages)] for pages in PDF_PAGE_CASES],
        "pdf_files": [
            {"bytes_b64": base64.b64encode(pdf).decode("ascii"), **_error_or(analyse.extract_text, "agb.pdf", pdf)}
            for pdf in (make_pdf(pages, footers) for pages, footers in PDF_FILE_CASES)
        ],
        "check_text": [
            {"length": n, "char": ch, **_error_or(lambda s: analyse.check_text(s) and None, ch * n)}
            for n, ch in [(0, "a"), (5, " "), (analyse.MAX_TEXT_CHARS, "a"), (analyse.MAX_TEXT_CHARS + 1, "a"),
                          (analyse.MAX_TEXT_CHARS + 1, "\U0001d400")]
        ],
        "file_suffix": [
            {"name": name, **_error_or(lambda n: analyse.extract_text(n, b"") and None, name)}
            for name in FILE_NAME_CASES
        ],
        "scope_warning": [[u, n, f, analyse.scope_warning(u, n, f)] for u, n, f in SCOPE_CASES],
        "analyse_labels": clf.labels,
        "analyse": analyse_cases,
    }


def write_fixture(path: Path = FIXTURE_PATH) -> Path:
    """Write :func:`build_fixture` to ``path`` (stable formatting, so diffs stay readable)."""
    fixture = build_fixture()
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(fixture, ensure_ascii=False, indent=0, sort_keys=True) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")
    log.info("Wrote %s (%.0f kB, %d texts, %d lines, %d overview cases)", path, len(text.encode()) / 1e3,
             len(fixture["texts"]), len(fixture["lines"]), len(fixture["analyse"]))
    return path
