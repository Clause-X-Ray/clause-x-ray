"""Tests for the local app (``clause_xray.app``) with a fake classifier.

No model files and no torch needed: :class:`FakeClassifier` has the same interface as
``GbertClassifier`` and decides by keywords, so every expected number below follows from
the sample text.
"""

from __future__ import annotations

import json
import logging
import tempfile

import numpy as np
import pytest

pytest.importorskip("fastapi")  # dependency group "app"
from fastapi.testclient import TestClient

from clause_xray.app import analyse as analyse_mod
from clause_xray.app import language, server, topics
from clause_xray.app.classifier import MODEL_DIR_ENV, resolve_model_dir

# One marker word per clause, so the logging test can check none of them leaks.
SAMPLE = """\
1. Geltungsbereich
Diese Allgemeinen Geschaeftsbedingungen gelten fuer alle Bestellungen im Shop Zebrafink.

2. Zahlung
Die Zahlung erfolgt per Rechnung oder PayPal. Fragen an kasse@zebrafink-shop.de bitte.

3. Widerrufsrecht
Sie haben das Recht, binnen vierzehn Tagen ohne Angabe von Gruenden zu widerrufen.

4. Sonstiges
Sollte eine Bestimmung unwirksam sein, bleibt der Rest des Vertrages Okapi wirksam.
"""
SECRET_WORDS = ("Zebrafink", "zebrafink-shop", "Okapi", "vierzehn")


class FakeClassifier:
    """Keyword rules instead of a model; records the inputs it was given."""

    name = "fake-model"
    device = "cpu"

    def __init__(self) -> None:
        self.labels = list(topics.ALL_TOPICS)
        self.inputs: list[str] = []

    def _row(self, top: str, p_top: float, second: str, p_second: float) -> np.ndarray:
        rest = (1.0 - p_top - p_second) / (len(self.labels) - 2)
        row = np.full(len(self.labels), rest)
        row[self.labels.index(top)] = p_top
        row[self.labels.index(second)] = p_second
        return row

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        self.inputs.extend(texts)
        rows = []
        for t in texts:
            low = t.lower()
            if "widerruf" in low:
                rows.append(self._row("withdrawal", 0.9, "warranty", 0.05))
            elif "zahlung" in low:
                rows.append(self._row("payment", 0.8, "prices", 0.1))
            elif "geltungsbereich" in low:
                rows.append(self._row("applicability", 0.7, "conclusionOfContract", 0.2))
            else:  # the model "hesitates": below the 50% threshold
                rows.append(self._row("severability", 0.4, "liability", 0.35))
        return np.array(rows)


@pytest.fixture
def fake() -> FakeClassifier:
    return FakeClassifier()


@pytest.fixture
def client(fake: FakeClassifier) -> TestClient:
    return TestClient(server.create_app(fake, static_dir=None))


def make_pdf(lines: list[str]) -> bytes:
    """A minimal one-page PDF with one text line per entry (ASCII, Helvetica)."""
    return make_multipage_pdf([lines])


def make_multipage_pdf(pages: list[list[str]], footers: list[str] | None = None) -> bytes:
    """A minimal PDF, one page per entry, one text line per string (ASCII, Helvetica).

    ``footers``: optional text drawn near the bottom of each page, after the body, the way
    real PDFs put running footers and page numbers.
    """

    def esc(s: str) -> str:
        return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    n = len(pages)
    # Objects: 1 catalog, 2 pages, 3 font, then per page: page object, content stream.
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


def check_sample_result(r: dict) -> None:
    """What the fake classifier gives for SAMPLE, from whichever input route."""
    assert [c["topic"] for c in r["clauses"]] == [
        "applicability",
        "payment",
        "withdrawal",
        "severability",
    ]
    assert [c["id"] for c in r["clauses"]] == [0, 1, 2, 3]
    assert r["clauses"][2]["title"] == "3. Widerrufsrecht"
    assert r["stats"]["clauses"] == 4
    assert r["model"] == {"name": "fake-model", "device": "cpu"}


# ---------------------------------------------------------------------------
# Input routes
# ---------------------------------------------------------------------------


def test_classify_pasted_text(client: TestClient):
    resp = client.post("/api/classify", json={"text": SAMPLE})
    assert resp.status_code == 200, resp.text
    check_sample_result(resp.json())


def test_classify_txt_upload(client: TestClient):
    resp = client.post(
        "/api/classify", files={"file": ("agb.txt", SAMPLE.encode("utf-8"), "text/plain")}
    )
    assert resp.status_code == 200, resp.text
    check_sample_result(resp.json())


def test_txt_upload_in_windows_1252_is_decoded(client: TestClient):
    text = SAMPLE.replace("Gruenden", "Gründen")
    resp = client.post("/api/classify", files={"file": ("agb.TXT", text.encode("cp1252"))})
    assert resp.status_code == 200, resp.text
    assert "Gründen" in resp.json()["clauses"][2]["text"]


def test_classify_pdf_upload(client: TestClient):
    pdf = make_pdf(SAMPLE.splitlines())
    resp = client.post("/api/classify", files={"file": ("agb.pdf", pdf, "application/pdf")})
    assert resp.status_code == 200, resp.text
    check_sample_result(resp.json())


def test_pdf_without_text_layer_is_rejected_with_a_message(client: TestClient):
    resp = client.post("/api/classify", files={"file": ("scan.pdf", make_pdf([]))})
    assert resp.status_code == 422
    assert "keine Textebene" in resp.json()["detail"]


def test_broken_pdf_is_rejected(client: TestClient):
    resp = client.post("/api/classify", files={"file": ("x.pdf", b"%PDF-1.4 not really")})
    assert resp.status_code == 422
    assert "konnte nicht gelesen werden" in resp.json()["detail"]


def test_other_file_types_are_rejected(client: TestClient):
    resp = client.post("/api/classify", files={"file": ("agb.docx", b"PK\x03\x04")})
    assert resp.status_code == 415
    assert ".txt- und .pdf" in resp.json()["detail"]


# ---------------------------------------------------------------------------
# PDF artefacts and text encodings
# ---------------------------------------------------------------------------

THREE_PAGES = [
    [
        "1. Geltungsbereich",
        "Diese Bedingungen gelten fuer alle Bestellungen im Shop.",
        "",
        "2. Lieferung",
        "Die Lieferung erfolgt innerhalb von drei Werktagen, sofern dies dem Kunden",
    ],
    [
        "zumut-",
        "bar ist und die Ware vorraetig ist.",
        "",
        "3. Zahlung",
        "Die Zahlung erfolgt per Rechnung oder Bild-",
        "und Tonkassette.",
    ],
    ["4. Haftung", "Wir haften nach den gesetzlichen Vorschriften."],
]


def test_pdf_headers_footers_page_breaks_and_hyphenation_are_repaired(client: TestClient):
    footers = [f"Shop GmbH - AGB - Seite {i} von 3" for i in (1, 2, 3)]
    pdf = make_multipage_pdf(THREE_PAGES, footers=footers)
    r = client.post("/api/classify", files={"file": ("agb.pdf", pdf)}).json()
    texts = [c["text"] for c in r["clauses"]]
    # The running footer is gone, not turned into clauses or glued to a sentence.
    assert not any("Seite" in t or "Shop GmbH" in t for t in texts), texts
    # The sentence over the page break is one clause, and the split word is whole again.
    assert texts[1] == (
        "Die Lieferung erfolgt innerhalb von drei Werktagen, sofern dies dem Kunden "
        "zumutbar ist und die Ware vorraetig ist."
    )
    # "Bild-" + "und ..." is a word pair: the hyphen stays.
    assert texts[2] == "Die Zahlung erfolgt per Rechnung oder Bild- und Tonkassette."
    assert [c["title"] for c in r["clauses"]] == [
        "1. Geltungsbereich",
        "2. Lieferung",
        "3. Zahlung",
        "4. Haftung",
    ]


def test_pdf_page_number_lines_are_dropped():
    pages = [
        "1. Geltungsbereich\nDiese Bedingungen gelten.\n- 1 -",
        "Seite 2\n(1) Der Vertrag kommt zustande.\n2",
    ]
    text = analyse_mod.pdf_pages_to_text(pages)
    assert text == (
        "1. Geltungsbereich\nDiese Bedingungen gelten.\n(1) Der Vertrag kommt zustande."
    )


def test_pdf_hyphenation_keeps_real_compounds():
    text = analyse_mod.pdf_pages_to_text(["Bestellung im Online-\nShop per E-\nMail und zumut-\nbar"])
    assert text == "Bestellung im Online-\nShop per E-\nMail und zumutbar"


@pytest.mark.parametrize(
    "encoding,bom",
    [("utf-16", b""), ("utf-16-le", b"\xff\xfe"), ("utf-16-be", b"\xfe\xff"), ("utf-16-le", b"")],
)
def test_utf16_txt_upload_is_decoded(client: TestClient, encoding: str, bom: bytes):
    # Windows PowerShell 5.1 `Out-File` / `>` and Notepad "Unicode" write UTF-16 LE with BOM.
    # ("utf-16" adds its own BOM; the others are given one explicitly or none at all.)
    text = SAMPLE.replace("Gruenden", "Gründen")
    data = bom + text.encode(encoding)
    resp = client.post("/api/classify", files={"file": ("agb.txt", data)})
    assert resp.status_code == 200, resp.text
    r = resp.json()
    check_sample_result(r)
    assert "Gründen" in r["clauses"][2]["text"]


@pytest.mark.parametrize(
    "data",
    [
        bytes(range(256)) * 50,  # binary file renamed to .txt
        b"Geltung\x00\x00\x00\x00\x00\x00\x00\x00 der AGB\x00\x00\x00" * 200,  # NUL-heavy
    ],
)
def test_garbage_txt_upload_is_rejected(client: TestClient, fake: FakeClassifier, data: bytes):
    resp = client.post("/api/classify", files={"file": ("agb.txt", data)})
    assert resp.status_code == 422
    assert "konnte nicht gelesen werden" in resp.json()["detail"]
    assert fake.inputs == []


@pytest.mark.parametrize("error", ["LimitReachedError", "ParseError", "NotImplementedError", "RecursionError"])
def test_pdf_library_errors_become_a_clean_json_error(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, error: str
):
    import builtins

    import pypdf
    import pypdf.errors

    exc_type = getattr(pypdf.errors, error, None) or getattr(builtins, error)

    def broken_reader(*args, **kwargs):
        raise exc_type("limit reached in object Zebrafink")

    monkeypatch.setattr(pypdf, "PdfReader", broken_reader)
    resp = client.post("/api/classify", files={"file": ("agb.pdf", make_pdf(["x"]))})
    assert resp.status_code == 422
    assert resp.headers["content-type"].startswith("application/json")
    assert "konnte nicht gelesen werden" in resp.json()["detail"]
    assert "default-src 'self'" in resp.headers["content-security-policy"]


def test_encrypted_pdf_needing_cryptography_says_not_supported(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    import pypdf
    from pypdf.errors import DependencyError

    def aes_reader(*args, **kwargs):
        raise DependencyError("cryptography is required for AES algorithm")

    monkeypatch.setattr(pypdf, "PdfReader", aes_reader)
    resp = client.post("/api/classify", files={"file": ("agb.pdf", make_pdf(["x"]))})
    assert resp.status_code == 422
    assert "verschlüsselte PDF-Dateien werden noch nicht unterstützt" in resp.json()["detail"]


# ---------------------------------------------------------------------------
# Empty and oversized input
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("text", ["", "   \n\t  "])
def test_empty_text_is_rejected(client: TestClient, text: str):
    resp = client.post("/api/classify", json={"text": text})
    assert resp.status_code == 422
    assert "leer" in resp.json()["detail"]


def test_empty_file_is_rejected(client: TestClient):
    resp = client.post("/api/classify", files={"file": ("agb.txt", b"")})
    assert resp.status_code == 422


def test_text_without_clauses_is_rejected(client: TestClient):
    resp = client.post("/api/classify", json={"text": "Hallo"})
    assert resp.status_code == 422
    assert "Keine Klauseln gefunden" in resp.json()["detail"]


def test_missing_text_field_is_rejected(client: TestClient):
    assert client.post("/api/classify", json={"txt": SAMPLE}).status_code == 400
    assert client.post("/api/classify", content=b"not json").status_code == 400


def test_oversized_text_is_rejected(client: TestClient, fake: FakeClassifier):
    resp = client.post("/api/classify", json={"text": "a" * (analyse_mod.MAX_TEXT_CHARS + 1)})
    assert resp.status_code == 413
    assert "Grenze" in resp.json()["detail"]
    assert fake.inputs == []  # rejected before the model


def test_oversized_upload_is_rejected_by_content_length(client: TestClient):
    big = b"a" * (analyse_mod.MAX_UPLOAD_BYTES + 100 * 1024)
    resp = client.post("/api/classify", files={"file": ("agb.txt", big)})
    assert resp.status_code == 413
    assert "größer als" in resp.json()["detail"]


@pytest.mark.parametrize("size_delta", [-100, 0])
def test_file_up_to_exactly_the_upload_limit_passes_the_size_checks(
    client: TestClient, size_delta: int
):
    # The drop zone allows files up to MAX_UPLOAD_BYTES; the multipart overhead must not
    # push such a file over the limit. Not a real PDF, so after the size checks it is
    # rejected as unreadable (422), not as too large (413).
    data = b"%PDF-1.4 " + b"0" * (analyse_mod.MAX_UPLOAD_BYTES + size_delta - 9)
    resp = client.post("/api/classify", files={"file": ("agb.pdf", data)})
    assert resp.status_code == 422, resp.text
    assert "konnte nicht gelesen werden" in resp.json()["detail"]


def test_file_one_byte_over_the_upload_limit_is_rejected(client: TestClient):
    # Within the multipart overhead slack, so only the per-file check can stop it.
    data = b"%PDF-1.4 " + b"0" * (analyse_mod.MAX_UPLOAD_BYTES + 1 - 9)
    resp = client.post("/api/classify", files={"file": ("agb.pdf", data)})
    assert resp.status_code == 413
    assert "größer als" in resp.json()["detail"]


def test_oversized_upload_is_cut_off_while_streaming(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    # Small limits, and a body without Content-Length (chunked generator): only the
    # streaming check can stop it, before the file is parsed.
    monkeypatch.setattr(server, "MAX_UPLOAD_BYTES", 1000)
    monkeypatch.setattr(server, "MULTIPART_OVERHEAD_BYTES", 500)
    read = []
    monkeypatch.setattr(server.UploadFile, "read", lambda self, *a: read.append(1))
    boundary = "zzBOUNDARYzz"

    def body():
        yield (
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="file"; filename="agb.txt"\r\n\r\n'
        ).encode()
        for _ in range(50):
            yield b"a" * 100
        yield f"\r\n--{boundary}--\r\n".encode()

    resp = client.post(
        "/api/classify",
        content=body(),
        headers={"content-type": f"multipart/form-data; boundary={boundary}"},
    )
    assert resp.status_code == 413
    assert read == []  # cut off while streaming, not by the per-file check


def test_text_over_the_limit_after_extraction_is_rejected(client: TestClient):
    # A file below the byte limit whose text is above the character limit.
    data = b"a" * (analyse_mod.MAX_TEXT_CHARS + 1)
    resp = client.post("/api/classify", files={"file": ("agb.txt", data)})
    assert resp.status_code == 413


def test_oversized_json_body_is_rejected_by_content_length(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(server, "MAX_JSON_BYTES", 1000)
    resp = client.post(
        "/api/classify", content=b'{"text": "' + b"a" * 2000 + b'"}',
        headers={"content-type": "application/json"},
    )
    assert resp.status_code == 413
    assert "länger als" in resp.json()["detail"]


def test_oversized_json_body_without_length_is_cut_off_while_streaming(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    # A generator body is sent chunked, without Content-Length: only the streaming check
    # can stop it. (The test client may buffer the body itself, so this checks the limit,
    # not how much the client sent.)
    monkeypatch.setattr(server, "MAX_JSON_BYTES", 1000)

    def body():
        yield b'{"text": "'
        for _ in range(50):
            yield b"a" * 100
        yield b'"}'

    resp = client.post("/api/classify", content=body(), headers={"content-type": "application/json"})
    assert resp.status_code == 413


def test_multipart_content_type_is_case_insensitive(client: TestClient):
    boundary = "zzBOUNDARYzz"
    body = (
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="file"; filename="agb.txt"\r\n'
        "Content-Type: text/plain\r\n\r\n"
    ).encode() + SAMPLE.encode() + f"\r\n--{boundary}--\r\n".encode()
    resp = client.post(
        "/api/classify",
        content=body,
        headers={"content-type": f"Multipart/Form-Data; boundary={boundary}"},
    )
    assert resp.status_code == 200, resp.text
    check_sample_result(resp.json())


def test_uploads_stay_in_memory(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    # Starlette keeps uploads in a SpooledTemporaryFile, which moves to disk ("rollover")
    # above its size limit. A 3 MB file is above Starlette's default 1 MB: it must not roll over.
    rolled = []

    def no_rollover(self):
        rolled.append(True)
        raise AssertionError("upload written to disk")

    monkeypatch.setattr(tempfile.SpooledTemporaryFile, "rollover", no_rollover)
    data = ("Die Lieferung erfolgt schnell.\n" * 100_000).encode()[: 3 * 1024 * 1024]
    resp = client.post("/api/classify", files={"file": ("agb.txt", data)})
    # Parsed completely in memory; then rejected for its length, which is fine here.
    assert rolled == []
    assert resp.status_code == 413
    assert "Zeichen" in resp.json()["detail"]


# ---------------------------------------------------------------------------
# The result: groups, completeness, unsure marks, model input
# ---------------------------------------------------------------------------


def test_group_counts_and_jump_targets(client: TestClient):
    r = client.post("/api/classify", json={"text": SAMPLE}).json()
    groups = {g["id"]: g for g in r["groups"]}
    assert [g["id"] for g in r["groups"]] == [g.id for g in topics.GROUPS]
    assert {k: g["count"] for k, g in groups.items() if g["count"]} == {
        "contract": 1,
        "payment": 1,
        "withdrawal": 1,
        "other": 1,
    }
    assert sum(g["count"] for g in r["groups"]) == len(r["clauses"])
    assert groups["withdrawal"]["first_clause_id"] == 2
    assert groups["delivery"]["first_clause_id"] is None
    assert [g["id"] for g in r["groups"] if g["read_first"]] == [
        "withdrawal",
        "payment",
        "delivery",
        "warranty",
        "liability",
    ]
    assert groups["payment"]["topics"] == ["payment", "prices", "retentionOfTitle"]


def test_completeness_list(client: TestClient):
    r = client.post("/api/classify", json={"text": SAMPLE}).json()
    # Found with >= 50%: applicability, payment, withdrawal. severability is unsure and is
    # not an expected topic anyway.
    assert [m["topic"] for m in r["missing_topics"]] == [
        "conclusionOfContract",
        "delivery",
        "warranty",
        "retentionOfTitle",
        "prices",
        "arbitration",
    ]
    assert r["missing_topics"][1] == {
        "topic": "delivery",
        "label": "Lieferung",
        "group": "delivery",
        "unsure_match_clause_id": None,
    }
    assert r["expected_topics"] == list(topics.EXPECTED_TOPICS)


def test_unsure_topic_does_not_count_as_found(fake: FakeClassifier):
    # A withdrawal clause the model is unsure about: withdrawal stays on the missing list.
    def unsure_withdrawal(texts):
        return np.array([fake._row("withdrawal", 0.45, "warranty", 0.3) for _ in texts])

    fake.predict_proba = unsure_withdrawal  # type: ignore[method-assign]
    r = analyse_mod.analyse("3. Widerrufsrecht\nSie koennen den Vertrag binnen 14 Tagen widerrufen.", fake)
    assert r["clauses"][0]["unsure"] is True
    assert "withdrawal" in [m["topic"] for m in r["missing_topics"]]


def test_unsure_only_topic_is_flagged_not_contradicted(fake: FakeClassifier):
    # The only withdrawal clause is unsure: the group counts it (Read first can jump to it),
    # the completeness list keeps withdrawal as missing but names that clause, so the UI can
    # say "only an unsure match found" instead of "no clause found".
    def rows(texts):
        return np.array(
            [
                fake._row("withdrawal", 0.45, "warranty", 0.3)
                if "widerruf" in t.lower()
                else fake._row("payment", 0.9, "prices", 0.05)
                for t in texts
            ]
        )

    fake.predict_proba = rows  # type: ignore[method-assign]
    text = (
        "1. Zahlung\nDie Zahlung erfolgt per Rechnung.\n\n"
        "2. Widerrufsrecht\nSie koennen den Vertrag binnen 14 Tagen widerrufen."
    )
    r = analyse_mod.analyse(text, fake)
    groups = {g["id"]: g for g in r["groups"]}
    assert groups["withdrawal"]["count"] == 1
    assert groups["withdrawal"]["unsure_count"] == 1
    assert groups["withdrawal"]["first_clause_id"] == 1
    assert groups["payment"]["unsure_count"] == 0
    missing = {m["topic"]: m for m in r["missing_topics"]}
    assert missing["withdrawal"]["unsure_match_clause_id"] == 1
    assert missing["delivery"]["unsure_match_clause_id"] is None
    assert "payment" not in missing


def test_unsure_marking_and_runner_up(client: TestClient):
    r = client.post("/api/classify", json={"text": SAMPLE}).json()
    c = r["clauses"][3]
    assert c["unsure"] is True
    assert c["topic_2"] == "liability"
    assert c["confidence"] == pytest.approx(0.4)
    assert c["confidence_2"] == pytest.approx(0.35)
    assert [x["unsure"] for x in r["clauses"]] == [False, False, False, True]
    assert r["stats"]["unsure"] == 1
    assert r["unsure_threshold"] == topics.UNSURE_THRESHOLD == 0.5
    assert set(r["topic_labels"]) == set(topics.ALL_TOPICS)


def test_model_input_matches_training_format(client: TestClient, fake: FakeClassifier):
    r = client.post("/api/classify", json={"text": SAMPLE}).json()
    # title + "\n" + text, contact details masked as in the training data ...
    assert fake.inputs[1] == (
        "2. Zahlung\nDie Zahlung erfolgt per Rechnung oder PayPal. Fragen an [EMAIL] bitte."
    )
    # ... while the user sees the original text.
    assert "kasse@zebrafink-shop.de" in r["clauses"][1]["text"]


def test_label_string_title_is_blanked_for_the_model():
    assert analyse_mod.model_input("payment:methods", "Zahlung per Rechnung.") == (
        "Zahlung per Rechnung."
    )


# ---------------------------------------------------------------------------
# Privacy, health, static files, startup checks
# ---------------------------------------------------------------------------


def test_text_is_not_logged(client: TestClient, caplog: pytest.LogCaptureFixture):
    caplog.set_level(logging.DEBUG)
    client.post("/api/classify", json={"text": SAMPLE})
    client.post("/api/classify", files={"file": ("Zebrafink-AGB.txt", SAMPLE.encode())})
    client.post("/api/classify", files={"file": ("Zebrafink-AGB.pdf", make_pdf(SAMPLE.splitlines()))})
    logged = caplog.text
    assert "Classified 4 clauses" in logged  # counts are logged ...
    for word in SECRET_WORDS:  # ... the text and the file name are not
        assert word not in logged


def test_unhandled_error_gives_json_with_headers_and_logs_no_text(
    fake: FakeClassifier, caplog: pytest.LogCaptureFixture
):
    caplog.set_level(logging.DEBUG)

    def failing(texts):
        # Like a real library error that quotes its input.
        raise RuntimeError(f"cannot handle {texts[0]!r}")

    fake.predict_proba = failing  # type: ignore[method-assign]
    c = TestClient(server.create_app(fake, static_dir=None), raise_server_exceptions=False)
    resp = c.post("/api/classify", json={"text": SAMPLE})
    assert resp.status_code == 500
    assert resp.headers["content-type"].startswith("application/json")
    assert "Fehler aufgetreten" in resp.json()["detail"]
    assert "default-src 'self'" in resp.headers["content-security-policy"]
    assert resp.headers["x-content-type-options"] == "nosniff"
    for word in SECRET_WORDS:
        assert word not in resp.text
    assert "Unhandled RuntimeError" in caplog.text
    for word in (*SECRET_WORDS, "cannot handle"):
        assert word not in caplog.text


def test_error_responses_carry_security_headers(client: TestClient):
    for resp in (
        client.post("/api/classify", json={"text": ""}),  # InputError
        client.get("/api/nope"),  # 404 from the router
    ):
        assert "default-src 'self'" in resp.headers["content-security-policy"]
        assert resp.headers["referrer-policy"] == "no-referrer"


def test_fastapi_telemetry_is_off(fake: FakeClassifier):
    app = server.create_app(fake, static_dir=None)
    config = app._telemetry  # private, but the only way to see what was configured
    assert (config["tracing"], config["metrics"], config["logs"]) == (False, False, False)


def test_health(client: TestClient):
    h = client.get("/api/health").json()
    assert h["status"] == "ok"
    assert h["model"] == "fake-model"
    assert h["loaded"] is True
    assert h["desktop"] is False  # serve / Docker: the page keeps "App herunterladen"


def test_update_route_exists_in_the_desktop_app_only(fake: FakeClassifier, client: TestClient):
    from clause_xray.updates import UpdateChecker

    assert client.get("/api/update").status_code == 404  # serve / Docker never check

    releases = [{"tag_name": "v9.0.0", "assets": [{"name": "clause-x-ray-9.0.0-windows-x64-setup.exe"}]}]
    checker = UpdateChecker("0.1.0", fetch=lambda url: json.dumps(releases).encode())
    checker.run()
    desk = TestClient(server.create_app(fake, static_dir=None, desktop=True, updates=checker))
    assert desk.get("/api/health").json()["desktop"] is True
    assert desk.get("/api/health").json()["update_check"] is True
    assert client.get("/api/health").json()["update_check"] is False
    r = desk.get("/api/update")
    assert r.status_code == 200 and r.headers["cache-control"] == "no-store"
    assert r.json() == {
        "status": "available",
        "current": "0.1.0",
        "latest": "9.0.0",
        "url": "https://github.com/clause-x-ray/clause-x-ray/releases/tag/v9.0.0",
    }


def test_csp_header_allows_this_origin_only(client: TestClient):
    csp = client.get("/api/health").headers["content-security-policy"]
    assert "default-src 'self'" in csp
    assert "http" not in csp  # no external host is allowed anywhere
    assert "frame-ancestors 'none'" in csp


def test_hosted_app_may_be_framed_by_the_space_page_only(fake: FakeClassifier):
    # The Hugging Face Space page shows the app in an iframe; nothing else may frame it, and
    # the hosted CSP still loads and connects to this origin only.
    c = TestClient(server.create_app(fake, static_dir=None, deployment="hosted"))
    csp = c.get("/api/health").headers["content-security-policy"]
    assert "frame-ancestors 'self' https://huggingface.co;" in csp
    assert csp.count("http") == 1
    assert "connect-src 'self'" in csp and "script-src 'self'" in csp
    # Error responses carry the same hosted header.
    assert c.post("/api/classify", json={}).headers["content-security-policy"] == csp


def test_no_external_docs_pages(client: TestClient):
    # FastAPI's /docs loads Swagger UI from a CDN; it is switched off.
    assert client.get("/docs").status_code == 404


def test_built_frontend_is_served(fake: FakeClassifier, tmp_path):
    (tmp_path / "index.html").write_text("<!doctype html><title>Clause X-ray</title>")
    c = TestClient(server.create_app(fake, static_dir=tmp_path))
    assert "Clause X-ray" in c.get("/").text
    assert c.get("/api/health").status_code == 200


def test_app_refuses_a_model_with_unknown_topics():
    other = FakeClassifier()
    other.labels = [*other.labels[:-1], "termination"]
    with pytest.raises(ValueError, match="termination"):
        server.create_app(other, static_dir=None)


def test_topic_tables_are_consistent():
    topics.check_tables(list(topics.ALL_TOPICS))
    assert len(topics.ALL_TOPICS) == 22
    assert len(topics.EXPECTED_TOPICS) == 9


def test_resolve_model_dir(tmp_path, monkeypatch: pytest.MonkeyPatch):
    with pytest.raises(FileNotFoundError, match="--model-dir"):
        resolve_model_dir(tmp_path / "nope")
    (tmp_path / "config.json").write_text("{}")
    with pytest.raises(FileNotFoundError, match="no config.json or no model weights"):
        resolve_model_dir(tmp_path)
    (tmp_path / "model.safetensors").write_bytes(b"")
    assert resolve_model_dir(tmp_path) == tmp_path.resolve()
    monkeypatch.setenv(MODEL_DIR_ENV, str(tmp_path))
    assert resolve_model_dir(None) == tmp_path.resolve()


# ---------------------------------------------------------------------------
# Language check: the model only knows German AGB, other languages get a warning.

ENGLISH_AGB = """\
1. Scope
These terms and conditions apply to all orders placed by consumers through our online shop.
The presentation of products in the shop does not constitute a legally binding offer.

2. Right of withdrawal
You have the right to withdraw from this contract within fourteen days without giving any
reason. The withdrawal period expires fourteen days after the day on which you acquire
physical possession of the goods.

3. Liability
We are liable without limitation for damages resulting from injury to life, body or health.
The law of the Federal Republic of Germany applies.
"""


FRENCH_AGB = """\
1. Champ d'application
Les présentes conditions générales de vente s'appliquent à toutes les commandes passées par
des consommateurs sur notre boutique en ligne. La présentation des produits ne constitue pas
une offre juridiquement contraignante.

2. Droit de rétractation
Vous disposez d'un délai de quatorze jours pour exercer votre droit de rétractation sans avoir
à justifier de motifs. Nous sommes responsables sans limitation des dommages résultant d'une
atteinte à la vie, au corps ou à la santé.
"""


def test_german_text_gets_no_language_warning(client: TestClient):
    # SAMPLE spells umlauts as "ae"/"ue", like some plain-text exports: it must still pass.
    assert language.is_probably_german(SAMPLE)
    r = client.post("/api/classify", json={"text": SAMPLE}).json()
    assert r["language_warning"] is None


def test_other_language_is_classified_with_a_warning(client: TestClient):
    assert not language.is_probably_german(FRENCH_AGB)
    resp = client.post("/api/classify", json={"text": FRENCH_AGB})
    # Not rejected: the clauses are there, the warning says the topics are unreliable.
    assert resp.status_code == 200
    r = resp.json()
    assert len(r["clauses"]) == 2  # one per section: the wrapped lines are joined
    assert "nicht auf Deutsch" in r["language_warning"]


def test_english_text_gets_a_language_message_instead_of_no_clauses(client: TestClient):
    # The splitter drops English paragraphs (page furniture on crawled pages), so nothing is
    # left to classify; the message must say why.
    assert not language.is_probably_german(ENGLISH_AGB)
    resp = client.post("/api/classify", json={"text": ENGLISH_AGB})
    assert resp.status_code == 422
    assert "nicht auf Deutsch" in resp.json()["detail"]


def test_short_text_counts_as_german():
    # Too few words to judge: an English heading must not trigger the warning.
    assert language.is_probably_german("Terms and conditions of our shop")
    assert language.is_probably_german("")
    assert language.language_warning("Terms and conditions of our shop") is None


def test_german_text_with_english_product_names_passes():
    german = SAMPLE + "\nWir liefern Smart Home Kits, Gaming Headsets und Wireless Chargers.\n"
    assert language.language_warning(german) is None


# ---------------------------------------------------------------------------
# Deployment mode: decides the privacy statement the UI shows.


def test_deployment_defaults_to_local(fake: FakeClassifier, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv(server.DEPLOYMENT_ENV, raising=False)
    c = TestClient(server.create_app(fake, static_dir=None))
    assert c.get("/api/health").json()["deployment"] == "local"


@pytest.mark.parametrize("value", ["hosted", " Hosted "])
def test_hosted_deployment_from_the_environment(
    fake: FakeClassifier, monkeypatch: pytest.MonkeyPatch, value: str
):
    monkeypatch.setenv(server.DEPLOYMENT_ENV, value)
    c = TestClient(server.create_app(fake, static_dir=None))
    assert c.get("/api/health").json()["deployment"] == "hosted"


def test_deployment_argument_wins_over_the_environment(
    fake: FakeClassifier, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv(server.DEPLOYMENT_ENV, "hosted")
    c = TestClient(server.create_app(fake, static_dir=None, deployment="local"))
    assert c.get("/api/health").json()["deployment"] == "local"


def test_unknown_deployment_is_refused_at_startup(
    fake: FakeClassifier, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv(server.DEPLOYMENT_ENV, "hostd")
    with pytest.raises(ValueError, match="hostd"):
        server.create_app(fake, static_dir=None)


# --- "Doesn't look like shop AGB" (scope warning) -----------------------------------------


def _german_doc(n_sure: int, n_unsure: int) -> str:
    """German AGB-like text with n_sure clauses the fake classifies sure, n_unsure unsure."""
    parts = [
        f"§ {i + 1} Zahlung\nDie Zahlung erfolgt per Rechnung oder Vorkasse innerhalb von "
        f"vierzehn Tagen nach Erhalt der Ware, Variante {i}."
        for i in range(n_sure)
    ] + [
        f"§ {n_sure + i + 1} Sonstiges\nFür die Mitgliedschaft im Studio gelten die bei "
        f"Vertragsschluss vereinbarten Bedingungen und Laufzeiten, Variante {i}."
        for i in range(n_unsure)
    ]
    return "\n\n".join(parts)


@pytest.mark.parametrize(
    ("n_unsure", "n_clauses", "language_flagged", "expected"),
    [
        (2, 10, False, {"unsure_share": 0.2}),  # exactly at the threshold: warn
        (1, 10, False, None),  # below
        (9, 9, False, None),  # too few clauses to say anything
        (10, 10, True, None),  # the language warning already says it
        (0, 0, False, None),
    ],
)
def test_scope_warning_rule(n_unsure, n_clauses, language_flagged, expected):
    assert analyse_mod.scope_warning(n_unsure, n_clauses, language_flagged) == expected


def test_typical_shop_agb_gets_no_scope_warning(fake: FakeClassifier):
    r = analyse_mod.analyse(_german_doc(n_sure=12, n_unsure=1), fake)
    assert r["stats"]["clauses"] == 13
    assert r["scope_warning"] is None


def test_many_unsure_clauses_give_a_scope_warning(client: TestClient):
    r = client.post("/api/classify", json={"text": _german_doc(n_sure=8, n_unsure=4)}).json()
    assert r["stats"]["clauses"] == 12 and r["stats"]["unsure"] == 4
    assert r["language_warning"] is None
    assert r["scope_warning"] == {"unsure_share": round(4 / 12, 4)}


def test_scope_threshold_is_stricter_than_agb_de_test_contracts():
    # docs/app.md: AGB-DE test contracts reach at most 8.8% unsure clauses. A threshold near
    # that would flag ordinary shop AGB; keep a clear margin.
    assert analyse_mod.SCOPE_UNSURE_SHARE >= 0.15
    assert analyse_mod.SCOPE_MIN_CLAUSES >= 5
