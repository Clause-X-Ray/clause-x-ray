"""Tests for the local app (``clause_xray.app``) with a fake classifier.

No model files and no torch needed: :class:`FakeClassifier` has the same interface as
``GbertClassifier`` and decides by keywords, so every expected number below follows from
the sample text.
"""

from __future__ import annotations

import logging

import numpy as np
import pytest

pytest.importorskip("fastapi")  # dependency group "app"
from fastapi.testclient import TestClient

from clause_xray.app import analyse as analyse_mod
from clause_xray.app import server, topics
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

    def esc(s: str) -> str:
        return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    content = "BT /F1 10 Tf 14 TL 50 780 Td " + " ".join(f"({esc(line)}) Tj T*" for line in lines) + " ET"
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            "/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>"
        ),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        f"<< /Length {len(content)} >>\nstream\n{content}\nendstream",
    ]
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
    assert "no text layer" in resp.json()["detail"]


def test_broken_pdf_is_rejected(client: TestClient):
    resp = client.post("/api/classify", files={"file": ("x.pdf", b"%PDF-1.4 not really")})
    assert resp.status_code == 422
    assert "could not be read" in resp.json()["detail"]


def test_other_file_types_are_rejected(client: TestClient):
    resp = client.post("/api/classify", files={"file": ("agb.docx", b"PK\x03\x04")})
    assert resp.status_code == 415
    assert ".txt and .pdf" in resp.json()["detail"]


# ---------------------------------------------------------------------------
# Empty and oversized input
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("text", ["", "   \n\t  "])
def test_empty_text_is_rejected(client: TestClient, text: str):
    resp = client.post("/api/classify", json={"text": text})
    assert resp.status_code == 422
    assert "empty" in resp.json()["detail"]


def test_empty_file_is_rejected(client: TestClient):
    resp = client.post("/api/classify", files={"file": ("agb.txt", b"")})
    assert resp.status_code == 422


def test_text_without_clauses_is_rejected(client: TestClient):
    resp = client.post("/api/classify", json={"text": "Hallo"})
    assert resp.status_code == 422
    assert "No clauses found" in resp.json()["detail"]


def test_missing_text_field_is_rejected(client: TestClient):
    assert client.post("/api/classify", json={"txt": SAMPLE}).status_code == 400
    assert client.post("/api/classify", content=b"not json").status_code == 400


def test_oversized_text_is_rejected(client: TestClient, fake: FakeClassifier):
    resp = client.post("/api/classify", json={"text": "a" * (analyse_mod.MAX_TEXT_CHARS + 1)})
    assert resp.status_code == 413
    assert "limit" in resp.json()["detail"]
    assert fake.inputs == []  # rejected before the model


def test_oversized_upload_is_rejected_by_content_length(client: TestClient):
    big = b"a" * (analyse_mod.MAX_UPLOAD_BYTES + 100 * 1024)
    resp = client.post("/api/classify", files={"file": ("agb.txt", big)})
    assert resp.status_code == 413
    assert "larger than" in resp.json()["detail"]


def test_oversized_upload_is_cut_off_while_streaming(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    # Small limit: the Content-Length pre-check (limit + 64 KB slack) lets it through, so
    # only the streaming check can stop it.
    monkeypatch.setattr(server, "MAX_UPLOAD_BYTES", 1000)
    resp = client.post("/api/classify", files={"file": ("agb.txt", b"a" * 5000)})
    assert resp.status_code == 413


def test_text_over_the_limit_after_extraction_is_rejected(client: TestClient):
    # A file below the byte limit whose text is above the character limit.
    data = b"a" * (analyse_mod.MAX_TEXT_CHARS + 1)
    resp = client.post("/api/classify", files={"file": ("agb.txt", data)})
    assert resp.status_code == 413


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
    assert r["missing_topics"][1] == {"topic": "delivery", "label": "Delivery", "group": "delivery"}
    assert r["expected_topics"] == list(topics.EXPECTED_TOPICS)


def test_unsure_topic_does_not_count_as_found(fake: FakeClassifier):
    # A withdrawal clause the model is unsure about: withdrawal stays on the missing list.
    def unsure_withdrawal(texts):
        return np.array([fake._row("withdrawal", 0.45, "warranty", 0.3) for _ in texts])

    fake.predict_proba = unsure_withdrawal  # type: ignore[method-assign]
    r = analyse_mod.analyse("3. Widerrufsrecht\nSie koennen den Vertrag binnen 14 Tagen widerrufen.", fake)
    assert r["clauses"][0]["unsure"] is True
    assert "withdrawal" in [m["topic"] for m in r["missing_topics"]]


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


def test_health(client: TestClient):
    h = client.get("/api/health").json()
    assert h["status"] == "ok"
    assert h["model"] == "fake-model"
    assert h["loaded"] is True


def test_csp_header_allows_this_origin_only(client: TestClient):
    csp = client.get("/api/health").headers["content-security-policy"]
    assert "default-src 'self'" in csp
    assert "http" not in csp  # no external host is allowed anywhere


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
