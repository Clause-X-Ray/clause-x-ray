import math
import unicodedata

import pandas as pd
import pytest

from clause_xray import clean


def test_normalize_unicode_composes_umlauts():
    nfd = unicodedata.normalize("NFD", "Gewährleistung")
    assert nfd != "Gewährleistung"
    assert clean.normalize_unicode(nfd) == "Gewährleistung"


def test_remove_control_chars():
    assert clean.remove_control_chars("Info\x02Bereich") == "Info Bereich"
    assert clean.remove_control_chars("a\u00a0b") == "a b"  # NBSP -> space
    assert clean.remove_control_chars("Gewähr\u00adleistung") == "Gewährleistung"
    assert clean.remove_control_chars("a\u200bb\ufeff") == "ab"
    # Newlines and tabs are structure, handled by normalize_whitespace.
    assert clean.remove_control_chars("a\nb\tc") == "a\nb\tc"


@pytest.mark.parametrize(
    "raw, fixed",
    [
        ("1.1?Diese Allgemeinen", "1.1 Diese Allgemeinen"),
        ("10.2?Geschenkgutscheine", "10.2 Geschenkgutscheine"),
        ("dann fu?llen Sie", "dann füllen Sie"),
        ("Vertrag u?ber den Kauf", "Vertrag über den Kauf"),
        ("gema?ß Art. 14", "gemäß Art. 14"),
        ("Die Europa?ische", "Die Europäische"),
    ],
)
def test_repair_lost_chars(raw, fixed):
    assert clean.repair_lost_chars(raw) == fixed


@pytest.mark.parametrize(
    "url",
    [
        "https://example.com/EMEA/ContactUs?country=DE&brand=x",
        "https://example.com/legal/terms/000000/de_de/invoice?fee=0",
        "https://www.example.com/de/webapps/mpp/ua/useragreement-full?locale.x=de_DE",
    ],
)
def test_repair_lost_chars_leaves_urls_alone(url):
    text = f"Siehe {url} und so?"
    assert clean.repair_lost_chars(text) == text


def test_repair_lost_chars_keeps_real_questions():
    text = "Was gilt? Wann sind Sie anwendbar? 2 Fragen?"
    assert clean.repair_lost_chars(text) == text


def test_collapse_fill_lines():
    assert clean.collapse_fill_lines("Datum ____________ Ort") == "Datum ___ Ort"
    assert clean.collapse_fill_lines("am: ……………………") == "am: ___"
    assert clean.collapse_fill_lines("am ........ x") == "am ___ x"
    # A normal ellipsis and short underscores stay.
    assert clean.collapse_fill_lines("usw... a_b") == "usw... a_b"


def test_normalize_whitespace():
    raw = "  §1\t Geltung \n\n\n  (1) Text  mit   Lücken \n"
    assert clean.normalize_whitespace(raw) == "§1 Geltung\n(1) Text mit Lücken"
    assert (
        clean.normalize_whitespace(raw, keep_newlines=False)
        == "§1 Geltung (1) Text mit Lücken"
    )
    assert clean.normalize_whitespace("\n") == ""


def test_clean_text_combines_steps_and_is_idempotent():
    raw = "1.1?Diese  AGB\u00a0gelten\x02 für ______ alle\n\n\nVerträge. "
    once = clean.clean_text(raw)
    assert once == "1.1 Diese AGB gelten für ___ alle\nVerträge."
    assert clean.clean_text(once) == once


def test_mask_entities_dataset_placeholders():
    raw = (
        "Die <<NAME>> GmbH, <<STRASSE>>, 000000 <<STADT>>, Tel.: 00 00 12345678, "
        "E-Mail: hello@example.com, Web: https://www.example.com/agb"
    )
    assert clean.mask_entities(raw) == (
        "Die [NAME] GmbH, [STRASSE], [PLZ] [ORT], Tel.: [TELEFON], "
        "E-Mail: [EMAIL], Web: [URL]"
    )
    assert clean.mask_entities("Firma <<Name>>") == "Firma [NAME]"


def test_mask_entities_real_world_contact_details():
    raw = "Kontakt: info@shop-beispiel.de, Tel. +49 30 1234567, www.shop-beispiel.de"
    assert clean.mask_entities(raw) == "Kontakt: [EMAIL], Tel. [TELEFON], [URL]"
    assert clean.mask_entities("IBAN: DE89 3704 0044 0532 0130 00") == "IBAN: [ID]"


def test_mask_entities_keeps_public_service_urls():
    text = "Plattform: https://ec.europa.eu/consumers/odr/ und www.paypal.com, Shop: www.shop.de"
    assert clean.mask_entities(text) == (
        "Plattform: https://ec.europa.eu/consumers/odr/ und www.paypal.com, Shop: [URL]"
    )


@pytest.mark.parametrize(
    "text",
    [
        "Die Frist beträgt 14 Tage ab dem 27. April 2016.",
        "Verordnung (EU) 2016/679 (DSGVO)",
        "Versandkosten € 10,00 bis € 19,99",
        "gemäß § 312g Abs. 2 BGB",
    ],
)
def test_mask_entities_leaves_numbers_in_legal_text(text):
    assert clean.mask_entities(text) == text


def test_dedup_key_ignores_numbering_case_spacing_and_placeholders():
    a = "(1) Gegenstand des Vertrages ist der Verkauf von Waren ."
    b = "2.1?Gegenstand des  Vertrages ist der Verkauf von Waren."
    expected = "gegenstand des vertrages ist der verkauf von waren"
    assert clean.dedup_key(a) == clean.dedup_key(b) == expected
    assert clean.dedup_key("Die <<NAME>> haftet") == clean.dedup_key(
        "die <<Name>> haftet"
    )


@pytest.mark.parametrize(
    "text, reason",
    [
        ("\n", "empty"),
        ("#NAME?", "spreadsheet error value"),
        ("withdrawal:effects", "label instead of text"),
        ("Widerrufsrecht", None),
        ("E-Mail: hello@example.com", None),
    ],
)
def test_artifact_reason(text, reason):
    assert clean.artifact_reason(text) == reason


def test_fix_subtopics():
    assert clean.fix_subtopics("payment:mtehods") == "payment:methods"
    assert (
        clean.fix_subtopics("delivery:time, withrdrawal:effects")
        == "delivery:time,withdrawal:effects"
    )
    assert math.isnan(clean.fix_subtopics(float("nan")))


@pytest.fixture
def dup_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "contract": [1, 2, 3, 4, 5, 6],
            "key": ["a", "a", "a", "b", "b", "c"],
            "topics": ["payment", "payment", "prices", "x", "y", "z"],
            "label": ["payment", "payment", "prices", "x", "y", "z"],
        }
    )


def test_label_conflicts(dup_df):
    out = clean.label_conflicts(dup_df, "key")
    assert out["contract"].tolist() == [1, 2, 3, 4, 5]


def test_majority_label(dup_df):
    out = clean.majority_label(dup_df, "key")
    assert out.iloc[:3].tolist() == ["payment"] * 3
    assert out.iloc[3:5].isna().all()  # tie -> no majority
    assert out.iloc[5] == "z"


def test_merge_within_contract_duplicates():
    df = pd.DataFrame(
        {
            "contract": [1, 1, 1, 2, 2],
            "key": ["a", "a", "a", "a", "b"],
            "topic_list": [
                ["delivery"],
                ["delivery"],
                ["warranty"],
                ["payment"],
                ["prices"],
            ],
            "void": [0.0, 1.0, 0.0, 0.0, 0.0],
        }
    )
    df["topics"] = df["topic_list"].str.join(",")
    df["label"] = df["topic_list"].str[0]
    out = clean.merge_within_contract_duplicates(df, "key")
    assert len(out) == 3
    first = out.iloc[0]
    assert first["topic_list"] == ["delivery", "warranty"]
    assert first["topics"] == "delivery,warranty"
    assert first["label"] == "delivery"
    assert first["void"] == 1.0
    # Same text in another contract is not merged: that is template reuse, not a duplicate row.
    assert out.iloc[1]["topics"] == "payment"
    assert len(df) == 5  # input untouched
