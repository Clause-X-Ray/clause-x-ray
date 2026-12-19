import math
import random
import re
import time
import unicodedata

import numpy as np
import pandas as pd
import pytest

from clause_xray import clean
from clause_xray.data import DEFAULT_CSV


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


def corpus(rows: list[dict]) -> pd.DataFrame:
    """A small frame shaped like ``attach_splits(data.load())``; rows override defaults."""
    base = {
        "contract": 1,
        "title": "Titel",
        "subtopics": float("nan"),
        "topics": "payment",
        "void": 0.0,
        "is_test": False,
    }
    df = pd.DataFrame([base | {"id": i + 1} | r for i, r in enumerate(rows)])
    df["topic_list"] = df["topics"].str.split(",")
    df["label"] = df["topic_list"].str[0]
    df["input_text"] = (df["title"].fillna("") + "\n" + df["text"]).str.strip()
    return df


def test_clean_corpus_needs_split():
    raw = corpus([{"text": "Zahlung per Rechnung."}]).drop(columns="is_test")
    with pytest.raises(ValueError, match="attach_splits"):
        clean.clean_corpus(raw)


def test_clean_corpus_fixes_subtopics_without_mutating_input():
    raw = corpus(
        [
            {"text": "Zahlung per Rechnung.", "subtopics": "payment:mtehods"},
            {"text": "Widerruf binnen 14 Tagen.", "subtopics": "withrdrawal:effects"},
            {"text": "Lieferung in 3 Tagen."},
        ]
    )
    before = raw.copy()
    out = clean.clean_corpus(raw)
    assert out["subtopics"].iloc[0] == "payment:methods"
    assert out["subtopics"].iloc[1] == "withdrawal:effects"
    assert pd.isna(out["subtopics"].iloc[2])
    pd.testing.assert_frame_equal(raw, before)  # input left untouched


def test_clean_corpus_drops_broken_rows():
    raw = corpus(
        [
            {"text": "Zahlung per Rechnung."},
            {"text": "#NAME?"},
            {"text": "\n"},
            {"text": "withdrawal:effects"},
        ]
    )
    out = clean.clean_corpus(raw)
    assert out["id"].tolist() == [1]
    assert out.index.tolist() == [0]  # original index kept for traceability


def test_clean_corpus_blanks_label_titles_and_rebuilds_input():
    raw = corpus([{"title": "payment:methods", "text": "Zahlung per   Rechnung."}])
    out = clean.clean_corpus(raw)
    assert pd.isna(out["title"].iloc[0])
    # input_text no longer contains the label and uses the cleaned text
    assert out["input_text"].iloc[0] == "Zahlung per Rechnung."


def test_clean_corpus_repairs_text_and_title():
    raw = corpus([{"title": "1.1?Zahlung", "text": "Bitte zuru?ck\tsenden."}])
    out = clean.clean_corpus(raw)
    assert out["title"].iloc[0] == "1.1 Zahlung"
    assert out["text"].iloc[0] == clean.clean_text("Bitte zuru?ck\tsenden.")
    assert "?" not in out["text"].iloc[0]


def test_clean_corpus_merges_within_contract_duplicates():
    raw = corpus(
        [
            {"text": "Die Lieferung erfolgt in 3 Tagen.", "topics": "delivery"},
            {"text": "Die Lieferung  erfolgt in 3 Tagen.", "topics": "warranty"},
            # same text in another contract: a template copy, not merged
            {"contract": 2, "text": "Die Lieferung erfolgt in 3 Tagen.", "topics": "delivery"},
        ]
    )
    out = clean.clean_corpus(raw)
    assert len(out) == 2
    first = out.iloc[0]
    assert first["topic_list"] == ["delivery", "warranty"]
    assert first["label"] == "delivery"
    assert first["merged_ids"] == [1, 2]


VOUCHER = "Gutscheine sind übertragbar."


def test_clean_corpus_majority_vote_only_touches_dev_rows():
    raw = corpus(
        [
            {"contract": 1, "text": VOUCHER, "topics": "payment"},
            {"contract": 2, "text": VOUCHER, "topics": "payment"},
            {"contract": 3, "text": VOUCHER, "topics": "conclusionOfContract"},
            # contracts 4 and 5 are test: they must not vote, and must not change
            {"contract": 4, "text": VOUCHER, "topics": "conclusionOfContract", "is_test": True},
            {"contract": 5, "text": VOUCHER, "topics": "conclusionOfContract", "is_test": True},
        ]
    )
    out = clean.clean_corpus(raw)
    assert out["label"].tolist() == [
        "payment",
        "payment",
        "payment",  # dev row relabelled by the dev majority (2 vs 1)
        "conclusionOfContract",
        "conclusionOfContract",
    ]
    # the wrong topic is replaced, not kept as a second topic
    assert out["topics"].iloc[2] == "payment"


def test_clean_corpus_majority_vote_keeps_ties():
    raw = corpus(
        [
            {"contract": 1, "text": VOUCHER, "topics": "payment"},
            {"contract": 2, "text": VOUCHER, "topics": "prices"},
        ]
    )
    out = clean.clean_corpus(raw)
    assert out["label"].tolist() == ["payment", "prices"]


def test_clean_corpus_masks_entities_in_model_input():
    raw = corpus([{"title": "<<NAME>> GmbH", "text": "Kontakt: hello@example.com"}])
    out = clean.clean_corpus(raw)
    assert out["text"].iloc[0] == "Kontakt: [EMAIL]"
    assert out["input_text"].iloc[0] == "[NAME] GmbH\nKontakt: [EMAIL]"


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


@pytest.fixture
def merge_df() -> pd.DataFrame:
    df = pd.DataFrame(
        {
            "id": [10, 11, 12, 13, 14, 15, 16, 17],
            "contract": [1, 1, 1, 2, 2, 3, 3, 3],
            "key": ["a", "a", "a", "a", "b", np.nan, np.nan, ""],
            "title": ["T1", "T2", "T1", "T", "T", "x", "y", "z"],
            "topic_list": [
                ["delivery"],
                ["delivery"],
                ["warranty"],
                ["payment"],
                ["prices"],
                ["age"],
                ["changes"],
                ["description"],
            ],
            "void": [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "fold": [4, 4, 4, 2, 2, 1, 1, 1],
        }
    )
    df["topics"] = df["topic_list"].str.join(",")
    df["label"] = df["topic_list"].str[0]
    return df


def test_merge_within_contract_duplicates(merge_df):
    before = merge_df.copy(deep=True)
    out = clean.merge_within_contract_duplicates(merge_df, "key")
    # 3 copies -> 1 row; contract 2 untouched; NaN/"" keys passed through unmerged.
    assert out["id"].tolist() == [10, 13, 14, 15, 16, 17]
    first = out.iloc[0]
    assert first["topic_list"] == ["delivery", "warranty"]
    assert first["topics"] == "delivery,warranty"
    assert first["label"] == "delivery"
    assert first["void"] == 1.0
    assert first["merged_ids"] == [10, 11, 12]
    assert first["merged_titles"] == ["T1", "T2"]
    # Same text in another contract is not merged: that is template reuse, not a duplicate row.
    assert out.iloc[1]["topics"] == "payment"
    # Rows without a key keep their own topics, and other columns are preserved.
    assert out["topics"].tolist()[3:] == ["age", "changes", "description"]
    assert out["merged_ids"].tolist()[3:] == [[15], [16], [17]]
    assert out["fold"].tolist() == [4, 2, 2, 1, 1, 1]
    assert out["title"].tolist() == ["T1", "T", "T", "x", "y", "z"]
    pd.testing.assert_frame_equal(merge_df, before)  # input untouched


def test_label_conflicts_ignores_empty_keys_and_does_not_mutate(dup_df):
    df = pd.concat(
        [
            dup_df,
            pd.DataFrame(
                {
                    "contract": [7, 8],
                    "key": ["", ""],
                    "topics": ["p", "q"],
                    "label": ["p", "q"],
                }
            ),
        ],
        ignore_index=True,
    )
    before = df.copy(deep=True)
    out = clean.label_conflicts(df, "key")
    assert set(out["key"]) == {"a", "b"}
    pd.testing.assert_frame_equal(df, before)


def test_majority_label_votes_only_from_voters(dup_df):
    # Rows 0-2 share key "a": payment, payment, prices. If only rows 1-2 may vote, it's a tie.
    voters = pd.Series([False, True, True, True, True, True])
    out = clean.majority_label(dup_df, "key", voters=voters)
    assert out.iloc[:3].isna().all()
    # Rows that cannot vote still get the voters' decision (here: key "c" has a voter).
    voters = pd.Series([True, True, True, True, True, False])
    out = clean.majority_label(dup_df, "key", voters=voters)
    assert out.iloc[0] == "payment"
    assert pd.isna(out.iloc[5])  # nobody with key "c" voted


def test_dedup_key_strips_roman_numerals_before_lowercasing():
    assert clean.dedup_key("IV. Gewährleistung") == "gewährleistung"
    assert clean.dedup_key("I. Allgemeines") == "allgemeines"
    assert clean.dedup_key("Ihre Rechte") == "ihre rechte"  # a word, not a numeral


def test_missing_values_pass_through():
    assert clean.clean_text(None) is None
    assert math.isnan(clean.clean_text(float("nan")))
    assert clean.mask_entities(None) is None
    assert clean.dedup_key(float("nan")) == ""
    assert clean.artifact_reason(float("nan")) == "missing"
    assert clean.artifact_reason("\x00") == "empty"


def test_is_label_string():
    assert clean.is_label_string("payment:methods")
    assert clean.is_label_string(" withdrawal:effects ")
    assert not clean.is_label_string("Hinweis: Zahlung")
    assert not clean.is_label_string(float("nan"))


def test_mask_entities_abbreviations_are_not_urls():
    assert clean.mask_entities("z.B.de") == "z.B.de"
    assert (
        clean.mask_entities("Zahlung z.B. per Rechnung") == "Zahlung z.B. per Rechnung"
    )


@pytest.mark.parametrize(
    "evil",
    ["a." * 20000, "a@" * 20000, "0 " * 20000, "a" * 40000 + ".de", "1.1?" * 10000],
)
def test_regexes_stay_linear_on_long_tokens(evil):
    # Unbounded patterns took ~30 s on 40k characters ("a."*20000); bounded, it's ms.
    start = time.perf_counter()
    clean.dedup_key(evil)  # runs clean_text and mask_entities, i.e. every regex
    assert time.perf_counter() - start < 1.0


_ALPHABET = "abcuoAOUäöüßxyzÄ019 .,;:-()/§%&!?'\"\n\t_…<>@" + "\x02\u00a0\u00ad"


def _skeleton(s: str) -> str:
    # What clean_text may change: whitespace, control/invisible chars, fill characters,
    # "?" after a digit or vowel (the repairs) and a/o/u -> ä/ö/ü. Remove/fold all of that;
    # everything else must survive unchanged and in order.
    s = re.sub(r"[\s_….?\x00-\x1f\u00ad]", "", s)
    return s.translate(str.maketrans("äöüÄÖÜ", "aouAOU"))


def test_clean_text_only_changes_whitespace_and_known_repairs():
    rng = random.Random(0)
    for _ in range(2000):
        s = "".join(rng.choice(_ALPHABET) for _ in range(rng.randint(0, 60)))
        assert _skeleton(clean.clean_text(s)) == _skeleton(s), repr(s)


@pytest.mark.skipif(not DEFAULT_CSV.exists(), reason="dataset not downloaded")
def test_clean_text_on_real_data_only_changes_whitespace_and_known_repairs():
    texts = pd.read_csv(DEFAULT_CSV, encoding="utf-8")["text"]
    for s in texts:
        assert _skeleton(clean.clean_text(s)) == _skeleton(s)


def test_clean_corpus_can_skip_majority_vote():
    raw = corpus(
        [
            {"contract": 1, "text": VOUCHER, "topics": "payment"},
            {"contract": 2, "text": VOUCHER, "topics": "payment"},
            {"contract": 3, "text": VOUCHER, "topics": "conclusionOfContract"},
        ]
    )
    out = clean.clean_corpus(raw, majority_vote=False)
    assert out["label"].tolist() == ["payment", "payment", "conclusionOfContract"]
