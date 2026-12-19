"""Offline tests for the merged dataset builder (merged.py).

No data files: small in-memory frames with invented AGB-style sentences.
"""

import pandas as pd
import pytest

from clause_xray import merged

DEV_TEXT = "Alle Preise enthalten die gesetzliche Mehrwertsteuer und zuzüglich Versandkosten."
TEST_TEXT = "Der Kunde kann die Ware innerhalb von vierzehn Tagen ohne Angabe von Gründen zurücksenden."
NEW_TEXT = "Gutscheine sind drei Jahre gültig und können nicht gegen Bargeld eingelöst werden."
NEW_TEXT_2 = "Wir liefern ausschließlich an Lieferadressen innerhalb der Bundesrepublik Deutschland."


def agb_frame() -> pd.DataFrame:
    """Shape of clean.clean_corpus output (only the columns merged.py reads)."""
    return pd.DataFrame(
        {
            "id": [10, 11, 12],
            "contract": [1, 2, 3],
            "title": ["§ 1 Preise", None, "§ 4 Widerruf"],
            "text": [DEV_TEXT, "Es gilt das Recht der Bundesrepublik Deutschland für alle Verträge.", TEST_TEXT],
            "label": ["payment", "applicableLaw", "withdrawal"],
            "topics": ["payment", "applicableLaw", "withdrawal"],
            "void": [0, 1, 0],
            "is_test": [False, False, True],
            "fold": [0, 3, -1],
        }
    )


def collected_frame() -> pd.DataFrame:
    """Shape of filter.filter_clauses output."""
    return pd.DataFrame(
        {
            "contract": ["www.a.de", "www.a.de", "b.de", "johnreed.fitness"],
            "sector": ["fashion", "fashion", "gyms", "gyms"],
            "title": ["1. Gutscheine", "2. Preise", "Lieferung", "Mitgliedschaft"],
            "text": [NEW_TEXT, "1.2 " + DEV_TEXT, NEW_TEXT_2, "Die Mitgliedschaft läuft zwölf Monate ab dem Tag des Vertragsschlusses."],
            "drop_reason": [None, None, None, None],
        }
    )


def test_merge_schema_splits_and_drops():
    m, dropped = merged.merge(agb_frame(), collected_frame())
    assert list(m.columns) == merged.COLUMNS
    agb = m[m["source"] == "agb-de"]
    assert agb["id"].tolist() == ["agbde-10", "agbde-11", "agbde-12"]
    assert agb["split"].tolist() == ["dev", "dev", "test"]
    assert agb["fold"].tolist()[:2] == [0, 3] and pd.isna(agb["fold"].iloc[2])
    assert agb["void"].tolist() == [0, 1, 0]

    col = m[m["source"] == "collected"]
    # Renumbered copy of an AGB-DE clause and the duplicate RSG document are dropped.
    assert sorted(col["site"]) == ["a.de", "b.de"]
    assert (col["split"] == "train_only").all()
    assert col["topic"].isna().all() and col["void"].isna().all() and col["fold"].isna().all()
    assert set(dropped["drop_reason"]) == {merged.DROP_AGBDE_COPY, merged.DROP_SAME_DOC}
    assert "drop_reason" not in m.columns


def test_collected_ids_are_stable_and_ignore_numbering():
    a = merged.collected_id("www.a.de", "1.2 " + NEW_TEXT)
    assert a == merged.collected_id("a.de", "3.1 " + NEW_TEXT)
    assert a != merged.collected_id("a.de", NEW_TEXT_2)
    assert a.startswith("col-a.de-")


def test_sanity_checks_pass_and_catch_test_leaks():
    agb = agb_frame()
    m, _ = merged.merge(agb, collected_frame())
    table = merged.sanity_checks(m, [TEST_TEXT], expected_agbde=agb)
    assert table["Passed"].all()

    leak = collected_frame()
    leak.loc[0, "text"] = TEST_TEXT.replace("vierzehn", "14")
    m2, _ = merged.merge(agb, leak)
    with pytest.raises(ValueError, match="close to an AGB-DE test clause"):
        merged.sanity_checks(m2, [TEST_TEXT], expected_agbde=agb)


def test_sanity_checks_catch_changed_agbde_rows():
    agb = agb_frame()
    m, _ = merged.merge(agb, collected_frame())
    with pytest.raises(ValueError, match="AGB-DE rows and splits unchanged"):
        merged.sanity_checks(m.drop(index=0), [TEST_TEXT], expected_agbde=agb)


def test_markdown_table():
    t = pd.DataFrame({"Clauses": [3, 1]}, index=pd.Index(["a", "b"], name="Source"))
    assert merged._md(t).splitlines() == ["| Source | Clauses |", "|---|---|", "| a | 3 |", "| b | 1 |"]
