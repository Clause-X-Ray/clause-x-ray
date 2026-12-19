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


GYM_TEXT = "Die Mitgliedschaft läuft zwölf Monate ab dem Tag des Vertragsschlusses."
GYM_TEXT_2 = "Das Training ist nur mit gültiger Mitgliedskarte und in Sportkleidung gestattet."
SPLIT_SPEC = {"test_contracts": [3], "cv_fold": {"1": 0, "2": 3}}


def collected_frame() -> pd.DataFrame:
    """Shape of filter.filter_clauses output."""
    return pd.DataFrame(
        {
            "contract": ["www.a.de", "www.a.de", "b.de", "johnreed.fitness", "www.mcfit.com"],
            "sector": ["fashion", "fashion", "gyms", "gyms", "gyms"],
            "title": ["1. Gutscheine", "2. Preise", "Lieferung", "Mitgliedschaft", "Training"],
            "text": [NEW_TEXT, "1.2 " + DEV_TEXT, NEW_TEXT_2, GYM_TEXT, GYM_TEXT_2],
            "drop_reason": [None] * 5,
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
    assert sorted(col["site"]) == ["a.de", "b.de", "mcfit.com"]
    assert (col["split"] == "train_only").all()
    assert col["topic"].isna().all() and col["void"].isna().all() and col["fold"].isna().all()
    assert col["linked_contract_id"].isna().all() and col["linked_fold"].isna().all()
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
    table = merged.sanity_checks(m, [TEST_TEXT], expected_agbde=agb, split_spec=SPLIT_SPEC)
    assert table["Passed"].all()

    leak = collected_frame()
    leak.loc[0, "text"] = TEST_TEXT.replace("vierzehn", "14")
    m2, _ = merged.merge(agb, leak)
    with pytest.raises(ValueError, match="close to an AGB-DE test clause"):
        merged.sanity_checks(m2, [TEST_TEXT], expected_agbde=agb)


def test_sanity_checks_catch_changed_agbde_rows():
    agb = agb_frame()
    m, _ = merged.merge(agb, collected_frame())
    with pytest.raises(ValueError, match="AGB-DE rows unchanged"):
        merged.sanity_checks(m.drop(index=0), [TEST_TEXT], expected_agbde=agb)


@pytest.mark.parametrize(
    "spec",
    [
        # Test and dev contract swapped: the merged split no longer matches splits.json.
        {"test_contracts": [1], "cv_fold": {"3": 0, "2": 3}},
        # Two dev folds swapped.
        {"test_contracts": [3], "cv_fold": {"1": 3, "2": 0}},
    ],
)
def test_sanity_checks_compare_split_with_splits_json(spec):
    agb = agb_frame()
    m, _ = merged.merge(agb, collected_frame())
    with pytest.raises(ValueError, match="AGB-DE split equals splits.json"):
        merged.sanity_checks(m, [TEST_TEXT], split_spec=spec)


def test_sanity_checks_catch_a_flipped_fold_in_the_data():
    agb = agb_frame()
    m, _ = merged.merge(agb, collected_frame())
    m.loc[m["id"] == "agbde-10", "fold"] = 2
    with pytest.raises(ValueError, match="AGB-DE split equals splits.json"):
        merged.sanity_checks(m, [TEST_TEXT], split_spec=SPLIT_SPEC)


def _dev_close_frame(linked_contract=None, linked_fold=None) -> pd.DataFrame:
    """A kept collected row that rewords the dev clause of contract 2 (fold 3)."""
    col = collected_frame()
    col["linked_contract"] = pd.array([pd.NA] * len(col), dtype="Int64")
    col["linked_fold"] = pd.array([pd.NA] * len(col), dtype="Int64")
    col.loc[2, "text"] = "Es gilt das Recht der Bundesrepublik Deutschland für sämtliche Verträge."
    if linked_contract is not None:
        col.loc[col["contract"] == "b.de", "linked_contract"] = linked_contract
        col.loc[col["contract"] == "b.de", "linked_fold"] = linked_fold
    return col


def test_sanity_checks_catch_dev_fold_leaks():
    agb = agb_frame()
    # Unlinked row close to a dev clause: fails.
    m, _ = merged.merge(agb, _dev_close_frame())
    with pytest.raises(ValueError, match="outside its linked fold"):
        merged.sanity_checks(m, [TEST_TEXT])
    # Linked to the right contract and fold: passes, and the link is in the dataset.
    m, _ = merged.merge(agb, _dev_close_frame(2, 3))
    row = m[m["site"] == "b.de"].iloc[0]
    assert row["linked_contract_id"] == "agbde-2" and row["linked_fold"] == 3
    assert pd.isna(row["fold"]) and row["split"] == "train_only"
    assert merged.sanity_checks(m, [TEST_TEXT])["Passed"].all()
    # Linked to a fold that is not the contract's: both the similarity and the link check fail.
    m, _ = merged.merge(agb, _dev_close_frame(2, 0))
    with pytest.raises(ValueError, match="Linked folds match"):
        merged.sanity_checks(m, [TEST_TEXT])


def test_same_agb_compares_slugs_and_needs_its_target():
    col = collected_frame()
    col.loc[3, "contract"] = "www.johnreed.fitness"  # "www." must not hide the rule
    m, dropped = merged.merge(agb_frame(), col)
    assert "johnreed.fitness" not in set(m["site"])
    assert merged.DROP_SAME_DOC in set(dropped["drop_reason"])
    with pytest.raises(ValueError, match="mcfit.com is not collected"):
        merged.merge(agb_frame(), collected_frame().iloc[:4])


def test_site_slug_collision_raises():
    col = collected_frame()
    col.loc[2, "contract"] = "a.de"  # "a.de" and "www.a.de" would share contract_id "col-a.de"
    with pytest.raises(ValueError, match="share a site slug"):
        merged.merge(agb_frame(), col)


def test_markdown_table():
    t = pd.DataFrame({"Clauses": [3, 1]}, index=pd.Index(["a", "b"], name="Source"))
    assert merged._md(t).splitlines() == ["| Source | Clauses |", "|---|---|", "| a | 3 |", "| b | 1 |"]
