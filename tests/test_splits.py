import pandas as pd
import pytest

from clause_xray.splits import attach_splits, make_splits


@pytest.fixture
def toy_df() -> pd.DataFrame:
    rows = []
    labels = ["payment", "withdrawal", "delivery", "warranty"]
    for c in range(1, 41):
        for i in range(8):
            rows.append(
                {
                    "contract": c,
                    "label": labels[(c + i) % len(labels)],
                    "input_text": f"c{c} t{i}",
                }
            )
    return pd.DataFrame(rows)


def test_every_contract_in_exactly_one_place(toy_df):
    s = make_splits(toy_df)
    test = set(s["test_contracts"])
    cv = {int(c) for c in s["cv_fold"]}
    assert test.isdisjoint(cv)
    assert test | cv == set(toy_df["contract"])


def test_no_contract_spans_two_folds(toy_df):
    d = attach_splits(toy_df, make_splits(toy_df))
    per_contract = d.groupby("contract")[["fold", "is_test"]].nunique()
    assert (per_contract == 1).all().all()


def test_split_is_deterministic(toy_df):
    assert make_splits(toy_df, seed=1) == make_splits(toy_df, seed=1)


def test_folds_all_used(toy_df):
    s = make_splits(toy_df, n_folds=5)
    assert set(s["cv_fold"].values()) == set(range(5))
