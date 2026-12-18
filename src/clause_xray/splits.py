"""Contract-level splits, so clauses of one contract never sit on both sides.

The upstream repo splits randomly by clause. That leaks: clauses of the same contract,
and template text copied between shops, end up in train and test. We split by contract.

Layout (saved to ``data/splits/splits.json`` and committed, so every model uses it):
- ``test``: about 20 percent of contracts, held out. Touch only for final numbers.
- ``cv_fold``: the remaining contracts in 5 folds for cross-validation.
Both use StratifiedGroupKFold so rare topics are spread over the folds as well as possible.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from clause_xray.data import REPO_ROOT

DEFAULT_SPLITS = REPO_ROOT / "data" / "splits" / "splits.json"
SEED = 42
N_FOLDS = 5


def make_splits(df: pd.DataFrame, seed: int = SEED, n_folds: int = N_FOLDS) -> dict:
    """Return {"seed", "n_folds", "test_contracts", "cv_fold": {contract_id: fold}}.

    Only contract ids are stored, not row ids: the split stays valid as long as the contract
    numbering of the CSV does not change (data.py checks the file's checksum for that).
    """
    # Step 1: hold out ~1/5 of the contracts as test. We take the first of 5 grouped,
    # stratified folds instead of a plain random pick so rare topics also reach the test set.
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    dev_idx, test_idx = next(outer.split(df, df["label"], groups=df["contract"]))
    test_contracts = sorted(df.iloc[test_idx]["contract"].unique().tolist())

    # Step 2: split the remaining (dev) contracts into CV folds, again grouped by contract.
    dev = df.iloc[dev_idx]
    inner = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    cv_fold: dict[int, int] = {}
    for fold, (_, val_idx) in enumerate(
        inner.split(dev, dev["label"], groups=dev["contract"])
    ):
        for c in dev.iloc[val_idx]["contract"].unique():
            cv_fold[int(c)] = fold

    return {
        "seed": seed,
        "n_folds": n_folds,
        "test_contracts": [int(c) for c in test_contracts],
        "cv_fold": {str(c): f for c, f in sorted(cv_fold.items())},
    }


def save_splits(splits: dict, path: Path = DEFAULT_SPLITS) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(splits, indent=2) + "\n", encoding="utf-8")
    return path


def load_splits(path: Path = DEFAULT_SPLITS) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def attach_splits(df: pd.DataFrame, splits: dict) -> pd.DataFrame:
    """Add ``is_test`` and ``fold`` (-1 for test rows) columns."""
    out = df.copy()
    test = set(splits["test_contracts"])
    fold_map = {int(c): f for c, f in splits["cv_fold"].items()}
    out["is_test"] = out["contract"].isin(test)
    out["fold"] = out["contract"].map(fold_map).fillna(-1).astype(int)
    # Guard: a contract that is neither test nor in a fold means the CSV and the split file
    # don't match (e.g. a new dataset version). Fail loudly instead of silently dropping rows.
    missing = out[(~out["is_test"]) & (out["fold"] < 0)]
    if len(missing):
        raise ValueError(
            f"{missing['contract'].nunique()} contracts have no split assignment"
        )
    return out
