"""Derive the app's "doesn't look like shop AGB" threshold from saved predictions (offline).

Where this fits: the app (``clause_xray.app.analyse``) warns when a document is probably not
the kind it was trained on (AGB of online shops selling goods). The signal is the share of
clauses the model is unsure about (top-1 probability below ``topics.UNSURE_THRESHOLD``, the
same definition the result view uses). This script measures that share per document on

- the 45 collected AGB (``data/merged/predictions_gbert-base-seed43.csv``, gbert-base seed 43,
  the app's model; joined with ``data/merged/clauses.csv`` for the sector), which the model
  never saw in training, and
- the AGB-DE test contracts (``predictions_agb-test_gbert-base-seed43.csv``),

groups the collected sites into goods shops, platforms and services/subscriptions, and
reports per threshold how many documents of each kind would be flagged. No model runs, no
clause text is read into the output: only ids, sectors, confidences and counts.

Run: ``uv run python scripts/scope_threshold.py`` (main checkout, or ``--data-dir`` pointing
at a ``data/merged`` folder; it is gitignored and holds third-party text).
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from clause_xray.app import topics
from clause_xray.app.analyse import SCOPE_MIN_CLAUSES, SCOPE_UNSURE_SHARE
from clause_xray.data import REPO_ROOT
from clause_xray.log import setup_logging, step

log = logging.getLogger("clause_xray.scope_threshold")

# Sectors of the collect seed list where the AGB is a shop selling goods (what AGB-DE has and
# the app is for). Delivery and meal kits count: the contract is still a sale of goods.
GOODS = {
    "furniture", "fashion", "photo and print", "sports", "small webshops", "pets",
    "electronics", "pharmacy", "groceries and delivery",
}
# Marketplaces: the platform's AGB governs the platform, not a sale. Kept apart, neither a
# false alarm nor a hit.
PLATFORMS = {"marketplaces"}
# Everything else (gyms, SaaS, streaming, education, travel, energy, ...) is a service or
# subscription: the documents the warning is for.

THRESHOLDS = (0.10, 0.125, 0.15, 0.175, 0.20, 0.225, 0.25, 0.30)


def kind(sector: str) -> str:
    """Document kind of a collected site's sector."""
    if sector in GOODS:
        return "Goods shop"
    if sector in PLATFORMS:
        return "Platform"
    return "Service / subscription"


def per_document(data_dir: Path) -> pd.DataFrame:
    """One row per document: kind, sector, clauses, unsure share. Collected and AGB-DE test."""
    col = pd.read_csv(
        data_dir / "predictions_gbert-base-seed43.csv",
        usecols=["id", "contract_id", "confidence"],
    )
    # Sector from the dataset itself (read-only), not from the prediction file's copy.
    meta = pd.read_csv(data_dir / "clauses.csv", usecols=["id", "sector"])
    col = col.merge(meta, on="id", how="left", validate="one_to_one")
    if col["sector"].isna().any():
        log.warning("%d collected predictions have no sector in clauses.csv", col["sector"].isna().sum())
    col["kind"] = col["sector"].map(kind)

    test = pd.read_csv(
        data_dir / "predictions_agb-test_gbert-base-seed43.csv",
        usecols=["id", "contract_id", "confidence"],
    )
    test["sector"] = "AGB-DE test"
    test["kind"] = "AGB-DE test contract"

    both = pd.concat([col, test], ignore_index=True)
    both["unsure"] = both["confidence"] < topics.UNSURE_THRESHOLD
    return (
        both.groupby(["kind", "sector", "contract_id"])
        .agg(clauses=("unsure", "size"), unsure_share=("unsure", "mean"))
        .reset_index()
    )


def flagged(docs: pd.DataFrame, threshold: float) -> pd.Series:
    """Same rule as the app: enough clauses, and the unsure share at or above the threshold."""
    return (docs["clauses"] >= SCOPE_MIN_CLAUSES) & (docs["unsure_share"] >= threshold)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data" / "merged")
    ap.add_argument("-v", "--verbose", action="count", default=0)
    ap.add_argument("-q", "--quiet", action="store_true")
    args = ap.parse_args()
    setup_logging(-1 if args.quiet else args.verbose, command="scope-threshold")
    pd.set_option("display.width", 160)

    with step("Unsure share per document"):
        docs = per_document(args.data_dir)
    log.info("%d documents (%d clauses)", len(docs), docs["clauses"].sum())

    by_sector = (
        docs.assign(flag=flagged(docs, SCOPE_UNSURE_SHARE))
        .groupby(["kind", "sector"])
        .agg(
            **{
                "Documents": ("contract_id", "size"),
                "Clauses": ("clauses", "sum"),
                "Median unsure (%)": ("unsure_share", "median"),
                "Max unsure (%)": ("unsure_share", "max"),
                f"Flagged at {SCOPE_UNSURE_SHARE:.0%}": ("flag", "sum"),
            }
        )
    )
    by_sector.index.names = ["Kind", "Sector"]
    for c in ("Median unsure (%)", "Max unsure (%)"):
        by_sector[c] = (by_sector[c] * 100).round(1)
    by_sector = by_sector.sort_values(["Kind", "Median unsure (%)"])
    log.info("Per sector (counts only):\n%s", by_sector.to_string())

    rows = []
    for t in THRESHOLDS:
        f = flagged(docs, t)
        row = {"Threshold (unsure share)": f"{t:.1%}"}
        for k in ("Goods shop", "AGB-DE test contract", "Service / subscription", "Platform"):
            m = docs["kind"] == k
            row[f"{k}: flagged"] = f"{int(f[m].sum())}/{int(m.sum())}"
            row[f"{k} (%)"] = round(100 * f[m].mean(), 1)
        rows.append(row)
    sweep = pd.DataFrame(rows).set_index("Threshold (unsure share)")
    log.info("Threshold sweep (a document needs >= %d clauses):\n%s", SCOPE_MIN_CLAUSES, sweep.to_string())
    log.info(
        "App setting: warn at >= %.0f%% unsure clauses (min %d clauses)",
        100 * SCOPE_UNSURE_SHARE, SCOPE_MIN_CLAUSES,
    )


if __name__ == "__main__":
    main()
