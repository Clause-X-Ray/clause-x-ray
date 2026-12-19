"""Build ONE merged, cleaned clause dataset from AGB-DE and the collected AGB clauses.

Where this fits: ``uv run clause-xray build-merged`` runs after ``clause-xray collect``
(or ``collect-reextract``) has written ``data/collected/clauses.csv``. It is the hand-over
point to labelling: a later step labels risky clauses in ``data/merged/clauses.csv``.

Steps (all reproducible from the raw inputs, no network, nothing labelled here):

1. AGB-DE: ``data.load`` + ``splits.attach_splits`` + ``clean.clean_corpus``, exactly as the
   training pipeline does, so the AGB-DE rows here are the rows every model sees.
2. Collected: :func:`collect.filter.filter_clauses` (all test-leakage rules, the dev-fold
   rules, fragments, duplicates, per-document cap) and then the same text cleaning AGB-DE gets
   (:func:`clean_collected`), plus two merge-level rules: a clause whose dedup key equals an
   AGB-DE clause's, and every clause of a document that is the same AGB as another
   collected document (:data:`SAME_AGB_AS`).
3. One table with one row per clause (:data:`COLUMNS`); dropped collected rows go to a
   separate file with their reason, so the dataset itself has no ``drop_reason`` column.
4. Sanity checks (:func:`sanity_checks`) fail the build instead of writing a leaky set.

Split rule: AGB-DE rows keep the committed contract split (``test`` stays test, ``dev`` rows
keep their CV ``fold``). Collected rows are always ``train_only``: they have no gold labels,
and putting them in a validation fold or the test set would change what the existing scores
measure. They can only ever be added to training.

Dev-fold link: a collected document that is a version of an AGB-DE dev contract (filter rule
1b in :mod:`collect.filter`) keeps ``split = train_only`` and an empty ``fold``, but its rows
carry ``linked_contract_id`` and ``linked_fold``. Training code must leave a row out whenever
its ``linked_fold`` is the validation fold; otherwise the fold that validates on that
contract would train on reworded copies of it. ``fold`` stays empty on purpose: code that
picks validation rows by ``fold == k`` must never pick unlabelled collected rows.

The outputs (``data/merged/``) are gitignored: they contain third-party AGB text.
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from clause_xray import clean, data, splits
from clause_xray.collect import filter as cfilter
from clause_xray.log import step

log = logging.getLogger(__name__)

DEFAULT_COLLECTED = data.REPO_ROOT / "data" / "collected"
DEFAULT_OUT = data.REPO_ROOT / "data" / "merged"

# Output columns, in order. See the datasheet written by :func:`write_datasheet`.
COLUMNS = [
    "id",
    "source",
    "contract_id",
    "site",
    "sector",
    "title",
    "text",
    "topic",
    "topics",
    "void",
    "split",
    "fold",
    "linked_contract_id",
    "linked_fold",
    "n_words",
]

# Collected documents that are the same AGB as another collected document, by site slug
# (:func:`site_slug`, so "www." does not matter). johnreed.fitness and mcfit.com both belong
# to the RSG Group and publish the same terms; keeping both would count one contract twice.
# The filter's template rule already drops nearly all of the copy's clauses; this drops the
# rest, so the document is gone as a whole. The target must be in the collection: dropping
# the copy of a document we do not have would lose that AGB altogether.
SAME_AGB_AS = {"johnreed.fitness": "mcfit.com"}

DROP_SAME_DOC = "same AGB as another collected document"
DROP_AGBDE_COPY = "exact duplicate of an AGB-DE clause"
DROP_EMPTY = "empty after cleaning"
MERGE_REASONS = (DROP_SAME_DOC, DROP_AGBDE_COPY, DROP_EMPTY)


# ---------------------------------------------------------------------------
# Sources
# ---------------------------------------------------------------------------


def load_agbde() -> pd.DataFrame:
    """Cleaned AGB-DE with the committed split, exactly as the training pipeline builds it."""
    df = data.load(data.download())
    return clean.clean_corpus(splits.attach_splits(df, splits.load_splits()))


def agbde_rows(agb: pd.DataFrame) -> pd.DataFrame:
    """AGB-DE in the merged schema.

    ``id`` is "agbde-<raw id>": the raw CSV id of the row (for merged within-contract copies,
    the first copy's), so every row traces back to the upstream file. ``topic`` is the single
    label every model trains on (the first topic after cleaning), ``topics`` all of them.
    """
    return pd.DataFrame(
        {
            "id": "agbde-" + agb["id"].astype(int).astype(str),
            "source": "agb-de",
            "contract_id": "agbde-" + agb["contract"].astype(int).astype(str),
            "site": pd.NA,
            "sector": pd.NA,
            "title": agb["title"],
            "text": agb["text"],
            "topic": agb["label"],
            "topics": agb["topics"],
            "void": agb["void"].astype("Int64"),
            "split": np.where(agb["is_test"], "test", "dev"),
            "fold": agb["fold"].where(~agb["is_test"]).astype("Int64"),
            "linked_contract_id": pd.NA,
            "linked_fold": pd.array([pd.NA] * len(agb), dtype="Int64"),
        }
    )


def clean_collected(df: pd.DataFrame) -> pd.DataFrame:
    """Apply AGB-DE's text cleaning to collected clauses (a copy is returned).

    The label steps of :func:`clean.clean_corpus` (label-string titles, majority vote,
    subtopic typos) do not apply: collected rows have no labels. The text steps do, in the
    same order: drop broken rows (:func:`clean.artifact_reason`), :func:`clean.clean_text`,
    :func:`clean.mask_entities`. The collector already applied both text functions while
    splitting; running them again is a no-op on correct input and is logged, so a change
    in either function shows up as a non-zero count here instead of silently diverging.
    Within-contract duplicates (step 4) are handled by the filter's duplicate rules.
    """
    out = df.copy()
    for col in ("text", "title"):
        before = out[col].astype(object)
        after = before.map(clean.clean_text).map(clean.mask_entities)
        changed = int((after.ne(before) & before.notna()).sum())
        out[col] = after
        log.info("Collected cleaning: clean_text + mask_entities changed %d %ss", changed, col)
    return out


def collected_id(site: str, text: str) -> str:
    """Stable id of a collected clause: site + hash of its dedup key.

    A hash of the text (not the clause's position) keeps the id of an unchanged clause the
    same when the splitter changes elsewhere in the document; the dedup key ignores
    numbering and punctuation, so a renumbered clause keeps its id too.
    """
    h = hashlib.sha1(clean.dedup_key(text).encode("utf-8")).hexdigest()[:12]
    return f"col-{site_slug(site)}-{h}"


def site_slug(site: str) -> str:
    """Domain without "www." ("www.ebay.de" -> "ebay.de")."""
    return str(site).strip().lower().removeprefix("www.")


# ---------------------------------------------------------------------------
# Merge
# ---------------------------------------------------------------------------


def merge(
    agb: pd.DataFrame, collected_filtered: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Join cleaned AGB-DE and filtered collected clauses.

    ``agb``: output of :func:`load_agbde`. ``collected_filtered``: output of
    :func:`collect.filter.filter_clauses` (has ``drop_reason``). Returns ``(merged, dropped)``:
    ``merged`` holds only kept rows in :data:`COLUMNS` order; ``dropped`` holds every dropped
    collected row with ``drop_reason``.
    """
    col = clean_collected(collected_filtered)
    col["text"] = col["text"].fillna("").astype(str)
    reason = col["drop_reason"].astype(object).copy()
    for c in ("linked_contract", "linked_fold"):  # absent when the filter ran without dev
        if c not in col:
            col[c] = pd.NA
    col["site"] = col["contract"].map(site_slug)
    # contract_id and row ids are built from the slug, so "a.de" and "www.a.de" would become
    # one document. The seed list has unique domains; this makes sure it stays that way.
    slugs = col.groupby("site")["contract"].nunique()
    if (slugs > 1).any():
        clash = col[col["site"].isin(slugs.index[slugs > 1])]["contract"].unique()
        raise ValueError(f"collected documents share a site slug: {', '.join(sorted(clash))}")

    def mark(mask: pd.Series, name: str) -> None:
        n = int((mask & reason.isna()).sum())
        reason[mask & reason.isna()] = name
        log.info("Merge: dropped %d collected rows (%s)", n, name)

    present = set(col["site"])
    for copy, target in SAME_AGB_AS.items():
        if copy in present and target not in present:
            raise ValueError(
                f"{copy} is listed as the same AGB as {target}, but {target} is not collected"
            )
    mark(col["site"].isin(SAME_AGB_AS), DROP_SAME_DOC)
    agb_keys = set(agb["text"].map(clean.dedup_key)) - {""}
    mark(col["text"].map(clean.dedup_key).isin(agb_keys), DROP_AGBDE_COPY)
    empty = col["text"].map(clean.artifact_reason).notna() | col["text"].str.strip().eq("")
    mark(empty, DROP_EMPTY)
    col["drop_reason"] = reason

    col["id"] = [collected_id(s, t) for s, t in zip(col["contract"], col["text"])]
    linked = pd.to_numeric(col["linked_contract"], errors="coerce").astype("Int64")
    collected = pd.DataFrame(
        {
            "id": col["id"],
            "source": "collected",
            "contract_id": "col-" + col["site"],
            "site": col["site"],
            "sector": col["sector"],
            "title": col["title"],
            "text": col["text"],
            # No gold labels for collected rows, and no pseudo-labels: empty on purpose.
            "topic": pd.NA,
            "topics": pd.NA,
            "void": pd.array([pd.NA] * len(col), dtype="Int64"),
            "split": "train_only",
            "fold": pd.array([pd.NA] * len(col), dtype="Int64"),
            "linked_contract_id": ("agbde-" + linked.astype("string")).astype(object),
            "linked_fold": pd.to_numeric(col["linked_fold"], errors="coerce").astype("Int64"),
            "drop_reason": col["drop_reason"],
        }
    )
    kept = collected[collected["drop_reason"].isna()].drop(columns="drop_reason")
    dropped = collected[collected["drop_reason"].notna()].copy()
    dropped["n_words"] = dropped["text"].map(cfilter.n_words)

    merged = pd.concat([agbde_rows(agb), kept], ignore_index=True)
    merged["title"] = merged["title"].astype(object).where(merged["title"].notna(), pd.NA)
    merged["linked_contract_id"] = (
        merged["linked_contract_id"].astype(object).where(merged["linked_contract_id"].notna(), pd.NA)
    )
    merged["n_words"] = merged["text"].map(cfilter.n_words)
    return merged[COLUMNS], dropped


def sanity_checks(
    merged: pd.DataFrame,
    test_texts: list[str],
    expected_agbde: pd.DataFrame | None = None,
    split_spec: dict | None = None,
) -> pd.DataFrame:
    """Check the invariants the labelling and training steps rely on; raise if one fails.

    Returns a small table (check, result, passed) for the log and the datasheet.

    - ``expected_agbde``: the cleaned AGB-DE frame; the merged AGB-DE rows must have exactly
      its ids (the merge must not add or drop a single AGB-DE row).
    - ``split_spec``: the committed split (:func:`splits.load_splits`). Compared directly,
      not via :func:`agbde_rows` (which would compare the merge's output with itself): the
      contracts with ``split == "test"`` must be exactly ``test_contracts``, and every dev
      contract's ``fold`` must be its ``cv_fold``.
    - Collected rows vs AGB-DE dev clauses (taken from ``merged`` itself): no collected row
      may be >= :data:`collect.filter.DEV_CLOSE_SIMILARITY` similar to a dev clause of a fold
      other than its ``linked_fold`` (for unlinked rows: of any fold), and ``linked_fold``
      must be the fold of ``linked_contract_id``. Scored with the filter's own
      :func:`collect.filter.similarity_by_group`, so a clause the filter kept gets the same
      score here.
    """
    rows = []

    def check(name: str, ok: bool, detail: str) -> None:
        rows.append({"Check": name, "Result": detail, "Passed": bool(ok)})

    n_dup = int(merged["id"].duplicated().sum())
    check("No duplicate ids", n_dup == 0, f"{n_dup} duplicate ids")
    n_empty = int(merged["text"].fillna("").str.strip().eq("").sum())
    check("No empty texts", n_empty == 0, f"{n_empty} empty texts")

    col = merged[merged["source"] == "collected"].reset_index(drop=True)
    agb = merged[merged["source"] == "agb-de"]
    if len(col) and len(test_texts):
        sim = cfilter.similarity_by_group(col["text"], list(test_texts))["all"]
        n_close = int((sim >= cfilter.TEST_CLOSE_SIMILARITY).sum())
    else:
        n_close = 0
    check(
        "No collected row close to an AGB-DE test clause",
        n_close == 0,
        f"{n_close} rows with similarity >= {cfilter.TEST_CLOSE_SIMILARITY}",
    )

    dev = agb[agb["split"] == "dev"].reset_index(drop=True)
    n_dev_close = 0
    n_bad_link = 0
    if len(col) and len(dev):
        by_contract = cfilter.similarity_by_group(col["text"], dev["text"], dev["contract_id"])
        fold_of = dev.groupby("contract_id")["fold"].first().astype(int)
        fold_sim = cfilter.fold_similarity(by_contract, fold_of)
        n_dev_close = int(cfilter.close_outside_fold(fold_sim, col["linked_fold"]).sum())
        link = col[col["linked_contract_id"].notna() | col["linked_fold"].notna()]
        expected_fold = link["linked_contract_id"].map(fold_of)
        n_bad_link = int((expected_fold.astype("Int64") != link["linked_fold"]).fillna(True).sum())
    check(
        "No collected row close to an AGB-DE dev clause outside its linked fold",
        n_dev_close == 0,
        f"{n_dev_close} rows with similarity >= {cfilter.DEV_CLOSE_SIMILARITY}",
    )
    check(
        "Linked folds match the linked dev contracts",
        n_bad_link == 0,
        f"{n_bad_link} rows with a wrong or half-filled link",
    )
    bad_split = int((col["split"] != "train_only").sum() + col["fold"].notna().sum())
    check("Collected rows are train-only", bad_split == 0, f"{bad_split} rows elsewhere")
    has_label = int(col["topic"].notna().sum() + col["void"].notna().sum())
    check("Collected rows have no labels", has_label == 0, f"{has_label} labelled values")
    n_agb_link = int(agb["linked_contract_id"].notna().sum() + agb["linked_fold"].notna().sum())
    check("AGB-DE rows have no dev link", n_agb_link == 0, f"{n_agb_link} linked values")

    if expected_agbde is not None:
        exp_ids = set("agbde-" + expected_agbde["id"].astype(int).astype(str))
        same_ids = set(agb["id"]) == exp_ids and len(agb) == len(expected_agbde)
        check(
            "AGB-DE rows unchanged",
            same_ids,
            f"{len(agb)} rows (expected {len(expected_agbde)}), "
            f"ids {'equal' if same_ids else 'DIFFER'}",
        )
    if split_spec is not None:
        cid = agb["contract_id"].str.removeprefix("agbde-").astype(int)
        got_test = set(cid[agb["split"] == "test"])
        want_test = {int(c) for c in split_spec["test_contracts"]}
        want_fold = {int(c): int(f) for c, f in split_spec["cv_fold"].items()}
        dev_rows = agb["split"] == "dev"
        got_fold = agb.loc[dev_rows, "fold"]
        exp_fold = cid[dev_rows].map(want_fold)
        n_wrong_fold = int((got_fold.astype("Int64") != exp_fold.astype("Int64")).fillna(True).sum())
        n_other = int((~agb["split"].isin(["test", "dev"])).sum())
        n_test_fold = int(agb.loc[agb["split"] == "test", "fold"].notna().sum())
        ok = got_test == want_test and n_wrong_fold == 0 and n_other == 0 and n_test_fold == 0
        check(
            "AGB-DE split equals splits.json",
            ok,
            f"test contracts {'equal' if got_test == want_test else 'DIFFER'} "
            f"({len(got_test)} vs {len(want_test)}), {n_wrong_fold} dev rows with a wrong fold, "
            f"{n_test_fold} test rows with a fold, {n_other} rows in another split",
        )

    table = pd.DataFrame(rows).set_index("Check")
    failed = table[~table["Passed"]]
    if len(failed):
        raise ValueError("Merged dataset failed sanity checks:\n" + failed.to_string())
    return table


# ---------------------------------------------------------------------------
# Report tables (readable column names)
# ---------------------------------------------------------------------------


def split_table(merged: pd.DataFrame) -> pd.DataFrame:
    """Rows per source and split (dev broken down by fold), with shares."""
    split = merged["split"].where(
        merged["fold"].isna(), "dev fold " + merged["fold"].astype("string")
    )
    t = (
        merged.assign(Split=split)
        .groupby(["source", "Split"])
        .agg(Clauses=("id", "size"), Contracts=("contract_id", "nunique"))
    )
    t["Share of all rows (%)"] = (100 * t["Clauses"] / len(merged)).round(1)
    t.index = t.index.set_names(["Source", "Split"])
    return t


def sector_table(merged: pd.DataFrame, dropped: pd.DataFrame) -> pd.DataFrame:
    """Collected clauses per sector: documents, kept and dropped clauses."""
    kept = merged[merged["source"] == "collected"]
    t = pd.DataFrame(
        {
            "Documents": kept.groupby("sector")["site"].nunique(),
            "Clauses kept": kept.groupby("sector").size(),
            "Clauses dropped": dropped.groupby("sector").size(),
            "Median length (words)": kept.groupby("sector")["n_words"].median(),
        }
    ).fillna(0)
    t = t.astype({"Documents": int, "Clauses kept": int, "Clauses dropped": int})
    t["Kept (%)"] = (100 * t["Clauses kept"] / (t["Clauses kept"] + t["Clauses dropped"])).round(1)
    t.index.name = "Sector"
    return t.sort_values("Clauses kept", ascending=False)


def length_table(merged: pd.DataFrame) -> pd.DataFrame:
    """Clause length in words per source."""
    return cfilter.length_table(
        {
            "AGB-DE": merged.loc[merged["source"] == "agb-de", "text"],
            "Collected": merged.loc[merged["source"] == "collected", "text"],
            "All": merged["text"],
        }
    )


def drop_table(dropped: pd.DataFrame, n_collected: int) -> pd.DataFrame:
    """Dropped collected rows per reason, in filter order."""
    order = [*cfilter.REASONS, *MERGE_REASONS]
    s = dropped["drop_reason"].value_counts().reindex(order).dropna().astype(int)
    t = pd.DataFrame({"Clauses": s, "Share of collected (%)": (100 * s / n_collected).round(1)})
    t.index.name = "Drop reason"
    return t


def dev_link_table(merged: pd.DataFrame, dropped: pd.DataFrame) -> pd.DataFrame:
    """Per collected site touched by the dev-fold rules: linked contract and fold, rows kept,
    rows dropped by the dev rules (whole document or close to another fold)."""
    kept = merged[merged["source"] == "collected"]
    dev_reasons = [cfilter.DROP_DEV_AMBIGUOUS, cfilter.DROP_DEV_CLOSE]
    dev_drop = dropped[dropped["drop_reason"].isin(dev_reasons)]
    sites = sorted(set(kept.loc[kept["linked_fold"].notna(), "site"]) | set(dev_drop["site"]))
    rows = []
    for site in sites:
        k = kept[kept["site"] == site]
        d = dev_drop[dev_drop["site"] == site]
        link = pd.concat([k, dropped[dropped["site"] == site]])["linked_contract_id"].dropna()
        lf = pd.concat([k, dropped[dropped["site"] == site]])["linked_fold"].dropna()
        rows.append(
            {
                "Site": site,
                "Linked AGB-DE contract": link.iloc[0] if len(link) else "",
                "Linked fold": str(int(lf.iloc[0])) if len(lf) else "",
                "Clauses kept": len(k),
                "Dropped: versions in different folds": int(
                    (d["drop_reason"] == dev_reasons[0]).sum()
                ),
                "Dropped: close to another fold's dev clause": int(
                    (d["drop_reason"] == dev_reasons[1]).sum()
                ),
            }
        )
    cols = [
        "Site",
        "Linked AGB-DE contract",
        "Linked fold",
        "Clauses kept",
        "Dropped: versions in different folds",
        "Dropped: close to another fold's dev clause",
    ]
    t = pd.DataFrame(rows, columns=cols).set_index("Site")
    return t.sort_values(["Linked fold", "Clauses kept"], ascending=[False, False])


# ---------------------------------------------------------------------------
# Datasheet
# ---------------------------------------------------------------------------


def _md(df: pd.DataFrame) -> str:
    """A DataFrame as a GitHub markdown table (no tabulate dependency)."""
    d = df.reset_index()
    head = "| " + " | ".join(map(str, d.columns)) + " |"
    sep = "|" + "|".join("---" for _ in d.columns) + "|"
    body = ["| " + " | ".join("" if pd.isna(v) else str(v) for v in r) + " |" for r in d.itertuples(index=False)]
    return "\n".join([head, sep, *body])


_DATASHEET = """\
# Merged clause dataset: datasheet

Generated by `uv run clause-xray build-merged` (module `clause_xray.merged`). Do not edit by
hand; re-run the command. This folder is gitignored: it holds third-party AGB text.

## Files

- `clauses.csv`: the dataset, one row per clause (UTF-8, comma-separated).
- `dropped.csv`: collected clauses that were dropped, with `drop_reason`.
- `datasheet.md`: this file.

## Sources

- **agb-de**: AGB-DE (Braun and Matthes, ACL 2024, CC-BY-SA 4.0), anonymized German consumer
  AGB with gold topic and void labels. Cleaned with `clean.clean_corpus`, exactly as for model
  training.
- **collected**: {n_sites} public German AGB collected from company websites by
  `clause-xray collect` (robots.txt and TDM reservations respected), split into clauses by
  `collect/extract.py`, filtered by `collect/filter.py`. No labels.

## Columns

| Column | Meaning |
|---|---|
| `id` | Unique, stable row id. AGB-DE: `agbde-<raw CSV id>`. Collected: `col-<site>-<hash of the clause's dedup key>`. |
| `source` | `agb-de` or `collected`. |
| `contract_id` | Document id: `agbde-<contract>` or `col-<site>`. |
| `site` | Collected only: the shop's domain without `www.`. |
| `sector` | Collected only: sector from the seed list. |
| `title` | Section heading of the clause (may be empty). |
| `text` | Clause text, cleaned and masked (`[NAME]`, `[EMAIL]`, `[URL]`, ...). |
| `topic` | AGB-DE only: gold topic (first topic after cleaning, the training label). Empty for collected rows. |
| `topics` | AGB-DE only: all gold topics, comma-separated. |
| `void` | AGB-DE only: 1 if the clause was annotated as legally void, else 0. Empty for collected rows: there is no gold void label for them. |
| `split` | `test` / `dev` (AGB-DE, the committed contract split) or `train_only` (collected). |
| `fold` | AGB-DE dev rows: CV fold 0-4. Empty otherwise (also for collected rows linked to a fold, see below). |
| `linked_contract_id` | Collected rows of a document that is a version of an AGB-DE dev contract: that contract (`agbde-<contract>`). Empty otherwise. |
| `linked_fold` | The CV fold of `linked_contract_id`. Leave the row out of training whenever this fold is the validation fold. |
| `n_words` | Whitespace word count of `text`. |

## Split rule

AGB-DE keeps `data/splits/splits.json` exactly: test contracts stay test, dev rows keep their
CV fold. Collected rows are always `train_only`: never test, never a validation fold. They have
no gold labels, and adding them to an evaluation set would change what the existing scores
measure.

**Versions of AGB-DE dev contracts.** Some collected AGB are newer versions of a contract in
AGB-DE's dev set (same shop or same shop group). Training on them while validating on that
contract would score the model on text it has seen reworded. Rule (filter rule 1b, the
dev analogue of the test-contract rule): a collected document is a version of dev contract C
when at least {min_copies} and at least {doc_share:.0%} of its clauses are near-copies
(similarity >= 0.9) of C's clauses, counting only near-copies that match at most
{max_contracts} dev contracts (statutory and template text match many and prove nothing).
Such a document keeps its rows, with `linked_contract_id` = C and `linked_fold` = C's fold:
**training code must drop these rows whenever `linked_fold` is the validation fold.** If a
document is a version of dev contracts in different folds, it is dropped whole (no single
fold could be excluded). Any remaining collected row that is >= {close:.1f} similar to a dev
clause of another fold (for unlinked rows: of any fold) is dropped; the sanity checks verify
this on the built file.

## Cleaning and filtering of collected clauses

1. Splitter (`collect/extract.py`): section headings, paragraphs, lists joined to their
   lead-in, hard-wrapped lines joined, page furniture removed, the model withdrawal form kept
   as one clause, missing spaces after section numbers inserted, title numbering repaired.
2. Filter (`collect/filter.py`), first matching reason wins: near-copies of AGB-DE test
   clauses (>= 0.9); whole documents that are versions of AGB-DE test contracts; clauses
   >= 0.8 similar to any test clause; whole documents that are versions of dev contracts in
   different folds; clauses >= 0.8 similar to a dev clause outside their linked fold;
   fragments, contact lines, form lines, headings; exact
   duplicates; near-copies of AGB-DE dev clauses; template copies between collected
   documents; at most 160 clauses per document.
3. Merge (`merged.py`): AGB-DE's text cleaning (`clean_text`, `mask_entities`); drop exact
   copies (same dedup key) of any AGB-DE clause; drop documents that are the same AGB as
   another collected document (johnreed.fitness = mcfit.com).

Collected clauses before filtering: {n_before}; kept: {n_kept}.

## Counts

{tables}
## Known noise and limits

- Titles of collected clauses come from the page's headings. Where a page hid its headings in
  UI elements, a title can be empty or belong to an earlier section.
- Some collected rows are list lead-ins or several paragraphs in one row rather than one clean
  clause; the filter's rules are heuristics.
- Collected texts still name the shop (only contact details are masked); AGB-DE has `[NAME]`
  placeholders instead.
- AGB-DE topic labels carry some annotation noise (see `docs/errors-and-fixes.md`).
"""


def write_datasheet(
    path: Path, merged: pd.DataFrame, dropped: pd.DataFrame, tables: dict[str, pd.DataFrame]
) -> Path:
    """Write ``datasheet.md`` next to the data: columns, counts, sources, cleaning steps."""
    col = merged[merged["source"] == "collected"]
    text = _DATASHEET.format(
        min_copies=cfilter.TEST_DOC_MIN_COPIES,
        doc_share=cfilter.TEST_DOC_SHARE,
        max_contracts=cfilter.DEV_SPECIFIC_MAX_CONTRACTS,
        close=cfilter.DEV_CLOSE_SIMILARITY,
        n_sites=col["site"].nunique(),
        n_before=len(col) + len(dropped),
        n_kept=len(col),
        tables="".join(f"### {name}\n\n{_md(t)}\n\n" for name, t in tables.items()),
    )
    path.write_text(text, encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def build(
    collected_dir: Path | None = None, out_dir: Path | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build and write the merged dataset; returns ``(merged, dropped)``."""
    collected_dir = Path(collected_dir or DEFAULT_COLLECTED)
    out_dir = Path(out_dir or DEFAULT_OUT)
    with step("Load AGB-DE (cleaned, with split)"):
        agb = load_agbde()
        test_texts = agb.loc[agb["is_test"], "text"].tolist()
        dev = agb.loc[~agb["is_test"], ["text", "contract", "fold"]]
    with step("Load and filter collected clauses"):
        path = collected_dir / "clauses.csv"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found: run 'clause-xray collect' first")
        raw = pd.read_csv(path)
        filtered = cfilter.filter_clauses(raw, test_texts=test_texts, dev=dev)
    with step("Merge"):
        merged, dropped = merge(agb, filtered)
    with step("Sanity checks"):
        checks = sanity_checks(
            merged, test_texts, expected_agbde=agb, split_spec=splits.load_splits()
        )

    tables = {
        "Rows per source and split": split_table(merged),
        "Collected documents linked to an AGB-DE dev fold or dropped for one": dev_link_table(
            merged, dropped
        ),
        "Collected clauses per sector": sector_table(merged, dropped),
        "Clause length per source": length_table(merged),
        "Dropped collected clauses per reason": drop_table(dropped, len(raw)),
        "Sanity checks": checks,
    }
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        for name, t in tables.items():
            log.info("%s:\n%s", name, t.to_string())

    out_dir.mkdir(parents=True, exist_ok=True)
    merged.to_csv(out_dir / "clauses.csv", index=False, encoding="utf-8")
    dropped.to_csv(out_dir / "dropped.csv", index=False, encoding="utf-8")
    sheet = write_datasheet(out_dir / "datasheet.md", merged, dropped, tables)
    log.info(
        "Wrote %s (%d rows: %d AGB-DE, %d collected), %s (%d rows) and %s",
        out_dir / "clauses.csv",
        len(merged),
        int((merged["source"] == "agb-de").sum()),
        int((merged["source"] == "collected").sum()),
        out_dir / "dropped.csv",
        len(dropped),
        sheet,
    )
    return merged, dropped
