"""Build ONE merged, cleaned clause dataset from AGB-DE and the collected AGB clauses.

Where this fits: ``uv run clause-xray build-merged`` runs after ``clause-xray collect``
(or ``collect-reextract``) has written ``data/collected/clauses.csv``. It is the hand-over
point to labelling: a later step labels risky clauses in ``data/merged/clauses.csv``.

Steps (all reproducible from the raw inputs, no network, nothing labelled here):

1. AGB-DE: ``data.load`` + ``splits.attach_splits`` + ``clean.clean_corpus``, exactly as the
   training pipeline does, so the AGB-DE rows here are the rows every model sees.
2. Collected: :func:`collect.filter.filter_clauses` (all test-leakage rules, fragments,
   duplicates, per-document cap) and then the same text cleaning AGB-DE gets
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
from clause_xray.evaluate import near_duplicate_mask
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
    "n_words",
]

# Collected documents that are the same AGB as another collected document. johnreed.fitness
# and mcfit.com both belong to the RSG Group and publish the same terms; keeping both would
# count one contract twice. The filter's template rule already drops nearly all of the copy's
# clauses; this drops the rest, so the document is gone as a whole.
SAME_AGB_AS = {"johnreed.fitness": "www.mcfit.com"}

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

    def mark(mask: pd.Series, name: str) -> None:
        n = int((mask & reason.isna()).sum())
        reason[mask & reason.isna()] = name
        log.info("Merge: dropped %d collected rows (%s)", n, name)

    mark(col["contract"].isin(SAME_AGB_AS), DROP_SAME_DOC)
    agb_keys = set(agb["text"].map(clean.dedup_key)) - {""}
    mark(col["text"].map(clean.dedup_key).isin(agb_keys), DROP_AGBDE_COPY)
    empty = col["text"].map(clean.artifact_reason).notna() | col["text"].str.strip().eq("")
    mark(empty, DROP_EMPTY)
    col["drop_reason"] = reason

    col["id"] = [collected_id(s, t) for s, t in zip(col["contract"], col["text"])]
    collected = pd.DataFrame(
        {
            "id": col["id"],
            "source": "collected",
            "contract_id": "col-" + col["contract"].map(site_slug),
            "site": col["contract"].map(site_slug),
            "sector": col["sector"],
            "title": col["title"],
            "text": col["text"],
            # No gold labels for collected rows, and no pseudo-labels: empty on purpose.
            "topic": pd.NA,
            "topics": pd.NA,
            "void": pd.array([pd.NA] * len(col), dtype="Int64"),
            "split": "train_only",
            "fold": pd.array([pd.NA] * len(col), dtype="Int64"),
            "drop_reason": col["drop_reason"],
        }
    )
    kept = collected[collected["drop_reason"].isna()].drop(columns="drop_reason")
    dropped = collected[collected["drop_reason"].notna()].copy()
    dropped["n_words"] = dropped["text"].map(cfilter.n_words)

    merged = pd.concat([agbde_rows(agb), kept], ignore_index=True)
    merged["title"] = merged["title"].astype(object).where(merged["title"].notna(), pd.NA)
    merged["n_words"] = merged["text"].map(cfilter.n_words)
    return merged[COLUMNS], dropped


def sanity_checks(
    merged: pd.DataFrame,
    test_texts: list[str],
    expected_agbde: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Check the invariants the labelling and training steps rely on; raise if one fails.

    Returns a small table (check, result, passed) for the log and the datasheet.
    ``expected_agbde``: the cleaned AGB-DE frame; AGB-DE row count and split/fold counts in
    ``merged`` must equal it (the merge must not add, drop or move a single AGB-DE row).
    """
    rows = []

    def check(name: str, ok: bool, detail: str) -> None:
        rows.append({"Check": name, "Result": detail, "Passed": bool(ok)})

    n_dup = int(merged["id"].duplicated().sum())
    check("No duplicate ids", n_dup == 0, f"{n_dup} duplicate ids")
    n_empty = int(merged["text"].fillna("").str.strip().eq("").sum())
    check("No empty texts", n_empty == 0, f"{n_empty} empty texts")

    col = merged[merged["source"] == "collected"]
    if len(col) and len(test_texts):
        close = near_duplicate_mask(
            col["text"].tolist(), list(test_texts), cfilter.TEST_CLOSE_SIMILARITY
        )
        n_close = int(close.sum())
    else:
        n_close = 0
    check(
        "No collected row close to an AGB-DE test clause",
        n_close == 0,
        f"{n_close} rows with similarity >= {cfilter.TEST_CLOSE_SIMILARITY}",
    )
    bad_split = int((col["split"] != "train_only").sum() + col["fold"].notna().sum())
    check("Collected rows are train-only", bad_split == 0, f"{bad_split} rows elsewhere")
    has_label = int(col["topic"].notna().sum() + col["void"].notna().sum())
    check("Collected rows have no labels", has_label == 0, f"{has_label} labelled values")

    if expected_agbde is not None:
        agb = merged[merged["source"] == "agb-de"]
        exp = agbde_rows(expected_agbde)
        same_n = len(agb) == len(exp)
        got_split = agb.groupby(["split", agb["fold"].fillna(-1)]).size()
        exp_split = exp.groupby(["split", exp["fold"].fillna(-1)]).size()
        same_split = got_split.sort_index().equals(exp_split.sort_index())
        same_ids = set(agb["id"]) == set(exp["id"])
        check(
            "AGB-DE rows and splits unchanged",
            same_n and same_split and same_ids,
            f"{len(agb)} rows (expected {len(exp)}), split counts "
            f"{'equal' if same_split else 'DIFFER'}, ids {'equal' if same_ids else 'DIFFER'}",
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
| `fold` | AGB-DE dev rows: CV fold 0-4. Empty otherwise. |
| `n_words` | Whitespace word count of `text`. |

## Split rule

AGB-DE keeps `data/splits/splits.json` exactly: test contracts stay test, dev rows keep their
CV fold. Collected rows are always `train_only`: never test, never a validation fold. They have
no gold labels, and adding them to an evaluation set would change what the existing scores
measure.

## Cleaning and filtering of collected clauses

1. Splitter (`collect/extract.py`): section headings, paragraphs, lists joined to their
   lead-in, hard-wrapped lines joined, page furniture removed, the model withdrawal form kept
   as one clause, missing spaces after section numbers inserted, title numbering repaired.
2. Filter (`collect/filter.py`), first matching reason wins: near-copies of AGB-DE test
   clauses (>= 0.9); whole documents that are versions of AGB-DE test contracts; clauses
   >= 0.8 similar to any test clause; fragments, contact lines, form lines, headings; exact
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
    with step("Load and filter collected clauses"):
        path = collected_dir / "clauses.csv"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found: run 'clause-xray collect' first")
        raw = pd.read_csv(path)
        filtered = cfilter.filter_clauses(raw, test_texts=test_texts)
    with step("Merge"):
        merged, dropped = merge(agb, filtered)
    with step("Sanity checks"):
        checks = sanity_checks(merged, test_texts, expected_agbde=agb)

    tables = {
        "Rows per source and split": split_table(merged),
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
