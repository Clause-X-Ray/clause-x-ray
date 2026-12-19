"""Run the AGB collector over the seed list and write ``data/collected/``.

Where this fits: ``uv run clause-xray collect --limit 50`` calls :func:`run`. Per company in
``sources.csv`` (taken round-robin over sectors, so a partial run is still diverse):

1. fetch the homepage (robots.txt, tdmrep.json, TDM header/meta checked by the client),
2. stop if the page states a TDM reservation,
3. try up to :data:`find.MAX_CANDIDATES` AGB URLs (footer links, then ``/agb``),
4. keep the first that is a German AGB without a contact directory, split it into clauses.

It stops once ``limit`` documents are collected. Then it measures template copies and the
overlap with AGB-DE (:mod:`dedup`) and writes:

- ``data/collected/<domain>/agb.html`` and ``agb.txt`` (raw page, extracted text),
- ``data/collected/<domain>/meta.json`` (the fetch outcome, reused by later runs),
- ``data/collected/documents.csv`` (one row per company tried, collected or skipped),
- ``data/collected/clauses.csv`` (one row per clause, AGB-DE-like ``title``/``text``/``contract``).

Re-running reuses ``meta.json`` and the saved HTML (no network) unless ``refetch=True``:
improving the splitter must not mean hitting the same sites again. :func:`reextract`
(``clause-xray collect-reextract``) goes further: it only re-splits the saved pages listed in
``documents.csv`` and never creates an HTTP client for shops (it may download the public
AGB-DE CSV for the overlap flags).
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from clause_xray import data, splits
from clause_xray.clean import clean_corpus, dedup_key, mask_entities
from clause_xray.collect import dedup, extract, find, policy
from clause_xray.collect.fetch import FetchResult, PoliteClient
from clause_xray.evaluate import near_duplicate_mask
from clause_xray.log import step

log = logging.getLogger(__name__)

DEFAULT_SOURCES = Path(__file__).with_name("sources.csv")
DEFAULT_OUT = data.REPO_ROOT / "data" / "collected"
MIN_CLAUSES = (
    5  # fewer paragraphs than this: the page is a stub or a link list, not an AGB
)

# Skip kinds, in the order of the summary table.
SKIP_KINDS = (
    "robots",
    "TDM opt-out",
    "AGB not found",
    "not German",
    "not an AGB",
    "personal data",
    "error",
)


def load_sources(path: Path = DEFAULT_SOURCES) -> pd.DataFrame:
    """Read the seed list and order it round-robin over sectors.

    Round-robin (first company of every sector, then the second, ...) instead of file
    order, so that stopping at ``limit`` still covers every sector rather than the first few.
    """
    src = pd.read_csv(path)
    missing = {"company", "domain", "sector"} - set(src.columns)
    if missing:
        raise ValueError(f"{path} lacks columns: {', '.join(sorted(missing))}")
    src["domain"] = src["domain"].str.strip().str.lower()
    dups = src[src["domain"].duplicated()]
    if len(dups):
        log.warning(
            "Dropping %d duplicate domains: %s", len(dups), ", ".join(dups["domain"])
        )
        src = src.drop_duplicates("domain")
    src["_rank"] = src.groupby("sector").cumcount()
    src["_sector_order"] = src["sector"].map(
        {s: i for i, s in enumerate(src["sector"].unique())}
    )
    return (
        src.sort_values(["_rank", "_sector_order"])
        .drop(columns=["_rank", "_sector_order"])
        .reset_index(drop=True)
    )


def _skip(meta: dict, kind: str, reason: str) -> dict:
    meta["skip_kind"], meta["skip_reason"] = kind, reason
    return meta


def _kind_of(res: FetchResult) -> str:
    """Map a failed fetch to a skip kind; a 404/410 on an AGB URL means "not found"."""
    if res.skip_kind == "robots":
        return "robots"
    if res.skip_kind == "tdm":
        return "TDM opt-out"
    if res.status in (404, 410):
        return "AGB not found"
    return "error"


def collect_one(client: PoliteClient, src: pd.Series, out_dir: Path) -> dict:
    """Try to collect the AGB of one company. Returns its ``meta`` dict (see module docstring)."""
    domain = src["domain"]
    meta = {
        "company": src["company"],
        "domain": domain,
        "sector": src["sector"],
        "how_found": src.get("how_found", ""),
        "url": "",
        "fetch_date": datetime.now(UTC).strftime("%Y-%m-%d"),
        "http_status": None,
        "robots": "",
        "tdm": "",
        "candidates_tried": [],
        "skip_kind": None,
        "skip_reason": None,
    }
    home = client.get(f"https://{domain}/")
    meta["http_status"], meta["robots"], meta["tdm"] = (
        home.status,
        home.robots,
        home.tdm,
    )
    if not home.ok:
        kind = _kind_of(home)
        return _skip(
            meta,
            "error" if kind == "AGB not found" else kind,
            f"homepage: {home.skip_reason}",
        )
    tdm_stmt = policy.tdm_text_reason(extract.visible_text(home.html))
    if tdm_stmt:
        meta["tdm"] = tdm_stmt
        return _skip(meta, "TDM opt-out", f"homepage: {tdm_stmt}")

    candidates = find.agb_candidates(home.html, home.final_url or home.url)
    log.debug("  candidates: %s", candidates)
    # The most informative failure wins the final skip reason: a page that was fetched but
    # was not an AGB says more than a 404 on a guessed /agb path.
    best: tuple[int, str, str] = (99, "AGB not found", "no AGB link on the homepage")
    priority = {
        "TDM opt-out": 0,
        "personal data": 1,
        "not German": 2,
        "not an AGB": 3,
        "robots": 4,
        "error": 5,
        "AGB not found": 6,
    }
    for url in candidates:
        meta["candidates_tried"].append(url)
        res = client.get(url)
        if not res.ok:
            kind = _kind_of(res)
            best = min(best, (priority[kind], kind, f"{url}: {res.skip_reason}"))
            if kind == "TDM opt-out":
                meta["tdm"] = res.tdm
                break  # a site that reserves TDM anywhere is left alone entirely
            continue
        tdm_stmt = policy.tdm_text_reason(extract.visible_text(res.html))
        if tdm_stmt:
            meta["tdm"] = tdm_stmt
            best = (0, "TDM opt-out", f"{url}: {tdm_stmt}")
            break
        text = extract.html_to_text(res.html, res.final_url)
        bad = extract.agb_reason(text)
        if bad is None:
            pd_reason = extract.personal_data_reason(text)
            if pd_reason:
                best = min(
                    best,
                    (priority["personal data"], "personal data", f"{url}: {pd_reason}"),
                )
                continue
            n = len(extract.split_clauses(text))
            if n < MIN_CLAUSES:
                bad = ("not an AGB", f"only {n} clauses after splitting")
        if bad is not None:
            best = min(best, (priority[bad[0]], bad[0], f"{res.final_url}: {bad[1]}"))
            continue
        # Success: keep the raw page and the extracted text for later re-processing.
        d = out_dir / domain
        d.mkdir(parents=True, exist_ok=True)
        (d / "agb.html").write_text(res.html, encoding="utf-8")
        (d / "agb.txt").write_text(text, encoding="utf-8")
        meta.update(
            url=res.final_url,
            http_status=res.status,
            robots=res.robots,
            tdm=meta["tdm"] or res.tdm,
        )
        return meta
    return _skip(meta, best[1], best[2])


def clauses_from_saved(
    domain: str, out_dir: Path, url: str | None = None
) -> tuple[str, list[dict]]:
    """Re-extract text and clauses from the saved HTML (no network).

    ``url``: the page's final URL, passed to :func:`extract.html_to_text` exactly as
    :func:`collect_one` does (trafilatura uses it for metadata and link handling), so a
    re-extraction gives the same text as the original run.
    """
    html = (out_dir / domain / "agb.html").read_text(encoding="utf-8")
    text = extract.html_to_text(html, url or None)
    (out_dir / domain / "agb.txt").write_text(text, encoding="utf-8")
    return text, extract.split_clauses(text)


def _load_agbde() -> pd.DataFrame:
    """AGB-DE with the split attached and the pipeline's cleaning applied (texts masked)."""
    df = data.load(data.download())
    return clean_corpus(splits.attach_splits(df, splits.load_splits()))


def run(
    limit: int = 50,
    sources: Path = DEFAULT_SOURCES,
    out_dir: Path = DEFAULT_OUT,
    refetch: bool = False,
    min_interval: float = 2.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Collect up to ``limit`` AGB documents; returns ``(documents, clauses)`` and writes both CSVs.

    ``min_interval`` (seconds between two requests to one host) is raised to at least 1.0
    here, not only in the CLI: the politeness rule must hold for every caller.
    """
    if min_interval < 1.0:
        log.warning("min_interval %.2fs is below the 1 s rule; using 1.0s", min_interval)
        min_interval = 1.0
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    src = load_sources(sources)
    log.info(
        "Seed list: %d companies in %d sectors (%s)",
        len(src),
        src["sector"].nunique(),
        sources,
    )
    client = PoliteClient(min_interval=min_interval)

    metas: list[dict] = []
    rows: list[dict] = []
    n_ok = 0
    with step(f"Collect up to {limit} AGB"):
        for _, s in src.iterrows():
            if n_ok >= limit:
                break
            t0 = time.perf_counter()
            cache = out_dir / s["domain"] / "meta.json"
            if cache.exists() and not refetch:
                meta = json.loads(cache.read_text(encoding="utf-8"))
                cached = " (cached)"
            else:
                try:
                    meta = collect_one(client, s, out_dir)
                except Exception as e:  # one broken site must not end the run
                    log.debug("Unexpected failure on %s", s["domain"], exc_info=True)
                    meta = _skip(
                        {
                            "company": s["company"],
                            "domain": s["domain"],
                            "sector": s["sector"],
                            "how_found": s.get("how_found", ""),
                            "fetch_date": datetime.now(UTC).strftime("%Y-%m-%d"),
                        },
                        "error",
                        f"{type(e).__name__}: {e}",
                    )
                cache.parent.mkdir(parents=True, exist_ok=True)
                cache.write_text(
                    json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8"
                )
                cached = ""
            if meta.get("skip_kind"):
                log.warning(
                    "  skip %-28s %-16s %s%s",
                    s["domain"],
                    meta["skip_kind"],
                    meta["skip_reason"][:150],
                    cached,
                )
            else:
                clauses = _document_rows(meta, s, out_dir)
                rows.extend(clauses)
                n_ok += 1
                log.info(
                    "  [%2d/%d] %-28s %-26s %3d clauses, %6d chars  (%.1fs)%s",
                    n_ok,
                    limit,
                    s["domain"],
                    s["sector"],
                    len(clauses),
                    meta["text_length"],
                    time.perf_counter() - t0,
                    cached,
                )
            metas.append(meta)
    log.info("HTTP requests this run: %d", client.n_requests)

    return _write_outputs(metas, rows, out_dir)


def _document_rows(meta: dict, src: pd.Series | dict, out_dir: Path) -> list[dict]:
    """Split one saved document into clause rows (masked) and update its ``meta`` counts."""
    text, clauses = clauses_from_saved(src["domain"], out_dir, meta.get("url") or None)
    meta["text_length"] = len(text)
    meta["n_clauses"] = len(clauses)
    meta["content_hash"] = hashlib.sha256(dedup_key(text).encode("utf-8")).hexdigest()[:16]
    return [
        {
            "contract": src["domain"],
            "clause_no": i,
            "company": src["company"],
            "sector": src["sector"],
            "title": mask_entities(c["title"]),
            "text": mask_entities(c["text"]),
        }
        for i, c in enumerate(clauses)
    ]


def reextract(out_dir: Path = DEFAULT_OUT) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Re-split every collected document from its saved ``agb.html``; never contacts a shop.

    For splitter fixes: reads ``documents.csv`` (written by :func:`run`), re-extracts the
    text and clauses of each collected document, recomputes the overlap flags and rewrites
    both CSVs. Skipped companies keep their row unchanged. No HTTP client is created here,
    so this cannot reach a shop even by accident. The overlap flags need AGB-DE, so the one
    possible download is the public AGB-DE CSV (:func:`data.download`, only if it is not
    in ``data/raw/`` yet).
    """
    out_dir = Path(out_dir)
    docs_path = out_dir / "documents.csv"
    if not docs_path.exists():
        raise FileNotFoundError(f"{docs_path} not found: run 'clause-xray collect' first")
    old = pd.read_csv(docs_path)
    metas: list[dict] = []
    rows: list[dict] = []
    with step(f"Re-extract clauses from {int(old['skip_kind'].isna().sum())} saved documents"):
        for meta in old.to_dict("records"):
            meta = {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in meta.items()}
            meta["candidates_tried"] = str(meta.get("candidates_tried") or "").split()
            if meta.get("skip_kind") is None:
                if not (out_dir / meta["domain"] / "agb.html").exists():
                    raise FileNotFoundError(f"{meta['domain']}: saved agb.html is missing")
                before = meta.get("n_clauses")
                doc_rows = _document_rows(meta, meta, out_dir)
                rows.extend(doc_rows)
                log.info(
                    "  %-28s %4s -> %4d clauses",
                    meta["domain"],
                    "?" if before is None else int(before),
                    len(doc_rows),
                )
            metas.append(meta)
    return _write_outputs(metas, rows, out_dir)


def _write_outputs(
    metas: list[dict], rows: list[dict], out_dir: Path
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build both tables, add the overlap flags and write ``documents.csv``/``clauses.csv``."""
    docs = pd.DataFrame(metas)
    for col in ("text_length", "n_clauses", "content_hash"):
        if col not in docs:
            docs[col] = np.nan
    docs["candidates_tried"] = docs["candidates_tried"].map(
        lambda v: " ".join(v) if isinstance(v, list) else ""
    )
    clauses = pd.DataFrame(
        rows, columns=["contract", "clause_no", "company", "sector", "title", "text"]
    )
    if len(clauses):
        docs, clauses = annotate_duplicates(docs, clauses)
    docs.to_csv(out_dir / "documents.csv", index=False)
    clauses.to_csv(out_dir / "clauses.csv", index=False)
    log.info(
        "Wrote %s (%d rows) and %s (%d rows)",
        out_dir / "documents.csv",
        len(docs),
        out_dir / "clauses.csv",
        len(clauses),
    )
    return docs, clauses


def annotate_duplicates(
    docs: pd.DataFrame, clauses: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Add template and AGB-DE overlap columns to both tables."""
    with step("Template copies between collected documents"):
        mask, shared = dedup.cross_document_copies(
            clauses["text"].tolist(), clauses["contract"].tolist()
        )
        clauses["copy_in_collected"] = mask
        counts = clauses.groupby("contract").size().to_dict()
        cluster = dedup.template_clusters(counts, shared)
    with step("Overlap with AGB-DE"):
        agb = _load_agbde()
        texts = clauses["text"].tolist()
        clauses["copy_in_agbde"] = near_duplicate_mask(texts, agb["text"].tolist())
        clauses["near_copy_of_test"] = near_duplicate_mask(
            texts, agb.loc[agb["is_test"], "text"].tolist()
        )
    t = dedup.document_template_table(clauses, doc_col="contract")
    docs = docs.drop(
        columns=[
            c
            for c in (
                "template_cluster",
                "share_template",
                "mostly_template",
                "test_near_copies",
            )
            if c in docs
        ]
    )
    docs["template_cluster"] = docs["domain"].map(cluster).astype("Int64")
    docs["share_template"] = docs["domain"].map(t["share_template"]).round(3)
    docs["mostly_template"] = docs["domain"].map(t["mostly_template"]).astype("boolean")
    docs["test_near_copies"] = docs["domain"].map(
        clauses.groupby("contract")["near_copy_of_test"].sum()
    )
    same_hash = docs["content_hash"].notna() & docs["content_hash"].duplicated(
        keep=False
    )
    if same_hash.any():
        log.warning(
            "Identical documents on different domains: %s",
            ", ".join(docs.loc[same_hash, "domain"]),
        )
    return docs, clauses


# ---------------------------------------------------------------------------
# Report tables (readable column names, as in the notebooks)
# ---------------------------------------------------------------------------


def sector_table(docs: pd.DataFrame, clauses: pd.DataFrame) -> pd.DataFrame:
    ok = docs[docs["skip_kind"].isna()]
    lengths = (
        clauses.assign(length=clauses["text"].str.len())
        .groupby("sector")["length"]
        .median()
    )
    tried = docs.groupby("sector").size()
    t = pd.DataFrame(
        {
            "Companies tried": tried,
            "Documents": ok.groupby("sector").size(),
            "Clauses": clauses.groupby("sector").size(),
            "Median clause length (chars)": lengths,
            "Template clauses (%)": 100
            * clauses.assign(t=clauses["copy_in_collected"] | clauses["copy_in_agbde"])
            .groupby("sector")["t"]
            .mean(),
            "Mostly-template docs (%)": 100
            * ok["mostly_template"].astype(float).groupby(ok["sector"]).mean(),
        }
    ).fillna({"Documents": 0, "Clauses": 0})
    t.index.name = "Sector"
    t = t.astype({"Documents": int, "Clauses": int}).sort_values(
        ["Documents", "Clauses"], ascending=False
    )
    total = pd.DataFrame(
        {
            "Companies tried": [len(docs)],
            "Documents": [len(ok)],
            "Clauses": [len(clauses)],
            "Median clause length (chars)": [clauses["text"].str.len().median()],
            "Template clauses (%)": [
                100 * (clauses["copy_in_collected"] | clauses["copy_in_agbde"]).mean()
            ],
            "Mostly-template docs (%)": [
                100 * ok["mostly_template"].astype(float).mean()
            ],
        },
        index=pd.Index(["All sectors"], name="Sector"),
    )
    return pd.concat([t, total]).round(1)


def skip_table(docs: pd.DataFrame) -> pd.DataFrame:
    s = docs["skip_kind"].fillna("collected").value_counts()
    order = ["collected", *SKIP_KINDS]
    s = s.reindex(
        [k for k in order if k in s.index] + [k for k in s.index if k not in order]
    )
    t = pd.DataFrame({"Companies": s, "Share (%)": (100 * s / s.sum()).round(1)})
    t.index.name = "Outcome"
    return t


def log_report(docs: pd.DataFrame, clauses: pd.DataFrame, seed: int = 0) -> None:
    """Log the summary tables and a few random example clauses."""
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        log.info("Per sector:\n%s", sector_table(docs, clauses).to_string())
        log.info("Outcome per company:\n%s", skip_table(docs).to_string())
        if len(clauses):
            n_test = int(clauses["near_copy_of_test"].sum())
            n_agb = int(clauses["copy_in_agbde"].sum())
            log.info(
                "AGB-DE overlap: %d of %d collected clauses (%.1f%%) near-copy an AGB-DE clause; "
                "%d (%.1f%%) near-copy an AGB-DE TEST clause (never train on those).",
                n_agb,
                len(clauses),
                100 * n_agb / len(clauses),
                n_test,
                100 * n_test / len(clauses),
            )
            ok = docs[docs["skip_kind"].isna()]
            clusters = ok.groupby("template_cluster").size()
            multi = clusters[clusters > 1]
            log.info(
                "Template clusters: %d documents in %d clusters; %d clusters with >1 document (%s)",
                len(ok),
                len(clusters),
                len(multi),
                ", ".join(
                    f"#{c}: " + "/".join(ok.loc[ok["template_cluster"] == c, "domain"])
                    for c in multi.index
                )
                or "none",
            )
            ex = clauses.sample(min(5, len(clauses)), random_state=seed)
            lines = [
                f"  [{r.contract}] {r.title[:50]!r}: {r.text[:160]}"
                for r in ex.itertuples()
            ]
            log.info("Random example clauses:\n%s", "\n".join(lines))
