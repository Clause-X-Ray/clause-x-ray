"""Command line entry point: ``clause-xray [-v|-q] download | split | baseline | collect | ...``.

Each subcommand is one step of milestone 1, in this order:
    uv run clause-xray download   # fetch + checksum the AGB-DE CSV (cached afterwards)
    uv run clause-xray split      # create data/splits/splits.json (once; it is committed)
    uv run clause-xray baseline   # clean the data, train/evaluate TF-IDF, write reports/baseline.*

``baseline --raw`` (no cleaning) and ``baseline --no-vote`` (cleaning without the majority
vote) write ``reports/baseline_raw.*`` / ``reports/baseline_no_vote.*`` for comparison;
notebook 02 shows all three side by side.

``collect`` gathers public German AGB from company websites for later labelling (see
``clause_xray.collect``); it writes only to data/collected/ (gitignored). ``collect-filter``
then marks which collected clauses are usable for training (``collect/filter.py``) and writes
``data/collected/clauses_filtered.csv`` with a ``drop_reason`` per clause.
``collect-reextract`` re-splits the saved pages after a splitter fix; it never contacts a
shop, but may download the public AGB-DE CSV for the overlap flags.

``build-merged`` joins cleaned AGB-DE and the filtered collected clauses into one dataset in
data/merged/ (gitignored), see ``clause_xray.merged``.

``serve`` runs the local app (``clause_xray.app``, see docs/app.md): it loads the fine-tuned
model once and serves the API and the built frontend on http://127.0.0.1:8000.

Progress goes to the terminal via logging; a full DEBUG log of every run is written to logs/.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path

from clause_xray import data, splits
from clause_xray.log import setup_logging, step

log = logging.getLogger("clause_xray.cli")

# Set to 1 in the Dockerfile: `serve` runs in a container, where 0.0.0.0 is expected.
IN_CONTAINER_ENV = "CLAUSE_XRAY_IN_CONTAINER"


def cmd_download(args: argparse.Namespace) -> int:
    with step("Download AGB-DE"):
        path = data.download(force=args.force)
    log.info("Dataset ready at %s (checksum verified)", path)
    return 0


def cmd_split(args: argparse.Namespace) -> int:
    # The split file is shared by every model (baseline here, encoders on Colab later).
    # Regenerating it would make old and new scores incomparable, so it needs --force.
    if splits.DEFAULT_SPLITS.exists() and not args.force:
        log.error(
            "%s exists. It is the shared split for all models; use --force only if you mean to change it.",
            splits.DEFAULT_SPLITS,
        )
        return 1
    with step("Load data"):
        df = data.load(data.download())
    with step(f"Build contract-level split (seed {args.seed})"):
        s = splits.make_splits(df, seed=args.seed)
        path = splits.save_splits(s)
        d = splits.attach_splits(df, s)
    test = d[d["is_test"]]
    log.info("Wrote %s", path)
    log.info(
        "  test  : %4d clauses, %2d contracts", len(test), test["contract"].nunique()
    )
    for k, g in d[~d["is_test"]].groupby("fold"):
        log.info(
            "  fold %d: %4d clauses, %2d contracts", k, len(g), g["contract"].nunique()
        )
    missing = sorted(set(d["label"]) - set(test["label"]))
    if missing:
        log.warning("Topics with no clause in the test set: %s", ", ".join(missing))
    return 0


def cmd_baseline(args: argparse.Namespace) -> int:
    # Imported here so `download`/`split` start fast without loading the experiment code.
    from clause_xray.experiments import baseline_variant

    # The CLI always retrains; the notebook reuses saved results instead.
    variant = "raw" if args.raw else "cleaned, no vote" if args.no_vote else "cleaned"
    if variant != "cleaned":
        log.info("Variant %r: for comparison only, the model is not saved", variant)
    r = baseline_variant(variant, rerun=True)

    # Final summary: the numbers that matter, side by side.
    log.info("Summary                              clauses  accuracy  macro-F1  text-leak")
    for key, name in (
        ("random_split_cv", "random clause split (CV)"),
        ("contract_split_cv", "contract split (CV)"),
        ("held_out_test", "held-out test contracts"),
        ("held_out_test_no_near_dups", "held-out test, no near-copies"),
    ):
        m = r[key]
        log.info(
            "  %-32s %7d  %8.3f  %8.3f  %8.1f%%",
            name,
            m["n"],
            m["accuracy"],
            m["macro_f1"],
            100 * m["exact_text_leak_rate"],
        )
    hn = r["held_out_test_no_near_dups"]
    log.info(
        "  (left out: %d test clauses (%.1f%%) with a near-copy in dev; macro-F1 skips "
        "topics with no clause: %s)",
        hn["excluded_rows"],
        100 * hn["excluded_share"],
        ", ".join(r["held_out_test"]["macro_f1_excluded_labels"]) or "none",
    )
    return 0


def cmd_collect(args: argparse.Namespace) -> int:
    # Imported here: the collector needs trafilatura (dependency group "collect").
    from clause_xray.collect import pipeline

    docs, clauses = pipeline.run(
        limit=args.limit,
        sources=args.sources or pipeline.DEFAULT_SOURCES,
        out_dir=args.out or pipeline.DEFAULT_OUT,
        refetch=args.refetch,
        # Politeness rule: never faster than one request per second per host.
        min_interval=max(1.0, args.min_interval),
    )
    pipeline.log_report(docs, clauses)
    return 0


def cmd_collect_reextract(args: argparse.Namespace) -> int:
    """Re-split the saved AGB pages. Never contacts a shop (no HTTP client is created); it
    may download the public AGB-DE CSV (data.download) to recompute the overlap flags."""
    from clause_xray.collect import pipeline

    docs, clauses = pipeline.reextract(args.dir or pipeline.DEFAULT_OUT)
    pipeline.log_report(docs, clauses)
    return 0


def cmd_build_merged(args: argparse.Namespace) -> int:
    from clause_xray import merged

    merged.build(collected_dir=args.collected, out_dir=args.out)
    return 0


def cmd_collect_filter(args: argparse.Namespace) -> int:
    import pandas as pd

    from clause_xray import clean
    from clause_xray.collect import filter as cfilter
    from clause_xray.collect.pipeline import DEFAULT_OUT

    folder = args.dir or DEFAULT_OUT
    with step("Load collected clauses and AGB-DE test and dev texts"):
        clauses = pd.read_csv(folder / "clauses.csv")
        agb = clean.clean_corpus(
            splits.attach_splits(data.load(data.download()), splits.load_splits())
        )
        test_texts = agb.loc[agb["is_test"], "text"].tolist()
        dev = agb.loc[~agb["is_test"], ["text", "contract", "fold"]]
    with step("Filter collected clauses"):
        out = cfilter.filter_clauses(clauses, test_texts=test_texts, dev=dev)
    path = folder / "clauses_filtered.csv"
    out.to_csv(path, index=False)
    kept = out[out["drop_reason"].isna()]
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        log.info("Filter steps:\n%s", cfilter.step_table(out).to_string())
        log.info(
            "Clause length (words):\n%s",
            cfilter.length_table(
                {
                    "AGB-DE": agb["text"],
                    "Collected": out["text"],
                    "Collected, kept": kept["text"],
                }
            ).to_string(),
        )
        docs = cfilter.document_table(out)
        log.info(
            "Documents with the lowest kept share:\n%s",
            docs[["Clauses", "Kept", "Kept (%)", "Most common title (% of rows)"]]
            .head(10)
            .to_string(),
        )
    log.info("Wrote %s (%d rows, %d kept)", path, len(out), len(kept))
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    """Load the model once, then serve the API and the built frontend until Ctrl+C."""
    try:
        import uvicorn

        from clause_xray.app import classifier as app_classifier
        from clause_xray.app import server
    except ImportError as e:
        log.error(
            "The app needs the dependency groups 'app' and 'encoder' (%s). Run: "
            "uv run --group app --group encoder clause-xray serve",
            e,
        )
        return 1
    try:
        model_dir = app_classifier.resolve_model_dir(args.model_dir)
        # Checked before the model loads: a wrong mode fails in a second, not after it.
        deployment = server.resolve_deployment()
    except (FileNotFoundError, ValueError) as e:
        log.error("%s", e)
        return 1
    log.info("Deployment mode: %s (%s)", deployment, server.DEPLOYMENT_ENV)
    in_container = os.environ.get(IN_CONTAINER_ENV) == "1"
    if in_container:
        # Inside Docker the app must listen on 0.0.0.0 to be reachable through the published
        # port; who can reach it is decided by the port mapping (compose.yaml publishes on
        # 127.0.0.1 only), so the network warning below would be a false alarm.
        log.info(
            "Running in a container: listening on %s:%d inside it; the port is published by "
            "Docker (compose.yaml: 127.0.0.1 only)",
            args.host,
            args.port,
        )
    elif args.host not in ("127.0.0.1", "localhost", "::1"):
        log.warning(
            "Listening on %s: other machines on the network can send documents to this app.",
            args.host,
        )

    with step(f"Load model from {model_dir}"):
        clf = app_classifier.GbertClassifier(model_dir)
    log.info("Model %s on %s, %d topics", clf.name, clf.device, len(clf.labels))
    app = server.create_app(clf, static_dir=server.FRONTEND_DIST, deployment=deployment)
    if (server.FRONTEND_DIST / "index.html").is_file():
        log.info("Serving the frontend from %s", server.FRONTEND_DIST)
    else:
        log.warning(
            "No built frontend in %s: API only. Build it with: cd frontend && npm ci && npm run build",
            server.FRONTEND_DIST,
        )

    # uvicorn's own messages (startup, errors) go to the same console and log file as ours.
    # Its access log is off: the app logs one line per request itself (counts and timings).
    ours = logging.getLogger("clause_xray")
    uv_log = logging.getLogger("uvicorn")
    uv_log.handlers = list(ours.handlers)
    uv_log.setLevel(logging.INFO)
    uv_log.propagate = False
    # 0.0.0.0 / :: are "all interfaces", not an address a browser can open.
    browser_host = "localhost" if args.host in ("0.0.0.0", "::") or in_container else args.host
    log.info("Open http://%s:%d in the browser (Ctrl+C stops the server)", browser_host, args.port)
    uvicorn.run(app, host=args.host, port=args.port, log_config=None, access_log=False)
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="clause-xray",
        description="Clause X-ray: German AGB clause topic classifier.",
    )
    verbosity = p.add_mutually_exclusive_group()
    verbosity.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="show DEBUG details in the terminal",
    )
    verbosity.add_argument(
        "-q", "--quiet", action="store_true", help="only warnings and errors"
    )
    p.add_argument(
        "--no-log-file", action="store_true", help="do not write a log file to logs/"
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("download", help="download and verify the AGB-DE CSV")
    d.add_argument("--force", action="store_true", help="download again even if cached")
    d.set_defaults(func=cmd_download)

    s = sub.add_parser("split", help="create the contract-level split file")
    s.add_argument("--seed", type=int, default=splits.SEED)
    s.add_argument(
        "--force", action="store_true", help="overwrite the existing split file"
    )
    s.set_defaults(func=cmd_split)

    b = sub.add_parser("baseline", help="train and evaluate the TF-IDF baseline")
    which = b.add_mutually_exclusive_group()
    which.add_argument(
        "--raw",
        action="store_true",
        help="train on the uncleaned data (writes reports/baseline_raw.*) to measure cleaning",
    )
    which.add_argument(
        "--no-vote",
        action="store_true",
        help="clean without the majority vote (writes reports/baseline_no_vote.*), an ablation",
    )
    b.set_defaults(func=cmd_baseline)

    c = sub.add_parser("collect", help="collect public German AGB into data/collected/")
    c.add_argument(
        "--limit", type=int, default=50, help="stop after this many AGB (default 50)"
    )
    c.add_argument(
        "--sources",
        type=Path,
        default=None,
        help="seed CSV (default: the packaged sources.csv)",
    )
    c.add_argument(
        "--out", type=Path, default=None, help="output folder (default data/collected)"
    )
    c.add_argument(
        "--refetch",
        action="store_true",
        help="fetch again even if data/collected/<domain>/meta.json exists",
    )
    c.add_argument(
        "--min-interval",
        type=float,
        default=2.0,
        help="seconds between two requests to the same host (minimum 1.0)",
    )
    c.set_defaults(func=cmd_collect)

    cf = sub.add_parser(
        "collect-filter", help="mark which collected clauses are usable for training"
    )
    cf.add_argument(
        "--dir",
        type=Path,
        default=None,
        help="collected folder (default data/collected)",
    )
    cf.set_defaults(func=cmd_collect_filter)

    cr = sub.add_parser(
        "collect-reextract",
        help="re-split the saved AGB pages in data/collected/ (never contacts shops; "
        "may download the AGB-DE CSV)",
    )
    cr.add_argument(
        "--dir",
        type=Path,
        default=None,
        help="collected folder (default data/collected)",
    )
    cr.set_defaults(func=cmd_collect_reextract)

    bm = sub.add_parser(
        "build-merged",
        help="build the merged AGB-DE + collected dataset in data/merged/",
    )
    bm.add_argument(
        "--collected",
        type=Path,
        default=None,
        help="collected folder (default data/collected)",
    )
    bm.add_argument(
        "--out", type=Path, default=None, help="output folder (default data/merged)"
    )
    bm.set_defaults(func=cmd_build_merged)

    sv = sub.add_parser(
        "serve",
        help="run the local app: upload an AGB, see its clauses by topic (groups app + encoder)",
    )
    sv.add_argument(
        "--model-dir",
        type=Path,
        default=None,
        help="folder of the fine-tuned model (default: $CLAUSE_XRAY_MODEL_DIR, "
        "else models/gbert-base-seed43)",
    )
    sv.add_argument(
        "--host",
        default="127.0.0.1",
        help="address to listen on (default 127.0.0.1: this computer only)",
    )
    sv.add_argument("--port", type=int, default=8000, help="port (default 8000)")
    sv.set_defaults(func=cmd_serve)

    args = p.parse_args(argv)
    log_path = setup_logging(
        verbosity=1 if args.verbose else -1 if args.quiet else 0,
        command=args.cmd,
        log_file=not args.no_log_file,
    )
    if log_path:
        log.debug("Log file: %s", log_path)
    log.debug("Python %s, argv: %s", sys.version.split()[0], sys.argv)

    t0 = time.perf_counter()
    try:
        rc = args.func(args)
    except Exception:
        # Full traceback goes to the log file; the terminal gets it too, plus where to look.
        log.exception("'%s' failed", args.cmd)
        if log_path:
            log.error("Full log: %s", log_path)
        return 1
    log.info(
        "Finished '%s' in %.1fs%s",
        args.cmd,
        time.perf_counter() - t0,
        f"  (log: {log_path})" if log_path else "",
    )
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
