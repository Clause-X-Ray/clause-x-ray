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

``judge`` (needs ``uv sync --group judge`` and GEMINI_API_KEY) scores AGB-DE test and the
collected clauses against the 22 topics + "other" with Gemini Decision 2, see
``clause_xray.judge``. Resumable: run it again to continue; notebook 05 reads its CSVs.

``label`` (needs ``uv sync --group judge`` and GEMINI_API_KEY) labels the clauses of step 2 of
docs/new-topics-plan.md with keyword rules + a cheap Gemini model, see ``clause_xray.labeller``.
Resumable like ``judge``; a run stops cleanly at the daily request budget (``--rpd``), run it
again the next day. ``label --estimate`` only counts and estimates, without the API.
``label-combine`` then writes data/labels/new_topics.csv from the saved answers (no API); it
always covers all shops there, ``--set train|test`` needs ``--labels-out``. By default it reads
Gemini's answers; ``--model-tag gemma-3-12b`` or ``--answers <csv>`` uses another labeller's.

``label-export --to <folder>`` writes the selection and the prompt spec for labelling with Gemma
on Colab (notebook 07, ``clause_xray.local_llm``); local only, the folder must not be in the repo.

``serve`` runs the local app (``clause_xray.app``, see docs/app.md): it loads the fine-tuned
model once and serves the API and the built frontend on http://127.0.0.1:8000. ``serve --backend
onnx`` (or ``CLAUSE_XRAY_BACKEND=onnx``) runs the exported ONNX model instead of PyTorch.

``export-onnx`` exports the fine-tuned model to ONNX and quantizes it to int8 for the desktop
app; ``eval-onnx`` compares PyTorch, ONNX fp32 and ONNX int8 on the AGB-DE test split (see
``clause_xray.onnx_export``). ``desktop`` starts the desktop app from source
(``clause_xray.desktop``; it has its own options and logs to the user's app-data folder).

``publish-model``, ``publish-onnx`` and ``deploy-space`` publish the model, its ONNX export
and the hosted app to the Hugging Face Hub (``clause_xray.hf_publish``, docs/deploy-hf-space.md,
docs/deploy-vercel.md). Without ``--upload`` both only stage
the files in runs/ for checking.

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


def cmd_judge(args: argparse.Namespace) -> int:
    from clause_xray import judge

    out_dir = args.out or data.REPO_ROOT / "data" / "merged"
    failed = 0
    for name in args.set:
        with step(f"judge {name}"):
            out = judge.judge_clauses(
                judge.load_set(name), out_dir, name, limit=args.limit, retry_errors=args.retry_errors
            )
        errors = int(out["error"].notna().sum()) if "error" in out else 0
        if errors:
            log.warning("judge %s: %d clauses have no answer (error saved); rerun with --retry-errors", name, errors)
        failed += errors
        if out.attrs.get("stopped_for_the_day"):
            # The daily budget is shared by all sets: asking the next set today would only fail.
            log.info("stopped for today; the remaining sets continue when the same command runs again")
            break
    # Non-zero exit when answers are missing, so scripts notice an incomplete run.
    return 1 if failed else 0


def _label_inputs(args: argparse.Namespace):
    """Merged clauses, shop split and selection for ``label`` and ``label-combine``."""
    import pandas as pd

    from clause_xray import gemini, labeller

    with step("Load the merged set, the shop split and select the clauses to label"):
        clauses = gemini.load_merged(args.merged)
        split = pd.read_csv(args.split_file or labeller.SHOP_SPLIT_CSV)
        sel = labeller.select_clauses(clauses, split, args.set)
    with pd.option_context("display.width", 200):
        log.info("Clauses to label (set %s):\n%s", args.set, labeller.selection_table(sel).to_string())
    log.info("Total: %d clauses from %d shops", len(sel), sel["site"].nunique())
    return sel


def _log_label_summary(labels) -> None:
    import pandas as pd

    from clause_xray import labeller

    with pd.option_context("display.width", 200, "display.max_rows", 50):
        for title, table in labeller.summary_tables(labels).items():
            log.info("%s:\n%s", title, table.to_string())


def cmd_label(args: argparse.Namespace) -> int:
    from clause_xray import labeller

    rpm, tpm, rpd = args.rpm or labeller.FREE_TIER_RPM, args.tpm or labeller.FREE_TIER_TPM, args.rpd or labeller.FREE_TIER_RPD
    sel = _label_inputs(args)
    est = labeller.estimate(sel, model=args.model, rpm=rpm, tpm=tpm, rpd=rpd)
    log.info("Estimate (before resume, so an upper bound): %s", ", ".join(f"{k} {v}" for k, v in est.items()))
    if args.estimate:
        log.info("--estimate: nothing sent")
        return 0
    out_dir = args.out or data.REPO_ROOT / "data" / "merged"
    with step(f"label {args.set} with {args.model}"):
        answers = labeller.label_clauses(
            sel, out_dir, args.set, model=args.model, limit=args.limit, retry_errors=args.retry_errors,
            tpm=int(tpm * 0.9), rpm=max(int(rpm * 0.9), 1), rpd=rpd,
        )
    errors = int(answers["error"].notna().sum()) if len(answers) else 0
    labels = labeller.combine(sel, answers)
    log.info("Answers: %d of %d selected clauses, %d errors, %d input + %d output tokens saved in total",
             len(answers), len(sel), errors, int(answers["tokens"].fillna(0).sum()) if len(answers) else 0,
             int(answers["tokens_out"].fillna(0).sum()) if len(answers) else 0)
    _log_label_summary(labels)
    if answers.attrs.get("stopped_for_the_day"):
        # A clean stop, not a failure: exit 0 unless answers failed. The unsent clauses have no row.
        log.info("Not finished: %d selected clauses are still unlabelled; run the same command again tomorrow",
                 len(sel) - len(answers))
    else:
        log.info("Next: uv run clause-xray label-combine  (writes %s)", labeller.NEW_TOPICS_CSV)
    if errors:
        log.warning("%d clauses have no label (error saved); rerun with --retry-errors", errors)
    return 1 if errors else 0


def cmd_label_combine(args: argparse.Namespace) -> int:
    from clause_xray import labeller

    # new_topics.csv holds the labels of all shops (training and test). Writing it from one set
    # would silently drop the other set's labels, so a partial set needs its own output file.
    if args.set != "all" and args.labels_out is None:
        log.error("label-combine --set %s would overwrite %s with a subset; use --set all (the default) "
                  "or give --labels-out for a separate file", args.set, labeller.NEW_TOPICS_CSV)
        return 2
    sel = _label_inputs(args)
    out_dir = args.out or data.REPO_ROOT / "data" / "merged"
    # Which labeller's answers: Gemini (default, by --model), a local model by its tag (Gemma from
    # notebook 07, file copied back into --out), or any answers file named directly.
    if args.answers is not None:
        answers_file = args.answers
    elif args.model_tag is not None:
        from clause_xray import local_llm

        answers_file = local_llm.answers_path(out_dir, args.model_tag)
    else:
        answers_file = labeller.answers_path(out_dir, args.model)
    if not answers_file.exists():
        log.error("No answers file at %s", answers_file)
        return 1
    answers = labeller.read_answers_file(answers_file)
    models = ", ".join(sorted(answers["model"].dropna().astype(str).unique())) if len(answers) else "none"
    log.info("Answers file %s: %d rows (labeller: %s)", answers_file.name, len(answers), models)
    with step("Combine keyword candidates and LLM answers"):
        labels = labeller.combine(sel, answers)
    missing = len(sel) - len(labels)
    if missing:
        log.warning("%d selected clauses have no valid answer and get no label (run `label` again)", missing)
    path = args.labels_out or labeller.NEW_TOPICS_CSV
    path.parent.mkdir(parents=True, exist_ok=True)
    labels.to_csv(path, index=False, lineterminator="\n")
    log.info("Wrote %s (%d labels, %d in training)", path, len(labels), int(labels["in_training"].sum()))
    _log_label_summary(labels)
    return 0


def cmd_label_export(args: argparse.Namespace) -> int:
    """Selection + prompt spec for notebook 07 (Gemma on Colab). Local only: no model, no API."""
    from clause_xray import labeller, local_llm

    sel = _label_inputs(args)
    out_dir = args.out or data.REPO_ROOT / "data" / "merged"
    gemini = labeller.answers_path(out_dir, args.model) if args.with_gemini_answers else None
    try:
        with step(f"Export {len(sel)} clauses for Colab"):
            paths = local_llm.export_selection(sel, args.to, args.set, gemini_answers=gemini)
    except ValueError as e:
        log.error("%s", e)
        return 2
    for kind, path in paths.items():
        log.info("  %-9s %s", kind, path)
    log.info("Next: uv run python scripts/sync_to_drive.py, then open notebooks/07_label_gemma.ipynb on a Colab T4")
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
        backend = app_classifier.resolve_backend(args.backend)
        model_dir = app_classifier.resolve_model_dir(args.model_dir, backend=backend)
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

    with step(f"Load model from {model_dir} ({backend})"):
        clf = app_classifier.load_classifier(model_dir, backend=backend)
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


def cmd_publish_model(args: argparse.Namespace) -> int:
    from clause_xray import hf_publish
    from clause_xray.app import classifier as app_classifier

    model_dir = app_classifier.resolve_model_dir(args.model_dir)
    with step("Stage model"):
        staged = hf_publish.stage_model(model_dir, args.out)
    if not args.upload:
        log.info("Dry run: nothing uploaded. Check %s, then add --upload to publish it to %s",
                 staged, args.repo)
        return 0
    with step(f"Upload to {args.repo}"):
        url = hf_publish.upload_model(staged, args.repo)
    log.info("Published: %s", url)
    return 0


def cmd_publish_onnx(args: argparse.Namespace) -> int:
    from clause_xray import hf_publish, onnx_export

    onnx_dir = Path(args.onnx_dir) if args.onnx_dir else onnx_export.DEFAULT_ONNX_DIR
    with step("Stage ONNX model"):
        try:
            staged = hf_publish.stage_onnx(onnx_dir, args.out)
        except (FileNotFoundError, ValueError) as e:
            log.error("%s", e)
            return 1
    if not args.upload:
        log.info("Dry run: nothing uploaded. Check %s, then add --upload to publish it to %s",
                 staged, args.repo)
        return 0
    with step(f"Upload to {args.repo}"):
        url = hf_publish.upload_model(staged, args.repo)
    log.info("Published: %s (pin this commit for the desktop build and the browser version)", url)
    return 0


def cmd_deploy_space(args: argparse.Namespace) -> int:
    from clause_xray import hf_publish

    commit = hf_publish.commit_id(args.ref)
    with step(f"Stage Space sources of {commit}"):
        staged = hf_publish.stage_space(args.out, args.ref)
    if not args.upload:
        log.info("Dry run: nothing uploaded. Check %s, then add --upload to deploy to %s",
                 staged, args.repo)
        return 0
    with step(f"Upload to the Space {args.repo}"):
        url = hf_publish.upload_space(staged, commit, args.repo)
    log.info("Deployed %s: %s (the Space now rebuilds, a few minutes)", commit, url)

def cmd_export_onnx(args: argparse.Namespace) -> int:
    from clause_xray import onnx_export
    from clause_xray.app.classifier import resolve_model_dir

    try:
        model_dir = resolve_model_dir(args.model_dir, backend="torch")
    except FileNotFoundError as e:
        log.error("%s", e)
        return 1
    out = Path(args.out) if args.out else onnx_export.DEFAULT_ONNX_DIR
    onnx_export.export(model_dir, out, quantize=not args.no_quantize, opset=args.opset)
    log.info("Wrote %s; next: clause-xray eval-onnx --onnx-dir %s", out, out)
    return 0


def cmd_eval_onnx(args: argparse.Namespace) -> int:
    from clause_xray import onnx_export
    from clause_xray.app.classifier import resolve_model_dir
    from clause_xray.finetune import prepare_data

    try:
        model_dir = resolve_model_dir(args.model_dir, backend="torch")
        onnx_dir = resolve_model_dir(args.onnx_dir or onnx_export.DEFAULT_ONNX_DIR, backend="onnx")
    except FileNotFoundError as e:
        log.error("%s", e)
        return 1
    with step("Load the AGB-DE test split"):
        test = prepare_data()
        test = test[test["is_test"]]
        if args.limit:
            test = test.head(args.limit)
    log.info("%d test clauses", len(test))
    table = onnx_export.compare_backends(model_dir, onnx_dir, list(test["input_text"]), list(test["label"]))
    log.info("PyTorch vs ONNX on the AGB-DE test split:\n%s", table.to_string())
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out)
    log.info("Wrote %s", out)
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ["desktop"]:
        # The desktop app sets up its own logging (to the user's app-data folder) and has
        # its own options, exactly as in the packaged build.
        from clause_xray.desktop import main as desktop_main

        return desktop_main(argv[1:])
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

    jg = sub.add_parser(
        "judge",
        help="score clauses against the 22 topics + 'other' with Gemini Decision 2 (resumable)",
    )
    jg.add_argument(
        "--set",
        nargs="+",
        choices=["agb-test", "collected"],
        default=["agb-test", "collected"],
        help="which clauses to judge (default: both, AGB-DE test first)",
    )
    jg.add_argument("--limit", type=int, default=None, help="judge at most N new clauses per set (pilot)")
    jg.add_argument("--retry-errors", action="store_true", help="judge clauses that failed before again")
    jg.add_argument("--out", type=Path, default=None, help="output folder (default data/merged)")
    jg.set_defaults(func=cmd_judge)

    def label_common(sp: argparse.ArgumentParser) -> None:
        from clause_xray import labeller

        sp.add_argument("--set", choices=["train", "test", "all"], default="all",
                        help="training shops (keyword candidates + hard negatives), test shops (all clauses), or both")
        sp.add_argument("--model", default=labeller.MODEL, help=f"Gemini model id (default {labeller.MODEL})")
        sp.add_argument("--merged", type=Path, default=None, help="merged clauses CSV (default data/merged/clauses.csv)")
        sp.add_argument("--split-file", type=Path, default=None, help="shop split CSV (default data/labels/shop_split.csv)")
        sp.add_argument("--out", type=Path, default=None, help="folder of the answers CSV (default data/merged)")

    lb = sub.add_parser("label", help="label new-topic candidates and the test shops with keywords + Gemini (resumable)")
    label_common(lb)
    lb.add_argument("--limit", type=int, default=None, help="label at most N new clauses (pilot)")
    lb.add_argument("--retry-errors", action="store_true", help="label clauses that failed before again")
    lb.add_argument("--estimate", action="store_true", help="only count clauses and estimate tokens, time and price")
    lb.add_argument("--rpm", type=int, default=None, help="requests per minute of your tier (default: assumed free tier)")
    lb.add_argument("--tpm", type=int, default=None, help="input tokens per minute of your tier")
    lb.add_argument("--rpd", type=int, default=None, help="requests per day of your tier")
    lb.set_defaults(func=cmd_label)

    lc = sub.add_parser("label-combine", help="write data/labels/new_topics.csv from the saved answers (no API)")
    label_common(lc)
    lc.add_argument("--labels-out", type=Path, default=None,
                    help="output CSV (default data/labels/new_topics.csv, which needs --set all)")
    which_answers = lc.add_mutually_exclusive_group()
    which_answers.add_argument("--model-tag", default=None,
                               help="use a local model's answers in --out, e.g. gemma-3-12b (notebook 07) "
                                    "instead of Gemini's")
    which_answers.add_argument("--answers", type=Path, default=None, help="use this answers CSV")
    lc.set_defaults(func=cmd_label_combine)

    le = sub.add_parser("label-export",
                        help="write the selection and the prompt for labelling on Colab (notebook 07; no model, no API)")
    label_common(le)
    le.add_argument("--to", type=Path, required=True,
                    help="folder for the export, e.g. your Drive's clause-x-ray/labels-in (never inside the repo)")
    le.add_argument("--with-gemini-answers", action="store_true",
                    help="also copy the Gemini answers file of the current prompt (from --out), for the comparison")
    le.set_defaults(func=cmd_label_export)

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
    sv.add_argument(
        "--backend",
        choices=["torch", "onnx"],
        default=None,
        help="torch (default, $CLAUSE_XRAY_BACKEND) or onnx (folder from export-onnx)",
    )
    sv.set_defaults(func=cmd_serve)

    # Staging folders default to runs/ (gitignored), never inside a tracked folder.
    pm = sub.add_parser(
        "publish-model",
        help="stage the model + model card; with --upload publish it to the Hugging Face Hub",
    )
    pm.add_argument("--model-dir", type=Path, default=None,
                    help="model folder (default: as for serve)")
    pm.add_argument("--repo", default="clause-x-ray/gbert-base-agb", help="model repo id")
    pm.add_argument("--out", type=Path, default=Path("runs/hf-model"), help="staging folder")
    pm.add_argument("--upload", action="store_true",
                    help="upload (needs a write token: HF_TOKEN or `hf auth login`)")
    pm.set_defaults(func=cmd_publish_model)

    po = sub.add_parser(
        "publish-onnx",
        help="stage the int8 ONNX export + card; with --upload publish it to the Hugging Face Hub",
    )
    po.add_argument("--onnx-dir", type=Path, default=None,
                    help="folder written by export-onnx (default: models/gbert-base-seed43-onnx)")
    po.add_argument("--repo", default="clause-x-ray/gbert-base-agb-onnx", help="ONNX model repo id")
    po.add_argument("--out", type=Path, default=Path("runs/hf-onnx"), help="staging folder")
    po.add_argument("--upload", action="store_true",
                    help="upload (needs a write token: HF_TOKEN or `hf auth login`)")
    po.set_defaults(func=cmd_publish_onnx)

    ds = sub.add_parser(
        "deploy-space",
        help="stage a commit's app sources for the Hugging Face Space; --upload deploys them",
    )
    ds.add_argument("--ref", default="HEAD", help="commit to deploy (default HEAD)")
    ds.add_argument("--repo", default="clause-x-ray/clause-x-ray", help="Space repo id")
    ds.add_argument("--out", type=Path, default=Path("runs/hf-space"), help="staging folder")
    ds.add_argument("--upload", action="store_true",
                    help="upload (needs a write token: HF_TOKEN or `hf auth login`)")
    ds.set_defaults(func=cmd_deploy_space)

    ex = sub.add_parser("export-onnx", help="export the fine-tuned model to ONNX fp32 + int8")
    ex.add_argument("--model-dir", type=Path, default=None,
                    help="fine-tuned model (default: $CLAUSE_XRAY_MODEL_DIR, else models/gbert-base-seed43)")
    ex.add_argument("--out", type=Path, default=None, help="output folder (default models/gbert-base-seed43-onnx)")
    ex.add_argument("--opset", type=int, default=17, help="ONNX opset (default 17)")
    ex.add_argument("--no-quantize", action="store_true", help="fp32 only, no int8 model")
    ex.set_defaults(func=cmd_export_onnx)

    ev = sub.add_parser("eval-onnx", help="compare PyTorch, ONNX fp32 and int8 on the AGB-DE test split")
    ev.add_argument("--model-dir", type=Path, default=None, help="fine-tuned PyTorch model (as for serve)")
    ev.add_argument("--onnx-dir", type=Path, default=None, help="folder from export-onnx")
    ev.add_argument("--limit", type=int, default=None, help="first N test clauses only (quick check)")
    ev.add_argument("--out", type=Path, default=Path("reports/onnx_comparison.csv"), help="table as CSV")
    ev.set_defaults(func=cmd_eval_onnx)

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
