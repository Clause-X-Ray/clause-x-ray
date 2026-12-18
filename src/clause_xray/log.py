"""Logging setup: readable console output plus a full DEBUG log file per run."""

from __future__ import annotations

import logging
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from clause_xray.data import REPO_ROOT

LOG_DIR = REPO_ROOT / "logs"
log = logging.getLogger("clause_xray")


def setup_logging(
    verbosity: int = 0, command: str = "run", log_file: bool = True
) -> Path | None:
    """verbosity: -1 quiet (warnings only), 0 normal (info), 1+ debug on the console.

    The log file always records DEBUG, so a quiet console run can still be inspected later.
    """
    console_level = (
        logging.WARNING
        if verbosity < 0
        else logging.INFO
        if verbosity == 0
        else logging.DEBUG
    )
    root = logging.getLogger("clause_xray")
    root.setLevel(logging.DEBUG)
    root.handlers.clear()
    root.propagate = False

    console = logging.StreamHandler(sys.stderr)
    console.setLevel(console_level)
    console.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)-5s %(message)s", "%H:%M:%S")
    )
    root.addHandler(console)

    path = None
    if log_file:
        LOG_DIR.mkdir(exist_ok=True)
        path = LOG_DIR / f"{datetime.now():%Y%m%d-%H%M%S}-{command}.log"
        fh = logging.FileHandler(path, encoding="utf-8")
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(
            logging.Formatter(
                "%(asctime)s %(levelname)-5s %(name)s: %(message)s", "%Y-%m-%d %H:%M:%S"
            )
        )
        root.addHandler(fh)

    # Route Python warnings (e.g. scikit-learn FutureWarning) into the log instead of raw stderr.
    logging.captureWarnings(True)
    pw = logging.getLogger("py.warnings")
    pw.handlers.clear()
    for h in root.handlers:
        pw.addHandler(h)
    pw.propagate = False
    return path


@contextmanager
def step(name: str, logger: logging.Logger = log) -> Iterator[None]:
    """Log the start and end (with duration) of a step."""
    logger.info("> %s", name)
    t0 = time.perf_counter()
    try:
        yield
    except Exception:
        logger.error("x %s failed after %.1fs", name, time.perf_counter() - t0)
        raise
    logger.info("< %s done in %.1fs", name, time.perf_counter() - t0)
