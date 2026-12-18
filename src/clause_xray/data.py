"""Download and load the AGB-DE corpus (Braun and Matthes, ACL 2024, CC-BY-SA 4.0)."""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path

import pandas as pd
import requests

log = logging.getLogger(__name__)

DATA_URL = (
    "https://raw.githubusercontent.com/DaBr01/AGB-DE/main/corpus/agb-de-anonym.csv"
)
# SHA-256 of the file as downloaded on 2026-12-18. If upstream changes, this check fails on purpose.
DATA_SHA256 = "a0c56aa13732f590fe70b8b0b7347aa8a4178a7d80766fb2777b8760246cca14"

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CSV = REPO_ROOT / "data" / "raw" / "agb-de-anonym.csv"


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download(dest: Path = DEFAULT_CSV, force: bool = False) -> Path:
    """Download the CSV if missing (or if force) and verify its checksum."""
    dest = Path(dest)
    if force or not dest.exists():
        log.info("Downloading %s", DATA_URL)
        dest.parent.mkdir(parents=True, exist_ok=True)
        resp = requests.get(DATA_URL, timeout=60)
        resp.raise_for_status()
        dest.write_bytes(resp.content)
        log.info("Saved %s (%.1f MB)", dest, len(resp.content) / 1e6)
    else:
        log.debug("Using cached %s", dest)
    digest = sha256_of(dest)
    if digest != DATA_SHA256:
        raise ValueError(
            f"Checksum mismatch for {dest}: got {digest}, expected {DATA_SHA256}. "
            "The upstream file may have changed; inspect it before updating DATA_SHA256."
        )
    log.debug("Checksum OK (sha256 %s...)", digest[:12])
    return dest


def load(path: Path = DEFAULT_CSV) -> pd.DataFrame:
    """Load the corpus and add the columns the pipeline uses.

    Added columns:
    - ``topic_list``: list of topics (the ``topics`` field is comma-separated).
    - ``label``: the first topic, used as the single label in v1.
    - ``input_text``: title and text joined, the model input.
    """
    df = pd.read_csv(path, encoding="utf-8")
    df["topic_list"] = (
        df["topics"].str.split(",").apply(lambda ts: [t.strip() for t in ts])
    )
    df["label"] = df["topic_list"].str[0]
    df["input_text"] = (df["title"].fillna("") + "\n" + df["text"]).str.strip()
    log.info(
        "Loaded %d clauses, %d contracts, %d topics (%d multi-topic rows use their first topic)",
        len(df),
        df["contract"].nunique(),
        df["label"].nunique(),
        int((df["topic_list"].str.len() > 1).sum()),
    )
    counts = df["label"].value_counts()
    log.debug("Label counts: %s", ", ".join(f"{k}={v}" for k, v in counts.items()))
    return df
