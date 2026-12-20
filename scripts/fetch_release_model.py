"""Download the int8 ONNX model for a release build from a pinned Hugging Face Hub revision.

Where this fits: the release workflow (.github/workflows/release-windows.yml) runs this
before ``scripts/build_desktop.py``, so a release is built from the repository alone. The
source is pinned in ``packaging/windows/model-source.json``: the Hub repo, a commit hash
(never a branch, which could move) and the SHA-256 of every file. A file whose checksum
does not match stops the build: the release must contain exactly the evaluated model.

    uv run python scripts/fetch_release_model.py --out models/release-onnx

This is a build-time download. The desktop app itself never downloads anything.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from clause_xray.log import setup_logging, step

log = logging.getLogger("clause_xray.fetch_model")
CONFIG = ROOT / "packaging" / "windows" / "model-source.json"


def load_config(path: Path = CONFIG) -> dict:
    cfg = json.loads(path.read_text(encoding="utf-8"))
    placeholders = [k for k in ("repo", "revision") if "REPLACE-ME" in cfg[k]]
    placeholders += [f for f, h in cfg["files"].items() if "REPLACE-ME" in h]
    if placeholders:
        raise SystemExit(
            f"{path} still has placeholders ({', '.join(placeholders)}): publish the model on the "
            "Hugging Face Hub first and pin repo, revision and checksums (docs/app.md, release checklist)."
        )
    if len(cfg["revision"]) != 40:
        raise SystemExit("revision must be a full 40-character commit hash, not a branch or tag")
    return cfg


def fetch(cfg: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for name, expected in cfg["files"].items():
        url = f"https://huggingface.co/{cfg['repo']}/resolve/{cfg['revision']}/{name}"
        target = out / name
        h = hashlib.sha256()
        with step(f"Download {name}"), requests.get(url, stream=True, timeout=60) as r:
            r.raise_for_status()
            with open(target, "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
                    h.update(chunk)
        if h.hexdigest() != expected.lower():
            target.unlink()
            raise SystemExit(f"SHA-256 mismatch for {name}: expected {expected}, got {h.hexdigest()}")
        log.info("  %s: %.1f MB, SHA-256 verified", name, target.stat().st_size / 1e6)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", type=Path, default=ROOT / "models" / "release-onnx")
    p.add_argument("--config", type=Path, default=CONFIG)
    args = p.parse_args(argv)
    setup_logging(0, command="fetch-model")
    cfg = load_config(args.config)
    log.info("Model %s at %s", cfg["repo"], cfg["revision"])
    fetch(cfg, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
