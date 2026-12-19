"""Copy the repo's code to Google Drive so a Colab runtime can load it.

Copies every file git would commit (tracked + untracked-but-not-ignored), so private files,
data downloads, models and the venv never go to Drive. The destination folder is a mirror:
files there that are no longer in the repo are removed.

There is no default destination on purpose: Drive for desktop can mount several Google
accounts (work and personal), and syncing into the wrong one would put project files into
someone else's Drive. Set the project folder of the right account once:

    setx CLAUSE_XRAY_DRIVE_ROOT "H:/My Drive/clause-x-ray"    # Windows, new terminals
    uv run python scripts/sync_to_drive.py                     # -> <root>/code
    uv run python scripts/sync_to_drive.py --dest "H:/My Drive/clause-x-ray/code"  # one-off

In Colab the same folder is at /content/drive/MyDrive/clause-x-ray/code.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
_ROOT = os.environ.get("CLAUSE_XRAY_DRIVE_ROOT")
DEFAULT_DEST = Path(_ROOT) / "code" if _ROOT else None
# Marker file so we never mirror into (and delete from) a folder we did not create.
MARKER = ".clause-xray-sync"


def repo_files() -> list[str]:
    out = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
    ).stdout.decode("utf-8")
    return sorted(f for f in out.split("\0") if f and (REPO_ROOT / f).is_file())


def sync(dest: Path, dry_run: bool = False) -> None:
    if dest.exists() and any(dest.iterdir()) and not (dest / MARKER).exists():
        sys.exit(f"Refusing to sync: {dest} is not empty and has no {MARKER} marker.")

    files = repo_files()
    wanted = set(files) | {MARKER}
    copied = removed = 0

    for rel in files:
        src, dst = REPO_ROOT / rel, dest / rel
        if (
            dst.exists()
            and dst.stat().st_size == src.stat().st_size
            and dst.read_bytes() == src.read_bytes()
        ):
            continue
        copied += 1
        print(f"copy   {rel}")
        if not dry_run:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

    if dest.exists():
        for p in sorted(dest.rglob("*"), reverse=True):
            rel = p.relative_to(dest).as_posix()
            if p.is_file() and rel not in wanted:
                removed += 1
                print(f"remove {rel}")
                if not dry_run:
                    p.unlink()
            elif p.is_dir() and not dry_run and not any(p.iterdir()):
                p.rmdir()

    if not dry_run:
        dest.mkdir(parents=True, exist_ok=True)
        (dest / MARKER).write_text(
            "Managed by scripts/sync_to_drive.py. Do not edit files here.\n"
        )
    print(
        f"{'Would sync' if dry_run else 'Synced'} {len(files)} files to {dest}: "
        f"{copied} copied, {removed} removed."
    )


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Mirror the committable repo files to Google Drive for Colab."
    )
    ap.add_argument("--dest", type=Path, default=DEFAULT_DEST)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.dest is None:
        sys.exit("No destination: set CLAUSE_XRAY_DRIVE_ROOT or pass --dest (see the module docstring).")
    sync(a.dest, a.dry_run)


if __name__ == "__main__":
    main()
