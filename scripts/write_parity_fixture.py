"""Write the browser parity fixture (Python reference cases for the TypeScript ports).

Where this fits: ``clause_xray.app.parity`` builds the cases; this script writes them to
``frontend/src/core/__fixtures__/parity.json``, which the Vitest suite reads. Run it after
any change to the text pipeline (clause splitting, cleaning, masking, decoding, PDF page
cleaning, language check, scope warning, topic tables), then run the frontend tests to see
whether the TypeScript ports still agree. Offline: no model, no network.

Run: ``uv run --group app python scripts/write_parity_fixture.py``
"""

from __future__ import annotations

import argparse
import logging

from clause_xray.app.parity import FIXTURE_PATH, write_fixture
from clause_xray.log import setup_logging, step

log = logging.getLogger("clause_xray.parity")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("-v", "--verbose", action="count", default=0, help="more detail on the console")
    ap.add_argument("-q", "--quiet", action="store_true", help="warnings only")
    args = ap.parse_args()
    setup_logging(-1 if args.quiet else args.verbose, command="parity-fixture")
    with step(f"Write parity fixture to {FIXTURE_PATH.name}"):
        write_fixture()


if __name__ == "__main__":
    main()
