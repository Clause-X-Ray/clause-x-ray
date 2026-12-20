"""The browser parity fixture is up to date with the Python implementation.

``frontend/src/core/__fixtures__/parity.json`` holds Python input -> output pairs that the
TypeScript ports are tested against (``clause_xray.app.parity``). If a Python rule changes
and the fixture is not rebuilt, the frontend tests would still pass against stale answers:
this test catches that. Fix: ``uv run --group app python scripts/write_parity_fixture.py``,
then run the frontend tests.
"""

from __future__ import annotations

import json

import pytest

from clause_xray.app import parity


def test_fixture_matches_the_python_implementation():
    pytest.importorskip("pypdf")  # the PDF cases need the "app" dependency group
    assert parity.FIXTURE_PATH.is_file(), "run scripts/write_parity_fixture.py"
    committed = json.loads(parity.FIXTURE_PATH.read_text(encoding="utf-8"))
    fresh = json.loads(json.dumps(parity.build_fixture(), ensure_ascii=False))
    for key in sorted(set(committed) | set(fresh)):
        assert committed.get(key) == fresh.get(key), (
            f"parity fixture section {key!r} is stale: run scripts/write_parity_fixture.py"
        )


def test_test_strings_rebuild_concatenations_of_constants():
    strings = parity.test_strings()
    # From tests/test_collect.py: "## Widerruf\n\n" + form + prose + "\n" needs runtime
    # values (a local variable), but module constants and literal parts are found.
    assert any(s.startswith("Muster-Widerrufsformular") for s in strings)
    assert any(s.startswith("## 7. Widerrufsrecht\n\n**Folgen des Widerrufs**") for s in strings)
    assert all(parity.MIN_LITERAL_CHARS <= len(s) <= parity.MAX_LITERAL_CHARS for s in strings)


def test_fake_probabilities_never_tie_at_the_top():
    rows = parity.fake_probs(30, [f"t{i}" for i in range(22)])
    for row in rows:
        a, b, c = sorted(row, reverse=True)[:3]
        assert a > b > c
        assert abs(sum(row) - 1) < 1e-9
