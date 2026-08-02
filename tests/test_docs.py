"""The documentation must not drift from the results it cites.

`docs/` exists to be audited, which is worthless if its numbers quietly go stale
when a sweep is re-run. These tests check that every relative link resolves and
that the headline figures quoted in the documents still match the committed
result files.

When a sweep legitimately changes a number, these tests fail and the document has
to be updated -- which is the intended workflow, not an obstacle.
"""

from __future__ import annotations

import json
import pathlib
import re

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
RESULTS = ROOT / "results"


def test_docs_exist_and_are_indexed():
    docs = sorted(p.name for p in DOCS.glob("*.md"))
    assert len(docs) >= 15, docs
    index = (DOCS / "00-index.md").read_text()
    for name in docs:
        if name == "00-index.md":
            continue
        assert name in index, f"{name} is not linked from the index"


def test_no_broken_relative_links():
    broken = []
    for doc in sorted(DOCS.glob("*.md")):
        for link in re.findall(r"\]\(([^)#]+?)\)", doc.read_text()):
            if link.startswith(("http://", "https://")):
                continue
            if not (doc.parent / link).resolve().exists():
                broken.append(f"{doc.name} -> {link}")
    assert not broken, broken


def _load(name):
    p = RESULTS / name
    if not p.exists():
        pytest.skip(f"{name} not generated")
    return json.loads(p.read_text())


def test_sweep_numbers_quoted_in_docs_are_current():
    by = {(r["p0_pos"], r["estimator"]): r for r in _load("sweep.json")["rows"]}

    def dep(p0, est):
        return 100.0 * (by[(p0, est)]["nees_survivors"] - 4.0) / 4.0

    # Quoted across 06, 07, 08, 10, 11 and SUMMARY.
    assert dep(1000.0, "ekf") == pytest.approx(81.8, abs=0.3)
    assert dep(1000.0, "ckf") == pytest.approx(8.9, abs=0.3)
    assert dep(600.0, "ekf") == pytest.approx(19.2, abs=0.3)
    assert by[(1000.0, "oracle")]["nees_survivors"] == pytest.approx(4.165, abs=0.01)
    assert by[(1000.0, "oracle")]["nees"] == pytest.approx(9.736, abs=0.01)
    assert by[(600.0, "ekf")]["nees"] == pytest.approx(4.770, abs=0.01)
    assert by[(600.0, "ckf")]["nees"] == pytest.approx(4.440, abs=0.01)

    # The oracle sits near nominal among survivors at *every* level -- this is the
    # claim that there is one mechanism, not two (doc 07).
    for p0 in (300.0, 450.0, 600.0, 800.0, 1000.0):
        assert 4.0 <= by[(p0, "oracle")]["nees_survivors"] <= 4.25

    # Zero track loss through 600 m is what makes the regime clean (doc 06).
    for p0 in (300.0, 450.0, 600.0):
        assert by[(p0, "ekf")]["track_loss"] == 0.0

    # Iterating destabilises (doc 09).
    assert by[(1000.0, "ickf")]["track_loss"] == pytest.approx(0.338, abs=0.01)

    # NIS stays at its noise floor (doc 07, figure 1).
    r = by[(1000.0, "ekf")]
    assert 100.0 * (r["nis"] - r["nis_target"]) / r["nis_target"] == pytest.approx(0.9, abs=0.15)


def test_gate_numbers_quoted_in_docs_are_current():
    rows = {r["gate_prob"]: r for r in _load("gate_sweep.json")["rows"]}
    assert rows[0.997]["nis"] == pytest.approx(0.974, abs=0.002)
    assert rows[0.997]["nis_truncated_ref"] == pytest.approx(0.9709, abs=0.001)
    assert rows[0.90]["nees"] == pytest.approx(6.641, abs=0.01)
    # The correction fixes NIS and not NEES (doc 12).
    assert rows[0.90]["nees"] > 1.6 * rows[0.9999]["nees"]


def test_snr_numbers_quoted_in_docs_are_current():
    data = _load("snr_sweep.json")
    rows = {(r["fade_db"], r["r_assumption"]): r for r in data["rows"]}
    assert data["control_nees"] == pytest.approx(3.996, abs=0.01)

    def dep(row, target):
        return 100.0 * (row[target[0]] - target[1]) / target[1]

    best0 = rows[(0.0, "best")]
    assert dep(best0, ("nees", 4.0)) == pytest.approx(58.8, abs=0.3)
    assert 100.0 * (best0["nis"] - best0["nis_target"]) / best0["nis_target"] == pytest.approx(
        78.2, abs=0.5
    )
    # The control: NIS sees a mis-specified R, unlike the linearisation mechanism.
    assert abs(dep(best0, ("nees", 4.0))) / abs(
        100.0 * (best0["nis"] - best0["nis_target"]) / best0["nis_target"]
    ) == pytest.approx(0.75, abs=0.1)
