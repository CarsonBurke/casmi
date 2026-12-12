"""Synthetic release headers exercise the historical tie boundary without any real held inputs."""

import json
from pathlib import Path

import numpy as np
import pytest

from scripts.v34 import nomination_hold_judge as comparison
from scripts.v35 import hold, hold_hard, hold_judge, nested_grade, provenance
from scripts.v35.hold_judge import digest

# The V34 reference header and the 37333 source inventory independently recorded this SHA.
LEGACY_JUDGE = "ecf14fcabacc3260cef80d9a8367eaa8bbb7d2a57be725cc7358461109a5372a"


def _header(path, **fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(fields))
    return digest(path)


@pytest.fixture
def issued(tmp_path, monkeypatch):
    """Build a self-contained score issue with authentic reader, weight and grid checks."""
    root = tmp_path / "issued"
    fit = tmp_path / "fit" / "receipt.json"
    grids = tmp_path / "grids"
    monkeypatch.setattr(hold, "ROOT", root)
    monkeypatch.setattr(hold, "FIT", fit)
    monkeypatch.setattr(provenance, "ROOT", grids)
    monkeypatch.setattr(comparison, "REPORT", tmp_path / "prior" / "grade.json")
    train = _header(grids / "fit" / "receipt.json", role="fit")
    grid = _header(grids / "held" / "receipt.json", role="held")
    weights = fit.with_name("weights.pt")
    weights.parent.mkdir()
    weights.write_bytes(b"synthetic weights")
    teacher = _header(
        fit,
        schema="casmi.v35.fit.v1",
        role="fit",
        allow_promotion=False,
        arms=hold.ARMS,
        uniform=True,
        weights=digest(weights),
        grid_sha=train,
    )
    root.mkdir()
    values = np.tile([-4.0, 1.0, np.nextafter(1.0, 2.0), 0.0], 7362)
    scores = root / "scores.npz"
    np.savez(scores, **dict.fromkeys(hold.ARMS, values))
    issue = _header(
        root / "receipt.json",
        schema="casmi.v35.held.v1",
        role="local_component_zero",
        allow_promotion=False,
        verification=hold.anonymous.VERIFY_SHA,
        arms=hold.ARMS,
        order="canonical candidate slots",
        reader=digest(Path(hold.__file__)),
        permutation=digest(Path(hold.anonymous.__file__)),
        uniform=True,
        fit=teacher,
        grid=grid,
        tape=digest(scores),
    )
    return issue, teacher, grid, values


def test_authenticated_old_reference_stops_before_opening_v34_tape(issued, monkeypatch):
    issue = issued[0]
    # Pin a synthetic report, with valid seal and audit but the historical judge.
    reference = _header(
        comparison.REPORT, judge=LEGACY_JUDGE, sealed=comparison.SEALED, audit=comparison.AUDIT
    )
    monkeypatch.setattr(hold_judge, "REFERENCE", reference)
    monkeypatch.setattr(comparison, "load", lambda: pytest.fail("read V34 tape under a different judge"))
    with pytest.raises(ValueError, match="changed V34 judge"):
        hold_judge.grade(hold.ROOT, issue, "unused")
    comparison.REPORT.write_bytes(b"{}")
    with pytest.raises(ValueError, match="protocol input changed"):
        hold_judge.grade(hold.ROOT, issue, "unused")


def test_hard_issue_rejects_one_changed_dependency_before_scores(tmp_path, monkeypatch):
    for name in ("ISSUED", "TAPE", "GRADE", "FIT"):
        monkeypatch.setattr(hold_hard, name, tmp_path / name)
    current = hold_hard.sources()
    legacy = current | {"nomination_hold_judge.py": LEGACY_JUDGE}
    assert current["nomination_hold_judge.py"] == digest(Path(comparison.__file__))
    fields = dict(
        grid=hold_hard.GRID_SHA,
        controls=hold_hard.CONTROL_SHA,
        fit=_header(hold_hard.FIT, role="fit"),
        order="canonical",
        allow_promotion=False,
        arms=hold_hard.ARMS,
        tape="0" * 64,
    )
    old = _header(hold_hard.ISSUED, sources=legacy, **fields)
    with pytest.raises(ValueError, match="wrong prediction lineage"):
        hold_hard.grade(old)
    # A matching inventory gets to the synthetic tape and still enforces its digest.
    hold_hard.TAPE.write_bytes(b"untrusted synthetic tape")
    live = _header(hold_hard.ISSUED, sources=current, **fields)
    with pytest.raises(ValueError, match="protocol input changed"):
        hold_hard.grade(live)
    hold_hard.GRADE.write_bytes(b"already sealed")
    with pytest.raises(ValueError, match="already graded"):
        hold_hard.grade(old)
    assert hold_hard.GRADE.read_bytes() == b"already sealed"


def test_nested_teacher_reads_issue_independently_of_historical_grade(issued, monkeypatch):
    issue, teacher, grid, values = issued
    assert not comparison.REPORT.exists()
    for key, value in (("REFERENCE", issue), ("TEACHER", teacher), ("GRID", grid)):
        monkeypatch.setattr(nested_grade, key, value)
    start = np.arange(0, len(values) + 1, 4)
    assert nested_grade.compare_teacher(start, values) == 0.0
    # This is below the numerical tolerance. It still reverses an exact comparison.
    changed = values.copy()
    changed[1], changed[2] = values[2], values[1]
    with pytest.raises(ValueError, match="teacher logits or ranks differ"):
        nested_grade.compare_teacher(start, changed)
    (hold.ROOT / "scores.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="protocol input changed"):
        nested_grade.compare_teacher(start, values)
