from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import observed_scan_marks_grade as marks


def test_partition_uses_only_retained_anchors():
    raw = np.zeros((4, 8, 48), np.uint16)
    raw[1:, :, 0] = 0x3F00
    raw[2:, :1, 16] = 0x3E00
    raw[3, 1, 16] = 0x3F00
    result, n = marks.partition(raw)
    assert n == dict(anchors=24, marked=3)
    for k, ix in zip(("missing", "none", "weak", "strong"), range(4), strict=True):
        assert np.flatnonzero(result[k]).tolist() == [ix]
    raw[0, 1, 16] = 0x3F00
    with pytest.raises(ValueError, match="invalid support"):
        marks.partition(raw)


def test_registered_pairs_and_roles():
    trial = marks.event.trial(marks.TRIAL)
    assert marks.event.arms(trial) == marks.ARMS
    assert len(marks.common.comparisons(trial, marks.PAIRS)) == 28
    with pytest.raises(ValueError, match="invalid control"):
        marks.common.comparisons(trial, (*marks.PAIRS, ("cross", "complete")))
    with pytest.raises(ValueError, match="unsupported"):
        marks.assess(trial, "test")


def test_matched_components_ignore_unretained_rows():
    families = np.arange(10) // 2
    hit = np.arange(10) != 1
    x = np.arange(10, dtype=float)
    losses = dict(a=(x, 2 * x), b=(x * 3, 0 * x))
    result = marks.common.intervals(families, hit, losses, (("a", "b"),), draws=64)["a - b"]
    assert result["total"]["delta"] == 0.0
    assert result["formula"]["delta"] == pytest.approx(2 * x[hit].mean())
    assert result["total"]["simultaneous95"] == [0.0, 0.0]


@pytest.mark.parametrize("control", ["cross", "repeat"])
def test_raw_controls_are_bitwise(monkeypatch, control):
    current = SimpleNamespace(ARMS=marks.ARMS, PRIMARY=marks.PAIRS[0])
    old = SimpleNamespace(ARMS=("cross", "repeat"), PRIMARY=("cross", "repeat"))
    report = {"reports": {r: dict(owners=r, rows=[r]) for r in marks.event.ROLES}}

    def tape(n):
        return {
            r: {p: np.zeros((n, 2, 4), np.float32) for p in ("full", "products")} for r in marks.event.ROLES
        }

    monkeypatch.setattr(marks.event, "trial", lambda name: old)
    monkeypatch.setattr(marks.common.direct, "load", lambda *_: (tape(2), report))
    raw = tape(len(current.ARMS))
    marks.common.check(current, raw, report)
    raw["prospective"]["products"][marks.ARMS.index(control), 0, 3] = -0.0
    with pytest.raises(ValueError, match="misaligned path"):
        marks.common.check(current, raw, report)
