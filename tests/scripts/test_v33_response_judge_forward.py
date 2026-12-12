import numpy as np
import pytest

from scripts.v33 import response_judge as primary
from scripts.v33 import response_judge_forward as audit


def test_forward_orientation_and_held_rows():
    held = np.array([True, False, True])
    g = np.full((6, 2, 4), np.nan, np.float32)
    x = np.array([[3, -2], [1, 7], [-5, 9], [8, 0]])
    y = np.array([[2, 0], [3, 5], [0, 9], [1, 4]])
    g[held.repeat(2), 0, :2] = x
    g[held.repeat(2), 1, :2] = y
    result = audit.raw_margins(g, held)
    np.testing.assert_array_equal(result["ll_fwd"], [[1, -2], [-5, 7]])
    np.testing.assert_array_equal(result["ll_obs"], [[-2, 2], [0, -4]])
    for k, v in audit.raw_margins(g[:, ::-1, :], held).items():
        np.testing.assert_array_equal(v, -result[k])
    with pytest.raises(ValueError, match="dimensions"):
        audit.raw_margins(g.astype(float), held)
    with pytest.raises(ValueError, match="dimensions"):
        audit.raw_margins(g[:-1], held)
    with pytest.raises(ValueError, match="nonfinite"):
        audit.raw_margins(g, ~held)


def test_posthoc_reproduces_primary_means_and_resamples_whole_components():
    groups = np.array([5, 5, 10])
    masks = {k: np.ones(3, bool) for k in primary.CORE}
    a = np.array([[1, -1], [1, -1], [-1, 1]])
    b = -a
    tape = {k: a for k in primary.ARMS}
    tape["paths"] = b
    previous = primary.evaluate(tape, groups, masks, draws=100)["cells"]
    tape.update(ll_fwd=b, ll_obs=a)
    report = audit.compare(tape, groups, masks, previous, draws=100)
    effects = report["cells"]["all"]["differences"]
    assert report["simultaneous_single"]["contrasts"] == 35
    assert effects["full-ll_obs"]["simultaneous95"] is None
    for name in ("physics-ll_fwd", "full-ll_fwd", "no_edit-paths"):
        d = effects[name]
        assert d["pairs_better"] == 2 and d["pairs_worse"] == 1
        assert d["net_correct_directions"] == 2
        assert d["delta"]["single"] == pytest.approx(1 / 3)
        assert d["ci95"]["single"] == [-1, 1]
    tape["physics"] = b
    with pytest.raises(ValueError, match="learned arm"):
        audit.compare(tape, groups, masks, previous, draws=100)
