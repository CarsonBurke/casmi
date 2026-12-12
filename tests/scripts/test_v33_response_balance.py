from types import SimpleNamespace

import numpy as np
import pytest

from scripts.v33 import response_balance_graph as graph


def test_graph_projection_depends_only_on_drawing():
    a = np.array([[0, 1, 3, 2, 0, 0, 0, 1, 4], [3, 1, 1, 2, 0, 0, 0, 1, 2], [2, 0, 3, 2, 0, 0, 0, 1, 3]])
    store = SimpleNamespace(
        status=np.array([0, 1]),
        atom_off=np.array([0, 2, 3]),
        atom_feat=a,
        bond_off=np.array([0, 1, 1]),
        bond_feat=np.array([[1, 0, 0]]),
        frag_off=np.array([0, 4, 5]),
        formula_off=np.array([0, 2, 3]),
    )
    names, values = graph.counts(store, np.array([1, 0, 1]))
    assert np.array_equal(values[0], values[2])
    assert values[:, names.index("fragments_per_formula")].tolist() == [1, 2, 1]
    assert values[:, names.index("element_O")].tolist() == [0, 1, 0]
    assert values[:, names.index("free_single")].tolist() == [0, 1, 0]
    assert values.dtype == np.float32
    with pytest.raises(ValueError):
        graph.counts(store, np.array([-1]))


@pytest.mark.parametrize("arm", ["single", "assignment", "balance", "joint", "retain", "graph"])
def test_gradients_match_finite_difference_and_flip(arm):
    from scipy.optimize import check_grad

    from scripts.v33 import response_balance as rb

    rng = np.random.default_rng(3)
    x = rng.normal(size=(8, 3))
    raw = np.array([9.0, 3.0, 1.0, -3.0, -1.0, 2.0, 11.0, 13.0])
    w = np.array([1.0, 2.0, 1.0, 1.0])
    dr, dv = rb.coordinates(x)
    args = (None if arm == "graph" else dr, dv, *rb.coordinates(raw), w, arm)
    assert (
        check_grad(
            lambda x: rb.objective(x, *args)[0], lambda x: rb.objective(x, *args)[1], rng.normal(size=3)
        )
        < 1e-4
    )
    if arm == "graph":
        # Pure graph updates can only change the shared offset.
        param = rb.fit_arm(arm, raw, dv, w)["beta"]
        shifted = raw + np.repeat(dv @ param, 2)
        np.testing.assert_allclose(rb.coordinates(shifted)[0], rb.coordinates(raw)[0], atol=1e-12)
        assert np.mean(abs(rb.coordinates(shifted)[1])) < np.mean(abs(rb.coordinates(raw)[1]))


def test_single_scan_predictions_cannot_access_companion_and_reverse_exactly():
    from scripts.v33 import response_balance as rb

    rng = np.random.default_rng(99)
    names = ("raw", "obs", "conditional.shared.res", "pooled.res")
    x = rng.normal(size=(20, len(names)))
    graph = rng.normal(size=(10, 4))
    control = {
        "columns": list(names),
        "scale": [1.0] * len(names),
        "arms": {
            k: {"beta": rng.normal(size=rb.pc.arm_indices(names, k).sum()).tolist()} for k in rb.pc.ARMS
        },
    }
    model = rb.fit(control, names, x, graph, np.ones(10))
    rows = np.repeat(graph, 2, axis=0)
    expected = rb.score(model, control, names, x, rows)
    swapped = rb.score(model, control, names, -x, -rows)
    alone = rb.score(model, control, names, x[[5]], rows[[5]])
    assert set(expected) == set(rb.ARMS)
    for k, value in expected.items():
        np.testing.assert_array_equal(value, -swapped[k])
        np.testing.assert_allclose(value[[5]], alone[k], rtol=0, atol=1e-12)
        assert np.isfinite(value).all()
    for arm in rb.STARTS:
        diff = expected[arm + "_graph"] - expected[arm]
        np.testing.assert_allclose(diff[::2], diff[1::2], rtol=0, atol=1e-12)


def test_conditional_control_has_identical_directional_fit():
    from scripts.v33 import response_balance as rb

    rng = np.random.default_rng(23)
    x = rng.normal(size=(80, 3))
    names = ("raw", "conditional.res", "pooled.res")
    w = np.tile([1.0, 4.0], 20)
    ordinary = rb.pc.train(names, x, np.tile([1.0, -1.0], 40), np.repeat(w, 2))
    scores, z = rb.design(ordinary, names, x)
    calibration = rb.fit_arm("single", scores["raw"], z, w)
    np.testing.assert_allclose(calibration["beta"], ordinary["arms"]["conditional"]["beta"], atol=1e-6)
