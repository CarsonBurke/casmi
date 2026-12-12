import hashlib

import numpy as np
import polars as pl
import pytest

from scripts.v33 import response_judge as judge


def test_one_scan_wins_do_not_use_assignments_or_partner_labels():
    a = np.array([[2, -1], [1, 0], [2, 1], [-2, -1], [0, 0], [-2, 1], [1, 1]])
    v = judge.measures(a)
    np.testing.assert_array_equal(v["single"], [1, 0.75, 0.5, 0.5, 0.5, 0, 0.5])
    np.testing.assert_array_equal(v["both"], [1, 0, 0, 0, 0, 0, 0])
    np.testing.assert_array_equal(v["exchange"], [1, 1, 1, 0, 0, 0, 0])
    np.testing.assert_array_equal(v["exchange_half"], [1, 1, 1, 0, 0.5, 0, 0.5])
    np.testing.assert_array_equal(v["both"], v["response"] > v["abs_intercept"])
    np.testing.assert_array_equal(v["response"] + v["intercept"], a[:, 0])
    np.testing.assert_array_equal(v["intercept"] - v["response"], a[:, 1])
    np.testing.assert_array_equal(v["weaker_margin"], v["response"] - v["abs_intercept"])
    np.testing.assert_allclose(v["nll"], v["assignment_nll"] + v["intercept_penalty"])
    assert np.all(v["intercept_penalty"] >= 0.0) and v["intercept_penalty"][4] == 0.0
    assert v["nll"][4] == pytest.approx(np.log(2))
    turned = judge.measures(-a[:, ::-1])
    for key in ("single", "exchange", "nll", "response", "both", "abs_intercept"):
        np.testing.assert_array_equal(v[key], turned[key])
    np.testing.assert_array_equal(v["intercept"], -turned["intercept"])
    changed = a.copy()
    changed[:, 1] = 100
    np.testing.assert_array_equal(v["single_s"], judge.measures(changed)["single_s"])


def test_reference_aggregation_excludes_train_rows_including_empty_and_co_detection():
    held = np.array([False, True, False, True])
    off = np.array([0, 0, 1, 3, 4, 4, 5, 6, 8])
    prior = np.array([99, 2, 6, -1, 98, 0, 3, -3])
    measured = judge.reference_means(off, prior, held)
    np.testing.assert_array_equal(measured, [[4, -1], [0, 0]])
    labels = np.array([2, 0, 2, 2, 1, 0, 1, 2])
    np.testing.assert_array_equal(judge.shared_fraction(off, labels, held), [0.75, 0.25])
    labels[1] = 1
    with pytest.raises(ValueError, match="orientation"):
        judge.shared_fraction(off, labels, held)
    with pytest.raises(ValueError, match="observation"):
        judge.reference_means(off, prior, ~held)


def test_tie_flip_is_rejected_even_if_near_equal():
    baseline = np.array([[0.5, -0.5], [0.0, 0.0]])
    assert judge.verify_control(baseline, baseline) == 0
    with pytest.raises(ValueError, match="decisions"):
        judge.verify_control(baseline + 1e-8, baseline)
    with pytest.raises(ValueError, match="order"):
        judge.verify_control(baseline[::-1], baseline)
    with pytest.raises(ValueError, match="scale"):
        judge.verify_control(baseline * 2, baseline)


def test_signed_tape_requires_finite_all_arms_and_exact_axis(tmp_path):
    path = tmp_path / "tape.npz"
    d = {k: np.zeros((5, 2), np.float32) for k in judge.ARMS}

    def read(a):
        np.savez(path, **a)
        return judge.read_tape(path, hashlib.sha256(path.read_bytes()).hexdigest(), 5)

    assert read(d).keys() == d.keys()
    with pytest.raises(ValueError, match="frozen"):
        judge.read_tape(path, "0" * 64, 5)
    for bad in (np.zeros((2, 5), np.float32), np.zeros((5, 2)), np.full((5, 2), np.nan, np.float32)):
        with pytest.raises(ValueError, match="invalid full"):
            read({**d, "full": bad})
    del d["independent"]
    with pytest.raises(ValueError, match="missing"):
        read(d)


def test_chemical_overlap_requires_same_row_order_consistent_pair_bounds():
    p = pl.DataFrame({"s": [1, 2], "t": [4, 3], "row_x": [6, 7], "row_y": [9, 8], "similarity": [0.5, 0.8]})
    table = p.with_columns(
        tx=pl.Series([0.5, 0.3]),
        ty=pl.Series([0.6, 0.1]),
        t_pair=pl.Series([0.5, 0.01]),
        shared_scaffold=False,
        scaffold_missing=pl.Series([False, True]),
        identity_missing=False,
        skeleton_missing=False,
        exact_spectrum=False,
        partner_copy=pl.Series([False, True]),
        same_precursor=True,
        unmatched_raw_energy=False,
        graph_overlap=False,
        acquisition_copy=pl.Series([True, False]),
    )
    direct = np.array([[1, 4, 6, 9], [2, 3, 7, 8]], dtype="<i8")
    assert judge.roster_sha256(p) == hashlib.sha256(direct.tobytes()).hexdigest()
    mask = judge.overlap_cells(p, table)
    np.testing.assert_array_equal(mask["near_neither_close"], [False, True])
    np.testing.assert_array_equal(mask["near_pair_close"], [True, False])
    np.testing.assert_array_equal(mask["near_no_graph_or_copy"], [False, True])
    np.testing.assert_array_equal(mask["near_no_shared_scaffold"], [True, False])
    assert not mask["near_distinct_acquisitions"].any()
    assert not judge.overlap_cells(p, table.with_columns(identity_missing=True))[
        "near_no_graph_or_copy"
    ].any()
    with pytest.raises(ValueError, match="misalignment"):
        judge.overlap_cells(p, table.reverse())
    with pytest.raises(ValueError, match="similarity"):
        judge.overlap_cells(p, table.with_columns(t_pair=0.6))


def test_simultaneous_ranges_pair_components_and_account_for_repeated_slices():
    groups = np.repeat(np.arange(7), [2, 3, 1, 2, 2, 1, 1])
    n = len(groups)
    arms = {k: np.tile([1.0, -1.0], (n, 1)) for k in judge.ARMS}
    arms["full"][groups < 3] *= -1
    masks = {name: np.ones(n, bool) for name in judge.CORE}
    masks["unsupported"] = np.zeros(n, bool)
    masks["rare"] = groups == 1
    out = judge.evaluate(arms, groups, masks, draws=256)
    assert out["cells"]["unsupported"] == {"pairs": 0, "components": 0}
    assert out["cells"]["rare"]["differences"]["full-local_query"]["ci95"] is None
    assert out["simultaneous_single"]["contrasts"] == 77
    assert out["simultaneous_single"]["nonconstant"] == 42
    item = out["cells"]["near"]["differences"]["full-local_query"]
    assert item["pairs_worse"] == 6 and item["net_correct_directions"] == -12
    assert item["delta"]["single"] == pytest.approx(-0.5)
    assert item["simultaneous95"][0] < -0.5 < item["simultaneous95"][1]
    control = out["cells"]["near"]["differences"]["physics-local_query"]
    assert control["simultaneous95"] is None
    _, draws = judge.component_draws(groups, 256)
    weights = draws @ np.bincount(groups).astype(float)
    losses = draws @ np.bincount(groups[groups < 3], minlength=7).astype(float)
    np.testing.assert_allclose(item["ci95"]["single"], np.quantile(-losses / weights, [0.025, 0.975]))


def test_all_identical_predictions_have_no_estimable_multiple_contrast():
    groups = np.arange(10)
    arms = {k: np.zeros((10, 2)) for k in judge.ARMS}
    masks = {k: groups >= 0 for k in judge.CORE}
    out = judge.evaluate(arms, groups, masks, draws=32)
    assert out["simultaneous_single"] == {"contrasts": 77, "nonconstant": 0, "critical": None}
    del masks["near"]
    with pytest.raises(ValueError, match="incomplete"):
        judge.evaluate(arms, groups, masks, draws=32)
