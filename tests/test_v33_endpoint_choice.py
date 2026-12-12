"""Geometry, scan independence, mirrored direction and locked training folds."""

import numpy as np
import pytest
from rdkit import Chem
from scipy.optimize import check_grad

from casmi.chem import ELEMENT_INDEX, ELEMENT_MASSES, MONOISOTOPIC, PROTON
from casmi.structure.graph import clipped, drawn_graph
from scripts.v33 import endpoint_choice_calibration as cal
from scripts.v33 import physical_correction as pc
from scripts.v33.endpoint_choice_fit import ARMS, design, fit, measures, objective, select
from scripts.v33.endpoint_choice_geometry import align
from scripts.v33.endpoint_choice_ions import L, S, W, _index, _join, _paths


def graph(s):
    a, b, t = drawn_graph(Chem.MolFromSmiles(s))
    return clipped(a), b.astype(np.int16), t


def test_alignment_and_directed_fragment_masks():
    x, y = graph("O=C(O)c1ccccc1O"), graph("O=C(O)c1ccc(O)cc1")
    a, b = align(x, y)
    assert (a.residue.sum(), b.residue.sum()) == (1, 1)
    assert a.shift == pytest.approx(MONOISOTOPIC["O"])
    assert a.distance[0, a.alternate] == 2
    assert a.residue[a.fixed] and not a.residue[a.anchor]
    reverse = align(y, x)
    assert reverse[1].anchor == a.anchor and reverse[1].alternate == a.alternate
    left = 1 << int(a.anchor)
    right = 1 << int(a.alternate)
    fixed = 1 << int(a.fixed)
    lo = np.array([left | fixed, right, left, right | fixed, left | right | fixed], np.uint64)
    tags = _paths(*x, np.zeros(5, np.uint8), np.zeros((5, 3), np.int16), lo, np.zeros_like(lo), a)
    assert tags[:, 0].tolist() == [1, -1, 2, 3, 0]
    assert align(x, x) is None
    assert align(graph("CCO"), x) is None


def test_mass_shift_looks_on_same_ion_lane_and_scan():
    fm = np.zeros((1, len(ELEMENT_MASSES)), dtype=np.int16)
    fm[0, ELEMENT_INDEX["C"]] = 2
    fm[0, ELEMENT_INDEX["H"]] = 5
    delta = fm[0].astype(np.int64) // 2
    mass = fm @ ELEMENT_MASSES
    shift = delta @ ELEMENT_MASSES
    cuts = np.array([1], np.uint8)
    indices = _index(np.array([0], np.int32), mass, cuts, 3)
    molecule = (mass, fm, *indices, cuts, np.array([[1, 0, 0, 0, 0]]))

    def run(offset):
        mz = np.array([mass[0] - shift + PROTON + offset, mass[0] + PROTON])
        paired = np.zeros((2, 2), bool)
        z = _join(mz, np.array([0.7, 0.3]), 150.0, 1, np.nan, 0, molecule, shift, delta, paired)
        assert paired[0, 1] == (offset == 0.0)
        assert paired.sum() == (offset == 0.0)
        return z

    both = run(0.0)
    assert both[1, 0, S + 2] > 0 and both[1, 0, S + 1] == 0
    assert np.expm1(both[1, 0, S + 3]) == pytest.approx(0.3)
    missing = run(0.1)
    assert missing[1, 0, S + 2] == 0 and missing[1, 0, S + 1] > 0
    assert np.array_equal(both, run(0.0))


def test_no_peer_measurement_or_candidate_order_leaks():
    rng = np.random.default_rng(5)
    v = rng.random((6, 2, 2, 2, 3, W))
    c = rng.normal(size=(6, 2, 12))
    for arm in ARMS:
        x = design(v, c, arm)
        assert np.array_equal(design(v[:, :, ::-1], c[:, ::-1], arm), -x)
        assert np.array_equal(design(v[:, ::-1], c, arm), x[:, ::-1])
        model = fit(x, 0.1, 0.5)
        assert np.array_equal(model.margin(x), -model.margin(-x))
        assert np.array_equal(measures(model.margin(x)), measures(-model.margin(x[:, ::-1])))
    alt = v.copy()
    alt[:, :, :, 1] = 0.0
    alt[..., S + 3] = 0.0
    alt[..., S + 9] = 0.0
    assert np.array_equal(design(v, c, "no_intensity"), design(alt, c, "no_intensity"))


def test_exchange_gradient_and_fold_zero_guard():
    x = np.random.default_rng(11).normal(size=(8, 2, 5))
    w = np.arange(5) * 0.12
    for aux in (0.0, 0.5):
        diff = check_grad(
            lambda a, aux=aux: objective(a, x, 0.5, aux)[0],
            lambda a, aux=aux: objective(a, x, 0.5, aux)[1],
            w,
        )
        assert diff < 1e-6
    with pytest.raises(ValueError, match="training must use"):
        select(x, np.arange(8) % 5, np.ones(8, bool))
    assert measures(np.zeros((1, 2))).tolist() == [[0.5, 0.0, 0.0, 1.0]]


def test_intensity_ratio_localizes_and_discards_missing_copredictions():
    obs = np.zeros((2, 2, len(pc.OBS)))
    obs[:, :, :2] = 1
    obs[:, :, 7] = [[0.8], [0.2]]
    obs[:, :, 4] = [[0.4, 0.3], [0.1, 0.3]]
    paths = np.zeros((2, 2, 3, W))
    paths[0, 0, 0, [2, L + 1]] = np.log(2.0)
    companions = np.array([[False, True], [False, False]])
    feature, n = cal.relative(obs, paths, companions)
    assert n == 1
    assert (feature[[0, 1, -1]] > 0).all()
    assert not feature[2:-1].any()
    rev, _ = cal.relative(obs[:, ::-1], paths[::-1], companions)
    assert np.array_equal(rev, -feature)
    obs[:, 1, 4] *= 0.5
    assert np.allclose(cal.relative(obs, paths, companions)[0], feature)
    obs[1, 1, 4] = 0
    invalid, n = cal.relative(obs, paths, companions)
    assert not invalid.any() and n == 0


def test_nested_fit_recovers_physical_control_and_midpoint_gradients():
    x = np.random.default_rng(7).normal(size=(20, 6))
    names = ("raw", "a", "b", "c", "d", "e")
    weight = np.repeat([1.0, 4.0] * 5, 2)
    y = np.tile([1.0, -1.0], 10)
    base = pc.train(names, x, y, weight)
    z = (x / base["scale"]).clip(-8, 8)
    ids = np.array([0, 1, 8, 9])
    local = x[ids, :2]
    beta = cal.solve(z, local[:, :0], ids, x[:, 0], weight)
    assert np.allclose(beta, base["arms"]["conditional"]["beta"], atol=1e-7)
    with pytest.raises(ValueError, match="unaligned"):
        cal.solve(z, local, ids + 1, x[:, 0], weight)
    args = (z, local, ids, x[:, 0], weight, 0.05)
    diff = check_grad(
        lambda w: cal.objective(w, *args)[0],
        lambda w: cal.objective(w, *args)[1],
        np.arange(8) * 0.03,
    )
    assert diff < 1e-5


def test_training_scales_and_first_prediction_ignore_other_queries():
    rng = np.random.default_rng(113)
    x = rng.normal(size=(24, 4))
    ids = np.array([0, 1, 6, 7, 22, 23])
    a = rng.normal(size=(len(ids), 6 * len(cal.GROUPS)))
    first, scale = cal._fit(x, ids, np.ones(len(x)), a, x[:6], a)
    alt, shifted = x[:6].copy(), a.copy()
    alt[1:] *= -1e6
    shifted[1:] += 1e6
    second, check = cal._fit(x, ids, np.ones(len(x)), a, alt, shifted)
    assert np.array_equal(scale, check)
    for k in first:
        assert first[k][0, 0] == second[k][0, 0]
