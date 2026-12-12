"""Numerical and conservation checks for the candidate-by-observation kernel."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import rival_ions as ions
from scripts.discovery import rival_ions_check as check
from scripts.v34.slate_inputs import schedule


def _bag(hits, weights=None):
    matched = np.asarray(hits, float)
    n, p = matched.shape
    weights = np.full(p, 1 / p) if weights is None else np.asarray(weights, float)
    obs = np.stack(
        (matched, 0.96 * matched, 18 * matched - 15, 6 * matched - 9, np.broadcast_to(weights, (n, p))),
        axis=-1,
    )
    return ions.Bag(
        obs,
        np.array([0, p]),
        np.arange(p) + 50.0,
        np.array([150.0]),
        np.array([0]),
        np.ones((n, 16), int),
        np.zeros(n),
    )


def _repeat(bag):
    return replace(
        bag,
        obs=np.tile(bag.obs, (1, 2, 1)),
        off=np.array([0, 1, 2]) * len(bag.mz),
        mz=np.tile(bag.mz, 2),
        precursor=np.repeat(bag.precursor, 2),
        adduct=np.repeat(bag.adduct, 2),
    )


def test_signed_contrast_matches_direct_ion_differences():
    y = np.array([[0.05, 0.6, 0.15], [0.2, 0.2, 0.1], [0.6, 0.0, 0.9]])
    w = np.array([0.1, 0.5, 0.4])
    copies = np.array([1.0, 3.0, 2.0])
    d = (y[:, None] - y[None, :]) * w
    ref = d.sum(-1) / np.sqrt(((d * d + (0.05 * w) ** 2) * copies).sum(-1))
    np.testing.assert_allclose(ions._contrast(y, w, copies), ref, rtol=1e-14)


def test_same_peak_winners_different_joint_explanations():
    # Target misses the same peaks with identical maximum, mean and total
    # support for each ion. Only the first bag has a single rival with both.
    together = _bag([[0, 0], [1, 1], [0, 0]])
    disjoint = _bag([[0, 0], [1, 0], [0, 1]])
    a, b = ions.raw(together), ions.raw(disjoint)
    assert a[0, 0] < b[0, 0] and a[0, 1] < b[0, 1]
    assert a[0, 1] == pytest.approx(-0.96)
    # Each drawing in the second contest loses half its mass to one rival,
    # so all three tie after centering on the smallest worst-case loss.
    np.testing.assert_array_equal(b[:, 1], 0.0)


def test_repeats_count_once_and_carriers_stay_separate():
    single = _bag([[1, 1], [1, 0], [0, 0]])
    double = _repeat(single)
    diff = replace(double, adduct=np.array([0, 1]))
    a, b, c = map(ions.raw, (single, double, diff))
    np.testing.assert_allclose(a[:, 5:8], b[:, 5:8], atol=1e-13)
    np.testing.assert_allclose(a[:, 5:8] * np.sqrt(2), c[:, 5:8], atol=1e-13)
    assert b[0, 4] > b[2, 4] and not c[:, 4].any()
    assert b[0, -1] > 0 and b[2, -1] < 0
    assert not a[:, -1].any()


def test_opposite_wins_do_not_claim_scan_agreement():
    bag = _repeat(_bag([[1, 1], [1, 0]]))
    bag.obs[:, 2:] = bag.obs[::-1, :2]
    np.testing.assert_allclose(ions.raw(bag)[:, -1], 0.0, atol=1e-14)


def test_conditional_intensity_likes_the_observed_shape():
    bag = _bag([[1, 1], [1, 1]], weights=[0.8, 0.2])
    bag.obs[:, :, 3] = np.log([[0.8, 0.2], [0.2, 0.8]])
    result = ions.raw(bag)
    assert result[0, 3] == 0.0 and result[1, 3] == pytest.approx(-0.2)
    np.testing.assert_allclose(np.delete(result, 3, axis=1), 0.0, atol=1e-13)


def test_identical_ions_and_formula_ignore_different_external_scores():
    bag = _repeat(_bag([[1, 0], [1, 0], [0, 1]]))
    bag.energy[:] = [3.0, -18.0, 2.0]
    bag.obs[0, :, 4] += 2e-8
    result = ions.raw(bag)
    np.testing.assert_allclose(result[0], result[1], atol=1e-14)


def test_no_fragment_and_unknown_formula_abstain():
    bag = _bag([[0, 0], [1, 1]])
    bag.formula[:] = 0
    assert not ions.raw(bag)[:, 7].any()
    assert not ions.raw(replace(bag, precursor=np.array([50.0]))).any()
    bag.obs[:, :, -1] = 0.0
    assert not ions.raw(bag).any()


def test_ragged_order_alignment_and_corrupted_anchor(monkeypatch):
    menu = SimpleNamespace(start=np.array([0, 2]), owner=np.array([0, 0, 1, 1, 1]))
    tape = dict(formula=np.ones((5, 16), np.int16))
    common = dict(ll_fwd=np.arange(5.0), log_L_E=np.array([1.0, -1.0, 0.3, -0.2, -0.7]))
    sp = SimpleNamespace(
        mz=np.array([50.0, 51.0, 50.0, 51.0, 50.0, 51.0]),
        off=np.array([0, 2, 4, 6]),
        adduct_id=np.zeros(3, int),
        precursor_mz=np.full(3, 150.0),
    )
    rows = np.array([8, 3, 9, 6, 4])
    scan_owner = np.array([1, 0, 1])
    d = schedule(menu.owner, rows, scan_owner, 2)
    table = _bag([[0, 0], [1, 0], [1, 1], [0, 1], [1, 1]]).obs
    indices = d["rows"][:, None] == rows[None, :]
    d.update(
        owner=menu.owner,
        start=menu.start,
        scan_owner=scan_owner,
        mol_rows=rows,
        slots=common["ll_fwd"][:, None],
        off=np.arange(len(indices) + 1) * 2,
        obs=table[np.argmax(indices, axis=1)].reshape(-1, 5),
    )
    monkeypatch.setattr(ions.common_forward, "load", lambda _: (d, sp))
    x, names = ions.features(menu, tape, common)
    assert x.shape == (5, len(names)) and x.dtype == np.float64
    perm = np.array([1, 0, 3, 4, 2])
    perm_d = d | schedule(menu.owner, rows[perm], scan_owner, 2)
    perm_d.update(mol_rows=rows[perm], slots=d["slots"][perm])
    perm_common = {k: v[perm] for k, v in common.items()}
    y, _ = ions.transform(menu, tape, perm_common, perm_d, sp)
    np.testing.assert_array_equal(y, x[perm])
    perm_common["ll_fwd"][0] += 1
    with pytest.raises(ValueError, match="unmatched v8"):
        ions.transform(menu, tape, perm_common, perm_d, sp)


def test_coherence_null_only_reassigns_opponent_not_measurement():
    losses = np.array([[1.0, 2.0, 7.0], [0.0, 0.0, 7.0]])
    results = check.coherence(losses, np.random.default_rng(7), repeats=40)
    assert results[0] == 10 and set(results[1:]) == {9.0, 10.0}
    # Every rival gives the same explanation on all ions.
    np.testing.assert_equal(check.coherence(losses[:, 2:], np.random.default_rng(8)), 7.0)


def test_native_cap_recovered_by_ordinal_with_uneven_quotas_and_weight_ties():
    bag = _repeat(_bag(np.ones((2, 130))))
    # With equal weights the native selection retains the first 128 in each scan.
    sp = SimpleNamespace(
        mz=bag.mz,
        w=bag.obs[0, :, 4],
        off=bag.off,
        precursor_mz=bag.precursor,
        adduct_id=bag.adduct,
        ce=np.array([[20.0], [50.0]]),
        charge=np.array([1, 1]),
    )
    selected = check.retained(bag, sp, np.arange(2))
    np.testing.assert_array_equal(np.flatnonzero(~selected), [128, 129, 258, 259])
    mixed = replace(bag, off=np.array([0, 124, 260]))
    sp.off = mixed.off
    selected = check.retained(mixed, sp, np.arange(2))
    np.testing.assert_array_equal(np.flatnonzero(~selected), [256, 257, 258, 259])
