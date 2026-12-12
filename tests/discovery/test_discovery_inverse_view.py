from types import SimpleNamespace

import numpy as np
import pytest

from casmi.inverse import conditional_native, conditional_view
from scripts.discovery import inverse_view_support as support
from scripts.discovery.refit_spectra_features import BASE, _adducts, _encode


def _inputs():
    b = SimpleNamespace(
        _vocab=("[M+H]+", "[M-H]-"),
        owner_offsets=np.array([0, 1, 1, 3], np.int32),
        peak_off=np.array([0, 4, 7, 10], np.int32),
        precursor_mz=np.array([128, 200, 700], np.float64),
        mz=np.array([10, 11.003355, 11.99705, 127.8, 10, 11.003355, 12.99705, 10, 650, 700], np.float64),
        intensity=np.array([4, 1, 4, 9, 4, 1, 3, 1, 1, 6], np.float32),
        adduct_id=np.array([0, 0, 1], np.int32),
    )
    ptr, idx, val = _encode(
        b.owner_offsets,
        b.peak_off,
        b.mz,
        b.intensity,
        b.precursor_mz,
        b.adduct_id,
        np.array([[12], [14], [18]], np.float32),
        _adducts(b._vocab),
    )
    kept = np.array([1, 1, 1, 1, 1, 0, 0, 0, 1, 1], bool)
    x = SimpleNamespace(
        scans=b.owner_offsets,
        peaks=b.peak_off,
        total=np.add.reduceat(b.intensity, b.peak_off[:-1]),
        flags=kept.astype(np.uint8) * support.observed_ion_tail.RETAINED,
        retained=np.array([[0, 1, 2, 3], [-1] * 4, [4, 8, 9, -1]], np.int32),
    )
    return b, x, (ptr, idx, val)


def test_measured_share_respects_isotope_endpoints_and_intensity_in_shared_bins():
    b, x, sparse = _inputs()
    z, err = support.views(b, x, sparse)
    assert err < 5e-7
    assert z["peaks"].tolist() == [4, 0, 6]
    assert z["anchors"].tolist() == [4, 0, 3]
    assert z["tail_power"][0] == z["tail_power"][1] == 0
    assert 0 < z["tail_power"][2] < 1
    t = z["ptr"][1]
    val = z["values"]
    assert np.array_equal(val[0, :t], val[1, :t])
    assert np.array_equal(val[2, :t], val[3, :t])
    np.testing.assert_allclose(np.linalg.norm(val[:, t:], axis=1), 1, atol=1e-7)
    token = z["idx"][t:]
    shared = np.flatnonzero(token >= BASE[7])[0] + t
    mixed = np.flatnonzero(token == 500)[0] + t
    isotope = np.flatnonzero(token == BASE[5] + 10)[0] + t
    assert val[1, isotope] == 0 < val[2, isotope]
    # Equal total intensity. The two occurrences at m/z=10 have sqrt weights 2 and 1.
    ratio = val[:, mixed] / val[:, shared]
    np.testing.assert_allclose(ratio, [ratio[0], ratio[0] * 2 / 3, ratio[0] / 3, 0], rtol=2e-7)


def test_crossed_anchors_and_changed_signed_weights_rejected():
    b, x, sparse = _inputs()
    sparse[2][0] *= 1.002
    with pytest.raises(ValueError, match="norm|recover"):
        support.views(b, x, sparse)
    x.retained[0, 0] = 1
    with pytest.raises(ValueError, match="ownership"):
        support.views(b, x, sparse)


def test_address_order_across_exclusions_repetition_and_unsupported_owner():
    grid = SimpleNamespace(off=np.array([0, 10, 14]), reps=np.array([5, 4]))
    panel = SimpleNamespace(
        banned=np.array([0, 2, 11, 13]),
        routes=SimpleNamespace(
            owner=np.array([0, 0, 1, 2]),
            group=np.array([0, 1, 1, 0]),
            visible=np.array([3, 2, 2, 3]),
            active=np.array([True, True, False, True]),
            start=np.array([0, 10, 10, 0]),
        ),
    )

    class Query(SimpleNamespace):
        def __len__(self):
            return 3

    panel = Query(**vars(panel))
    m = SimpleNamespace(
        groups=np.array([[1, 0], [-1, -1], [0, -1]]),
        positions=np.array([[4, 1], [-1, -1], [6, -1]]),
        sid=np.array([[12, 3], [-1, -1], [3, -1]]),
    )
    m.valid = m.positions >= 0
    assert support.addresses(m, panel, grid).tolist() == [7, 3, 3]
    m.sid[0, 0] = 11
    with pytest.raises(ValueError, match="excluded"):
        support.addresses(m, panel, grid)


def test_conditional_fisher_residual_independent_reference():
    g = np.array([[2, 3, 2, 2, 3], [1, 1, 5, -1, -1], [-1] * 5])
    n, a, b, context, base, physical = np.random.default_rng(13).normal(size=(6, *g.shape)) * (g >= 0)
    prices, slope = conditional_view.prices(g, n, base, physical, (a, b, context))
    assert tuple(prices) == conditional_view.POLICIES
    assert np.array_equal(prices["half"], conditional_native.price(g, n, base, physical, "half"))
    assert np.array_equal(prices["unchanged"], base + physical)
    for p in prices.values():
        assert not p[g < 0].any()
        for i, row in enumerate(g):
            for key in np.unique(row[row >= 0]):
                on = row == key
                np.testing.assert_allclose(np.exp(p[i, on]).sum(), np.exp((base + physical)[i, on]).sum())
    d, expected = np.zeros_like(n), np.zeros_like(slope)
    for i in (0, 1):
        v, u = (n - a)[i].copy(), n[i].copy()
        w = np.exp(prices["half"][i])
        for key in np.unique(g[i]):
            here = g[i] == key
            for axis in (v, u):
                axis[here] -= np.average(axis[here], weights=w[here])
        expected[i] = np.dot(w * u, v) / np.dot(w * u, u)
        d[i] = v - expected[i] * u
    np.testing.assert_allclose(slope, expected)
    check = conditional_native.price(g, n - d, base, physical, "half")
    np.testing.assert_allclose(prices["orthogonal"], check)
    shapley = conditional_native.price(g, (context + a + n - b) / 2, base, physical, "half")
    np.testing.assert_allclose(prices["shapley"], shapley)


def test_no_private_observations_match_half_even_on_degenerate_groups():
    g = np.array([[1, 1, 2], [-1] * 3])
    n = np.array([[17.7, 17.7, 1.0], [0] * 3], np.float32)
    c = np.array([[2.1, 2.2, 1.2], [0] * 3], np.float32)
    prices, slope = conditional_view.prices(g, n, n, c, (n, c, c))
    for mode in ("orthogonal", "anchor", "shapley"):
        assert np.array_equal(prices["half"], prices[mode])
    assert not slope.any()
    c[1, 0] = 1
    with pytest.raises(ValueError, match="padding"):
        conditional_view.prices(g, n, n, n, (n, n, c))
