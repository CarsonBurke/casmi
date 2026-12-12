import numpy as np
import pytest
import torch
from scipy.special import logsumexp

from casmi.inverse import selection_chemistry as chem
from scripts.discovery.selection_chemistry_data import authorized


def drawn(elements, bonds):
    sites = np.zeros((1, 48, 8), np.uint8)
    for i, z in enumerate(elements):
        sites[0, i, :2] = (z, 64)
    for a, b in bonds:
        for x, y in ((a, b), (b, a)):
            row = sites[0, x]
            row[4 + row[2]] = y + 1
            row[2] += 1
    return sites


def test_pair_mask():
    rows = np.array([[0, 1], [3, 4], [5, 2]], np.int32)
    veto = np.array([True, False, False, False, True, False])
    assert authorized(rows, veto).tolist() == [[5, 2]]
    with pytest.raises(ValueError):
        authorized(rows[:, ::-1], veto[:-1])
    rows[0, 0] = 2
    with pytest.raises(ValueError):
        authorized(rows, veto)


def test_ring_motifs():
    f = np.zeros((1, 16), np.int32)
    f[0, [0, 1, 3]] = 3, 6, 1
    edges = [(0, 1), (1, 2), (2, 3), (3, 0)]
    a = chem.counts(f, drawn([1, 4, 1, 1], edges))
    b = chem.counts(f, drawn([1, 1, 1, 4], edges))
    assert np.array_equal(a, b)
    start = chem.FORMULA + chem.CLASSES
    hist = a[0, start:-9].reshape(3, chem.PAIRS)
    assert hist.sum(1).tolist() == [4, 2, 0]
    c = chem.counts(f, drawn([1, 4, 1, 1], edges[:-1]))
    assert c[0, start:-9].reshape(3, chem.PAIRS).sum(1).tolist() == [3, 2, 1]
    bad = drawn([1, 4, 1, 1], edges)
    bad[0, 0, 4] = 8
    with pytest.raises(ValueError, match="neighborhood"):
        chem.counts(f, bad)


def test_equal_mixture():
    z = np.array([-1e5, 0, 1e5])
    assert np.allclose(chem.shift(z, 0.1), np.log([0.5 / 0.9, 1, 0.5 / 0.1]))
    assert np.allclose(chem.shift(z, 0.5), 0)
    with pytest.raises(ValueError):
        chem.shift(z, 0)


def test_held_bin_and_residual():
    a = np.arange(1, 1025, dtype=np.int32)
    mask = chem.holdout(a)
    assert 116 < mask.sum() < 140
    assert np.array_equal(mask, chem.holdout(a[::-1])[::-1])
    m = chem.Contrast()
    features = torch.ones((2, chem.WIDTH))
    features[0, chem.FORMULA :] = 0
    y = m(chem.inputs(features))
    assert y.shape == (2, 2)
    torch.testing.assert_close(y[0, 0], y[1, 0])
    y[:, 1].sum().backward()
    assert torch.count_nonzero(m.formula[0].weight.grad) == 0
    assert torch.count_nonzero(m.refine[0].weight.grad) > 0


def test_locked_menu():
    market = np.array([[1.0, 3.0, -np.inf, 0.0], [2.0, 4.0, 5.0, -np.inf]])
    groups = np.array([[1, 1, -1, 2], [1, 1, 1, -1]])
    allowed = np.isfinite(market)
    allowed[1, 1] = False
    z = np.arange(market.size * 2).reshape(*market.shape, 2) * 0.2
    z[~allowed] = 0
    z[0, 1, 0] = z[0, 0, 0]
    public = allowed * 2.0
    out = chem.apply(market, groups, allowed, z, 0.05, market + 1.5, public)
    assert tuple(out) == chem.ARMS
    assert np.allclose(out["full"][allowed] - out["replace"][allowed], 2.0)
    assert out["formula"][0, 1] - out["formula"][0, 0] == pytest.approx(2.0)
    for result in out.values():
        assert np.array_equal(result[~allowed], market[~allowed])
    for r in range(2):
        group = groups[r] == 1
        assert logsumexp(out["within"][r, group]) == pytest.approx(logsumexp(market[r, group]))
    z[~allowed] = 1
    with pytest.raises(ValueError):
        chem.apply(market, groups, allowed, z, 0.05, market, public)


def test_written_calibration_excludes_duplicates_and_unreachable():
    from scripts.discovery.selection_chemistry_grade import calibration, similarity

    z = np.full((3, 256), -np.inf)
    z[0, :2] = 0.0
    z[1, [0, 128]] = 0.0
    truth = np.zeros_like(z, bool)
    truth[0, [0, 128]] = True
    truth[1, 128] = True
    truth[2, 0] = True
    s = calibration(z, truth)
    assert s["all"]["n"] == 2 and s["all"]["observed"] == 1
    assert s["all"]["mass"] == pytest.approx(0.5)
    assert s["generated"]["nll"] == pytest.approx(np.log(2))
    assert s["split"]["n"] == 1
    x = np.ones((2, 19), np.uint16)
    x[1, 0] = 14
    x[1, 16] = 2
    assert similarity(x, np.array([0]), np.array([1]))[0] == pytest.approx(0.75)
