import numpy as np
import pytest
import torch

from scripts.toys.native_physical_cosine import normalise_templates, render_top128, score_templates


def reference(logp, mass, pmz):
    valid = np.isfinite(logp)
    if not valid.any():
        return np.empty(0), np.empty(0)
    p = np.exp(logp[valid].astype(np.float64))
    p /= p.sum()
    mass = mass[valid].astype(np.float64)
    order = np.argsort(mass, kind="stable")
    ms = mass[order]
    start = np.r_[True, np.diff(ms) > 1e-6]
    weight = np.bincount(np.cumsum(start) - 1, weights=p[order])
    top = np.sort(np.argsort(-weight, kind="stable")[:128])
    mz = ms[start][top]
    w = weight[top]
    w = (w / w.sum()).astype(np.float32)
    raw = (w / w.max()) ** 2
    keep = (mz > 0) & (mz <= pmz + 0.5) & (raw > 0)
    raw = raw[keep]
    return mz[keep], np.sqrt(raw / raw.astype(np.float64).sum()).astype(np.float32)


def test_merge_before_cut_stable_ties_and_postcut_precursor():
    # 132 distinct candidate bins, many equally weighted. Three weak ions in a
    # heavy merged peak and transitive <1e-6 neighbors test both group operations.
    mz = np.r_[np.arange(2.0, 132.0), [160.0, 160.0, 160.0, 0.5, 0.5000007, 0.50000145, 0.0, 8.0]].astype(
        np.float32
    )
    raw = np.r_[np.ones(130), [0.45, 0.45, 0.45, 0.5, 0.5, 0.5, 1.8, 9]].astype(np.float32)
    lp = np.log(raw)
    lp[-1] = -np.inf
    order = np.random.default_rng(17).permutation(len(mz))
    logp = np.stack([lp[order], lp[order], np.full_like(lp, -np.inf)])
    mass = np.stack([mz[order]] * 3)
    # The excluded high mass uses a top128 slot, and its removal does not admit a replacement.
    pmz = np.array([200.0, 100.0, 200.0])
    m, w = render_top128(torch.from_numpy(logp), torch.from_numpy(mass), torch.from_numpy(pmz))
    for i in range(3):
        expect_m, expect_a = reference(logp[i], mass[i], pmz[i])
        out_m = m[i].numpy()
        out_a = w[i].numpy()
        assert np.array_equal(out_m[: len(expect_m)], expect_m)
        np.testing.assert_allclose(out_a[: len(expect_m)], expect_a, rtol=1e-7, atol=1e-8)
        assert np.count_nonzero(out_a[len(expect_m) :]) == 0 and np.count_nonzero(out_m[len(expect_m) :]) == 0
    assert (m[0] == 160.0).any() and (m[0] == 0.5).any()


def test_short_law_and_full_query_alignment():
    m, w = render_top128(
        torch.tensor([[0.0, 0.0, -np.inf]]), torch.tensor([[2.0, 2.0, 75.0]]), torch.tensor([90.0])
    )
    assert m.shape == (1, 128) and m[0, 0] == 2 and w[0, 0] == 1
    # Each matching peak is consumed, even when the second candidate centroid
    # lies closer to the already-consumed query; a useful match is beyond 128.
    query = np.r_[np.arange(1.0, 143.0), 143.0, 143.001, 2200.020].astype(np.float64)
    qw = np.full(len(query), 1 / np.sqrt(len(query)), np.float32)
    mz = np.array([[142.999, 143.0, 143.007, 2200.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0]])
    amp = np.array([[0.5, 0.5, 0.5, 0.5, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0]], np.float32)
    score = score_templates(
        mz, amp, np.array([0, 1, -1]), np.array([0, 0, 0]), np.array([0, len(query)]), query, qw
    )
    assert score[0] == pytest.approx(1.5 * qw[0], abs=1e-7) and np.isnan(score[1:]).all()
    xm, xa = normalise_templates(
        np.array([[0.0, 3.0, 4.0, 17.0, 0.0]]),
        np.array([[0.5, 0.2, 0.3, 0.4, 0.0]], np.float32),
        np.array([10.0]),
    )
    assert xm.tolist() == [[3.0, 4.0, 0.0, 0.0, 0.0]]
    np.testing.assert_allclose(xa[0, :2], [2 / np.sqrt(13), 3 / np.sqrt(13)], rtol=1e-6)
