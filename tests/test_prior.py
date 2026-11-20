import itertools

import numpy as np
import pytest

from casmi.metric import expected_rr
from casmi.studies import prior as pr


def _fps(n, rng, density=0.1):
    bits = rng.random((n, 2048)) < density
    return np.packbits(bits, axis=1).view(np.uint64), bits


def _tan(a, b):
    inter = (a & b).sum()
    union = (a | b).sum()
    return inter / union if union else 0.0


def test_key_u64_matches_base26():
    keys = np.array([b"AAAAAAAAAAAAAA", b"AAAAAAAAAAAAAB", b"ZZZZZZZZZZZZZZ", b"BSYNRYMUTXBXSQ"], "S14")
    ref = []
    for k in keys:
        v = 0
        for ch in k.decode():
            v = (v * 26 + ord(ch) - 65) % 2**64
        ref.append(v)
    assert pr.key_u64(keys).tolist() == ref
    assert pr.key_u64(keys.astype(str)).tolist() == ref


def test_window_lists_every_other_representative_with_tanimoto():
    rng = np.random.default_rng(0)
    fp, bits = _fps(10, rng)
    group_off = np.array([0, 4, 10])
    group_rep = np.array(
        [3, 5]
    )  # group 0: reps 0-2 (row 3 a duplicate); group 1: reps 4-8 (row 9 a duplicate)
    t_fp = fp[[1, 6]].copy()
    t_fp_novel, bits_novel = _fps(1, rng)
    t_fp = np.concatenate([t_fp, t_fp_novel])
    off, rows, tan = pr.window(fp, group_off, group_rep, t_fp, np.array([0, 1, 0]), np.array([1, 6, -1]))
    assert off.tolist() == [0, 2, 6, 9]
    assert (
        rows[0:2].tolist() == [0, 2]
        and rows[2:6].tolist() == [4, 5, 7, 8]
        and rows[6:9].tolist() == [0, 1, 2]
    )
    tb = np.concatenate([bits[[1, 6]], bits_novel])
    want = [
        _tan(tb[q], bits[r])
        for q, r in [(0, 0), (0, 2), (1, 4), (1, 5), (1, 7), (1, 8), (2, 0), (2, 1), (2, 2)]
    ]
    assert tan == pytest.approx(np.array(want, np.float32), abs=1e-6)


def test_neighbour_profile_matches_brute_force():
    rng = np.random.default_rng(1)
    base = rng.random(2048) < 0.1
    # references are perturbations of one structure, so similarities spread over the edges
    ref_bits = np.array([base ^ (rng.random(2048) < f) for f in np.linspace(0.0, 0.12, 40)])
    ref_fp = np.packbits(ref_bits, axis=1).view(np.uint64)
    ref_row = np.arange(100, 140)
    t_idx = [0, 5]  # truth 0 is reference row 100 (a listed truth playing unlisted); truth 1 is outside (-1)
    t_bits = np.array([ref_bits[0], base ^ (rng.random(2048) < 0.05)])
    t_fp = np.packbits(t_bits, axis=1).view(np.uint64)
    t_row = np.array([100, -1])
    c_bits = np.array([t_bits[0], ref_bits[3], ref_bits[10], t_bits[1], ref_bits[20]])
    c_row = np.array([100, 103, 110, -1, 120])
    c_fp = np.packbits(c_bits, axis=1).view(np.uint64)
    q_off = np.array([0, 3, 5])
    tau = 0.7
    counts, top = pr.neighbour_profile(q_off, c_fp, c_row, t_fp, t_row, ref_fp, ref_row, tau)
    for q in range(2):
        for c in range(q_off[q], q_off[q + 1]):
            for v in range(2):
                sims = []
                for j in range(len(ref_row)):
                    if ref_row[j] == t_row[q] or ref_row[j] == c_row[c]:
                        continue
                    if v == 1 and _tan(t_bits[q], ref_bits[j]) >= tau:
                        continue
                    sims.append(_tan(c_bits[c], ref_bits[j]))
                sims = np.array(sims)
                assert counts[c, v].tolist() == [int((sims >= e).sum()) for e in pr.EDGES]
                hi = sims[sims >= pr.EDGES[0]]
                assert top[c, v] == pytest.approx(hi.max() if len(hi) else 0.0, abs=1e-6)
    assert t_idx  # documents the layout above


def test_series_mask():
    rng = np.random.default_rng(2)
    fp, bits = _fps(30, rng, 0.2)
    t = fp[[3, 7]]
    m = pr.series_mask(t, fp, 0.5)
    want = [max(_tan(bits[3], bits[j]), _tan(bits[7], bits[j])) >= 0.5 for j in range(30)]
    assert m.tolist() == want and m[3] and m[7]
    # mixed bit counts, so the bit-count window prunes: subsets of a dense truth
    dense = rng.random(2048) < 0.3
    sub = np.array([dense & (rng.random(2048) < f) for f in np.linspace(0.3, 1.0, 25)])
    fp2 = np.packbits(sub, axis=1).view(np.uint64)
    t2 = np.concatenate([np.packbits(dense[None], axis=1).view(np.uint64), fp2[[0]]])
    tb2 = np.concatenate([dense[None], sub[[0]]])
    m2 = pr.series_mask(t2, fp2, 0.7)
    want2 = [max(_tan(tb2[0], sub[j]), _tan(tb2[1], sub[j])) >= 0.7 for j in range(25)]
    assert m2.tolist() == want2 and 0 < sum(want2) < 25


def test_pb_rr_equals_enumeration():
    rng = np.random.default_rng(3)
    p = rng.random(7) * 0.6
    rr, top1 = pr.pb_rr(np.array([0, 7, 7]), p, kmax=5)
    want = 0.0
    for z in itertools.product([0, 1], repeat=7):
        w = np.prod([pi if zi else 1 - pi for pi, zi in zip(p, z, strict=True)])
        k = sum(z)
        want += w * (1 / (k + 1) if k < 5 else 0.0)
    assert rr[0] == pytest.approx(want, rel=1e-12)
    assert top1[0] == pytest.approx(np.prod(1 - p), rel=1e-12)
    assert rr[1] == 1.0 and top1[1] == 1.0


def test_prior_rr_and_won_mass():
    off = np.array([0, 4, 6])
    t = np.array([1.0, np.nan])
    r = np.array([2.0, 1.0, 0.0, 0.5, 3.0, 4.0])
    rr = pr.prior_rr(off, t, r)
    assert rr[0] == pytest.approx(expected_rr(np.array([1]), np.array([1]))[0])
    assert rr[1] == pytest.approx(expected_rr(np.array([0]), np.array([2]))[0])
    keep = np.array([False, True, True, True, True, True])
    assert pr.prior_rr(off, t, r, keep)[0] == pytest.approx(expected_rr(np.array([0]), np.array([1]))[0])
    a = pr.above(np.repeat(t, np.diff(off)), r)
    assert a.tolist() == [1.0, 0.5, 0.0, 0.0, 0.5, 0.5]
    p = np.array([0.2, 0.2, 0.1, 0.0, 0.1, 0.1])
    assert pr.won_mass(p, a) == pytest.approx((0 + 0.1 + 0.1 + 0 + 0.05 + 0.05) / 0.7)


def test_bit_lists_are_morgan_bit_indices():
    rng = np.random.default_rng(4)
    fp, bits = _fps(5, rng, 0.05)
    off, idx = pr.bit_lists(fp)
    for i in range(5):
        assert sorted(idx[off[i] : off[i + 1]].tolist()) == np.flatnonzero(bits[i]).tolist()


def test_fold_of_is_stable_and_spread():
    f = pr.fold_of(np.arange(10000))
    assert f.min() == 0 and f.max() == pr.FOLDS - 1
    assert (np.bincount(f) > 2300).all()
    assert (pr.fold_of(np.array([7, 7])) == pr.fold_of(np.array([7]))[0]).all()


def test_draw_negatives_keeps_nearest_and_eligible_within_group():
    rng = np.random.default_rng(5)
    base = rng.random(2048) < 0.1
    bits = np.array([base ^ (rng.random(2048) < f) for f in np.linspace(0, 0.3, 40)])
    fp = np.packbits(bits, axis=1).view(np.uint64)
    group_off, group_rep = (
        np.array([0, 30, 40]),
        np.array([30, 8]),
    )  # group 1: rows 30-37 reps, 38-39 duplicates
    eligible = np.ones(40, bool)
    eligible[[1, 2, 31]] = False
    out = np.full((2, 6), -2, np.int64)
    pr.draw_negatives(
        fp, group_off, group_rep, eligible, np.array([0, 30]), np.array([0, 1]), 64, 3, 3, 0, out
    )
    g0 = out[0]
    assert (g0 >= 0).all() and set(g0.tolist()) <= set(range(30)) - {1, 2}
    el = [r for r in range(30) if eligible[r]]
    sims = sorted(((_tan(bits[0], bits[r]), r) for r in el), reverse=True)
    assert set(g0[:3].tolist()) == {r for _, r in sims[:3]}
    assert len(set(g0.tolist())) == 6
    g1 = out[1]
    assert set(g1[g1 >= 0].tolist()) <= {30, 32, 33, 34, 35, 36, 37} and (g1 >= 0).sum() == 6


def test_contrast_model_is_a_bag_of_bits_and_lists_loss_masks_padding():
    import sys
    from pathlib import Path

    import torch

    sys.path.insert(0, str(Path(__file__).parents[1] / "scripts/toys/prior"))
    import contrast as C

    rng = np.random.default_rng(6)
    fp, bits = _fps(6, rng, 0.03)
    b = C.Bits(fp, np.arange(6))
    m = C.Model("mlp")
    with torch.no_grad():
        got = m(*b.batch(np.array([4, 1, 1])))
        for k, r in enumerate([4, 1, 1]):
            h = m.emb[torch.from_numpy(np.flatnonzero(bits[r]))].sum(0) + m.b0
            assert got[k].item() == pytest.approx(m.mlp(h[None])[0, 0].item(), rel=1e-5, abs=1e-6)
        assert C.score_fp(m, fp[[4, 1]]) == pytest.approx(got[:2].numpy(), rel=1e-5, abs=1e-6)
        lists = np.array([[0, 1, -1], [2, 3, 5]])
        s = m(*b.batch(np.arange(6))).double()
        want = -np.mean([s[0] - torch.logsumexp(s[[0, 1]], 0), s[2] - torch.logsumexp(s[[2, 3, 5]], 0)])
        assert C.lists_loss(m, b, lists).item() == pytest.approx(float(want), rel=1e-5)
