"""Reference reader (casmi.libmatch): alignment channels, draws, batch masking, model invariances, sub-lists."""

import numpy as np
import polars as pl
import torch

from casmi.libmatch.control import _take
from casmi.libmatch.lists import Lists, _mass_neighbours, _subset_copy
from casmi.libmatch.model import PROTON, Peaks, Reader, align, query_features
from casmi.libmatch.pairs import draw_refs
from casmi.libmatch.train import DeviceLists, plan_batches

P = 4


def peaks(spectra, mode, prec, adduct=None):
    n = len(spectra)
    mz = torch.zeros(n, P)
    it = torch.zeros(n, P, dtype=torch.float16)
    for i, sp in enumerate(spectra):
        for j, (m, x) in enumerate(sp):
            mz[i, j], it[i, j] = m, x
    z = torch.zeros(n, dtype=torch.long)
    return Peaks(mz=mz, inten=it, mode=torch.tensor(mode), adduct=torch.tensor(adduct or [0] * n), domain=z,
                 precursor=torch.tensor(prec, dtype=torch.float32), ce_unit=torch.ones(n, dtype=torch.long),
                 ce=torch.full((n,), 20.0), accurate=torch.ones(n), n=torch.full((n,), 3.0))


def test_align_channels():
    q = [(100.0, 1.0), (150.0, 0.5), (300.0, 0.2)]
    pk = peaks([q,
                [(100.004, 0.8), (150.2, 0.6), (250.0, 1.0)],              # fine hit at 100, coarse at 150
                [(100.0 - 2 * PROTON, 1.0), (150.0 - 2 * PROTON, 0.4)],     # negative-mode twin
                [(122.0, 0.9), (172.0, 0.3)]],                              # +22 precursor shift (Na adduct)
               mode=[0, 0, 1, 0], prec=[300.0, 300.0, 300.0 - 2 * PROTON, 322.0])
    cell, pair, _ = align(pk, torch.tensor([0]), torch.tensor([[[1], [2], [3]]]))
    d_f, d_c, _, s_f, _ = cell[0, :, 0].unbind(-1)
    assert abs(d_f[0, 0].item() - 0.8) < 1e-3 and d_f[0, 1:3].tolist() == [0.0, 0.0]
    assert abs(d_c[0, 1].item() - 0.6) < 1e-3
    assert d_f[1, 0] > 0.99 and d_f[1, 1] > 0.39            # polarity shift aligns
    assert d_f[2].max() == 0 and s_f[2, 0] > 0.89 and s_f[2, 1] > 0.29  # precursor shift aligns
    assert pair[0, 1, 0, 5] == 0 and pair[0, 0, 0, 5] == 1  # same-mode flag


def test_padding_candidates_zeroed():
    pk = peaks([[(100.0, 1.0)], [(100.0, 1.0)]], mode=[0, 0], prec=[200.0, 200.0])
    cell, pair, _ = align(pk, torch.tensor([0]), torch.tensor([[[1], [-1]]]))
    assert cell[0, 1].abs().sum() == 0 and pair[0, 1].abs().sum() == 0 and cell[0, 0, 0, 0, 0] == 1


def test_reader_masks_and_duplicate_invariance():
    torch.manual_seed(0)
    pk = peaks([[(100.0, 1.0), (120.0, 0.5)], [(100.0, 1.0)], [(120.0, 1.0)], [(90.0, 1.0)]],
               mode=[0, 0, 0, 0], prec=[200.0] * 4)
    m = Reader(d=16, blocks=1, heads=2).eval()
    q = torch.tensor([0])

    def run(r_row, mask):
        cell, pair, cats = align(pk, q, r_row)
        return m(cell, pair, cats, query_features(pk, q), mask, torch.tensor([0]), torch.tensor([0]), 1, 1)

    a = run(torch.tensor([[[1, 1], [2, 3], [-1, -1]]]), torch.tensor([[True, True, False]]))
    b = run(torch.tensor([[[1, 1], [2, 3], [3, 3]]]), torch.tensor([[True, True, False]]))
    assert torch.isinf(a[0, 3]) and torch.allclose(a[0, :3], b[0, :3], atol=1e-5)   # masked row ignored
    c = run(torch.tensor([[[1, 1], [2, 3]]]), torch.tensor([[True, True]]))
    d = run(torch.tensor([[[1, 1], [3, 2]]]), torch.tensor([[True, True]]))
    assert torch.allclose(c, d, atol=1e-5)                                           # reference order
    e = run(torch.tensor([[[1, 1, 1, 1], [2, 3, 2, 3]]]), torch.tensor([[True, True]]))
    assert torch.allclose(c, e, atol=1e-5)                                           # duplication / k


def lists_fixture():
    # list 0: 2 scans, 2 candidates (truth 1); list 1: 1 scan, 1 candidate, no truth; list 2: 3 scans, 3 candidates
    return Lists(q_off=np.array([0, 2, 3, 6]), q_rows=np.array([10, 11, 12, 13, 14, 15], np.int32),
                 c_off=np.array([0, 2, 3, 6]), c_key=np.array([5, 6, 7, 8, 9, 4], np.int32),
                 r_off=np.array([0, 1, 4, 5, 6, 8, 10]), r_rows=np.arange(100, 110, dtype=np.int32),
                 label=np.array([1, -1, 0]), meta=pl.DataFrame({"list_id": [0, 1, 2]}))


def test_batch_twin_and_draws():
    L = lists_fixture()
    dl = DeviceLists(L, torch.device("cpu"))
    g = torch.Generator().manual_seed(0)
    q_row, r_row, mask, ul, up, target = dl.batch(np.array([0, 1, 2]), np.array([True, False, False]), 2, 3, 4, g)
    assert target.tolist() == [0, 0, 1]
    assert ul.tolist() == [0, 0, 1, 2, 2] and up.tolist() == [0, 1, 0, 0, 1]
    assert set(q_row[:2].tolist()) == {10, 11} and q_row[2] == 12 and set(q_row[3:].tolist()) <= {13, 14, 15}
    assert mask[0].tolist() == [True, False, False, False]                 # twin masks the truth
    assert sorted(r_row[0, 0].tolist()) == [100, 100, 100]                  # one reference, cycled
    assert sorted(r_row[3, 1].tolist()) == [106, 106, 107] or sorted(r_row[3, 1].tolist()) == [106, 107, 107]
    assert (r_row[0, 2:] == -1).all()


def test_plan_covers_every_list_once():
    n_c = np.array([1, 3, 30, 2, 70, 5])
    batches = plan_batches(np.arange(6), np.zeros(6, bool), n_c, np.random.default_rng(0), train=True)
    got = np.concatenate([b[0] for b in batches])
    assert sorted(got.tolist()) == list(range(6))
    for ids, _, s, k, c_pad in batches:
        assert (n_c[ids] <= c_pad).all()


def test_draw_refs_distinct_then_cycled():
    d = draw_refs(np.array([0, 1, 5]), 4, np.random.default_rng(0))
    assert (d[0] == 0).all() and sorted(d[1].tolist()) == sorted(set(d[1].tolist())) and set(d[1]) <= {1, 2, 3, 4}


def test_take_and_subset_copy_and_neighbours():
    L = lists_fixture()
    S = _take(L, np.array([2, 0]))
    assert S.q_rows.tolist() == [13, 14, 15, 10, 11] and S.r_rows.tolist() == [105, 106, 107, 108, 109, 100, 101, 102, 103]
    assert S.label.tolist() == [0, 1]
    a = np.arange(100.0, 108.0)
    assert _subset_copy(a, np.sort(np.concatenate([a + 0.0004, [50.0]])), 1e-3)
    assert not _subset_copy(a[:7], a[:7], 1e-3)
    nb = _mass_neighbours(pl.DataFrame({"formula": ["A", "B", "C", "D"], "mass": [100.0, 100.01, 101.0078, 105.0]}))
    pairs = set(zip(nb["formula"], nb["other"]))
    assert ("A", "B") in pairs and ("A", "C") in pairs and ("B", "C") in pairs and not any("D" in p for p in pairs)


def test_llr_recovers_gaussian_ratio_per_condition():
    """Truth scores N(mu_c, 1), non-truth N(0, 1): the true LLR is mu_c * s - mu_c^2 / 2, whatever the base rate."""
    import numpy as np
    import polars as pl

    from casmi.libmatch.calib import LLR, cells

    rng = np.random.default_rng(0)
    rows = []
    for same, mu, n_pos, n_neg in ((0, 2.0, 3000, 20000), (1, 0.5, 300, 20000)):
        s = np.concatenate([rng.normal(mu, 1, n_pos), rng.normal(0, 1, n_neg)])
        rows.append(pl.DataFrame({"reader": s, "truth": np.arange(len(s)) < n_pos, "n_same": float(same), "tier": 3.0,
                                  "ce5": 0.0, "n_ref": 10.0, "source": "a"}))
    f = cells(pl.concat(rows))
    m = LLR("reader", C=100.0).fit(f)
    grid = cells(pl.DataFrame({"reader": [-1.0, 0.0, 1.0, 2.0] * 2, "n_same": [0.0] * 4 + [1.0] * 4, "tier": 3.0,
                               "ce5": 0.0, "n_ref": 10.0}))
    got = m(grid)
    mu = np.array([2.0] * 4 + [0.5] * 4)
    want = mu * grid["reader"].to_numpy() - mu ** 2 / 2
    assert np.abs(got - want).max() < 0.35, (got, want)
