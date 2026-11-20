import numpy as np
import polars as pl
from rdkit import Chem

from casmi.studies.assembly_attach import (
    EMPTY_BAG,
    H_MASS,
    PROTON,
    _eval_task,
    bag_arrays,
    piece_sides,
    rank_cuts,
)


def _i(*x):
    return np.array(x, np.int64)


def test_piece_sides_splits_in_two_or_refuses():
    mass = np.array([1.0, 2.0, 3.0, 4.0])
    # a path 0-1-2-3: cutting the middle edge leaves {0, 1} and {2, 3}; two edges leave three parts
    part, ok, side = piece_sides(4, _i(0, 1, 2), _i(1, 2, 3), _i(1, 0), _i(-1, 2), mass)
    assert ok.tolist() == [True, False]
    assert part[0].tolist() == [0, 0, 1, 1] and side[0].tolist() == [3.0, 7.0]
    # a 4-ring: one edge does not disconnect it, two opposite edges do
    part, ok, side = piece_sides(4, _i(0, 1, 2, 3), _i(1, 2, 3, 0), _i(0, 0), _i(-1, 2), mass)
    assert ok.tolist() == [False, True]
    assert part[1].tolist() == [0, 1, 1, 0] and side[1].tolist() == [5.0, 5.0]


def test_bag_arrays_keeps_the_most_intense_peaks_sorted_and_normalised():
    mz = np.arange(100, 0, -1, dtype=np.float32)
    inten = np.arange(100, dtype=np.float32)  # the most intense are the lowest m/z
    off, m, w, sign = bag_arrays([(mz, inten, -1)])
    assert off.tolist() == [0, 64] and sign.tolist() == [-1.0]
    assert (np.diff(m) > 0).all() and m[0] == 1 and m[-1] == 64
    assert np.isclose(w.sum(), 1.0) and w[0] == w.max()
    assert bag_arrays([])[0].tolist() == [0]


def _cleavage_spectrum(smiles: str) -> tuple:
    """[M+H]+ ions of both sides of every acyclic single bond of the molecule, as drawn (H counts kept)."""
    pt = Chem.GetPeriodicTable()
    mol = Chem.MolFromSmiles(smiles)
    mass = np.array([pt.GetMostCommonIsotopeMass(a.GetAtomicNum()) + a.GetTotalNumHs() * H_MASS for a in mol.GetAtoms()])
    ions = []
    for b in mol.GetBonds():
        if b.IsInRing() or b.GetBondTypeAsDouble() != 1:
            continue
        em = Chem.RWMol(mol)
        em.RemoveBond(b.GetBeginAtomIdx(), b.GetEndAtomIdx())
        for frag in Chem.GetMolFrags(em):
            ions.append(mass[list(frag)].sum() + PROTON)
    ions = np.unique(np.round(ions, 6))
    return bag_arrays([(ions.astype(np.float32), np.ones(len(ions), np.float32), 1)])


def test_true_attachment_explains_its_own_cleavages_best():
    """An isobutyl butanoate's spectrum holding exactly its single-bond cleavage ions: of every way to join the
    acyl and the alcohol pieces, the true one matches the most weight with the partner attached, and the truth's
    class pair is among the joins."""
    smiles = "CCCC(=O)OCC(C)C"
    mol = Chem.MolFromSmiles(smiles)
    ester = next(b.GetIdx() for b in mol.GetBonds() if not b.IsInRing() and b.GetBondTypeAsDouble() == 1
                 and {b.GetBeginAtom().GetSymbol(), b.GetEndAtom().GetSymbol()} == {"C", "O"}
                 and any(n.GetSymbol() == "O" and mol.GetBondBetweenAtoms(n.GetIdx(), x.GetIdx()).GetBondTypeAsDouble() == 2
                         for x in (b.GetBeginAtom(), b.GetEndAtom()) for n in x.GetNeighbors()))
    pairs, sites, info = _eval_task((0, smiles, [ester], _cleavage_spectrum(smiles), EMPTY_BAG))
    s = pl.DataFrame(sites, schema=["t", "b1", "side", "r", "n", "h0", "h1", "ty", "true",
                                    *[f"f{i}" for i in range(6)], *[f"s{i}" for i in range(6)]], orient="row")
    assert s.group_by("side").agg(pl.col("true").sum())["true"].to_list() == [1, 1]
    for side in (0, 1):
        x = s.filter(pl.col("side") == side)
        assert x.filter("true")["f0"][0] == x["f0"].max() > 0, x  # with the partner, no H shift
        assert (x.filter(~pl.col("true"))["f0"] < x["f0"].max()).all()
    assert (s["s0"] == 0).all()  # an empty swap bag matches nothing
    j = pl.DataFrame(pairs, schema=["t", "b1", "ra", "rb", "na", "nb", "key", "true", "smiles"], orient="row")
    assert j.filter("true")["key"][0] == info["truth"]
    assert all(Chem.MolFromSmiles(x) is not None for x in j["smiles"].drop_nulls())


def test_rank_cuts_sums_a_keys_pairs_and_ranks_ties_at_their_mean():
    j = pl.DataFrame({"panel": ["z"] * 4 + ["z"] * 2, "t": [0] * 4 + [1] * 2, "b1": [5] * 4 + [7] * 2,
                      "key": ["A", "B", "B", "C", "X", "Y"], "truth_key": ["B"] * 4 + ["X"] * 2,
                      "score": [np.log(3.0), np.log(1.0), np.log(1.0), 0.0, 0.0, 0.0]})
    r = rank_cuts(j).sort("t")
    # cut 0: A weighs 3, B 2 (two pairs), C 1: the truth B is second
    assert r["n_keys"].to_list() == [3, 2] and r["has_truth"].all()
    assert np.isclose(r["rr"][0], 1 / 2) and np.isclose(r["logp"][0], np.log(2 / 6))
    # cut 1: X and Y tie: expected rank 1.5
    assert np.isclose(r["rr"][1], 1 / 1.5) and np.isclose(r["logp"][1], np.log(1 / 2))


def test_head_learns_a_feature_that_marks_the_true_site_and_keeps_rows_aligned():
    """Site rows given out of order: the features must stay with their rows through `_tensors`' sort, and a head
    whose feature marks the true site must beat the spectrum-free fit on held-out examples."""
    import torch

    from casmi.studies import assembly_ceiling as ac
    from casmi.studies.assembly_attach import Head, _tensors

    rng = np.random.default_rng(0)
    rows = []
    for ex in range(400):
        for side in (0, 1):
            k = int(rng.integers(2, 6))
            true = int(rng.integers(0, k))
            for r in range(k):
                f = [1.0 if r == true else 0.0] + [float(rng.random())] + [0.0] * 4
                rows.append((ex * 1000, side, r, 1, int(rng.integers(0, 50)), int(rng.integers(0, 50)), 0, r == true, *f))
    d = pl.DataFrame(rows, schema=["ex", "side", "r", "n", "h0", "h1", "ty", "true", *[f"f{i}" for i in range(6)]],
                     orient="row").sample(fraction=1.0, shuffle=True, seed=1)
    cols = [f"f{i}" for i in range(6)]
    x, f, mu, sd = _tensors(d, cols)
    marked = (f[:, 0] > 0).numpy()
    assert np.array_equal(marked, x["true"].numpy())  # the marker feature sits on the true rows after sorting
    nll = {}
    for spectral in (False, True):
        p = Head.build(spectral)
        params = [p["U"], p["V"], p["W"]] + (list(p["g"].parameters()) if spectral else [])
        opt = torch.optim.Adam(params, lr=0.05)
        for _ in range(150):
            opt.zero_grad()
            loss = ac.pair_nll(Head.site_scores(p, x, f), p["W"], x)
            loss.backward()
            opt.step()
        nll[spectral] = float(loss)
    assert nll[True] < 0.2 < nll[False]


def test_boot_weights_truths_by_cut_count_and_resamples_whole_truths():
    from casmi.studies.assembly_attach import Boot

    # truth 0 has three cuts at RR 1, truth 1 one cut at RR 0: the cut-weighted mean is 3/4, not the truth mean 1/2
    x = pl.DataFrame({"t": [0, 0, 0, 1], "rr_A": [1.0, 1.0, 1.0, 0.0], "rr_B": [0.0] * 4})
    r = Boot(x, ["A", "B"], np.random.default_rng(0), n=500).ci(lambda m: m["A"] - np.maximum(m["B"], 0.0))
    assert np.isclose(r["d"], 0.75)
    # a resample holds whole truths, so its mean is 0, 3/4 or 1 (never 1/2 or 2/3, which split truth 0)
    assert r["ci90"][0] >= 0.0 and r["ci90"][1] <= 1.0
    b = Boot(x, ["A"], np.random.default_rng(1), n=500)
    means = b.s["A"][b.idx].sum(1) / b.n[b.idx].sum(1)
    assert set(np.round(means, 6)) <= {0.0, 0.75, 1.0}
