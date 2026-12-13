from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from casmi.models.inverse.annotate import annotate
from casmi.models.inverse.bag import spectra as sp
from casmi.models.inverse.bag.molecules import annotate_keys, match_keys
from casmi.models.inverse.fragments import match_fragments


def _fake_spectra(n_scans: int, rng: np.random.Generator) -> SimpleNamespace:
    mz = np.zeros((n_scans, sp.PEAKS), np.float32)
    inten = np.zeros((n_scans, sp.PEAKS), np.float32)
    count = rng.integers(5, sp.PEAKS + 1, n_scans)
    for s in range(n_scans):
        mz[s, : count[s]] = np.sort(rng.uniform(50, 500, count[s]))
        inten[s, : count[s]] = rng.uniform(0.001, 1, count[s])
        inten[s, rng.integers(count[s])] = 1.0
    deltas = np.array([[1.00727645, np.nan], [1.00727645, 22.98922], [-1.00727645, np.nan]])
    return SimpleNamespace(mz=mz, inten=inten, count=count.astype(np.int64), precursor=rng.uniform(300, 600, n_scans),
                           neutral=rng.uniform(300, 600, n_scans), adduct=rng.integers(0, 3, n_scans).astype(np.int64),
                           positive=rng.random(n_scans) < 0.7, ce=rng.uniform(10, 40, (n_scans, 3)).astype(np.float32),
                           has_ce=np.ones(n_scans, bool), deltas=deltas)


def _units(multi: bool, seed: int = 0, total: int = 384):
    rng = np.random.default_rng(seed)
    fake = _fake_spectra(60, rng)
    U = 12
    scans = np.full((U, sp.MAX_SCANS), -1, np.int32)
    for u in range(U):
        k = 1 + u % sp.MAX_SCANS
        scans[u, :k] = rng.choice(60, k, replace=False)
    shape = sp.UnitShape(16, 16, 512)
    fields = shape.fields()
    v = {k: np.zeros(s, d) for k, (d, s) in fields.items()}
    info = sp.units(fake, shape, v, scans, rng.uniform(300, 600, U), multi, total)
    return fake, scans, shape, v, info


def _allowed(v, multi):
    seg = v["tok_unit"] if multi else v["tok_scan"]
    return seg[:, None] == seg[None, :]


@pytest.mark.parametrize("multi", [True, False])
def test_units_attend_only_within_their_bag_or_scan(multi):
    _, scans, shape, v, info = _units(multi)
    assert info["fit"].all()
    L = shape.row_len
    allowed = _allowed(v, multi)
    row = np.arange(shape.rows * L) // L
    allowed &= row[:, None] == row[None, :]
    kind = v["tok_kind"]
    real = kind > 0
    unit = v["tok_unit"]
    cross_unit = allowed & real[:, None] & real[None, :] & (unit[:, None] != unit[None, :])
    assert not cross_unit.any()
    if not multi:
        scan = v["tok_scan"]
        assert not (allowed & real[:, None] & real[None, :] & (scan[:, None] != scan[None, :])).any()
        bag = np.flatnonzero(kind == sp.KIND_BAG)
        assert (allowed[bag][:, real].sum(1) == 1).all()


def test_each_scan_keeps_its_own_budget_and_the_bag_total_is_bounded():
    total = 120
    _, scans, shape, v, info = _units(True, seed=3, total=total)
    peaks = v["tok_kind"] == sp.KIND_PEAK
    for u in range(len(scans)):
        n = (scans[u] >= 0).sum()
        cap = min(sp.PEAKS, max(sp.MIN_SCAN_PEAKS, total // n))
        per = np.bincount(v["tok_scan"][peaks & (v["tok_unit"] == u)] - u * sp.MAX_SCANS, minlength=sp.MAX_SCANS)
        assert (per <= cap).all()
        assert per.sum() <= max(total, n * sp.MIN_SCAN_PEAKS)
        assert (per[:n] > 0).all() and (per[n:] == 0).all()


def test_cross_queries_are_the_unit_query_then_its_distinct_most_intense_peaks():
    fake, scans, shape, v, info = _units(True, seed=5)
    for u in range(len(scans)):
        n = info["x_len"][u]
        tok = v["x_tok"][u, :n]
        assert v["tok_kind"][tok[0]] == sp.KIND_BAG
        assert (v["tok_kind"][tok[1:]] == sp.KIND_PEAK).all()
        assert (v["tok_unit"][tok] == u).all()
        mz = info["x_mz"][u, 1:n]
        assert np.allclose(mz, v["tok_mz"][tok[1:]])
        w = v["tok_int"][tok[1:]]
        assert (np.diff(w) <= 1e-7).all()
        assert n - 1 <= sp.CROSS_PEAKS


def test_single_scan_units_query_from_their_scan_token():
    fake, scans, shape, v, info = _units(False, seed=7)
    for u in range(len(scans)):
        first = v["x_tok"][u, 0]
        want = sp.KIND_SCAN if (scans[u] >= 0).sum() == 1 else sp.KIND_BAG
        assert v["tok_kind"][first] == want


def test_per_query_annotation_equals_per_adduct_annotation():
    rng = np.random.default_rng(0)
    formula = np.zeros(16, np.int64)
    formula[[0, 1, 2, 3]] = [12, 18, 2, 4]
    Q = 9
    x_mz = np.zeros((1, Q))
    x_mz[0, 0] = 290.1267
    x_mz[0, 1:] = rng.uniform(60, 290, Q - 1)
    deltas = np.array([[1.00727645, np.nan], [1.00727645, 22.98922]])
    which = rng.integers(0, 2, Q)
    x_delta = np.zeros((1, Q, 2))
    x_delta[0] = deltas[which]
    x_delta[0, 0] = [0.0, np.nan]
    out = np.zeros((1, Q, 36), np.int16)
    annotate_keys(formula[None], np.zeros(1, np.int64), np.zeros(1, np.int64), x_mz, x_delta, np.array([Q]), out)
    for q in range(1, Q):
        ref = np.zeros((1, 36), np.int16)
        annotate(formula, x_mz[0, q:q + 1], x_delta[0, q], ref)
        assert (ref[0] == out[0, q]).all()


def test_per_query_fragment_match_equals_uniform_deltas():
    from casmi.models.inverse.bag.molecules import GRAPH_CACHE, _gather_csr
    from casmi.models.inverse.fragments import molecule_fragments

    off = np.asarray(np.memmap(GRAPH_CACHE / "off.bin", np.int64, "r"))
    data = np.asarray(np.memmap(GRAPH_CACHE / "idx.bin", np.uint8, "r"))
    rows = np.arange(1000, 1020)
    goff, rec, _ = _gather_csr(off, data, data, rows, False)
    frag_off, masses, cuts, masks = molecule_fragments(rec, goff, 2)
    rng = np.random.default_rng(1)
    Q = 12
    mz = rng.uniform(40, 300, (len(rows), Q))
    deltas = np.tile(np.array([1.00727645, np.nan]), (len(rows), 1))
    n = np.full(len(rows), Q)
    pm = np.arange(len(rows))
    a = (np.zeros((len(rows), Q), np.uint8), np.zeros((len(rows), Q, 2), np.uint64), np.zeros((len(rows), Q, 3), np.float32))
    b = tuple(np.zeros_like(x) for x in a)
    match_fragments(frag_off, masses, cuts, masks, pm, pm, mz, n, deltas, *a)
    match_keys(frag_off, masses, cuts, masks, pm, pm, mz, n, np.repeat(deltas[:, None], Q, 1), *b)
    for x, y in zip(a, b, strict=True):
        assert np.array_equal(x, y)


@pytest.fixture(scope="module")
def fit0():
    from casmi.models.inverse.bag.data import Fit

    return Fit(0)


def test_fit_bags_are_out_of_fold(fit0):
    from casmi.pipeline.crossfit import folds

    f = folds.load().sort("mol_id")
    fold, buffer = f["fold"].to_numpy(), f["buffer"].to_numpy()
    mol = fit0.mol_id
    assert (fold[mol] != 0).all()
    assert ((buffer[mol] & 1) == 0).all()
    assert fit0.allowed[mol].all()
    assert fit0.table["mass_ok"].all()


@pytest.mark.parametrize("arm", ["full", "control_b", "no_formula"])
def test_negatives_are_listed_rows_of_the_window_never_the_truth(fit0, arm):
    from casmi.models.inverse.bag.data import WINDOW_PPM, Sampler
    from casmi.models.inverse.bag.train import arm_config

    cfg = arm_config(arm, 0)
    s = Sampler(fit0, cfg.recipe, cfg.shape(), 0)
    c, m = s.cat, s.mols
    rng = np.random.default_rng(0)
    seen_lib = 0
    lib_count = np.diff(np.searchsorted(fit0.lib_mass, np.c_[fit0.true_mass * (1 - 1e-5), fit0.true_mass * (1 + 1e-5)]), axis=1)[:, 0]
    busy = np.flatnonzero(lib_count >= 8)
    for i in np.r_[rng.choice(len(fit0.bag), 300, replace=False), busy[:100]].tolist():
        _, mass = s.view(i, rng)
        ids, logw = s.candidates(i, mass, rng)
        neg = ids[1:][ids[1:] >= 0]
        assert (neg < m.mol0).all()
        lib = neg[neg >= c.n + c.x] - c.n - c.x
        cat = neg[neg < c.n + c.x]
        assert (np.abs(m.mass(cat) - mass) <= mass * WINDOW_PPM * 1e-6 * (1 + 1e-9)).all()
        assert (np.abs(fit0.lib_mass[lib] - mass) <= mass * WINDOW_PPM * 1e-6 * (1 + 1e-9)).all()
        assert fit0.allowed[fit0.lib_mol[lib]].all()
        assert ((fit0.lib_hide[lib] >> fit0.fold[i]) & 1 == 0).all()
        assert fit0.mol_id[i] not in fit0.lib_mol[lib].tolist()
        seen_lib += len(lib)
        store = cat[cat < c.n]
        assert (np.asarray(c.ident[np.sort(store)]) == np.sort(store)).all()
        assert c.ext_ok[cat[cat >= c.n] - c.n].all()
        truth = int(fit0.truth_row[i])
        assert truth not in neg.tolist()
        if 0 <= truth < c.n:
            assert int(c.ident[truth]) not in neg.tolist()
        drawn = ids[1 + len(lib):][ids[1 + len(lib):] >= 0]
        same = (m.formula(drawn) == m.formula(ids[:1])).all(1)
        assert (np.diff(same.astype(int)) <= 0).all()
        assert logw[0] == 0 and (logw[1:1 + len(lib)] == 0).all() and (logw[1:len(neg) + 1] >= 0).all()
        assert len(neg) <= cfg.recipe.same + cfg.recipe.other
        lib_same = (m.formula(c.n + c.x + lib) == m.formula(ids[:1])).all(1)
        assert lib_same.sum() <= cfg.recipe.same and (~lib_same).sum() <= cfg.recipe.other
    assert seen_lib > 0


def test_judged_list_mask_is_the_contract_seen():
    import torch

    from casmi.models.inverse.bag.evaluate import list_mask
    from casmi.pipeline.crossfit import folds, lists, roster

    f = folds.load().sort("mol_id")
    library = folds.fit_mask(f["fold"].to_numpy(), f["buffer"].to_numpy(), (0,))
    L = lists.Lists(library=library)
    t = roster.judged(L.table).filter(pl.col("fold") == 0)
    rng = np.random.default_rng(0)
    bags = np.sort(rng.choice(t["bag"].to_numpy(), 24, replace=False))
    scans, mass = L.view(bags, None)
    idx = L.plan(bags, mass, 8, 60_000)[0]
    b = L.batch(bags[idx], scans[idx], mass[idx], fit=False)
    got = list_mask(b, torch.arange(len(b.rows))).numpy()
    assert np.array_equal(got, b.seen())
    absent = L.table["absent"].to_numpy()[b.bag]
    assert (b.target[absent] == -1).all()


def _structure_featurizer(monkeypatch):
    """The discovery featurizer, compiled afresh (its numba cache is keyed to an importable module)."""
    import sys
    from pathlib import Path
    from types import ModuleType

    stub = ModuleType("scripts.discovery.panel_spectra")
    stub.TrainingBatch = object
    monkeypatch.setitem(sys.modules, "scripts.discovery.panel_spectra", stub)
    path = Path(__file__).parents[2] / "scripts/discovery/refit/refit_spectra_features.py"
    module = ModuleType("refit_spectra_features")
    exec(compile(path.read_text().replace("cache=True", "cache=False"), str(path), "exec"), module.__dict__)
    return module


def test_sparse_features_equal_the_structure_featurizer(monkeypatch):
    from casmi.models.inverse.bag import sparse

    ref = _structure_featurizer(monkeypatch)

    rng = np.random.default_rng(11)
    fake = _fake_spectra(40, rng)
    fake.names = ["[M+H]+", "[M+Na]+", "[M-H]-"]
    fake.ce[rng.random(40) < 0.2] = 0
    fake.has_ce = fake.ce[:, 1] > 0
    scans = np.full((6, sp.MAX_SCANS), -1, np.int32)
    for u in range(6):
        scans[u, : 1 + u] = rng.choice(40, 1 + u, replace=False)
    v = {k: np.zeros(s, d) for k, (d, s) in sparse.fields(8).items()}
    sparse.fill(fake, v, scans)
    ions = sparse.ions(tuple(fake.names))
    for u in range(6):
        rows = scans[u][scans[u] >= 0]
        counts = fake.count[rows]
        peak_off = np.r_[0, np.cumsum(counts)]
        mz = np.concatenate([fake.mz[r, : fake.count[r]] for r in rows]).astype(np.float64)
        inten = np.concatenate([fake.inten[r, : fake.count[r]] for r in rows]).astype(np.float64)
        ce = np.where(fake.has_ce[rows], fake.ce[rows, 1], 0.0)[:, None]
        ptr, idx, val = ref._encode(np.array([0, len(rows)]), peak_off, mz, inten, fake.precursor[rows],
                                    fake.adduct[rows], ce, ions)
        live = v["sp_idx"][u] < sparse.WIDTH
        got = dict(zip(v["sp_idx"][u][live].tolist(), v["sp_val"][u][live].tolist(), strict=True))
        want = dict(zip(idx.tolist(), val.tolist(), strict=True))
        assert got.keys() == want.keys()
        assert np.allclose([got[k] for k in want], list(want.values()), rtol=1e-5, atol=1e-7)
        assert (v["sp_val"][u][~live] == 0).all()
    assert v["u_valid"][:6].all() and not v["u_valid"][6:].any()


def test_list_pack_holds_the_cached_molecules():
    from casmi.models.inverse.bag import listpack
    from casmi.models.inverse.bag.molecules import Molecules

    if not listpack.path(0).exists():
        pytest.skip("fold 0 list pack not built")
    pack = listpack.ListPack(0)
    rng = np.random.default_rng(3)
    ids = np.sort(rng.choice(pack.ids, 3000, replace=False))
    cache, packed = Molecules(), Molecules()
    packed.use_pack(pack)
    for a, b in zip(cache.fingerprints(ids), packed.fingerprints(ids), strict=True):
        assert np.array_equal(a, b)
    for a, b in zip(cache.graphs(ids), packed.graphs(ids), strict=True):
        assert np.array_equal(a, b)
    assert np.array_equal(cache.morgan(ids), packed.morgan(ids))
