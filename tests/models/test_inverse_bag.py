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
        assert logw[0] == 0 and (logw[1:len(neg) + 1] >= 0).all()
        assert len(neg) <= cfg.recipe.same + cfg.recipe.other
        lib_same = (m.formula(c.n + c.x + lib) == m.formula(ids[:1])).all(1)
        assert lib_same.sum() <= cfg.recipe.same and (~lib_same).sum() <= cfg.recipe.other
    assert seen_lib > 0


def test_judged_list_mask_is_the_contract_seen():
    import torch

    from casmi.models.inverse.bag.evaluate import list_mask
    from casmi.pipeline.crossfit import folds, lists, roster

    f = folds.load().sort("mol_id")
    fit_mask = folds.fit_mask(f["fold"].to_numpy(), f["buffer"].to_numpy(), (0,))
    table = roster.load()
    fit_bags = np.flatnonzero(fit_mask[table["mol_id"].to_numpy()])
    L = lists.Lists(lists.instrument_ppm(table, fit_bags), table)
    t = roster.judged(L.table.filter(pl.Series(L.usable))).filter(pl.col("fold") == 0)
    rng = np.random.default_rng(0)
    bags = np.sort(rng.choice(t["bag"].to_numpy(), 24, replace=False))
    scans, mass = L.view(bags, None)
    idx = L.plan(bags, mass, 8, 60_000)[0]
    b = L.batch(bags[idx], scans[idx], mass[idx])
    got = list_mask(b, torch.arange(len(b.rows))).numpy()
    assert np.array_equal(got, b.seen())
    absent = L.table["absent"].to_numpy()[b.bag]
    assert (b.target[absent] == -1).all()


def test_sparse_features_invariants():
    from casmi.models.inverse.bag import sparse

    rng = np.random.default_rng(11)
    fake = _fake_spectra(40, rng)
    fake.names = ["[M+H]+", "[M+Na]+", "[M-H]-"]
    fake.ce[rng.random(40) < 0.2] = 0
    fake.has_ce = fake.ce[:, 1] > 0
    scans = np.full((6, sp.MAX_SCANS), -1, np.int32)
    for u in range(6):
        scans[u, : 1 + u] = rng.choice(40, 1 + u, replace=False)
    v = {k: np.zeros(s, d) for k, (d, s) in sparse.fields(8).items()}
    info = sparse.fill(fake, v, scans)
    assert info["fit"].all()
    for u in range(6):
        live = v["sp_idx"][u] < sparse.WIDTH
        assert live.any()
        assert (v["sp_val"][u][live] > 0).all()
        assert (v["sp_val"][u][~live] == 0).all()
        assert np.isclose(np.linalg.norm(v["sp_val"][u][live]), 1.0, atol=1e-5)
        assert len(np.unique(v["sp_idx"][u][live])) == int(live.sum())
    assert v["u_valid"][:6].all() and not v["u_valid"][6:].any()


def test_list_pack_holds_the_cached_molecules():
    from casmi.models.inverse.bag import listpack
    from casmi.models.inverse.bag.molecules import Molecules

    if not listpack.is_current(0):
        pytest.skip("fold 0 list pack not built for active generation")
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


def test_bag_level_floor_and_ce_augmentation():
    rng = np.random.default_rng(17)
    fake = _fake_spectra(60, rng)
    fake.has_ce[:10] = False
    fake.ce[:10] = 0.0
    U = 24
    scans = np.full((U, sp.MAX_SCANS), -1, np.int32)
    for u in range(U):
        scans[u, :4] = rng.choice(np.arange(10, 60), 4, replace=False)
    caps = sp.caps_of(scans, 384)
    _, floors = sp.augment(scans, caps, np.random.default_rng(1), 0.5, 0.5)
    for u in range(U):
        assert np.all(floors[u] == floors[u, 0])
    assert (floors[:, 0] > 0).any() and (floors[:, 0] == 0).any()

    shape = sp.UnitShape(U, 24, 512)
    v = {k: np.zeros(s, d) for k, (d, s) in shape.fields().items()}
    sp.units(fake, shape, v, scans, rng.uniform(300, 600, U), True, 384, np.random.default_rng(2),
             p_top=0.0, p_floor=0.0, p_ce_drop=0.5, ce_jitter=2.0)
    sc_ce = v["sc_ce"].reshape(U, sp.MAX_SCANS, 4)
    dropped = (sc_ce[:, :4, 3] == 0).all(1)
    kept = (sc_ce[:, :4, 3] == 1).all(1)
    assert (dropped | kept).all()
    assert dropped.any() and kept.any()
    assert (sc_ce[dropped] == 0).all()
    assert (sc_ce[kept, :4, :3] >= 1.0).all()


def test_np2_balance_covers_halves_cleanly():
    from casmi.models.inverse.bag.train import _epoch_indices, _steps_per_epoch

    fit = SimpleNamespace(
        bag=np.arange(100),
        natural=np.r_[np.ones(20, bool), np.zeros(80, bool)],
        synth=np.r_[np.zeros(90, bool), np.ones(10, bool)],
        timstof=np.r_[np.zeros(40, bool), np.ones(50, bool), np.zeros(10, bool)],
    )
    assert _steps_per_epoch(fit, "np2", 10) == (40 + 20 + 30) // 10
    rng = np.random.default_rng(0)
    half_perm: list[np.ndarray] = []
    ep0 = _epoch_indices(fit, "np2", 0, rng, half_perm)
    ep1 = _epoch_indices(fit, "np2", 1, rng, half_perm)
    c0 = np.bincount(ep0, minlength=100)
    c1 = np.bincount(ep1, minlength=100)
    assert (c0[:20] == 2).all() and (c1[:20] == 2).all()
    assert (c0[20:40] == 1).all() and (c1[20:40] == 1).all()
    assert ((c0[40:] + c1[40:]) == 1).all()


@pytest.mark.parametrize("multi", [True, False])
def test_bag_model_decouples_bit_query_from_bit_prior(multi):
    import torch

    from casmi.models.inverse.bag.model import BagConfig, BagModel

    _, _, shape, v, _ = _units(multi, seed=19)
    cfg = BagConfig(d_model=32, n_layers=1, n_heads=2, ffn_mult=2, d_embed=16, n_fourier=8,
                    multi=multi, mol_hidden=32, graph_d=16, graph_layers=1, graph_heads=2, cross_layers=0)
    model = BagModel(cfg).eval()
    with torch.no_grad():
        model.bit_prior.copy_(torch.linspace(-6.0, -1.0, model.bit_prior.numel()))
        tv = {k: torch.from_numpy(a) for k, a in v.items()}
        u, _ = model.units(tv)
    assert "bit_query" in u and "bits" in u
    assert torch.allclose(u["bits"] - u["bit_query"], model.bit_prior[None], atol=1e-5)


def test_fill_molecules_skips_fp_rejected_in_graph_packing():
    from casmi.core.molgraph import encode
    from casmi.models.inverse.bag.batch import Shape, fill_molecules

    small = encode("CCCCCC")
    large = encode("C" * 75)
    recs = [small, small, large, large]

    class _FakeMols:
        def fingerprints(self, ids):
            lens = np.array([10, 10, 10, 10], np.int64)
            off = np.r_[0, np.cumsum(lens)]
            idx = np.tile(np.arange(10, dtype=np.uint16), 4)
            val = np.ones(40, np.uint8)
            return off, idx, val

        def graphs(self, ids):
            parts = [np.asarray(recs[i], np.uint8) for i in ids]
            off = np.r_[0, np.cumsum([len(p) for p in parts])].astype(np.int64)
            return np.concatenate(parts), off

        def morgan(self, ids):
            return np.zeros((len(ids), 32), np.uint64)

    sh = Shape(sp.UnitShape(1, 1, 8), 5, 25, 2, 0, 0, False)
    buf = sh.empty()
    v = sh.views(buf)
    ok, _ = fill_molecules(v, _FakeMols(), np.arange(4, dtype=np.int64), np.arange(4, dtype=np.int64))
    assert ok.tolist() == [True, True, False, False]


def test_hard_isomer_mining_ranks_tanimoto_and_excludes_self():
    from casmi.models.inverse.bag.hard import _mine_group, _popcounts

    q_fp = np.zeros((1, 32), np.uint64)
    q_fp[0, 0] = np.uint64(0b1111)
    c_fps = np.zeros((5, 32), np.uint64)
    c_fps[0, 0] = np.uint64(0b1111)
    c_fps[1, 0] = np.uint64(0b1111)
    c_fps[2, 0] = np.uint64(0b1110)
    c_fps[3, 0] = np.uint64(0b1000)
    c_fps[4, 0] = np.uint64(0b1100)
    c_rows = np.array([10, 11, 12, 13, 14], np.int64)
    out = np.full((1, 4), -1, np.int64)
    _mine_group(q_fp, _popcounts(q_fp), np.array([10], np.int64), np.array([11], np.int64),
                c_fps, _popcounts(c_fps), c_rows, out, 4)
    assert out[0].tolist() == [12, 14, 13, -1]


def test_hard_arm_config_and_decoupled_cross_loss():
    from casmi.models.inverse.bag.train import arm_config

    cfg = arm_config("hard", 0)
    assert cfg.recipe.hard == 8 and cfg.recipe.same == 4 and cfg.recipe.other == 3
    assert cfg.recipe.cands == 16
    assert cfg.model.attn_dropout == 0.0
    assert cfg.cross_only_weight == 0.25 and cfg.cross_unweighted is True and cfg.inbatch_weight == 0.25


def test_hard_sampler_unbiased_logw_and_lib_reservation():
    from casmi.models.inverse.bag.data import Fit, Sampler
    from casmi.models.inverse.bag.train import arm_config

    cfg = arm_config("hard", 0)
    fit = Fit(0)
    s = Sampler(fit, cfg.recipe, cfg.shape(), 0)
    rng = np.random.default_rng(11)
    for i in range(100):
        _, mass = s.view(i, rng)
        ids, logw = s.candidates(i, mass, rng)
        live = ids[ids >= 0]
        assert len(np.unique(live)) == len(live)
        assert np.all(np.isfinite(logw))
        assert (logw >= 0).all()


def test_v3_use_ret_false_laplace_formula_and_bit_scale_clamp():
    import torch

    from casmi.models.inverse.bag.batch import Shape
    from casmi.models.inverse.bag.model import BagConfig, BagModel
    from casmi.models.inverse.bag.train import TrainConfig, arm_config, objective

    cfg_v3 = arm_config("v3", 0)
    assert cfg_v3.model.use_ret is False
    assert cfg_v3.model.formula_laplace is True
    assert cfg_v3.model.bit_scale_max == 100.0
    assert cfg_v3.model.bit_dropout == 0.1
    assert cfg_v3.model.cross_layers == 4 and cfg_v3.model.fragment_cuts == 3

    mcfg = BagConfig(
        d_model=32, n_layers=1, n_heads=2, ffn_mult=2, d_embed=16, n_fourier=8,
        mol_hidden=32, graph_d=16, graph_layers=1, graph_heads=2,
        cross_layers=1, cross_heads=2, cross_tokens=32, fragment_cuts=2,
        use_ret=False, formula_laplace=True, bit_scale_max=100.0, bit_dropout=0.1,
    )
    model = BagModel(mcfg)
    assert model.out is None and model.log_scale is None
    assert model.formula_w().item() > 0
    with torch.no_grad():
        model.log_bit_scale.fill_(10.0)
        assert 99.9 < model.bit_scale().item() <= 100.0
        model.log_bit_scale.fill_(3.7)
        model.formula_weight.fill_(-50.0)
        assert model.formula_w().item() >= 0.0
        model.formula_weight.fill_(-2.25)

    tcfg = TrainConfig(arm="v3", held=0, model=mcfg, units=4, rows=4, row_len=64, entries=128, graph_rows=8)
    tcfg.recipe.same = 1
    tcfg.recipe.other = 1
    sh = Shape(sp.UnitShape(4, 4, 64), 13, 128, 8, 12, 3, True, False)
    buf = sh.empty()
    v = sh.views(buf)
    v["u_valid"][:] = True
    v["u_tok"][:] = [0, 16, 32, 48]
    v["sc_valid"][:4] = True
    v["cand_valid"][:, :] = True
    v["cand_formula"][:, :, 0] = 10
    v["words"][:12, 0] = 7
    v["pair_unit"][:] = np.repeat(np.arange(4), 3)
    v["pair_mol"][:] = np.arange(12)
    v["x_len"][:] = 4
    v["g_len"][:12] = 4
    v["g_kind"][:48] = 1
    tv = {k: torch.from_numpy(a) for k, a in v.items()}
    loss, stats = objective(model, tcfg, tv)
    assert torch.isfinite(loss)
    loss.backward()
    missing = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert missing == [], f"unused params: {missing}"
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad)


def test_match_keys_core_computes_exact_intersection():
    from casmi.models.inverse.bag.molecules import match_keys_core
    from casmi.models.inverse.fragments import N_FRAGMENT_STATS

    frag_off = np.array([0, 3], np.int64)
    masses = np.array([100.0, 100.0, 200.0], np.float64)
    cuts = np.array([1, 1, 0], np.uint8)
    masks = np.array([[0b00111, 0], [0b01110, 0], [0b11111, 0]], np.uint64)
    pair_mol = np.array([0], np.int64)
    pair_unit = np.array([0], np.int64)
    x_mz = np.array([[200.0, 100.0, 150.0]], np.float64)
    x_len = np.array([3], np.int64)
    x_delta = np.array([[[0.0, np.nan], [0.0, np.nan], [0.0, np.nan]]], np.float64)
    code = np.zeros((1, 3), np.uint8)
    mask = np.zeros((1, 3, 2), np.uint64)
    core = np.zeros((1, 3, 2), np.uint64)
    stat = np.zeros((1, 3, N_FRAGMENT_STATS), np.float32)
    match_keys_core(frag_off, masses, cuts, masks, pair_mol, pair_unit, x_mz, x_len, x_delta, code, mask, core, stat)
    assert int(mask[0, 0, 0]) == 0b11111 and int(core[0, 0, 0]) == 0b11111
    assert int(mask[0, 1, 0]) == 0b01111 and int(core[0, 1, 0]) == 0b00110
    assert int(mask[0, 2, 0]) == 0 and int(core[0, 2, 0]) == 0
    assert int(core[0, 1, 0] & ~mask[0, 1, 0]) == 0


def test_cross_peaks_dedup_preserves_distinct_adducts():
    rng = np.random.default_rng(7)
    fake = _fake_spectra(4, rng)
    fake.adduct[:] = [0, 1, 0, 1]
    fake.positive[:] = True
    fake.count[:] = 2
    fake.mz[0, :2] = [150.05, 250.10]
    fake.mz[1, :2] = [150.05, 250.10]
    fake.inten[0, :2] = [0.9, 0.5]
    fake.inten[1, :2] = [0.8, 0.4]
    scans = np.full((1, sp.MAX_SCANS), -1, np.int32)
    scans[0, :2] = [0, 1]
    sh = sp.UnitShape(1, 1, 64)
    v = {k: np.zeros(s, d) for k, (d, s) in sh.fields().items()}
    info = sp.units(fake, sh, v, scans, np.array([300.0]), True, 64)
    assert info["x_len"][0] == 5


def test_np3_balance_covers_quarters_cleanly():
    from casmi.models.inverse.bag.train import _epoch_indices, _steps_per_epoch

    fit = SimpleNamespace(
        bag=np.arange(100),
        natural=np.r_[np.ones(10, bool), np.zeros(90, bool)],
        synth=np.r_[np.zeros(90, bool), np.ones(10, bool)],
        timstof=np.r_[np.zeros(30, bool), np.ones(60, bool), np.zeros(10, bool)],
    )
    assert _steps_per_epoch(fit, "np3", 10) == (30 + 20 + 70 // 4) // 10
    rng = np.random.default_rng(0)
    half_perm: list[np.ndarray] = []
    counts = np.zeros(100, np.int64)
    for ep in range(4):
        idx = _epoch_indices(fit, "np3", ep, rng, half_perm)
        c = np.bincount(idx, minlength=100)
        assert (c[:10] == 3).all()
        assert (c[10:30] == 1).all()
        counts += c
    assert (counts[30:] == 1).all()


def test_v4_cross_physics_forward_backward_and_compat():
    import torch

    from casmi.models.inverse.bag.model import BagConfig, BagModel
    from casmi.models.inverse.bag.train import TrainConfig, arm_config, objective

    cfg_v4 = arm_config("v4", 0)
    assert cfg_v4.model.cross_physics is True
    assert cfg_v4.model.attn_dropout == 0.0
    assert cfg_v4.model.graph_fp_dropout == 0.25
    assert cfg_v4.model.n_pool_queries == 4 and cfg_v4.model.bit_mlp_hidden == 1024
    assert cfg_v4.model.bit_joint_d == 256 and cfg_v4.model.bit_bank_gate is True and cfg_v4.model.mass_student_t is True
    assert cfg_v4.recipe.hard == 10 and cfg_v4.recipe.cands == 32 and cfg_v4.recipe.cross_cands == 7
    assert cfg_v4.balance == "np3" and cfg_v4.epochs == 12.0 and cfg_v4.units == 256 and cfg_v4.rows == 44
    assert cfg_v4.inbatch_weight == 0.25 and cfg_v4.swapguard_weight == 0.15 and cfg_v4.cross_only_weight == 0.20
    assert cfg_v4.muon_parity_opt is True and cfg_v4.adam_io is True and cfg_v4.head_lr_mult == 2.0

    mcfg = BagConfig(
        d_model=32, n_layers=1, n_heads=2, ffn_mult=2, d_embed=16, n_fourier=8,
        mol_hidden=32, graph_d=16, graph_layers=1, graph_heads=2,
        cross_layers=2, cross_heads=2, cross_tokens=32, fragment_cuts=3,
        use_ret=False, formula_laplace=True, bit_scale_max=100.0, bit_dropout=0.1,
        attn_dropout=0.0, cross_physics=True, graph_fp_dropout=0.25,
        n_pool_queries=4, bit_mlp_hidden=64, bit_joint_d=32, bit_bank_gate=True, mass_student_t=True,
    )
    model = BagModel(mcfg)
    tcfg = TrainConfig(
        arm="v4", held=0, model=mcfg, units=4, rows=4, row_len=64, entries=128, graph_rows=8,
        inbatch_weight=0.25, swapguard_weight=0.15, cross_only_weight=0.20,
        muon_parity_opt=True, adam_io=True, head_lr_mult=2.0,
    )
    tcfg.recipe.same = 4
    tcfg.recipe.other = 3
    tcfg.recipe.cross_cands = 6
    sh = tcfg.shape()
    assert sh.mols == 4 * 6 + 1 and sh.word_cands == 4 * 8 and sh.pairs == 4 * 6
    buf = sh.empty()
    v = sh.views(buf)
    v["u_valid"][:] = [True, True, True, False]
    v["u_tok"][:] = [0, 16, 32, 48]
    v["tok_kind"][0:4] = 3
    v["tok_kind"][16:20] = 3
    v["tok_kind"][32:36] = 3
    v["tok_unit"][0:16] = 0
    v["tok_unit"][16:32] = 1
    v["tok_unit"][32:48] = 2
    v["tok_unit"][48:] = 4
    v["sc_valid"][:3] = True
    v["cand_valid"][:3, :] = True
    v["cand_formula"][:, :, 0] = 10
    v["words"][:24, 0] = np.arange(1, 25, dtype=np.int64)
    v["pair_unit"][:18] = np.repeat(np.arange(3), 6)
    v["pair_mol"][:18] = np.arange(18)
    v["pair_unit"][18:] = 3
    v["pair_mol"][18:] = 24
    v["x_len"][:3] = 4
    v["x_len"][3] = 0
    v["x_tok"][:, 1] = 1
    v["x_tok"][:, 2] = 2
    v["x_tok"][:, 3] = 3
    v["tok_int"][1:4] = [0.9, 0.5, 0.2]
    v["x_frag"][:10, 1] = 11
    v["x_frag"][:10, 2] = 21
    v["x_frag"][:10, 3] = 31
    v["x_fmask"][:10, 1, 0] = 0b111
    v["x_fcore"][:10, 1, 0] = 0b011
    v["x_fmask"][:10, 2, 0] = 0b110
    v["x_fcore"][:10, 2, 0] = 0b100
    v["g_len"][:18] = 5
    v["g_len"][18:] = 0
    v["g_kind"][:90] = 1
    tv = {k: torch.from_numpy(a) for k, a in v.items()}
    loss, stats = objective(model, tcfg, tv)
    assert torch.isfinite(loss)
    loss.backward()
    missing = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert missing == [], f"unused params: {missing}"
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad)

    model.eval()
    with torch.no_grad():
        u_eval, x_eval = model.units(tv)
        _, st_eval, va_eval = model.molecules(tv)
        logits_eval = model.cross_logits(x_eval, tv, st_eval, va_eval, tv["pair_unit"].long(), tv["pair_mol"].long())
        assert torch.isfinite(logits_eval).all()
        s_shared = model.stage1_bits_and_jcov(u_eval, tv["words"][:8], bags=slice(0, 3))
        s_pairs = model.stage1_bits_and_jcov(u_eval, tv["words"][:3], bags=torch.arange(3), pairs=True)
        for k in ("bit", "jcov"):
            assert torch.allclose(s_shared[k][torch.arange(3), torch.arange(3)], s_pairs[k], atol=1e-4)


def test_v4_decoupled_sampler_exact_horvitz_thompson_and_batch():
    from dataclasses import replace

    from casmi.models.inverse.bag.data import Fit, Sampler
    from casmi.models.inverse.bag.train import arm_config

    cfg = replace(arm_config("v4", 0), units=8, rows=4, entries=40_000, graph_rows=32)
    fit = Fit(0)
    sh = cfg.shape()
    s = Sampler(fit, cfg.recipe, sh, 0)
    rng = np.random.default_rng(13)
    for i in range(60):
        _, mass = s.view(i, rng)
        ids, logw, xlogw = s.candidates_with_cross(i, mass, rng)
        live = ids[ids >= 0]
        assert len(np.unique(live)) == len(live)
        assert np.all(np.isfinite(logw)) and np.all(np.isfinite(xlogw))
        assert (logw >= 0).all() and (xlogw >= 0).all()
        live_s1 = ids[1:] >= 0
        live_x = ids[1 : cfg.recipe.cross_cands] >= 0
        w_s1 = float(np.exp(logw[1:][live_s1]).sum())
        w_x = float(np.exp(xlogw[1:][live_x]).sum())
        assert np.isclose(w_s1, w_x, rtol=1e-4, atol=1e-4)
    buf = sh.empty()
    stats = s.batch(np.arange(8, dtype=np.int64), 0, buf)
    assert stats["units"] > 0 and stats["cands"] > stats["units"]


def test_v4_1_bit_bank_norm_and_selective_frag_cache():
    from dataclasses import replace

    import torch

    from casmi.models.inverse.bag.batch import FragmentCache
    from casmi.models.inverse.bag.model import BagModel
    from casmi.models.inverse.bag.molecules import GRAPH_CACHE, _gather_csr
    from casmi.models.inverse.bag.train import arm_config, objective

    tcfg = replace(arm_config("v4_1", 0), units=4, rows=4, row_len=16, entries=64, graph_rows=8)
    mcfg = replace(tcfg.model, d_model=32, n_layers=1, n_heads=4, graph_d=32, graph_layers=1, graph_heads=4,
                   cross_layers=2, cross_heads=4, bit_mlp_hidden=64)
    tcfg = replace(tcfg, model=mcfg, recipe=replace(tcfg.recipe, hard=2, same=3, other=2, cross_cands=6))
    model = BagModel(mcfg)
    sh = tcfg.shape()
    buf = sh.empty()
    v = sh.views(buf)
    v["u_valid"][:3] = True
    v["u_tok"][:3] = [0, 16, 32]
    v["tok_kind"][:4] = 3
    v["tok_kind"][16:20] = 3
    v["tok_kind"][32:36] = 3
    v["tok_unit"][0:16] = 0
    v["tok_unit"][16:32] = 1
    v["tok_unit"][32:48] = 2
    v["tok_unit"][48:] = 4
    v["sc_valid"][:3] = True
    v["cand_valid"][:3, :] = True
    v["cand_formula"][:, :, 0] = 10
    v["words"][:32, 0] = np.arange(1, 33, dtype=np.int64)
    v["words"][:32, 40] = np.arange(1, 33, dtype=np.int64)
    v["words"][:32, 100] = np.arange(1, 33, dtype=np.int64)
    v["words"][:32, 130] = np.arange(1, 33, dtype=np.int64)
    v["pair_unit"][:18] = np.repeat(np.arange(3), 6)
    v["pair_mol"][:18] = np.arange(18)
    v["pair_unit"][18:] = 3
    v["pair_mol"][18:] = 24
    v["x_len"][:3] = 4
    v["x_tok"][:, 1:4] = [1, 2, 3]
    v["tok_int"][1:4] = [0.9, 0.5, 0.2]
    v["g_len"][:18] = 5
    v["g_kind"][:90] = 1
    tv = {k: torch.from_numpy(a) for k, a in v.items()}
    loss, _ = objective(model, tcfg, tv)
    assert torch.isfinite(loss)
    loss.backward()
    missing = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert missing == [], f"unused params: {missing}"
    model.eval()
    with torch.no_grad():
        u_eval, _ = model.units(tv)
        s_shared = model.stage1_bits_and_jcov(u_eval, tv["words"][:8], bags=slice(0, 3))["bit"]
        s_pairs = model.stage1_bits_and_jcov(u_eval, tv["words"][:3], bags=torch.arange(3), pairs=True)["bit"]
        s_batch = model.stage1_bits_and_jcov(u_eval, tv["words"][:12].view(3, 4, -1), bags=slice(0, 3))["bit"]
        assert torch.allclose(s_shared[torch.arange(3), torch.arange(3)], s_pairs, atol=1e-4)
        assert torch.allclose(s_batch[0], s_shared[0, :4], atol=1e-4)

    off = np.asarray(np.memmap(GRAPH_CACHE / "off.bin", np.int64, "r"))
    data = np.asarray(np.memmap(GRAPH_CACHE / "idx.bin", np.uint8, "r"))
    rows = np.arange(1000, 1006)
    goff, rec, _ = _gather_csr(off, data, data, rows, False)
    fc = FragmentCache(cap=10)
    mask = np.array([True, True, False, False, False, False])
    fo1, m1, c1, k1 = fc.fragments(rows, rec, goff, 2, cache_mask=mask)
    assert len(fc._store) == 2
    assert set(fc._store.keys()) == {1000, 1001}
    fo2, m2, c2, k2 = fc.fragments(rows, rec, goff, 2, cache_mask=mask)
    assert np.array_equal(fo1, fo2) and np.array_equal(m1, m2) and np.array_equal(c1, c2) and np.array_equal(k1, k2)


def test_inmemory_smiles_score_matches_catalogue_parity():
    from dataclasses import replace

    import torch

    from casmi.models.inverse.bag.model import BagModel
    from casmi.models.inverse.bag.molecules import Molecules
    from casmi.models.inverse.bag.serve import ServeEngine
    from casmi.models.inverse.bag.smiles_score import InMemoryMolecules, score_smiles_candidates
    from casmi.models.inverse.bag.train import arm_config
    from casmi.pipeline.crossfit import catalogue

    cat = catalogue.Catalogue()
    mols = Molecules(cat)
    rows = np.array([1000, 50000, 1000000], dtype=np.int64)
    heap = np.load(catalogue.STORE / "smiles_heap.npy", mmap_mode="r")
    off_s = np.load(catalogue.STORE / "smiles_off.npy", mmap_mode="r")
    smis = [bytes(heap[int(off_s[r]) : int(off_s[r + 1])]).decode() for r in rows]

    mem = InMemoryMolecules.from_smiles(smis + ["NOT_A_SMILES"], workers=1)
    assert mem.valid[:3].all() and not mem.valid[3]
    idx3 = np.arange(3, dtype=np.int64)
    assert np.array_equal(mem.morgan(idx3), mols.morgan(rows))
    o1, i1, v1 = mem.fingerprints(idx3)
    o2, i2, v2 = mols.fingerprints(rows)
    assert np.array_equal(o1, o2) and np.array_equal(i1, i2) and np.array_equal(v1, v2)
    g1, go1 = mem.graphs(idx3)
    g2, go2 = mols.graphs(rows)
    assert np.array_equal(g1, g2) and np.array_equal(go1, go2)
    assert np.array_equal(mem.formula(idx3), mols.formula(rows))
    assert np.allclose(mem.mass(idx3), mols.mass(rows), atol=1e-4)

    rng = np.random.default_rng(42)
    fake = _fake_spectra(12, rng)
    scans = np.full((2, sp.MAX_SCANS), -1, np.int32)
    scans[0, :2] = [0, 1]
    scans[1, :1] = [2]
    mass = np.array([float(mem.mass(idx3)[0]), float(mem.mass(idx3)[1])], dtype=np.float64)

    tcfg = arm_config("v4_1", 0)
    mcfg = replace(tcfg.model, d_model=32, n_layers=1, n_heads=4, graph_d=32, graph_layers=1, graph_heads=4,
                   cross_layers=2, cross_heads=4, bit_mlp_hidden=64)
    model = BagModel(mcfg).eval()
    dev = torch.device("cpu")
    s1_out, x_out = score_smiles_candidates(
        model, fake, scans, mass, [smis + ["NOT_A_SMILES"], []], dev, workers=1, score_cross=True
    )
    assert len(s1_out[0]) == 4 and s1_out[0][3] <= -1e8 and x_out[0][3] <= -1e8
    assert len(s1_out[1]) == 0 and len(x_out[1]) == 0

    eng = ServeEngine(model, mols, fake, dev, eval_units=2, eval_rows=4, cross_units=2, cross_mols=16, cross_graph_rows=16)
    try:
        x_ref = eng.cross_scores(scans[:1], mass[:1], [rows])[0]
    finally:
        eng.pool.shutdown(wait=True)
    assert np.allclose(x_out[0][:3], x_ref, atol=1e-4)


def test_v5_architecture_pretrain_nonleak_and_rich_bonds():
    from dataclasses import replace

    import torch

    from casmi.models.inverse.bag.model import BagModel
    from casmi.models.inverse.bag.train import arm_config, objective

    tcfg = replace(arm_config("v5", 0), units=4, rows=4, row_len=16, entries=64, graph_rows=8)
    mcfg = replace(tcfg.model, d_model=32, n_layers=2, n_heads=4, graph_d=32, graph_layers=2, graph_heads=4,
                   cross_layers=2, cross_heads=4, bit_mlp_hidden=64)
    tcfg = replace(tcfg, model=mcfg, recipe=replace(tcfg.recipe, hard=2, same=3, other=2, cross_cands=6))
    model = BagModel(mcfg)
    sh = tcfg.shape()
    buf = sh.empty()
    v = sh.views(buf)
    v["u_valid"][:3] = True
    v["u_tok"][:3] = [0, 16, 32]
    v["tok_kind"][0] = 1
    v["tok_kind"][1] = 2
    v["tok_kind"][2:5] = 3
    v["tok_kind"][16] = 1
    v["tok_kind"][17] = 2
    v["tok_kind"][18:21] = 3
    v["tok_kind"][32] = 1
    v["tok_kind"][33] = 2
    v["tok_kind"][34:37] = 3
    v["tok_mz"][1:5] = [300.1, 100.05, 150.07, 220.11]
    v["tok_mz"][17:21] = [400.2, 120.04, 180.08, 250.12]
    v["tok_mz"][33:37] = [500.3, 140.06, 200.09, 310.15]
    v["tok_unit"][0:16] = 0
    v["tok_unit"][16:32] = 1
    v["tok_unit"][32:48] = 2
    v["tok_unit"][48:] = 4
    v["sc_valid"][:3] = True
    v["cand_valid"][:3, :] = True
    v["cand_formula"][:, :, 0] = 10
    v["cand_formula"][:, :, 9] = 1
    v["cand_formula"][:, :, 10] = 1
    v["words"][:32, 0] = np.arange(1, 33, dtype=np.int64)
    v["words"][:32, 40] = np.arange(1, 33, dtype=np.int64)
    v["words"][:32, 100] = np.arange(1, 33, dtype=np.int64)
    v["words"][:32, 130] = np.arange(1, 33, dtype=np.int64)
    v["pair_unit"][:18] = np.repeat(np.arange(3), 6)
    v["pair_mol"][:18] = np.arange(18)
    v["pair_unit"][18:] = 3
    v["pair_mol"][18:] = 24
    v["x_len"][:3] = 4
    v["x_tok"][0, :4] = [0, 2, 3, 4]
    v["x_tok"][1, :4] = [16, 18, 19, 20]
    v["x_tok"][2, :4] = [32, 34, 35, 36]
    v["tok_int"][2:5] = [0.9, 0.5, 0.2]
    v["g_len"][:18] = 5
    v["g_kind"][:90] = 2
    v["g_kind"][0:90:5] = 1
    v["g_bond"][0, 0] = 1 | (1 << 3) | (1 << 4)
    v["g_bond_pos"][0, 0] = [1, 2]
    tv = {k: torch.from_numpy(a) for k, a in v.items()}
    loss, _ = objective(model, tcfg, tv)
    assert torch.isfinite(loss)
    loss.backward()
    missing = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert missing == [], f"unused params: {missing}"
    model.eval()
    with torch.no_grad():
        u_eval, _ = model.units(tv)
        s_shared = model.stage1_bits_and_jcov(u_eval, tv["words"][:8], bags=slice(0, 3))["bit"]
        s_pairs = model.stage1_bits_and_jcov(u_eval, tv["words"][:3], bags=torch.arange(3), pairs=True)["bit"]
        s_batch = model.stage1_bits_and_jcov(u_eval, tv["words"][:12].view(3, 4, -1), bags=slice(0, 3))["bit"]
        assert torch.allclose(s_shared[torch.arange(3), torch.arange(3)], s_pairs, atol=1e-4)
        assert torch.allclose(s_batch[0], s_shared[0, :4], atol=1e-4)

    pcfg = replace(arm_config("pretrain_v5", 0).model, d_model=32, n_layers=2, n_heads=4)
    pmodel = BagModel(pcfg).eval()
    masked = torch.zeros_like(tv["tok_kind"], dtype=torch.bool)
    masked[2] = True
    tv2 = {k: (t.clone() if k == "tok_mz" else t) for k, t in tv.items()}
    tv2["tok_mz"][2] = 999.99
    with torch.no_grad():
        h1 = pmodel.spec(tv, masked=masked)
        h2 = pmodel.spec(tv2, masked=masked)
    assert torch.allclose(h1, h2, atol=1e-6)

    rng = np.random.default_rng(7)
    fake = _fake_spectra(6, rng)
    fake.charge = np.array([1, 1, 2], dtype=np.int64)
    fake.adduct[:] = 2
    fake.mz[0, :4] = [200.0, 200.0 + sp.C13 / 2.0, 200.0 + sp.C13_2 / 2.0, 200.0 + sp.CL37_S34 / 2.0]
    fake.inten[0, :4] = [1.0, 0.30, 0.08, 0.02]
    fake.count[0] = 4
    fake.precursor[0] = 200.002
    us = sp.UnitShape(2, 2, 128)
    bv = {k: np.zeros(s, d) for k, (d, s) in us.fields().items()}
    sc = np.full((2, sp.MAX_SCANS), -1, np.int32)
    sc[0, 0] = 0
    sc[1, 0] = 1
    sp.units(fake, us, bv, sc, np.array([400.0, 400.0]), True, 128, rng=rng, p_top=1.0, p_floor=1.0, raw_iso=True)
    assert abs(bv["sc_iso"][0, 0] - 0.30) < 1e-4
    assert abs(bv["sc_iso"][0, 1] - 0.08) < 1e-4
    assert abs(bv["sc_iso"][0, 2] - 0.02) < 1e-4


def test_raw_iso_m2_serve_and_units_parity():
    import polars as pl

    from casmi.models.inverse.bag.serve import _pack_test_spectra

    pmz = 300.1234
    mzs = [100.0, pmz, pmz + sp.C13, pmz + 1.9970, pmz + 2.0067, pmz + 3.005]
    ints = [0.5, 1.0, 0.25, 0.32, 0.06, 0.04]
    df = pl.DataFrame({
        "molecule_id": ["m0"],
        "precursor_mz": [pmz],
        "adduct": ["[M+H]+"],
        "ionization_mode": ["positive"],
        "collision_energy_ev": [20.0],
        "ms2_mzs": [mzs],
        "ms2_normalized_intensities": [ints],
    })
    spectra, neutral, _, _ = _pack_test_spectra(df, ["[M+H]+", "[M-H]-"])
    assert (spectra.mz[0, : spectra.count[0]] <= pmz + 2.0).all()
    assert spectra.raw_iso_table.shape == (1, 6)
    us = sp.UnitShape(1, 1, 128)
    v = {k: np.zeros(s, d) for k, (d, s) in us.fields().items()}
    sc = np.full((1, sp.MAX_SCANS), -1, np.int32)
    sc[0, 0] = 0
    sp.units(spectra, us, v, sc, neutral, True, 128, raw_iso=True, raw_iso_m2=True)
    assert abs(v["sc_iso"][0, 0] - 0.25) < 1e-3
    assert abs(v["sc_iso"][0, 1] - 0.06) < 1e-3
    assert abs(v["sc_iso"][0, 2] - 0.32) < 1e-3
    assert v["sc_iso"][0, 3] == 1.0
    assert v["sc_iso"][0, 4] == 1.0

    v_drop = {k: np.zeros(s, d) for k, (d, s) in us.fields().items()}
    sp.units(spectra, us, v_drop, sc, neutral, True, 128, rng=np.random.default_rng(0),
             raw_iso=True, raw_iso_m2=True, p_iso_drop=1.0)
    assert (v_drop["sc_iso"][0, :5] == 0.0).all()
    assert v_drop["sc_iso"][0, 5] > 0.0
    mzs_frag = [pmz, 150.0 + sp.C13_2, 150.0, 150.0 + sp.CL37_S34, 150.0 + sp.C13, 100.0]
    ints_frag = [0.8, 0.20, 1.0, 0.33, 0.12, 0.4]
    df_f = pl.DataFrame({
        "molecule_id": ["m1"],
        "precursor_mz": [pmz],
        "adduct": ["[M+H]+"],
        "ionization_mode": ["positive"],
        "collision_energy_ev": [20.0],
        "ms2_mzs": [mzs_frag],
        "ms2_normalized_intensities": [ints_frag],
    })
    sp_f, neu_f, _, _ = _pack_test_spectra(df_f, ["[M+H]+", "[M-H]-"])
    vf = {k: np.zeros(s, d) for k, (d, s) in us.fields().items()}
    sp.units(sp_f, us, vf, sc, neu_f, True, 128, raw_iso=True, raw_iso_m2=True)
    pk_idx = np.flatnonzero(vf["tok_kind"] == sp.KIND_PEAK)
    p150 = pk_idx[np.argmin(np.abs(vf["tok_mz"][pk_idx] - 150.0))]
    assert abs(float(vf["tok_iso"][p150, 0]) - 0.12) < 1e-2
    assert abs(float(vf["tok_iso"][p150, 1]) - 0.33) < 1e-2
    assert float(vf["tok_iso"][p150, 2]) == 1.0
    mzs_c2 = [150.0, 150.0 + sp.C13_2, pmz]
    ints_c2 = [1.0, 0.25, 0.8]
    df_c2 = pl.DataFrame({
        "molecule_id": ["m2"],
        "precursor_mz": [pmz],
        "adduct": ["[M+H]+"],
        "ionization_mode": ["positive"],
        "collision_energy_ev": [20.0],
        "ms2_mzs": [mzs_c2],
        "ms2_normalized_intensities": [ints_c2],
    })
    sp_c2, neu_c2, _, _ = _pack_test_spectra(df_c2, ["[M+H]+", "[M-H]-"])
    vc2 = {k: np.zeros(s, d) for k, (d, s) in us.fields().items()}
    sp.units(sp_c2, us, vc2, sc, neu_c2, True, 128, raw_iso=True, raw_iso_m2=True)
    pk_c2 = np.flatnonzero(vc2["tok_kind"] == sp.KIND_PEAK)
    p150_c2 = pk_c2[np.argmin(np.abs(vc2["tok_mz"][pk_c2] - 150.0))]
    assert float(vc2["tok_iso"][p150_c2, 1]) == 0.0


def test_v7_config_and_np1_75_balance():
    from dataclasses import replace

    import torch

    from casmi.models.inverse.bag.batch import Shape
    from casmi.models.inverse.bag.model import BagModel
    from casmi.models.inverse.bag.molecules import WORDS_COUNT
    from casmi.models.inverse.bag.train import (
        _bag_hidden_matrices,
        _epoch_indices,
        _steps_per_epoch,
        arm_config,
        objective,
    )

    fit = SimpleNamespace(
        bag=np.arange(100),
        natural=np.r_[np.ones(20, bool), np.zeros(80, bool)],
        synth=np.r_[np.zeros(90, bool), np.ones(10, bool)],
        timstof=np.r_[np.zeros(40, bool), np.ones(50, bool), np.zeros(10, bool)],
    )
    rng = np.random.default_rng(5)
    hp: list[np.ndarray] = []
    counts = np.zeros(100, np.int64)
    for ep in range(4):
        idx = _epoch_indices(fit, "np1_75", ep, rng, hp)
        assert len(idx) == 20 + 20 + 45
        for x in idx:
            counts[x] += 1
    assert (counts[:20] == 4).all()
    assert (counts[20:40] == 4).all()
    assert (counts[40:] == 3).all()
    assert _steps_per_epoch(fit, "np1_75", 10) == 8

    base_v7 = arm_config("v7", 0)
    assert base_v7.model.raw_iso_m2 and base_v7.model.cross_attn_gate and base_v7.model.count_bits
    assert sum(b[0] for b in base_v7.model.cross_buckets) == base_v7.units * base_v7.recipe.cross_cands
    base_v7_1 = arm_config("v7_1", 0)
    assert base_v7_1.recipe.window_ppm == 15.0 and base_v7_1.recipe.unique_adduct_sample and base_v7_1.rows == 46
    mcfg = replace(base_v7.model, d_model=32, n_layers=2, n_heads=4, graph_d=32, graph_layers=1, graph_heads=4,
                   cross_layers=2, cross_heads=4, cross_peaks=8, cross_buckets=((12, 8), (6, 12)),
                   bit_mlp_hidden=64, n_pool_queries=2, mol_hidden=64)
    rcfg = replace(base_v7.recipe, hard=2, same=3, other=2, cross_cands=6)
    tcfg = replace(base_v7, model=mcfg, recipe=rcfg, units=3, rows=3, row_len=32, entries=64, graph_rows=4)
    model = BagModel(mcfg)
    hidden_ids = {id(p) for p in _bag_hidden_matrices(model, True)}
    for blk in model.cross.blocks:
        assert blk.attn_gate is not None
        assert id(blk.attn_gate.weight) not in hidden_ids
    sh = Shape(sp.UnitShape(3, 3, 32, cross_peaks=8), 19, 64, 4, 18, 8, True, False,
               word_cands=24, cross_cands=6, words=WORDS_COUNT, cross_peaks=8)
    v = sh.views(sh.empty())
    for u in range(3):
        t0 = u * 32
        v["u_tok"][u] = t0
        v["u_valid"][u] = True
        v["u_mass"][u] = 300.0
        v["u_scans"][u] = 1.0
        v["tok_kind"][t0] = sp.KIND_BAG
        v["tok_unit"][t0:t0 + 6] = u
        v["tok_kind"][t0 + 1] = sp.KIND_SCAN
        v["tok_kind"][t0 + 2:t0 + 6] = sp.KIND_PEAK
        v["tok_mz"][t0 + 2:t0 + 6] = [100.0, 150.0, 200.0, 250.0]
        v["tok_int"][t0 + 2:t0 + 6] = [1.0, 0.5, 0.3, 0.1]
        g = u * sp.MAX_SCANS
        v["sc_tok"][g] = t0 + 1
        v["sc_valid"][g] = True
        v["sc_prec"][g] = 301.0
        v["tok_scan"][t0 + 1:t0 + 6] = g
        v["x_len"][u] = 4
        v["x_tok"][u, :4] = [t0, t0 + 2, t0 + 3, t0 + 4]
    v["cand_valid"][:3, :] = True
    v["cand_formula"][:, :, 0] = 10
    v["words"][:24, 0] = np.arange(1, 25, dtype=np.int64)
    v["words"][:24, 140] = np.arange(1, 25, dtype=np.int64)
    v["pair_unit"][:18] = np.repeat(np.arange(3), 6)
    v["pair_mol"][:18] = np.arange(18)
    v["g_len"][:18] = 5
    v["g_kind"][:90] = 2
    v["g_kind"][0:90:5] = 1
    tv = {k: torch.from_numpy(a) for k, a in v.items()}
    loss, _ = objective(model, tcfg, tv)
    assert torch.isfinite(loss)
    loss.backward()
    missing = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert missing == [], f"unused params: {missing}"


def test_v8_physics_curve_iso_and_jcov():
    from dataclasses import replace

    import polars as pl
    import torch

    from casmi.core.chem import PROTON
    from casmi.core.isotopes import score_candidate_isotopes
    from casmi.models.inverse.bag.batch import Shape
    from casmi.models.inverse.bag.model import BagModel
    from casmi.models.inverse.bag.molecules import WORDS_COUNT
    from casmi.models.inverse.bag.serve import _pack_test_spectra, _stage1_chunk
    from casmi.models.inverse.bag.train import _bag_hidden_matrices, arm_config, objective

    pmz = 301.1000
    c_target = pmz + PROTON
    mzs1 = [120.0, c_target - 120.0, 200.0, 200.0 + sp.NL_H2O, 200.0 + sp.C13, pmz, pmz + sp.C13, pmz + 1.9970]
    int1 = [0.6, 0.5, 1.0, 0.4, 0.15, 0.9, 0.22, 0.30]
    mzs2 = [200.0, 200.0 + sp.NL_H2O, pmz]
    int2 = [0.5, 0.8, 0.3]
    df = pl.DataFrame({
        "molecule_id": ["b0", "b0"],
        "precursor_mz": [pmz, pmz],
        "adduct": ["[M+H]+", "[M+H]+"],
        "ionization_mode": ["positive", "positive"],
        "collision_energy_ev": [10.0, 40.0],
        "ms2_mzs": [mzs1, mzs2],
        "ms2_normalized_intensities": [int1, int2],
    })
    spectra, neu, _, _ = _pack_test_spectra(df, ["[M+H]+", "[M-H]-", "[M+Cl]-"])
    us = sp.UnitShape(1, 1, 128, cross_peaks=16)
    v = {k: np.zeros(s, d) for k, (d, s) in us.fields().items()}
    sc = np.full((1, sp.MAX_SCANS), -1, np.int32)
    sc[0, :2] = [0, 1]
    sp.units(spectra, us, v, sc, neu[:1], True, 128, raw_iso=True, raw_iso_m2=True)
    assert v["sc_iso_ok"][0] and v["sc_iso_ok"][1]
    iso_ok, iso_d = sp._adduct_iso_params(spectra)
    assert bool(iso_ok[2]) and float(iso_d[2, 3]) > 0.30
    pk = np.flatnonzero(v["tok_kind"] == sp.KIND_PEAK)
    p120 = pk[np.argmin(np.abs(v["tok_mz"][pk] - 120.0))]
    p200 = pk[np.argmin(np.abs(v["tok_mz"][pk] - 200.0))]
    assert v["tok_phys"][p120, 3] == 1.0 and v["tok_phys"][p120, 4] > 0.4
    assert v["tok_phys"][p200, 5] == 1.0 and abs(v["tok_phys"][p200, 0] - 0.15) < 1e-2
    assert v["x_curve"][0, 1, 0] == 1.0
    assert v["x_curve"][0, 1, 1] > 0.15 and v["x_curve"][0, 1, 2] > 0.25

    vd = {k: np.zeros(s, d) for k, (d, s) in us.fields().items()}
    sp.units(spectra, us, vd, sc, neu[:1], True, 128, rng=np.random.default_rng(0),
             p_ce_drop=1.0, p_iso_drop=1.0, raw_iso=True, raw_iso_m2=True)
    assert (vd["x_curve"][0, :, 1:3] == 0.0).all()
    assert (vd["tok_phys"][:, :3] == 0.0).all()
    assert (vd["tok_phys"][:, 3:] > 0.0).any()

    base_v8 = arm_config("v8", 0)
    assert base_v8.model.peak_physics and base_v8.model.cross_curve and base_v8.model.iso_physics
    assert base_v8.model.bit_joint_d == 512 and base_v8.s1_linear_weight == 0.5
    mcfg = replace(base_v8.model, d_model=32, n_layers=2, n_heads=4, graph_d=32, graph_layers=1, graph_heads=4,
                   cross_layers=2, cross_heads=4, cross_peaks=8, cross_buckets=((12, 8), (6, 12)),
                   bit_mlp_hidden=64, bit_joint_d=32, n_pool_queries=2, mol_hidden=64)
    rcfg = replace(base_v8.recipe, hard=2, same=3, other=2, cross_cands=6)
    tcfg = replace(base_v8, model=mcfg, recipe=rcfg, units=3, rows=3, row_len=32, entries=64, graph_rows=4)
    model = BagModel(mcfg)
    hidden_ids = {id(p) for p in _bag_hidden_matrices(model, True)}
    assert id(model.spec.peak_phys.weight) not in hidden_ids
    assert id(model.cross.curve_in.weight) not in hidden_ids

    obs_iso = np.array([[0.22, 0.05, 0.32, 1.0]], dtype=np.float32)
    obs_core = np.array([[0.9, 0.22, 0.32, 0.05, 0.0, 1.0]], dtype=np.float32)
    form = np.zeros((2, 16), dtype=np.int16)
    form[0, [0, 1, 5]] = [18, 20, 1]
    form[1, [0, 1, 3]] = [20, 24, 2]
    ref_ll = score_candidate_isotopes(obs_core, form)[:, 6]
    got_ll = model.iso_loglik(torch.from_numpy(obs_iso), torch.from_numpy(form)).numpy()
    assert np.allclose(got_ll, ref_ll, atol=1e-4)

    sh = Shape(sp.UnitShape(3, 3, 32, cross_peaks=8), 19, 64, 4, 18, 8, True, False,
               word_cands=24, cross_cands=6, words=WORDS_COUNT, cross_peaks=8)
    bv = sh.views(sh.empty())
    for u_i in range(3):
        t0 = u_i * 32
        bv["u_tok"][u_i] = t0
        bv["u_valid"][u_i] = True
        bv["u_mass"][u_i] = 300.0
        bv["u_scans"][u_i] = 1.0
        bv["tok_kind"][t0] = sp.KIND_BAG
        bv["tok_unit"][t0:t0 + 6] = u_i
        bv["tok_kind"][t0 + 1] = sp.KIND_SCAN
        bv["tok_kind"][t0 + 2:t0 + 6] = sp.KIND_PEAK
        bv["tok_mz"][t0 + 2:t0 + 6] = [100.0, 150.0, 200.0, 250.0]
        bv["tok_int"][t0 + 2:t0 + 6] = [1.0, 0.5, 0.3, 0.1]
        bv["tok_phys"][t0 + 2, 5] = 1.0
        g = u_i * sp.MAX_SCANS
        bv["sc_tok"][g] = t0 + 1
        bv["sc_valid"][g] = True
        bv["sc_iso_ok"][g] = True
        bv["sc_prec"][g] = 301.0
        bv["sc_iso"][g, :5] = [0.22, 0.05, 0.32, 1.0, 1.0]
        bv["tok_scan"][t0 + 1:t0 + 6] = g
        bv["x_len"][u_i] = 4
        bv["x_tok"][u_i, :4] = [t0, t0 + 2, t0 + 3, t0 + 4]
        bv["x_curve"][u_i, 1:4, 0] = 1.0
    bv["cand_valid"][:3, :] = True
    bv["cand_formula"][:, :, 0] = 10
    bv["cand_formula"][:, 1:, 5] = 1
    bv["words"][:24, 0] = np.arange(1, 25, dtype=np.int64)
    bv["words"][:24, 140] = np.arange(1, 25, dtype=np.int64)
    bv["pair_unit"][:18] = np.repeat(np.arange(3), 6)
    bv["pair_mol"][:18] = np.arange(18)
    bv["g_len"][:18] = 5
    bv["g_kind"][:90] = 2
    bv["g_kind"][0:90:5] = 1
    tv = {k: torch.from_numpy(a) for k, a in bv.items()}
    loss, _ = objective(model, tcfg, tv)
    assert torch.isfinite(loss)
    loss.backward()
    missing = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert missing == [], f"unused params: {missing}"

    model.eval()
    with torch.no_grad():
        u_eval, _ = model.units(tv)
        w_sh = tv["words"][:8]
        f_sh = tv["cand_formula"][0]
        ppm_sh = torch.zeros((3, 8))
        s_model = sum(model.stage1(u_eval, None, w_sh, f_sh, ppm_sh).values())
        f_ll = model.formula.loglik(u_eval["formula"][:, None], f_sh[None]).float()
        i_ll = model.iso_loglik(u_eval["obs_iso"][:, None], f_sh[None]).float()
        s_chunk = _stage1_chunk(
            model, u_eval, None, w_sh, torch.full((3,), 300.0), torch.full((8,), 300.0),
            f_ll, torch.arange(8), torch.arange(8), slice(0, 3), iso_ll=i_ll,
        )
        assert torch.allclose(s_model, s_chunk, atol=1e-4)


def test_v8_1_logit_cap_cal_jitter_and_rare_adduct():
    from dataclasses import replace

    import polars as pl
    import torch

    from casmi.models.inverse.bag.batch import Shape
    from casmi.models.inverse.bag.model import BagModel
    from casmi.models.inverse.bag.molecules import WORDS_COUNT
    from casmi.models.inverse.bag.serve import _pack_test_spectra
    from casmi.models.inverse.bag.train import arm_config, objective

    base = arm_config("v8_1", 0)
    assert base.model.peak_physics and base.model.cross_curve and base.model.iso_physics
    assert base.model.bit_joint_d == 0 and base.model.cross_logit_cap == 15.0
    assert base.recipe.p_cal_jitter == 0.25 and base.recipe.p_rare_adduct == 0.5
    assert base.cross_z_reg == 2e-3

    pmz = 301.1000
    df = pl.DataFrame({
        "molecule_id": ["c0"],
        "precursor_mz": [pmz],
        "adduct": ["[M+H]+"],
        "ionization_mode": ["positive"],
        "collision_energy_ev": [20.0],
        "ms2_mzs": [[120.0, 200.0, pmz]],
        "ms2_normalized_intensities": [[0.5, 1.0, 0.8]],
    })
    spectra, neu, _, _ = _pack_test_spectra(df, ["[M+H]+", "[M-H]-", "[M+Na]+"])
    us = sp.UnitShape(1, 1, 64, cross_peaks=8)
    v0 = {k: np.zeros(s, d) for k, (d, s) in us.fields().items()}
    v1 = {k: np.zeros(s, d) for k, (d, s) in us.fields().items()}
    sc = np.full((1, sp.MAX_SCANS), -1, np.int32)
    sc[0, 0] = 0
    scale = 1.0 + 8e-6
    c0 = sp.units(spectra, us, v0, sc, neu[:1], True, 64, raw_iso=True, raw_iso_m2=True)
    c1 = sp.units(spectra, us, v1, sc, neu[:1] * scale, True, 64, raw_iso=True, raw_iso_m2=True,
                  cal_scale=np.array([scale], np.float64))
    assert np.isclose(v1["sc_prec"][0], v0["sc_prec"][0] * scale, rtol=1e-6)
    assert np.isclose(c1["x_mz"][0, 1], c0["x_mz"][0, 1] * scale, rtol=1e-6)
    pk = np.flatnonzero(v0["tok_kind"] == sp.KIND_PEAK)
    assert np.allclose(v1["tok_mz"][pk], v0["tok_mz"][pk] * scale, rtol=1e-6)

    mcfg = replace(base.model, d_model=32, n_layers=2, n_heads=4, graph_d=32, graph_layers=1, graph_heads=4,
                   cross_layers=2, cross_heads=4, cross_peaks=8, cross_buckets=((12, 8), (6, 12)),
                   bit_mlp_hidden=64, n_pool_queries=2, mol_hidden=64, cross_logit_cap=5.0)
    rcfg = replace(base.recipe, hard=2, same=3, other=2, cross_cands=6)
    tcfg = replace(base, model=mcfg, recipe=rcfg, units=3, rows=3, row_len=32, entries=64, graph_rows=4)
    model = BagModel(mcfg)
    with torch.no_grad():
        model.cross.score.weight.fill_(10.0)
        model.cross.score.bias.fill_(50.0)
    sh = Shape(sp.UnitShape(3, 3, 32, cross_peaks=8), 19, 64, 4, 18, 8, True, False,
               word_cands=24, cross_cands=6, words=WORDS_COUNT, cross_peaks=8)
    bv = sh.views(sh.empty())
    for u_i in range(3):
        t0 = u_i * 32
        bv["u_tok"][u_i] = t0
        bv["u_valid"][u_i] = True
        bv["u_mass"][u_i] = 300.0
        bv["u_scans"][u_i] = 1.0
        bv["tok_kind"][t0] = sp.KIND_BAG
        bv["tok_unit"][t0:t0 + 6] = u_i
        bv["tok_kind"][t0 + 1] = sp.KIND_SCAN
        bv["tok_kind"][t0 + 2:t0 + 6] = sp.KIND_PEAK
        bv["tok_mz"][t0 + 2:t0 + 6] = [100.0, 150.0, 200.0, 250.0]
        bv["tok_int"][t0 + 2:t0 + 6] = [1.0, 0.5, 0.3, 0.1]
        g = u_i * sp.MAX_SCANS
        bv["sc_tok"][g] = t0 + 1
        bv["sc_valid"][g] = True
        bv["sc_iso_ok"][g] = True
        bv["sc_prec"][g] = 301.0
        bv["sc_iso"][g, :5] = [0.22, 0.05, 0.32, 1.0, 1.0]
        bv["tok_scan"][t0 + 1:t0 + 6] = g
        bv["x_len"][u_i] = 4
        bv["x_tok"][u_i, :4] = [t0, t0 + 2, t0 + 3, t0 + 4]
        bv["x_curve"][u_i, 1:4, 0] = 1.0
    bv["cand_valid"][:3, :] = True
    bv["cand_formula"][:, :, 0] = 10
    bv["words"][:24, 0] = np.arange(1, 25, dtype=np.int64)
    bv["pair_unit"][:18] = np.repeat(np.arange(3), 6)
    bv["pair_mol"][:18] = np.arange(18)
    bv["g_len"][:18] = 5
    bv["g_kind"][:90] = 2
    bv["g_kind"][0:90:5] = 1
    tv = {k: torch.from_numpy(a) for k, a in bv.items()}
    u, x = model.units(tv)
    _, states, valid = model.molecules(tv)
    cl = model.cross_logits(x, tv, states, valid, tv["pair_unit"].long(), tv["pair_mol"].long())
    assert torch.isfinite(cl).all() and (cl.abs() <= 5.0).all()
    with torch.no_grad():
        model.cross.score.weight.fill_(0.05)
        model.cross.score.bias.fill_(1.0)
    loss, _ = objective(model, tcfg, tv)
    assert torch.isfinite(loss)
    loss.backward()
    missing = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert missing == [], f"unused params: {missing}"
    assert float(model.cross.score.weight.grad.abs().sum()) > 0.0


def test_v9_balanced_cross_pool_and_dual_ssl():
    import polars as pl
    import torch

    from casmi.models.inverse.bag.model import BagModel
    from casmi.models.inverse.bag.mol_pretrain import MolSSLConfig, MolSSLModel
    from casmi.models.inverse.bag.serve import _cross_pack_key, _pack_test_spectra
    from casmi.models.inverse.bag.train import arm_config

    pmz_p, pmz_n = 301.10, 299.08
    df = pl.DataFrame({
        "molecule_id": ["m0", "m0"],
        "precursor_mz": [pmz_p, pmz_n],
        "adduct": ["[M+H]+", "[M-H]-"],
        "ionization_mode": ["positive", "negative"],
        "collision_energy_ev": [20.0, 20.0],
        "ms2_mzs": [
            [100.0, 110.0, 120.0, 130.0, 140.0, 150.0, 160.0, 170.0],
            [200.0, 210.0, 220.0, 230.0, 240.0, 250.0, 260.0, 270.0],
        ],
        "ms2_normalized_intensities": [
            [1.0, 0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65],
            [1.0, 0.15, 0.12, 0.10, 0.08, 0.06, 0.04, 0.02],
        ],
    })
    spectra, neu, _, _ = _pack_test_spectra(df, ["[M+H]+", "[M-H]-"])
    us = sp.UnitShape(1, 1, 64, cross_peaks=6)
    sc = np.full((1, sp.MAX_SCANS), -1, np.int32)
    sc[0, :2] = [0, 1]

    v_g = {k: np.zeros(s, d) for k, (d, s) in us.fields().items()}
    c_g = sp.units(spectra, us, v_g, sc, neu[:1], True, 64, balanced_cross_pool=False)
    g_mzs = c_g["x_mz"][0, 1 : c_g["x_len"][0]]
    assert int((g_mzs >= 200.0).sum()) == 1

    v_b = {k: np.zeros(s, d) for k, (d, s) in us.fields().items()}
    c_b = sp.units(spectra, us, v_b, sc, neu[:1], True, 64, balanced_cross_pool=True)
    b_mzs = c_b["x_mz"][0, 1 : c_b["x_len"][0]]
    assert int((b_mzs < 200.0).sum()) == 3
    assert int((b_mzs >= 200.0).sum()) == 3
    sc_rev = sc.copy()
    sc_rev[0, :2] = [1, 0]
    v_b2 = {k: np.zeros(s, d) for k, (d, s) in us.fields().items()}
    c_b2 = sp.units(spectra, us, v_b2, sc_rev, neu[:1], True, 64, balanced_cross_pool=True)
    assert np.allclose(c_b["x_mz"][0, 1:7], c_b2["x_mz"][0, 1:7])

    cfg_v9 = arm_config("v9", 0)
    assert cfg_v9.model.balanced_cross_pool and cfg_v9.recipe.balanced_cross_pool
    assert cfg_v9.cross_z_reg == 5e-4 and cfg_v9.recipe.p_rare_adduct == 0.35
    m_v81 = BagModel(arm_config("v8_1", 0).model)
    m_v9 = BagModel(cfg_v9.model)
    assert _cross_pack_key(m_v81) != _cross_pack_key(m_v9)
    ssl_sd = MolSSLModel(MolSSLConfig(d_model=256, n_layers=6, n_heads=8, rich_bonds=True)).export_bag_state()
    own = m_v9.state_dict()
    assert all(k in own and own[k].shape == t.shape for k, t in ssl_sd.items())
    with torch.no_grad():
        m_v9.load_state_dict(ssl_sd, strict=False)
    cfg_v9_1 = arm_config("v9_1", 0)
    assert cfg_v9_1.cross_spec_grad_scale == 0.25 and cfg_v9_1.cross_z_reg == 7e-4
    assert cfg_v9_1.model.balanced_cross_pool and cfg_v9_1.recipe.p_rare_adduct == 0.40


def test_v10_s1_hard_sampling_and_cross_upgrades():
    from dataclasses import replace

    import torch

    from casmi.models.inverse.bag.batch import Shape
    from casmi.models.inverse.bag.data import _sample_window_cands
    from casmi.models.inverse.bag.mine_s1_hard import (
        _normalize_cand_bits,
        _unpack_bits_fast,
        _weighted_bank_queries,
    )
    from casmi.models.inverse.bag.model import BagConfig, BagModel, unpack_bits
    from casmi.models.inverse.bag.molecules import WORDS_COUNT
    from casmi.models.inverse.bag.serve import _cross_pack_key
    from casmi.models.inverse.bag.train import _bag_hidden_matrices, arm_config, objective
    from casmi.models.inverse.regularization import muon_parity

    cfg_v10 = arm_config("v10", 0)
    assert cfg_v10.model.cross_bit_summary and cfg_v10.model.cross_kv_ffn
    assert cfg_v10.recipe.s1_hard == 6 and cfg_v10.recipe.hard == 5 and cfg_v10.recipe.cands == 24
    assert cfg_v10.cross_spec_grad_scale == 0.35 and cfg_v10.cross_z_reg == 1e-3
    assert _cross_pack_key(BagModel(arm_config("v9_1", 0).model)) != _cross_pack_key(BagModel(cfg_v10.model))

    group_off = np.array([0, 40, 70], np.int64)
    group_formula = np.zeros((2, 16), np.int16)
    group_formula[0, 0] = 10
    group_formula[1, 0] = 11
    ident = np.arange(70, dtype=np.int64)
    ident[5] = 0
    ext_ok = np.zeros(0, np.bool_)
    ext_formula = np.zeros((0, 16), np.int16)
    lib_ok = np.zeros(0, np.bool_)
    lib_hide = np.zeros(0, np.int64)
    lib_mol = np.zeros(0, np.int64)
    mol_formula = np.zeros((1, 16), np.int16)
    s1_rows = np.array([0, 5, 1, 2, 3, 4, 6, 7, 8, 9, 45], np.int64)
    h_rows = np.array([3, 4, 10, 11, 12, 13, 14, 15], np.int64)
    ids = np.empty(24, np.int64)
    lw = np.empty(24, np.float32)
    xlw = np.empty(9, np.float32)
    _sample_window_cands(
        0, 70, 0, 2, 0, 0, 70, 0, 0, 0,
        group_formula[0], group_off, group_formula, ident, ext_ok, ext_formula,
        s1_rows, h_rows, 0, 0, lib_ok, lib_hide, lib_mol, mol_formula, 0,
        6, 5, 7, 5, 9, 0, np.uint64(12345), ids, lw, xlw,
    )
    valid = ids >= 0
    assert valid.all()
    assert ids[0] == 0
    assert len(set(ids.tolist())) == 24
    assert 5 not in ids.tolist()
    negs = ids[1:]
    same_negs = negs[negs < 40]
    other_negs = negs[negs >= 40]
    assert len(same_negs) == 18 and len(other_negs) == 5
    np.testing.assert_allclose(np.exp(lw[1:][negs < 40]).sum(), 38.0, rtol=1e-4)
    np.testing.assert_allclose(np.exp(lw[1:][negs >= 40]).sum(), 30.0, rtol=1e-4)
    x_negs = ids[1:9]
    np.testing.assert_allclose(np.exp(xlw[1:][x_negs < 40]).sum(), 38.0, rtol=1e-4)
    np.testing.assert_allclose(np.exp(xlw[1:][x_negs >= 40]).sum(), 30.0, rtol=1e-4)

    torch.manual_seed(0)
    mcfg_base = BagConfig(
        d_model=64, n_layers=2, n_heads=4, d_embed=64, mol_hidden=64, graph_d=64, graph_layers=2, graph_heads=4,
        cross_layers=2, cross_heads=4, cross_peaks=8, cross_tokens=16, fragment_cuts=2, use_ret=False,
        formula_laplace=True, formula_all_elements=True, bit_mlp_hidden=64, bit_bank_norm=True, count_bits=True,
        cross_physics=True, cross_attn_gate=True, cross_curve=True, cross_logit_cap=15.0, balanced_cross_pool=True,
        mz_rope=True, attn_gate=True, v0_res=True, mass_student_t=True, iso_physics=True,
    )
    mcfg_v10 = replace(mcfg_base, cross_bit_summary=True, cross_kv_ffn=True)
    m_base = BagModel(mcfg_base).eval()
    m_v10 = BagModel(mcfg_v10).eval()
    m_v10.load_state_dict(m_base.state_dict(), strict=False)

    sh = Shape(sp.UnitShape(2, 2, 16, cross_peaks=8), 7, 64, 4, 6, 4, True, False,
               word_cands=8, cross_cands=3, words=WORDS_COUNT, cross_peaks=8)
    buf = sh.empty()
    v = sh.views(buf)
    v["u_valid"][:] = True
    v["u_tok"][:] = [0, 16]
    v["u_mass"][:] = [300.1, 320.1]
    v["u_scans"][:] = [1, 1]
    v["sc_valid"][0] = True
    v["sc_valid"][sp.MAX_SCANS] = True
    v["sc_prec"][0] = 301.1
    v["sc_prec"][sp.MAX_SCANS] = 321.1
    v["tok_unit"][:16] = 0
    v["tok_unit"][16:] = 1
    v["tok_kind"][0] = sp.KIND_BAG
    v["tok_kind"][1] = sp.KIND_SCAN
    v["tok_kind"][2:6] = sp.KIND_PEAK
    v["tok_kind"][16] = sp.KIND_BAG
    v["tok_kind"][17] = sp.KIND_SCAN
    v["tok_kind"][18:22] = sp.KIND_PEAK
    v["tok_scan"][1:6] = 0
    v["tok_scan"][17:22] = sp.MAX_SCANS
    v["tok_mz"][2:6] = [100.1, 150.1, 200.1, 250.1]
    v["tok_mz"][18:22] = [110.1, 160.1, 210.1, 260.1]
    v["tok_int"][2:6] = [1.0, 0.5, 0.3, 0.2]
    v["tok_int"][18:22] = [1.0, 0.6, 0.4, 0.1]
    v["x_len"][:] = 5
    v["x_tok"][0, :5] = [0, 2, 3, 4, 5]
    v["x_tok"][1, :5] = [16, 18, 19, 20, 21]
    v["cand_valid"][:] = True
    v["cand_formula"][:, :, 0] = 10
    rng = np.random.default_rng(7)
    v["words"][:] = rng.integers(0, 1 << 30, size=v["words"].shape, dtype=np.int64)
    v["mol_valid"][:6] = True
    v["g_len"][:6] = 4
    for m_i in range(6):
        base_t = m_i * 4
        v["g_mol_tok"][m_i] = base_t
        v["g_tok"][m_i, :4] = np.arange(base_t, base_t + 4)
        v["g_kind"][base_t] = 1
        v["g_kind"][base_t + 1 : base_t + 4] = 2
        v["g_mol"][base_t : base_t + 4] = m_i
        v["g_feat"][base_t + 1 : base_t + 4, 0] = 6
    v["pair_unit"][:] = [0, 0, 0, 1, 1, 1]
    v["pair_mol"][:] = [0, 1, 2, 3, 4, 5]

    tv = {k: torch.from_numpy(a) for k, a in v.items()}
    tv_eval = dict(tv)
    tv_eval["words"] = tv["words"][:7]
    with torch.no_grad():
        u0, x0 = m_base.units(tv_eval)
        _, st0, va0 = m_base.molecules(tv_eval)
        y_base = m_base.cross_logits(x0, tv_eval, st0, va0, tv_eval["pair_unit"].long(), tv_eval["pair_mol"].long())
        u1, x1 = m_v10.units(tv_eval)
        _, st1, va1 = m_v10.molecules(tv_eval)
        y_v10_words = m_v10.cross_logits(
            x1, tv_eval, st1, va1, tv_eval["pair_unit"].long(), tv_eval["pair_mol"].long(), u=u1
        )
        assert torch.allclose(y_base, y_v10_words, atol=1e-5)

        words_2d = tv_eval["words"][:6]
        bits_2d = unpack_bits(words_2d, dtype=torch.float32)
        assert torch.equal(bits_2d, _unpack_bits_fast(words_2d, torch.float32))
        y_v10_bits = m_v10.cross_logits(
            x1, tv_eval, st1, va1, tv_eval["pair_unit"].long(), tv_eval["pair_mol"].long(), u=u1, pair_bits=bits_2d
        )
        assert torch.allclose(y_v10_words, y_v10_bits, atol=1e-6)

        q_w = _weighted_bank_queries(m_v10, u1["bit_query"])
        b_n = _normalize_cand_bits(bits_2d.clone(), m_v10.banks, True)
        fast_s = (q_w @ b_n.T) * (m_v10.bit_scale() / len(m_v10.banks))
        ref_s = m_v10.stage1_bits_and_jcov(u1, words_2d)["bit"]
        assert torch.allclose(fast_s, ref_s, atol=1e-4)

    hidden_ids = {id(p) for p in _bag_hidden_matrices(m_v10, adam_io=True)}
    assert id(m_v10.cross.bit_summary.weight) not in hidden_ids
    assert id(m_v10.cross.kv_out_proj.weight) not in hidden_ids
    assert id(m_v10.cross.kv_ffn[0][1].weight) in hidden_ids
    lr_sc, _ = muon_parity(m_v10)
    assert id(m_v10.cross.kv_ffn[0][-1].weight) in lr_sc

    m_v10.train()
    with torch.no_grad():
        m_v10.cross.bit_summary.weight.normal_(0, 0.05)
        m_v10.cross.kv_out_proj.weight.normal_(0, 0.05)
        m_v10.cross.kv_ffn[0][-1].weight.normal_(0, 0.05)
    tcfg = replace(
        arm_config("v10", 0),
        model=replace(mcfg_v10, cross_buckets=((4, 8), (2, 16))),
        recipe=replace(
            arm_config("v10", 0).recipe,
            s1_hard=0, hard=0, same=2, other=1, cross_cands=3, cuts=2, raw_iso=False, raw_iso_m2=False,
        ),
        units=2,
    )
    loss, _ = objective(m_v10, tcfg, tv)
    assert torch.isfinite(loss)
    loss.backward()
    assert float(m_v10.cross.bit_summary.weight.grad.abs().sum()) > 0.0
    assert float(m_v10.cross.kv_ffn[0][1].weight.grad.abs().sum()) > 0.0
    assert float(m_v10.cross.kv_out_proj.weight.grad.abs().sum()) > 0.0

    m_v10.zero_grad()
    u_d, x_d = m_v10.units(tv_eval)
    _, st_d, va_d = m_v10.molecules(tv_eval)
    cl = m_v10.cross_logits(
        x_d.detach(), tv_eval, st_d.detach(), va_d, tv_eval["pair_unit"].long(), tv_eval["pair_mol"].long(), u=u_d
    )
    cl.sum().backward()
    assert m_v10.bit_head[1].weight.grad is None or float(m_v10.bit_head[1].weight.grad.abs().sum()) == 0.0

    from rdkit import Chem
    from rdkit.Chem import Descriptors

    from casmi.models.inverse.bag.smiles_score import InMemoryMolecules

    smi_q = "C[N+](C)(C)C"
    imm = InMemoryMolecules.from_smiles([smi_q], workers=1, need_graphs=False)
    want_m = float(Descriptors.ExactMolWt(Chem.MolFromSmiles(smi_q)))
    assert abs(float(imm._masses[0]) - want_m) < 1e-6
    assert int(imm._charges[0]) == 1 and bool(imm.valid[0])
    big_smi = "C" * 140
    imm_big = InMemoryMolecules.from_smiles([big_smi], workers=1, need_graphs=True)
    assert bool(imm_big.valid[0]) and not bool(imm_big.has_graph[0])

    import polars as pl

    from casmi.models.inverse.bag.serve import _pack_test_spectra

    df_iso = pl.DataFrame({
        "molecule_id": ["mk", "mcl", "mform", "mdim"],
        "precursor_mz": [300.0, 300.0, 300.0, 600.0],
        "adduct": ["[M+K]+", "[M+Cl]-", "[M+CH2O2-H]-", "[2M+H]+"],
        "ionization_mode": ["positive", "negative", "negative", "positive"],
        "collision_energy_ev": [20.0, 20.0, 20.0, 20.0],
        "ms2_mzs": [[100.0, 300.0, 301.0034, 301.997], [100.0, 300.0, 301.0034], [100.0, 300.0, 301.0034], [100.0, 600.0, 601.0034]],
        "ms2_normalized_intensities": [[0.5, 1.0, 0.2, 0.09], [0.5, 1.0, 0.2], [0.5, 1.0, 0.2], [0.5, 1.0, 0.4]],
    })
    sp_iso, neu_iso, _, _ = _pack_test_spectra(df_iso, ["[M+K]+", "[M+Cl]-", "[M+CH2O2-H]-", "[2M+H]+"])
    iso_ok, iso_d = sp._adduct_iso_params(sp_iso)
    assert bool(iso_ok[0]) and bool(iso_ok[1]) and bool(iso_ok[2]) and not bool(iso_ok[3])
    assert float(iso_d[0, 3]) > 0.07
    assert float(iso_d[1, 3]) > 0.30
    assert float(iso_d[2, 0]) > 0.01
    us_iso = sp.UnitShape(4, 4, 32, cross_peaks=4)
    v_iso = {k: np.zeros(s, d) for k, (d, s) in us_iso.fields().items()}
    sc_iso = np.full((4, sp.MAX_SCANS), -1, np.int32)
    sc_iso[:, 0] = [0, 1, 2, 3]
    sp.units(sp_iso, us_iso, v_iso, sc_iso, neu_iso, True, 32, raw_iso=True, raw_iso_m2=True)
    obs = m_v10._bag_obs_iso({k: torch.from_numpy(a) for k, a in v_iso.items()}, 4)
    assert obs.shape == (4, 9)
    assert float(obs[0, 3]) == 1.0 and float(obs[1, 3]) == 1.0 and float(obs[2, 3]) == 1.0 and float(obs[3, 3]) == 0.0
    form_c18 = torch.zeros((4, 1, 16), dtype=torch.float32)
    form_c18[:, 0, 0] = 18.0
    ll_iso = m_v10.iso_loglik(obs[:, None], form_c18)
    assert torch.isfinite(ll_iso).all()
    assert float(ll_iso[3, 0]) == 0.0
    assert float(ll_iso[1, 0]) > -1.0

    from casmi.models.inverse.bag.serve import ServeEngine

    m_v10.eval()
    eng = object.__new__(ServeEngine)
    eng.dev = torch.device("cpu")
    eng._cross_pair_chunk = lambda: 2
    with torch.no_grad():
        u_f, x_f = m_v10.units(tv_eval)
        _, st_f, va_f = m_v10.molecules(tv_eval)
        v_p5 = dict(tv_eval)
        for k in ("x_ann", "x_frag", "x_fstat", "x_fmask", "x_fcore"):
            if k in tv_eval:
                v_p5[k] = tv_eval[k][:5]
        y_full_p5 = m_v10.cross_logits(
            x_f, v_p5, st_f, va_f, tv_eval["pair_unit"][:5].long(), tv_eval["pair_mol"][:5].long(), u=u_f
        ).numpy()
        y_mb = eng._run_cross_microbatched(m_v10, tv_eval, tv_eval, 5, torch.float32)
        np.testing.assert_allclose(y_mb, y_full_p5, atol=1e-5)
