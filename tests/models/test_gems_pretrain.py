from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from casmi.core.chem import PROTON
from casmi.models.inverse.bag.gems_pretrain import (
    ADDUCT_DROPOUT,
    LSH_BAGS_SCHEMA,
    MH_ADDUCT_IDX,
    N_ADDUCTS,
    GemsBatchShape,
    GemsLoader,
    GemsPack,
    GemsPretrainConfig,
    GemsPretrainModel,
    compute_exclusion_mask,
    default_gems_pack_dir,
    gems_bag_config,
    gems_hidden_matrices,
    gems_pretrain_objective,
    load_or_build_lsh_bags,
    save_gems_checkpoint,
)
from casmi.models.inverse.bag.model import BagConfig, BagModel
from casmi.models.inverse.bag.spectra import C13, C13_2, KIND_BAG, KIND_PEAK, KIND_SCAN, MAX_SCANS, UnitShape
from casmi.models.inverse.bag.train import arm_config, load_pretrain_init, pretrain_objective
from casmi.nn.training import EMA
from casmi.pipeline.crossfit import folds
from scripts.crossfit.pretrain_bag_gems import run_pretrain


def _write_synth_pack(root: Path, n_rows: int = 80, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    root.mkdir(parents=True, exist_ok=True)
    mz_parts = []
    int_parts = []
    offsets = np.zeros(n_rows + 1, np.int64)
    pmz = np.zeros(n_rows, np.float32)
    charge = np.zeros(n_rows, np.int8)
    lsh = np.zeros(n_rows, np.int64)
    for i in range(n_rows):
        if i < n_rows // 2:
            grp = i // 8
            lsh[i] = 1000 + grp
            p = 250.15 + 17.0 * grp + float(rng.uniform(-0.005, 0.005))
            charge[i] = 1 if (grp % 2 == 0) else 0
        else:
            lsh[i] = 100000 + i
            p = float(rng.uniform(120.0, 600.0))
            charge[i] = 1 if (i % 2 == 0) else 0
        pmz[i] = p
        n_frag = int(rng.integers(10, 28))
        frags = rng.uniform(50.0, p - 5.0, n_frag).astype(np.float32)
        extras = np.array([-1.0, p, p + C13, p + C13_2, p + 5.0], dtype=np.float32)
        m = np.concatenate([frags, extras])
        w_frags = rng.uniform(0.05, 0.9, n_frag).astype(np.float32)
        w_extras = np.array([0.5, 1.0, 0.35, 0.12, 0.8], dtype=np.float32)
        w = np.concatenate([w_frags, w_extras]).astype(np.float16)
        mz_parts.append(m)
        int_parts.append(w)
        offsets[i + 1] = offsets[i] + len(m)
    np.save(root / "mz.npy", np.concatenate(mz_parts).astype(np.float32))
    np.save(root / "inten.npy", np.concatenate(int_parts).astype(np.float16))
    np.save(root / "offsets.npy", offsets)
    np.save(root / "pmz.npy", pmz)
    np.save(root / "charge.npy", charge)
    np.save(root / "lsh.npy", lsh)
    return root


def _small_bag_cfg() -> BagConfig:
    return BagConfig(
        d_model=64,
        n_layers=2,
        n_heads=4,
        ffn_mult=2,
        dropout=0.0,
        attn_dropout=0.0,
        use_ret=False,
        bits=False,
        formula=False,
        cross_layers=0,
        graph_d=16,
        graph_layers=1,
        graph_heads=2,
        mol_hidden=8,
        mz_rope=True,
        attn_gate=True,
        v0_res=True,
        raw_iso=True,
        pretrain=True,
    )


def test_numba_pack_unitshape_iso_m2_and_pretrain_objective_grad(tmp_path: Path):
    pdir = _write_synth_pack(tmp_path / "pack", n_rows=80, seed=7)
    shape = GemsBatchShape(UnitShape(units=32, rows=4, row_len=256))
    buf = shape.empty()
    with GemsPack(pack_dir=pdir, held=-1, save_cache=True) as pack:
        stats = pack.pack_batch(shape, buf, seed=42, multi_frac=0.5, total_peaks=128, adduct_drop=ADDUCT_DROPOUT)
    assert stats["units"] > 0 and stats["scans"] > stats["units"] and stats["peaks"] > 0
    v = shape.views(buf)
    U = shape.units.units
    kind = v["tok_kind"]
    real = kind > 0
    assert (v["tok_unit"][~real] == U).all()
    assert ((v["tok_unit"][real] >= 0) & (v["tok_unit"][real] < stats["units"])).all()
    pk = kind == KIND_PEAK
    own = v["tok_scan"][pk]
    assert (v["tok_mz"][pk] > 0.0).all()
    assert (v["tok_mz"][pk] <= v["sc_prec"][own] + 2.0 + 1e-4).all()
    assert ((v["tok_int"][pk] > 0.0) & (v["tok_int"][pk] <= 1.0 + 1e-5)).all()
    sc_v = v["sc_valid"]
    assert sc_v.sum() == stats["scans"]
    assert (v["sc_ce"][sc_v] == 0.0).all()
    assert (v["sc_iso"][sc_v, 0] > 0.1).all()
    assert (v["sc_iso"][sc_v, 1] > 0.05).all()
    assert (v["sc_iso"][sc_v, 3] == 1.0).all()
    assert (v["sc_iso"][sc_v, 4] == 1.0).all()
    adducts = set(v["sc_adduct"][sc_v].tolist())
    assert adducts <= {MH_ADDUCT_IDX, N_ADDUCTS}
    assert N_ADDUCTS in adducts
    saw_mh = False
    saw_unk = False
    for u in range(stats["units"]):
        assert v["u_valid"][u]
        assert v["tok_kind"][v["u_tok"][u]] == KIND_BAG
        g0 = u * MAX_SCANS
        g1 = g0 + int(v["u_scans"][u])
        assert v["sc_valid"][g0:g1].all()
        adds = v["sc_adduct"][g0:g1]
        precs = v["sc_prec"][g0:g1]
        expected_mass = float(np.where(adds == MH_ADDUCT_IDX, precs - PROTON, precs).mean())
        assert np.isclose(v["u_mass"][u], expected_mass, atol=1e-2)
        if (adds == MH_ADDUCT_IDX).all():
            saw_mh = True
        if (adds == N_ADDUCTS).all():
            saw_unk = True
        scan_sigs = []
        for g in range(g0, g1):
            assert v["tok_kind"][v["sc_tok"][g]] == KIND_SCAN
            s_pk = pk & (v["tok_scan"] == g)
            assert s_pk.any()
            assert np.isclose(float(v["tok_int"][s_pk].max()), 1.0, atol=1e-4)
            scan_sigs.append((float(v["sc_prec"][g]), int(s_pk.sum()), float(v["tok_mz"][s_pk][0])))
        assert len(set(scan_sigs)) == len(scan_sigs)
    assert saw_mh and saw_unk

    vt = {k: torch.from_numpy(a) for k, a in v.items()}
    cfg_small = _small_bag_cfg()
    torch.manual_seed(0)
    bmodel = BagModel(cfg_small)
    loss_b, stats_b = pretrain_objective(bmodel, arm_config("pretrain_v5", held=0), vt)
    assert torch.isfinite(loss_b) and torch.isfinite(stats_b).all()
    loss_b.backward()
    spec_grads = [p.grad for p in bmodel.spec.parameters() if p.grad is not None]
    assert spec_grads and all(torch.isfinite(g).all() for g in spec_grads)
    assert any(g.abs().sum().item() > 0.0 for g in spec_grads)

    torch.manual_seed(1)
    gmodel = GemsPretrainModel(cfg_small, bag_loss=True)
    loss_g, stats_g = gems_pretrain_objective(gmodel, vt, mask_rate=0.30, bag_loss_weight=0.25)
    assert torch.isfinite(loss_g) and torch.isfinite(stats_g).all()
    assert float(stats_g[3]) > 0.0
    loss_g.backward()
    g_grads = [p.grad for p in gmodel.spec.parameters() if p.grad is not None]
    assert g_grads and all(torch.isfinite(g).all() for g in g_grads)
    assert any(g.abs().sum().item() > 0.0 for g in g_grads)
    hidden = gems_hidden_matrices(gmodel)
    assert hidden and all(min(p.shape) >= 16 for p in hidden)
    assert id(gmodel.spec.scan_ce.weight) not in {id(p) for p in hidden}


def test_real_gems_1000_slice_pack_and_forward():
    pdir = default_gems_pack_dir()
    if not (pdir / "mz.npy").exists():
        pytest.skip("gems_ssl_pack_v1 not present")
    shape = GemsBatchShape(UnitShape(units=64, rows=4, row_len=512))
    buf = shape.empty()
    with GemsPack(pack_dir=pdir, held=-1, max_rows=1000, save_cache=False) as pack:
        assert pack.n_rows == 1000
        assert pack.n_clusters > 0
        stats = pack.pack_batch(shape, buf, seed=123, multi_frac=0.5, total_peaks=384)
    assert stats["units"] > 0 and stats["scans"] > 0 and stats["peaks"] > 0
    v = shape.views(buf)
    for name, arr in v.items():
        if np.issubdtype(arr.dtype, np.floating):
            assert np.isfinite(arr).all(), f"non-finite values in {name}"
    vt = {k: torch.from_numpy(a) for k, a in v.items()}
    model = GemsPretrainModel(_small_bag_cfg(), bag_loss=True)
    loss, st = gems_pretrain_objective(model, vt, mask_rate=0.30, bag_loss_weight=0.25)
    assert torch.isfinite(loss) and torch.isfinite(st).all()
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_lsh_bags_atomic_cache_roundtrip(tmp_path: Path):
    pdir = _write_synth_pack(tmp_path / "pack", n_rows=60, seed=3)
    lsh = np.load(pdir / "lsh.npy")
    pmz = np.load(pdir / "pmz.npy")
    off1, rows1, nm1 = load_or_build_lsh_bags(pdir, lsh, pmz, tol=0.02, save_cache=True)
    cache_file = pdir / "lsh_bags_v1.npz"
    assert cache_file.exists()
    with np.load(cache_file, allow_pickle=False) as z:
        assert str(z["schema"]) == LSH_BAGS_SCHEMA
        assert int(z["n_rows"]) == len(pmz)
    off2, rows2, nm2 = load_or_build_lsh_bags(pdir, lsh, pmz, tol=0.02, save_cache=True)
    assert nm1 == nm2 and nm1 > 0
    assert np.array_equal(off1, off2)
    assert np.array_equal(rows1, rows2)
    sizes = np.diff(off1)
    assert (sizes[:nm1] >= 2).all()
    assert (sizes[nm1:] == 1).all()
    for c in range(nm1):
        r = rows1[off1[c] : off1[c + 1]]
        assert len(np.unique(lsh[r])) == 1
        assert float(pmz[r].max() - pmz[r].min()) <= 0.02 + 1e-5


def test_fold_exclusion_drops_matching_held_spectra_and_clusters(tmp_path: Path):
    pdir = tmp_path / "excl_pack"
    pdir.mkdir(parents=True, exist_ok=True)
    spectra_mz = [
        np.array([100.050, 150.075, 200.100, 249.800], np.float32),
        np.array([95.040, 180.090, 220.110], np.float32),
        np.array([310.200], np.float32),
        np.array([100.050, 150.130, 200.180], np.float32),
        np.array([100.050, 150.075, 200.100], np.float32),
        np.array([80.010, 110.020, 175.060, 249.900], np.float32),
        np.array([75.020, 120.060, 190.080], np.float32),
    ]
    spectra_int = [
        np.array([0.2, 0.9, 0.4, 1.0], np.float16),
        np.array([0.3, 1.0, 0.2], np.float16),
        np.array([1.0], np.float16),
        np.array([0.2, 1.0, 0.4], np.float16),
        np.array([0.2, 1.0, 0.4], np.float16),
        np.array([0.8, 0.6, 0.3, 1.0], np.float16),
        np.array([0.5, 1.0, 0.3], np.float16),
    ]
    pmz = np.array([250.100, 250.105, 310.200, 250.102, 250.160, 250.115, 420.300], np.float32)
    lsh = np.array([77, 77, 88, 99, 101, 102, 103], np.int64)
    charge = np.ones(7, np.int8)
    offsets = np.r_[0, np.cumsum([len(x) for x in spectra_mz])].astype(np.int64)
    g_mz = np.concatenate(spectra_mz)
    g_int = np.concatenate(spectra_int)
    np.save(pdir / "mz.npy", g_mz)
    np.save(pdir / "inten.npy", g_int)
    np.save(pdir / "offsets.npy", offsets)
    np.save(pdir / "pmz.npy", pmz)
    np.save(pdir / "charge.npy", charge)
    np.save(pdir / "lsh.npy", lsh)

    h_pmz = np.array([250.104, 310.212], np.float32)
    h_top = np.array(
        [
            [150.070, 175.050, -1.0],
            [310.204, -1.0, -1.0],
        ],
        np.float32,
    )
    excl = compute_exclusion_mask(g_mz, g_int, offsets, pmz, h_pmz, h_top, pmz_tol=0.02, peak_tol=0.015)
    assert excl.tolist() == [True, False, True, False, False, True, False]

    with GemsPack(pack_dir=pdir, held=-1, save_cache=False, exclude_mask=excl) as pack:
        kept_rows = set(pack.cluster_rows.tolist())
        assert 0 not in kept_rows
        assert 1 not in kept_rows
        assert 2 not in kept_rows
        assert 5 not in kept_rows
        assert kept_rows == {3, 4, 6}


def test_init_pretrain_checkpoint_compat_v6_and_held_enforcement(tmp_path: Path):
    bcfg = gems_bag_config(dropout=0.1)
    model = GemsPretrainModel(bcfg, bag_loss=True)
    params = [p for p in model.parameters() if p.requires_grad]
    ema = EMA(params, decay=0.99, fused=False)
    with torch.no_grad():
        for t in ema.avg:
            t.add_(0.123)
    expected_spec = {}
    with ema.applied():
        for k, v in model.state_dict().items():
            if k.startswith("spec.") and k != "spec.mask_token":
                expected_spec[k] = v.detach().clone()

    cfg_f0 = GemsPretrainConfig(held=0)
    ckpt_f0 = tmp_path / "gems_f0.pt"
    save_gems_checkpoint(
        ckpt_f0,
        model,
        ema,
        cfg_f0,
        {"step": 10, "fold_generation": folds.generation()},
        step=10,
        best_loss=1.5,
        include_resume=False,
    )
    raw_f0 = torch.load(ckpt_f0, map_location="cpu", weights_only=False)
    assert raw_f0["ema"] is None
    assert all(k.startswith("spec.") and k != "spec.mask_token" for k in raw_f0["model"])
    init_f0 = load_pretrain_init(ckpt_f0, held=0)
    assert set(init_f0) == set(expected_spec)
    for k, t in expected_spec.items():
        assert torch.allclose(init_f0[k], t)
    v6_model = BagModel(arm_config("v6", held=0).model)
    own = v6_model.state_dict()
    assert all(k in own and own[k].shape == t.shape for k, t in init_f0.items())
    v6_model.load_state_dict(init_f0, strict=False)

    with pytest.raises(AssertionError):
        load_pretrain_init(ckpt_f0, held=1)

    cfg_all = replace(cfg_f0, held=-1)
    ckpt_all = tmp_path / "gems_all.pt"
    save_gems_checkpoint(
        ckpt_all,
        model,
        ema,
        cfg_all,
        {"step": 10, "fold_generation": None},
        step=10,
        best_loss=1.5,
        include_resume=False,
    )
    init_all = load_pretrain_init(ckpt_all, held=-1)
    assert set(init_all) == set(expected_spec)
    with pytest.raises(AssertionError):
        load_pretrain_init(ckpt_all, held=0)


def test_gems_loader_forkserver_and_cpu_resume_roundtrip(tmp_path: Path):
    pdir = _write_synth_pack(tmp_path / "pack", n_rows=64, seed=11)
    shape = GemsBatchShape(UnitShape(units=24, rows=2, row_len=256))
    l0 = GemsLoader(pack_dir=pdir, shape=shape, held=-1, workers=0, seed=5, save_cache=True)
    b0 = [(step, buf.copy(), st) for step, buf, st in l0.iter_batches(0, 4)]
    l2 = GemsLoader(pack_dir=pdir, shape=shape, held=-1, workers=2, seed=5, save_cache=True)
    b2 = [(step, buf.copy(), st) for step, buf, st in l2.iter_batches(0, 4)]
    assert len(b0) == len(b2) == 4
    for (s0, a0, st0), (s2, a2, st2) in zip(b0, b2, strict=True):
        assert s0 == s2
        assert st0 == st2
        assert np.array_equal(a0, a2)

    run_dir = tmp_path / "run_cpu"
    cfg1 = GemsPretrainConfig(
        held=-1,
        rows=2,
        row_len=256,
        units=24,
        steps=2,
        warmup_steps=1,
        ema_steps=4,
        workers=0,
        log_every=1,
        save_every=2,
        seed=9,
    )
    info1 = run_pretrain(
        cfg1,
        run_dir,
        pack_dir=pdir,
        resume=False,
        device="cpu",
        use_compile=False,
        use_graph=False,
    )
    assert info1["step"] == 2
    assert (run_dir / "last.pt").exists()
    assert (run_dir / "best.pt").exists()
    assert math.isfinite(float(info1["best_loss"]))

    cfg2 = replace(cfg1, steps=4)
    info2 = run_pretrain(
        cfg2,
        run_dir,
        pack_dir=pdir,
        resume=True,
        device="cpu",
        use_compile=False,
        use_graph=False,
    )
    assert info2["step"] == 4
    init = load_pretrain_init(run_dir / "best.pt", held=-1)
    v6_model = BagModel(arm_config("v6", held=0).model)
    own = v6_model.state_dict()
    assert all(k in own and own[k].shape == t.shape for k, t in init.items())
