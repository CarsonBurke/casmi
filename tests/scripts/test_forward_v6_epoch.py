"""Unit tests for Forward-v6 (`library_open_v2` epoch builder, exact edge counter, weighting & drop-in serving)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi.e2s.gpumatch import count_rows, match
from casmi.e2s.kpack import (
    Costs,
    PackedSpectra,
    PackedStore,
    RaggedCollator,
    RaggedShape,
    pack_store,
)
from casmi.forward.physics_v5 import ForwardPhysicsV5, PhysicsV5Config
from casmi.molstore import MolStore, build_store
from casmi.spectra import MAX_CE_VALUES, AdductVocab, SpectrumStore
from casmi.v8_unify.serve_engines import is_forward_v5_checkpoint

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts.forward_v6.build_libopen2_epoch import (  # noqa: E402
    FORMAT,
    I_H,
    I_O,
    count_edges_exact_cpu,
    filter_clean_libopen2_structures,
    open_libopen2_epoch,
    write_packed_spectra_fast,
)
from scripts.forward_v6.train_v6 import build_v6_scan_weights  # noqa: E402


def _make_tiny_spectra(tmp_path: Path) -> SpectrumStore:
    """Create a tiny valid SpectrumStore on disk with [M+H]+, [M+Na]+, and [M-H]- scans."""
    out = tmp_path / "spectra_store"
    out.mkdir(parents=True)
    adducts = ["[M+H]+", "[M+Na]+", "[M-H]-"]
    (out / "adducts.txt").write_text("\n".join(adducts))
    mzs = [
        np.array([60.0211, 79.0542, 121.0284, 181.0495], dtype=np.float64),
        np.array([85.0284, 139.0389, 203.0315], dtype=np.float64),
        np.array([59.0139, 93.0346, 137.0244, 179.0350], dtype=np.float64),
    ]
    ints = [
        np.array([0.2, 0.5, 1.0, 0.8], dtype=np.float32),
        np.array([0.4, 0.7, 1.0], dtype=np.float32),
        np.array([0.3, 0.6, 1.0, 0.5], dtype=np.float32),
    ]
    off = np.r_[0, np.cumsum([len(x) for x in mzs])].astype(np.int64)
    np.save(out / "peak_off.npy", off)
    np.save(out / "mz.npy", np.concatenate(mzs))
    np.save(out / "intensity.npy", np.concatenate(ints))
    ce = np.full((3, MAX_CE_VALUES), np.nan, dtype=np.float32)
    ce[0, 0] = 20.0
    ce[1, 0] = 40.0
    np.save(out / "ce.npy", ce)
    meta = pl.DataFrame(
        {
            "spec_id": [0, 1, 2],
            "mol_id": [0, 0, 1],
            "lib": ["gnps", "gnps-multiplex_ext", "riken"],
            "domain": ["orbitrap", "orbitrap", "qtof"],
            "high_res": [True, True, True],
            "adduct": adducts,
            "mode": ["positive", "positive", "negative"],
            "precursor_mz": [181.0495, 203.0315, 179.0350],
            "ppm": [1.0, 1.0, 1.0],
            "n_peaks": [4, 3, 4],
            "adduct_id": [0, 1, 2],
            "lib_id": [0, 1, 2],
            "domain_id": [1, 1, 2],
        }
    )
    meta.write_parquet(out / "meta.parquet")
    assert AdductVocab(adducts).names == adducts
    return SpectrumStore(out)


def test_count_edges_exact_cpu_matches_gpumatch(tmp_path: Path) -> None:
    """Numba exact CPU edge counter must match `casmi.e2s.gpumatch.match` bit-for-bit."""
    smis = ["CC(=O)Oc1ccccc1C(=O)O", "O=C(O)c1ccccc1O"]  # aspirin, salicylic acid
    ms_dir = tmp_path / "molstore"
    build_store(smis, ms_dir, workers=1, chunk=2)
    ms = MolStore(ms_dir)
    pk_dir = tmp_path / "packed"
    pack_store([(ms, 0), (ms, 1)], pk_dir, threads=1, sort_formulas=True)
    pstore = PackedStore(pk_dir)

    raw_spec = _make_tiny_spectra(tmp_path)
    ps_fast = write_packed_spectra_fast(raw_spec, tmp_path / "ps_fast", np.array([0, 1, 2], dtype=np.int64), workers=1)
    ps_ref = PackedSpectra.build(raw_spec, np.array([0, 1, 2], dtype=np.int64))
    assert np.array_equal(ps_fast.mz, ps_ref.mz)
    assert np.array_equal(ps_fast.w, ps_ref.w)
    assert np.array_equal(ps_fast.off, ps_ref.off)

    i_mol = np.array([0, 0, 1, 1], dtype=np.int64)
    i_spec = np.array([0, 1, 2, 0], dtype=np.int64)
    edges_cpu, max_hits = count_edges_exact_cpu(
        i_mol,
        i_spec,
        np.asarray(pstore.formula_off),
        np.asarray(pstore.formula_mass),
        np.ascontiguousarray(pstore.formulas[:, I_H]),
        np.ascontiguousarray(pstore.formulas[:, I_O]),
        np.asarray(ps_fast.off),
        np.asarray(ps_fast.mz),
        np.asarray(ps_fast.precursor_mz),
        np.asarray(ps_fast.charge),
        np.asarray(ps_fast.carrier_mass),
        np.asarray(ps_fast.carrier_h),
    )

    # Compare each instance individually against `casmi.e2s.gpumatch.match`
    for k in range(len(i_mol)):
        m_arr = i_mol[k : k + 1]
        s_arr = i_spec[k : k + 1]
        costs = Costs.of(pstore, ps_fast, m_arr, s_arr)
        sh = RaggedShape.fit(costs, 100_000, 1.0, 256, 256)
        coll = RaggedCollator(pstore, ps_fast, sh)
        buf = np.zeros(coll.nbytes, dtype=np.uint8)
        coll(m_arr, s_arr, out=buf)
        views = sh.views(torch.from_numpy(buf))
        bx = count_rows(views, sh)
        _, stats = match(bx, edges=max(16, int(edges_cpu[k]) + 16), hits=max(4, max_hits))
        assert int(stats["edge_overflow"].item()) == 0
        assert int(stats["hit_overflow"].item()) == 0
        assert int(edges_cpu[k]) == int(stats["edges"].item()), f"Mismatch at inst {k}"


def test_v6_scan_weights_and_dropin_checkpoint(tmp_path: Path) -> None:
    """Balanced scan weights & 22.3M Forward-v6 checkpoint format pass all contracts."""
    meta = pl.DataFrame(
        {
            "scan_id": [10, 11, 12, 13],
            "mol_id": [0, 0, 1, 2],
            "lib": ["enveda-180", "enveda-180", "gnps-multiplex_ext", "riken"],
            "domain": ["timstof", "timstof", "orbitrap", "qtof"],
            "adduct": ["[M+H]+", "[M+H]+", "[M+Na]+", "[M-H]-"],
            "mass": [300.0, 300.0, 700.0, 600.0],
        }
    )
    meta_p = tmp_path / "scan_meta.parquet"
    meta.write_parquet(meta_p)
    roster = np.array([[0, 10], [0, 11], [1, 12], [2, 13]], dtype=np.int64)
    w, info = build_v6_scan_weights(roster, meta_p)
    assert w.shape == (4,)
    assert np.isfinite(w).all() and (w > 0).all()
    assert abs(float(w.mean()) - 1.0) < 1e-5
    # Heavy minor-adduct multiplex and heavy QTOF must outweigh repeated synthetic timsTOF
    assert w[2] > w[0] and w[3] > w[0]
    assert info["slices"]["enveda_180_all"]["effective_share"] < info["slices"]["enveda_180_all"]["raw_share"]

    # Verify Forward-v6 config instantiates cleanly and passes `is_forward_v5_checkpoint`
    cfg = PhysicsV5Config(
        d_model=384,
        n_layers=8,
        n_heads=12,
        attn_pool_heads=6,
        n_adducts=22,
        library=False,
        noise_gate="peak",
        d_pair=256,
        frag_layers=3,
        frag_heads=8,
        frag_cascade=True,
        frag_cascade_dag="hybrid",
        n_energies=3,
        grass_tau=0.0005,
        censored_floor=False,
        absence_weight=0.20,
        energy_before_hidden=True,
        ce_noise_summary=True,
        ce_param_temp=4.0,
        no_ce_quadrature=True,
        learned_stepped_weights=True,
        denoise_mode="ABC",
        use_latent_ce=True,
        ce_aux_weight=0.10,
    )
    net = ForwardPhysicsV5(cfg)
    assert 20_000_000 <= sum(p.numel() for p in net.parameters()) <= 25_000_000
    ckpt_p = tmp_path / "dummy_v6.pt"
    torch.save({"config": {"format": "casmi-forward-v5-physics-v1", "model": cfg.__dict__}, "weights": {}}, ckpt_p)
    assert is_forward_v5_checkpoint(ckpt_p)


def test_filter_clean_libopen2_structures_enforces_h2_alias_closure() -> None:
    """Opaque-H2 alias closure must drop both tautomer canonical metric_key aliases and train_ik14s aliases."""
    # 2-pyridone vs 2-hydroxypyridine share canonical metric_key() despite different raw InChIKey14s
    st = pl.DataFrame(
        {
            "mol_id": [0, 1, 2, 3],
            "key": ["UBQKCCHYAOITMY", "FAKEKEYTWO0001", "FAKEKEYTHREE02", "BSYNRYMUTXBXSQ"],
            "smiles": [
                "O=c1cccc[nH]1",        # mol 0: dropped by h2_drop
                "Oc1ccccn1",            # mol 1: tautomer of mol 0 (h2_drop=False, raw key differs!)
                "CCO",                  # mol 2: clean smiles, but train_ik14s hits mol 0's alias
                "CC(=O)Oc1ccccc1C(=O)O",  # mol 3: genuinely clean aspirin
            ],
            "mass": [95.037, 95.037, 46.042, 180.042],
            "train_ik14s": [
                ["UBQKCCHYAOITMY", "ALIASFROMH2000"],
                ["FAKEKEYTWO0001"],
                ["FAKEKEYTHREE02", "ALIASFROMH2000"],
                ["BSYNRYMUTXBXSQ"],
            ],
        }
    )
    h2_drop = np.array([True, False, False, False], dtype=np.bool_)
    st_clean, stats = filter_clean_libopen2_structures(st, h2_drop, set(), set(), workers=1)
    assert st_clean["mol_id"].to_list() == [3]
    assert stats["n_alias_dropped_post_mask"] == 2
    assert stats["n_clean_owners"] == 1


def test_open_libopen2_epoch_fails_closed_without_h2_alias_closure_check(tmp_path: Path) -> None:
    """`open_libopen2_epoch` must fail closed with RuntimeError if `h2_alias_closure_leak_check` is missing or non-zero."""
    import json

    import pytest

    from casmi.omni.startup import STEP_CODEC

    base_manifest = {
        "format": FORMAT,
        "codec": list(STEP_CODEC),
        "audit": {
            "v4_leak_check": 0,
            "h2_mask_leak_check": 0,
            "copy_scan_leak_check": 0,
            "owner_leak_check": 0,
        },
    }
    ep_missing = tmp_path / "epoch_missing"
    ep_missing.mkdir()
    (ep_missing / "manifest.json").write_text(json.dumps(base_manifest))
    with pytest.raises(RuntimeError, match="h2_alias_closure_leak_check"):
        open_libopen2_epoch(ep_missing)

    ep_nonzero = tmp_path / "epoch_nonzero"
    ep_nonzero.mkdir()
    bad_manifest = {
        **base_manifest,
        "audit": {**base_manifest["audit"], "h2_alias_closure_leak_check": 1},
    }
    (ep_nonzero / "manifest.json").write_text(json.dumps(bad_manifest))
    with pytest.raises(RuntimeError, match="h2_alias_closure_leak_check"):
        open_libopen2_epoch(ep_nonzero)
