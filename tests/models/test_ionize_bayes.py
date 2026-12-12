"""Unit tests for casmi.ionize: scale invariance, zero-RDKit acid-base motifs, and model/scorer parity."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from casmi.ionize.features import (
    N_PHYSCHEM,
    PHYSCHEM_NAMES,
    WL_DIM,
    collate_graphs_numba,
    extract_physchem_and_wl,
    graph_from_smiles,
)
from casmi.ionize.model import IonizeBayesConfig, IonizeBayesNet, PARAM_DIM
from casmi.ionize.score import ScanInput, extract_bag_observation, is_valid_bpi, score_bag

IDX = {name: i for i, name in enumerate(PHYSCHEM_NAMES)}


def test_bpi_scale_invariance():
    """Multiplying all raw BPIs by any positive constant must produce identical observations and scores."""
    base_scans = [
        ScanInput("[M+H]+", "positive", 8.4e5, (20.0,), prec_tic=0.45),
        ScanInput("[M+H]+", "positive", 5.1e5, (40.0,), prec_tic=0.08),
        ScanInput("[M+H]+", "positive", 2.2e5, (60.0,), prec_tic=0.005),
        ScanInput("[M+H]+", "positive", 6.0e5, (20.0, 40.0, 60.0), prec_tic=0.15),
        ScanInput("[M-H]-", "negative", 1.2e5, (20.0,), prec_tic=0.30),
        ScanInput("[M+Na]+", "positive", 4.5e4, (20.0,), prec_tic=0.80),
        ScanInput("[M+CH2O2-H]-", "negative", 2.1e5, (20.0,), prec_tic=0.20),
    ]
    obs0 = extract_bag_observation(base_scans)
    assert obs0.pol_obs is not None
    assert len(obs0.adduct_obs) == 2  # Na/H and Form/M-H
    assert len(obs0.ce_bpi_obs) == 3  # 20->40, 40->60, 20->60
    assert len(obs0.step_bpi_obs) == 1
    assert len(obs0.prec_bpi_obs) == 3

    rng = np.random.default_rng(42)
    params = rng.normal(size=(16, PARAM_DIM)).astype(np.float32) * 0.5
    lsb = np.log(np.array([2.0, 2.0, 0.7, 0.6, 2.0, 1.5], dtype=np.float64))
    nu = np.full(6, 6.0, dtype=np.float64)
    sc0 = score_bag(params, obs0, lsb, nu, use_hetero=False)

    for scale in (1e-5, 3.14159265, 1e7):
        scaled = [
            ScanInput(s.adduct, s.mode, s.bpi * scale, s.ce, prec_tic=s.prec_tic, is_gnps=s.is_gnps)
            for s in base_scans
        ]
        obs_s = extract_bag_observation(scaled)
        sc_s = score_bag(params, obs_s, lsb, nu, use_hetero=False)
        for k in sc0:
            np.testing.assert_allclose(sc_s[k], sc0[k], rtol=1e-11, atol=1e-11)
            assert abs(float(np.mean(sc_s[k]))) < 1e-10


def test_single_scan_zero_fallback():
    """A single [M+H]+ scan with no CE produces exact 0.0 on all BPI-ratio, CE, and minor-presence channels."""
    obs = extract_bag_observation([ScanInput("[M+H]+", "positive", 5e5, (), prec_tic=float("nan"))])
    assert not obs.has_bpi_ratio
    assert obs.presence_bits == (1, 0, 0, 0, 0, 0)
    rng = np.random.default_rng(7)
    params = rng.normal(size=(8, PARAM_DIM)).astype(np.float32)
    lsb = np.zeros(6)
    nu = np.full(6, 6.0)
    sc = score_bag(params, obs, lsb, nu)
    for k in ("ll_pol", "ll_adduct", "ll_ce_bpi", "ll_step_bpi", "ll_bpi_only", "ll_prec_surv", "ll_pres_minor"):
        np.testing.assert_array_equal(sc[k], np.zeros(8))


def test_gnps_sentinel_filter():
    """GNPS sentinel BPIs (1, 100, 999, 1000, 10000) are rejected; valid BPIs are accepted."""
    for v in (1.0, 50.0, 100.0, 999.0, 1000.0, 10000.0, 0.0, -5.0, float("nan")):
        assert not is_valid_bpi(v, is_gnps=True)
    assert is_valid_bpi(25432.0, is_gnps=True)
    assert is_valid_bpi(1001.0, is_gnps=False)
    assert not is_valid_bpi(0.0, is_gnps=False)


def test_physchem_acid_base_and_lability_motifs():
    """Zero-RDKit Numba extractor detects canonical acidic, basic, chelating, and labile motifs from packed graphs."""
    mols = [
        "O=C(O)c1ccccc1",                           # 0: benzoic acid
        "Oc1ccccc1",                                # 1: phenol
        "CCN(CC)CC",                                # 2: triethylamine
        "c1ccncc1",                                 # 3: pyridine
        "c1ccc2[nH]ccc2c1",                         # 4: indole
        "OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O",   # 5: glucose
        "NS(=O)(=O)c1ccccc1",                       # 6: benzenesulfonamide
        "CC(=O)OC",                                 # 7: methyl acetate
        "Nc1ccccc1",                                # 8: aniline
        "",                                         # 9: empty graph safety
    ]
    g = graph_from_smiles(mols)
    rows = np.arange(len(mols), dtype=np.int64)
    phys, wo, wi, wv = extract_physchem_and_wl(g, rows, wl_dim=WL_DIM)
    assert phys.shape == (len(mols), N_PHYSCHEM)
    assert np.isfinite(phys).all()
    assert len(wo) == len(mols) + 1
    assert wo[-1] == len(wi) == len(wv)

    assert phys[0, IDX["n_carboxylic_acid"]] > 0.5
    assert phys[0, IDX["n_phenol"]] == 0.0
    assert phys[1, IDX["n_phenol"]] > 0.5
    assert phys[1, IDX["n_carboxylic_acid"]] == 0.0
    assert phys[2, IDX["n_tert_aliph_amine"]] > 0.5
    assert phys[3, IDX["n_basic_arom_n"]] > 0.5
    assert phys[3, IDX["n_acidic_arom_nh"]] == 0.0
    assert phys[4, IDX["n_acidic_arom_nh"]] > 0.5
    assert phys[4, IDX["n_basic_arom_n"]] == 0.0
    assert phys[5, IDX["n_glycosidic_acetal"]] > 0.5
    assert phys[5, IDX["n_vicinal_diol"]] > 0.5
    assert phys[5, IDX["n_aliph_oh"]] > 1.0
    assert phys[6, IDX["n_sulfonamide_nh"]] > 0.5
    assert phys[7, IDX["n_ester_acyclic"]] > 0.5
    assert phys[8, IDX["n_aniline"]] > 0.5
    np.testing.assert_array_equal(phys[9], np.zeros(N_PHYSCHEM, np.float32))


def test_model_forward_and_anchor_pinning():
    """IonizeBayesNet runs cleanly on packed graphs (including an empty graph) and pins enveda-180 offset to 0."""
    mols = ["O=C(O)c1ccccc1", "CCN(CC)CC", "OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O", ""]
    g = graph_from_smiles(mols)
    rows = np.arange(len(mols), dtype=np.int64)
    phys, wo, wi, wv = extract_physchem_and_wl(g, rows)
    af, ab, es, ed, ef = collate_graphs_numba(g.atom_feat, g.atom_off, g.bonds, g.bond_feat, g.bond_off, rows)

    cfg = IonizeBayesConfig(d_gnn=32, n_gnn_layers=2, d_wl=32, d_phys=32, d_trunk=64)
    model = IonizeBayesNet(cfg)
    # Perturb raw offsets and verify row 0 (enveda-180) and col 0 ([M+H]+) remain pinned to 0
    with torch.no_grad():
        model.lib_alpha_off.fill_(1.23)
        model.lib_prec_off.fill_(0.77)
        model.lib_pres_off.fill_(-0.55)
    assert torch.all(model.get_lib_alpha_off()[0] == 0.0)
    assert torch.all(model.get_lib_alpha_off()[:, 0] == 0.0)
    assert torch.all(model.get_lib_prec_off()[0] == 0.0)
    assert torch.all(model.get_lib_pres_off()[0] == 0.0)

    out = model(
        torch.as_tensor(af),
        torch.as_tensor(ab, dtype=torch.long),
        torch.as_tensor(es, dtype=torch.long),
        torch.as_tensor(ed, dtype=torch.long),
        torch.as_tensor(ef),
        torch.as_tensor(wi.astype(np.int64)),
        torch.as_tensor(wv),
        torch.as_tensor(wo[:-1]),
        torch.as_tensor(phys),
    )
    assert out.shape == (len(mols), PARAM_DIM)
    assert torch.isfinite(out).all()
    # Heteroscedastic delta_log_sigma is strictly bounded by hetero_clamp
    assert float(out[:, 27:33].abs().max().item()) <= cfg.hetero_clamp + 1e-6
    # Backward pass check
    out.pow(2).mean().backward()
    grad_ok = any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert grad_ok

    # Coupled physical ionization latent (v3) forward + backward + reg check
    cfg_c = IonizeBayesConfig(d_gnn=32, n_gnn_layers=2, d_wl=32, d_phys=32, d_trunk=64, coupled_latent=True)
    model_c = IonizeBayesNet(cfg_c)
    out_c = model_c(
        torch.as_tensor(af),
        torch.as_tensor(ab, dtype=torch.long),
        torch.as_tensor(es, dtype=torch.long),
        torch.as_tensor(ed, dtype=torch.long),
        torch.as_tensor(ef),
        torch.as_tensor(wi.astype(np.int64)),
        torch.as_tensor(wv),
        torch.as_tensor(wo[:-1]),
        torch.as_tensor(phys),
    )
    assert out_c.shape == (len(mols), PARAM_DIM)
    assert torch.isfinite(out_c).all()
    assert model_c._last_res_reg is not None
    (out_c.pow(2).mean() + model_c._last_res_reg).backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in model_c.parameters())
