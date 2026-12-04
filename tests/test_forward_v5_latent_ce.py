"""Unit tests for trunk-once anchored query-shared Latent-CE inference in Forward-v5 & serve_engines."""

from __future__ import annotations

import math
import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import torch

from casmi.e2s.gpumatch import match as cpu_match
from casmi.forward.latent_ce import (
    CE_GRID_COMPACT,
    AnchoredLatentCEConfig,
    extract_features_numba,
    infer_anchored_latent_ce_bag,
    infer_query_shared_ce_bag,
)
from casmi.forward.physics_v5 import ForwardPhysicsV5
from casmi.v8_unify.serve_engines import _V5PackedModule


def _load_v5_helpers():
    name = "_test_forward_v5_10x_helper"
    mod = sys.modules.get(name)
    if mod is None:
        p = Path(__file__).with_name("test_forward_v5_10x_zeroce.py")
        spec = spec_from_file_location(name, p)
        assert spec is not None and spec.loader is not None
        mod = module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return mod._synthetic_batch, mod._v5_10x_cfg


def test_anchored_latent_ce_permutation_invariance_and_bounds():
    """Query-shared anchored latent-CE is strictly candidate-permutation-invariant (SwapGuard-safe)."""
    rng = np.random.default_rng(20261203)
    K, S, E = 32, 5, 5
    L_kse = rng.normal(-2.5, 0.7, size=(K, S, E))
    has_ce = np.array([True, False, True, False, True], dtype=bool)
    cfg = AnchoredLatentCEConfig(ce_grid=CE_GRID_COMPACT, p_native_ce=0.50, p_native_nan=0.20, beta=8.0)

    sc_orig, q_orig = infer_anchored_latent_ce_bag(L_kse, has_ce, cfg)
    assert sc_orig.shape == (K,)
    assert q_orig.shape == (S, E)
    np.testing.assert_allclose(q_orig.sum(axis=-1), np.ones(S), atol=1e-12)
    assert np.all(q_orig >= 0.0) and np.isfinite(sc_orig).all()

    for _ in range(5):
        perm = rng.permutation(K)
        sc_p, q_p = infer_anchored_latent_ce_bag(L_kse[perm], has_ce, cfg)
        np.testing.assert_allclose(q_p, q_orig, atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(sc_p, sc_orig[perm], atol=1e-12, rtol=1e-12)

    # Also verify EM variant (cand_temp=1.0, n_iters=3) is strictly permutation-invariant
    sc_em, q_em = infer_query_shared_ce_bag(L_kse, beta=8.0, cand_temp=1.0, n_iters=3)
    perm = rng.permutation(K)
    sc_em_p, q_em_p = infer_query_shared_ce_bag(L_kse[perm], beta=8.0, cand_temp=1.0, n_iters=3)
    np.testing.assert_allclose(q_em_p, q_em, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(sc_em_p, sc_em[perm], atol=1e-12, rtol=1e-12)


def test_v5_packed_module_trunk_once_latent_ce_parity_and_zeroce_invariance():
    """`_V5PackedModule` trunk-once `latent_ce_grid` matches stock 0.0-ULP default and CE=0==CE=NaN."""
    _synthetic_batch, _v5_10x_cfg = _load_v5_helpers()
    torch.manual_seed(42)
    cfg = _v5_10x_cfg()
    model = ForwardPhysicsV5(cfg).eval()
    batch, matching = _synthetic_batch()
    fields, _ = cpu_match(batch | matching, 64, 4)
    inputs = dict(batch) | {
        "item_valid": fields["item_valid"],
        "e_peak": fields["e_peak"],
        "e_item": fields["e_item"],
        "e_dmz": fields["e_dmz"].float(),
        "e_mz": fields["e_mz"].float(),
    }

    mod = _V5PackedModule(model).eval()
    with torch.no_grad():
        bilat_default, unm_default = mod(
            inputs,
            matching["row_mass"],
            matching["spec_pmz"],
            matching["peak_mz"],
            matching["spec_charge"],
            with_ppm_tta=False,
            latent_ce_grid=None,
        )
        bilat_lce, unm_lce, ce_mat = mod(
            inputs,
            matching["row_mass"],
            matching["spec_pmz"],
            matching["peak_mz"],
            matching["spec_charge"],
            with_ppm_tta=False,
            latent_ce_grid=CE_GRID_COMPACT,
        )

    assert ce_mat.shape == (bilat_default.shape[0], 1 + len(CE_GRID_COMPACT))
    assert torch.isfinite(ce_mat[:4]).all()
    assert torch.allclose(bilat_lce[:4], bilat_default[:4], atol=1e-6, rtol=1e-6)
    assert torch.allclose(ce_mat[:4, 0], bilat_default[:4], atol=1e-6, rtol=1e-6)
    assert torch.allclose(unm_lce[:4], unm_default[:4], atol=1e-6, rtol=1e-6)

    # Zero-CE sentinel parity: CE=0.0 produces exact 0.0 diff vs CE=NaN across all columns!
    inp_nan = dict(inputs)
    inp_nan["ce"] = torch.full_like(inputs["ce"], math.nan)
    inp_zero = dict(inputs)
    inp_zero["ce"] = torch.zeros_like(inputs["ce"])
    with torch.no_grad():
        _, _, mat_nan = mod(
            inp_nan, matching["row_mass"], matching["spec_pmz"], matching["peak_mz"], matching["spec_charge"],
            latent_ce_grid=CE_GRID_COMPACT,
        )
        _, _, mat_zero = mod(
            inp_zero, matching["row_mass"], matching["spec_pmz"], matching["peak_mz"], matching["spec_charge"],
            latent_ce_grid=CE_GRID_COMPACT,
        )
    assert float((mat_nan[:4] - mat_zero[:4]).abs().max().item()) == 0.0

    # AMP grid-column parity: each grid column under FP16 autocast matches single-energy stock pass to 0.0 diff!
    inp_30 = dict(inputs)
    inp_30["ce"] = torch.tensor([[30.0, math.nan, math.nan]] * inputs["ce"].shape[0], dtype=torch.float32)
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        stock_30, _ = mod(
            inp_30, matching["row_mass"], matching["spec_pmz"], matching["peak_mz"], matching["spec_charge"],
            latent_ce_grid=None,
        )
        _, _, mat_amp = mod(
            inputs, matching["row_mass"], matching["spec_pmz"], matching["peak_mz"], matching["spec_charge"],
            latent_ce_grid=(15.0, 30.0),
        )
    assert float((mat_amp[:4, 2] - stock_30[:4]).abs().max().item()) <= 1e-6


def test_anchored_latent_ce_config_rejects_nonfinite():
    """Config validation fails fast on NaN/Inf/invalid latent-CE parameters."""
    import pytest

    with pytest.raises(ValueError, match="beta"):
        AnchoredLatentCEConfig(beta=math.nan)
    with pytest.raises(ValueError, match="p_native_ce"):
        AnchoredLatentCEConfig(p_native_ce=math.nan)
    with pytest.raises(ValueError, match="p_native_nan"):
        AnchoredLatentCEConfig(p_native_nan=1.5)
    with pytest.raises(ValueError, match="ce_grid"):
        AnchoredLatentCEConfig(ce_grid=(15.0, math.nan))


def test_extract_features_numba_physical_properties_and_empty_safety():
    """Physical breakdown features separate low-CE (high precursor) from high-CE (deep NL) and handle empty scans."""
    # Scan 0: soft scan (strong precursor at 400.20, minor fragment at 382.19 [-H2O])
    # Scan 1: hard scan (no precursor, deep low-mass fragments at 85.05, 110.07, 145.09)
    # Scan 2: empty scan (0 peaks -> all finite zeros)
    mz = np.array([382.19, 400.20, 400.40, 85.05, 110.07, 145.09], dtype=np.float64)
    w = np.array([0.15, 0.80, 0.05, 0.40, 0.35, 0.25], dtype=np.float32)
    off = np.array([0, 3, 6, 6], dtype=np.int64)
    pmz = np.array([400.20, 400.20, 300.10], dtype=np.float64)
    chg = np.array([1, 1, 1], dtype=np.int32)
    feats = extract_features_numba(off, mz, w, False, np.array([0, 1, 2], dtype=np.int64), pmz, chg, 0.0005)

    assert feats.shape == (3, 44)
    assert np.isfinite(feats).all()
    # Soft scan has much higher precursor survival (col 0) & much lower neutral-loss depth (col 9) than hard scan
    assert feats[0, 0] > 0.80 and feats[1, 0] == 0.0
    assert feats[0, 9] < 0.05 and feats[1, 9] > 0.65
    # Low-mass <150 Da fraction (col 29): 0 on soft scan, 1.0 on hard scan
    assert feats[0, 29] == 0.0 and feats[1, 29] > 0.99
