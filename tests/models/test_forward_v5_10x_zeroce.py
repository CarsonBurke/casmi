"""Unit tests for Forward-v5-10xData-ZeroCE: GPU SpecDenoise ABC parity, CE<=0.0 == CE=NaN bit-exactness,
ForwardLatentCEEstimator + ce_aux gradient flow, 8-head d_pair=256 hybrid DAG cascade + chunked T4 SDPA,
and drop-in serving / candidate-permutation-invariant delta_ppm TTA."""

from __future__ import annotations

import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from casmi.forward import cascade as cascade_mod
from casmi.forward.cascade import _packed_dag_sdpa
from casmi.forward.physics_v5 import (
    ForwardPhysicsV5,
    PhysicsV5Config,
    spec_denoise_keep_mask,
)
from casmi.forward.train import hidden_matrices
from casmi.specuni.denoise import DenoiseConfig, scan_keep_mask
from casmi.v8_unify.serve_engines import (
    _eb_ppm_aggregate_bag,
    _V5PackedModule,
    is_forward_v5_checkpoint,
)


def _synthetic_batch(*args, **kwargs):
    name = "_test_forward_v5_physics_helper"
    mod = sys.modules.get(name)
    if mod is None:
        p = Path(__file__).parents[1].joinpath("scripts/test_forward_v5_physics.py")
        spec = spec_from_file_location(name, p)
        assert spec is not None and spec.loader is not None
        mod = module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return mod._synthetic_batch(*args, **kwargs)


def _v5_10x_cfg(**overrides) -> PhysicsV5Config:
    base = dict(
        n_adducts=22,
        d_model=64,
        n_layers=2,
        n_heads=4,
        d_pair=64,
        frag_layers=1,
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
    base.update(overrides)
    return PhysicsV5Config(**base)


def test_spec_denoise_abc_matches_cpu_reference_and_fallback():
    """GPU-native `spec_denoise_keep_mask` matches `casmi.specuni.denoise` bit-for-bit incl. <2 fallback & |z|==2."""
    dcfg = DenoiseConfig.from_mode("ABC")
    # Spec 0 (|z|=1, pmz=300.2): valid frag, ringing (+0.20), above-pmz (+1.00335), impossible mass defect (150.50), valid prec
    mz0 = np.array([120.081, 300.40, 301.20335, 150.50, 300.20], dtype=np.float64)
    w0 = np.array([0.3, 0.2, 0.15, 0.15, 0.2], dtype=np.float32)
    # Spec 1 (|z|=1, pmz=200.1): only 1 peak survives ABC -> must trigger <2 fallback keeping all valid peaks
    mz1 = np.array([200.10, 200.30, 150.50], dtype=np.float64)
    w1 = np.array([0.5, 0.3, 0.2], dtype=np.float32)
    # Spec 2 (|z|=2, pmz=300.2): 150.50 is exempt from Filter C for doubly-charged ions
    mz2 = np.array([120.081, 150.50, 300.20], dtype=np.float64)
    w2 = np.array([0.4, 0.3, 0.3], dtype=np.float32)

    peak_mz = torch.tensor(np.concatenate([mz0, mz1, mz2, [100.0]]), dtype=torch.float64)
    peak_w = torch.tensor(np.concatenate([w0, w1, w2, [0.0]]), dtype=torch.float32)
    peak_spec = torch.tensor([0] * len(mz0) + [1] * len(mz1) + [2] * len(mz2) + [3], dtype=torch.int32)
    spec_pmz = torch.tensor([300.2, 200.1, 300.2, 100.0], dtype=torch.float64)
    spec_charge = torch.tensor([1, 1, 2, 0], dtype=torch.int32)
    spec_valid = torch.tensor([True, True, True, False], dtype=torch.bool)

    got = spec_denoise_keep_mask(peak_mz, peak_w, peak_spec, spec_pmz, spec_charge, spec_valid, "ABC", presorted=True)

    # Verify spec 0 against scan_keep_mask
    exp0 = scan_keep_mask(mz0, 300.2, dcfg, charge=1)
    assert exp0.tolist() == [True, False, False, False, True]
    assert got[: len(mz0)].tolist() == exp0.tolist()

    # Verify spec 1 triggered exact <2 fallback (keeps all 3 positive peaks)
    raw1 = scan_keep_mask(mz1, 200.1, dcfg, charge=1)
    assert int(raw1.sum()) == 1
    assert got[len(mz0) : len(mz0) + len(mz1)].tolist() == [True, True, True]

    # Verify spec 2 exempts |z|==2 from Filter C
    exp2 = scan_keep_mask(mz2, 300.2, dcfg, charge=2)
    assert exp2.tolist() == [True, True, True]
    assert got[len(mz0) + len(mz1) : len(mz0) + len(mz1) + len(mz2)].tolist() == exp2.tolist()

    # Dummy spectrum stays False
    assert not bool(got[-1].item())


def test_ce_zero_negative_equals_nan_bit_exact_with_latent_ce():
    """`CE=0.0` and `CE=-5.0` produce 0.0 ULP bit-identical ForwardPhysicsV5 outputs to `CE=NaN`."""
    torch.manual_seed(7)
    cfg = _v5_10x_cfg()
    model = ForwardPhysicsV5(cfg).eval()
    # Non-zero weights in latent_ce heads so amortized CE pathway is genuinely active
    with torch.no_grad():
        assert model.latent_ce is not None
        model.latent_ce.delta_ce_head.weight.normal_(0.0, 0.5)
        model.latent_ce.delta_ce_head.bias.normal_(0.0, 0.5)
        model.latent_ce.delta_pi_head.weight.normal_(0.0, 0.5)
        model.latent_ce.delta_pi_head.bias.normal_(0.0, 0.5)

    batch_nan, matching = _synthetic_batch()
    batch_nan["ce"][:] = float("nan")

    batch_zero = dict(batch_nan)
    batch_zero["ce"] = torch.zeros_like(batch_nan["ce"])

    batch_neg = dict(batch_nan)
    batch_neg["ce"] = torch.full_like(batch_nan["ce"], -5.0)
    batch_neg["ce"][0, 1] = 0.0

    with torch.no_grad():
        out_nan = model.forward_matched(batch_nan, matching, edges=64, hits=4)
        out_zero = model.forward_matched(batch_zero, matching, edges=64, hits=4)
        out_neg = model.forward_matched(batch_neg, matching, edges=64, hits=4)

    for key in ("spec_ll", "smooth_log_m", "bilateral_ll", "unmatched_mass", "explained"):
        assert torch.isfinite(out_nan[key]).all()
        assert torch.equal(out_nan[key], out_zero[key]), f"CE=0.0 drifted from CE=NaN on {key}"
        assert torch.equal(out_nan[key], out_neg[key]), f"CE=-5.0 drifted from CE=NaN on {key}"


def test_v5_10x_hybrid_8head_and_latent_ce_gradients_and_optimizer_routing():
    """Full backward pass gives finite non-zero grads on 8-head hybrid cascade + LatentCE + obs quadrature."""
    torch.manual_seed(11)
    cfg = _v5_10x_cfg()
    model = ForwardPhysicsV5(cfg).train()
    # Perturb zero-init EnergyFiLM output slightly (simulating step >= 1) so bilateral NLL flows into ce_eff
    with torch.no_grad():
        model.energy_cond.net[-1].weight.normal_(0.0, 0.05)
    batch, matching = _synthetic_batch()
    ce_true = batch["ce"].clone()
    # Drop CE on spec 0 as well so both known-CE and missing-CE paths run
    batch["ce"][0, :] = float("nan")

    out = model.forward_matched(batch, matching, edges=64, hits=4, ce_true=ce_true)
    loss = -out["bilateral_ll"].sum() + cfg.ce_aux_weight * out["ce_aux_loss"].sum()
    assert torch.isfinite(loss)
    assert float(out["ce_aux_loss"].sum().item()) > 0.0
    loss.backward()

    # LatentCEEstimator parameters must receive finite non-zero gradients and NOT be routed to NorMuon
    assert model.latent_ce is not None
    muon_ids = {id(p) for p in hidden_matrices(model)}
    for name, p in model.latent_ce.named_parameters():
        assert id(p) not in muon_ids, f"latent_ce.{name} must stay in AdamW, not NorMuon"
        assert p.grad is not None and torch.isfinite(p.grad).all()
    assert model.latent_ce.delta_ce_head.weight.grad.abs().sum().item() > 0.0
    assert model.latent_ce.delta_pi_head.weight.grad.abs().sum().item() > 0.0

    # Domain quadrature & 8-head hybrid cascade receive finite non-zero gradients
    assert model.obs.ce_quad_raw is not None and model.obs.ce_quad_raw.grad is not None
    assert model.obs.ce_quad_raw.grad.abs().sum().item() > 0.0
    assert model.obs.quad_pi_logits is not None and model.obs.quad_pi_logits.grad is not None
    assert model.obs.quad_pi_logits.grad.abs().sum().item() > 0.0
    blk = model.frag_set[0]
    assert blk.geo_q.weight.shape == (cfg.d_pair // 2, 72)
    assert blk.qkv.weight.grad is not None and torch.isfinite(blk.qkv.weight.grad).all()


def test_packed_dag_sdpa_large_run_chunking_exact_parity(monkeypatch):
    """Query-chunked large-run `_packed_dag_sdpa` matches explicit full attention mask for H=8 hybrid DAG."""
    torch.manual_seed(19)
    N, H, hd = 520, 8, 16  # > 512 triggers the `large` loop in _packed_dag_sdpa
    q = torch.randn(1, H, N, hd)
    k = torch.randn(1, H, N, hd)
    v = torch.randn(1, H, N, hd)
    run = torch.zeros(N, dtype=torch.int64)
    lo = torch.randint(1, 255, (N,), dtype=torch.int64)
    hi = torch.zeros(N, dtype=torch.int64)
    ctx = SimpleNamespace(run=run, lo=lo, hi=hi)

    # Build exact full reference mask
    lq, lk = lo[:, None], lo[None, :]
    is_c = (lk & ~lq) == 0
    is_p = (lq & ~lk) == 0
    eye = torch.eye(N, dtype=torch.bool)
    ht = torch.arange(H) & 3
    hs = ht[:, None, None]
    ref_mask = (((hs == 0) & is_c[None]) | ((hs == 1) & is_p[None]) | (hs >= 2) | eye[None])[None]
    ref = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=ref_mask)

    # Unchunked large path
    got_full = _packed_dag_sdpa(q, k, v, ctx, hybrid=True)
    assert torch.allclose(got_full, ref, atol=1e-5, rtol=1e-5)

    # Force multi-chunk query loop (q_chunk = 128 < 520) and verify exact parity
    monkeypatch.setattr(cascade_mod, "_PACKED_DAG_MAX_ELEMS", H * N * 128)
    got_chunked = _packed_dag_sdpa(q, k, v, ctx, hybrid=True)
    assert torch.allclose(got_chunked, ref, atol=1e-5, rtol=1e-5)


def test_v5_packed_module_parity_and_ppm_tta_permutation_invariance(tmp_path):
    """`_V5PackedModule` matches `forward_matched`, `delta_ppm` TTA is SwapGuard permutation-invariant, and ckpt detect works."""
    torch.manual_seed(23)
    cfg = _v5_10x_cfg()
    model = ForwardPhysicsV5(cfg).eval()
    batch, matching = _synthetic_batch()

    from casmi.e2s.gpumatch import match as cpu_match

    fields, _ = cpu_match(batch | matching, 64, 4)
    inputs = dict(batch) | {
        "item_valid": fields["item_valid"],
        "e_peak": fields["e_peak"],
        "e_item": fields["e_item"],
        "e_dmz": fields["e_dmz"].float(),
        "e_mz": fields["e_mz"].float(),
    }

    with torch.no_grad():
        ref = model.forward_matched(batch, matching, edges=64, hits=4, presorted=True)
        mod = _V5PackedModule(model).eval()
        bilat, sm, unm, ppm_mat = mod(
            inputs,
            matching["row_mass"],
            matching["spec_pmz"],
            matching["peak_mz"],
            matching["spec_charge"],
            with_ppm_tta=True,
        )

    assert torch.allclose(bilat[:4], ref["bilateral_ll"][:4], atol=1e-5, rtol=1e-5)
    assert torch.allclose(sm[:4], ref["smooth_log_m"][:4], atol=1e-5, rtol=1e-5)
    assert torch.allclose(unm[:4], ref["unmatched_mass"][:4], atol=1e-5, rtol=1e-5)
    assert ppm_mat.shape == (5, 9) and torch.isfinite(ppm_mat[:4]).all()

    # Exact candidate-permutation invariance of empirical-Bayes delta_ppm TTA
    rng = np.random.default_rng(123)
    K, S, D = 16, 4, 9
    ppm_ksd = rng.normal(-3.0, 0.8, size=(K, S, D))
    sm_ks = rng.normal(-0.5, 0.2, size=(K, S))
    s_orig = _eb_ppm_aggregate_bag(ppm_ksd, sm_ks, absence_weight=0.20)
    perm = rng.permutation(K)
    s_perm = _eb_ppm_aggregate_bag(ppm_ksd[perm], sm_ks[perm], absence_weight=0.20)
    np.testing.assert_allclose(s_perm, s_orig[perm], atol=1e-12, rtol=1e-12)

    # Checkpoint type detection for drop-in v10_native/serve.py auto-dispatch
    p_v5 = tmp_path / "v5.pt"
    p_v4 = tmp_path / "v4.pt"
    torch.save({"config": {"format": "casmi-forward-v5-physics-v1", "model": {"no_ce_quadrature": True}}}, p_v5)
    torch.save({"config": {"format": "casmi-forward-v4-cascade-v1", "model": {"frag_cascade": True}}}, p_v4)
    assert is_forward_v5_checkpoint(p_v5) is True
    assert is_forward_v5_checkpoint(p_v4) is False
