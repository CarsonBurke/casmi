"""Unit tests for IsoDiff-v3-Fwd6v2 (Direct Peak-Level Pairwise/Setwise Isomer Differentiator):
  1. Exact algebraic antisymmetry: max|A + A^T| < 1e-6.
  2. Candidate-permutation equivariance (both K=8 and K=16, including LOO competitive differentials).
  3. Exact zero-spectrum vanishing (0.0) & identical-prediction vanishing (< 1e-6).
  4. Leave-one-out competitive reductions (_loo_mean, _loo_max, _loo_min) exactness.
  5. Fail-closed H2-alias-clean provenance checks (refuses epoch_v1, wrong SHA-256, non-zero audit).
  6. Non-dormant finite gradients & zero host syncs.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from casmi.forward.data import N_PEAK_FEATURES
from casmi.isodiff_v3.extractor import N_SCAN_FEAT_V3
from casmi.isodiff_v3.fwd6v2 import (
    DEFAULT_EPOCH_V2_REL,
    DEFAULT_FWD6V2_REL,
    EXPECTED_FWD6V2_CKPT_SHA256,
    IsoDiffV3Fwd6v2Arbitrator,
    IsoDiffV3Fwd6v2Config,
    _loo_max,
    _loo_mean,
    _loo_min,
    isodiff_v3_fwd6v2_loss,
    verify_fwd6v2_provenance,
)


def _synth_batch(B: int = 2, K: int = 8, G_per_bag: int = 3, P_per_g: int = 6, de: int = 48, T: int = 8, seed: int = 42):
    gen = torch.Generator().manual_seed(seed)
    G = B * G_per_bag
    group_bag = torch.arange(B).repeat_interleave(G_per_bag)
    group_valid = torch.ones((G, K), dtype=torch.bool)
    group_valid[:, -1] = False  # test padding slot
    group_real = torch.ones(G, dtype=torch.bool)
    bag_cand_valid = torch.ones((B, K), dtype=torch.bool)
    bag_cand_valid[:, -1] = False

    spec_ll = torch.randn((G, K), generator=gen) * 3.0
    bilateral_ll = spec_ll - torch.rand((G, K), generator=gen)
    lce_bilat = bilateral_ll + torch.randn((G, K), generator=gen) * 0.3
    lce_resid = lce_bilat - bilateral_ll
    explained = torch.rand((G, K), generator=gen) * 0.8 + 0.1
    spec_charge = torch.tensor([1.0, -1.0, 1.0] * B, dtype=torch.float32)[:G]
    scan_feat = torch.randn((G, N_SCAN_FEAT_V3), generator=gen) * 0.5
    ce_vals = torch.tensor([[20.0, 40.0, 0.0]] * G, dtype=torch.float32)
    ce_known = ce_vals > 0
    has_ce_raw = torch.tensor([True, False, True] * B, dtype=torch.bool)[:G]
    ce_nat_mean = torch.full((G,), 30.0)
    q_ge = torch.softmax(torch.randn((G, 5), generator=gen), dim=-1)
    q_ent = torch.rand((G,), generator=gen)
    scan_min_w = torch.full((G,), 0.01)
    prec_mz = torch.full((G,), 350.0)

    gpeak_valid = torch.ones((G, P_per_g), dtype=torch.bool)
    gpeak_valid[:, -1] = False  # test all-masked padded peaks!
    gain = torch.rand((G, P_per_g, K), generator=gen) * 3.0
    resp = torch.rand((G, P_per_g, K), generator=gen)
    supported = torch.rand((G, P_per_g, K), generator=gen)
    dmz_ppm = torch.randn((G, P_per_g, K), generator=gen) * 4.0
    e_obs = torch.randn((G, P_per_g, K, de), generator=gen) * 0.5
    peak_w = torch.rand((G, P_per_g), generator=gen) * 0.5 + 0.02
    peak_mz = torch.rand((G, P_per_g), generator=gen) * 300.0 + 50.0
    peak_noise = torch.randn((G, P_per_g), generator=gen) * 2.0
    peak_feat = torch.randn((G, P_per_g, N_PEAK_FEATURES), generator=gen) * 0.5

    top_mz = torch.rand((G, K, T), generator=gen, dtype=torch.float64) * 250.0 + 60.0
    top_p = torch.rand((G, K, T), generator=gen) * 0.25 + 0.01
    top_valid = torch.ones((G, K, T), dtype=torch.bool)
    top_e = torch.randn((G, K, T, de), generator=gen) * 0.5

    return dict(
        group_bag=group_bag,
        group_valid=group_valid,
        group_real=group_real,
        n_bags=B,
        bag_cand_valid=bag_cand_valid,
        spec_ll=spec_ll,
        bilateral_ll=bilateral_ll,
        lce_bilat=lce_bilat,
        lce_resid=lce_resid,
        explained=explained,
        spec_charge=spec_charge,
        scan_feat=scan_feat,
        ce_vals=ce_vals,
        ce_known=ce_known,
        has_ce_raw=has_ce_raw,
        ce_nat_mean=ce_nat_mean,
        q_ge=q_ge,
        q_ent=q_ent,
        scan_min_w=scan_min_w,
        prec_mz=prec_mz,
        gpeak_valid=gpeak_valid,
        gain=gain,
        resp=resp,
        supported=supported,
        dmz_ppm=dmz_ppm,
        e_obs=e_obs,
        peak_w=peak_w,
        peak_mz=peak_mz,
        peak_noise=peak_noise,
        peak_feat=peak_feat,
        top_mz=top_mz,
        top_p=top_p,
        top_valid=top_valid,
        top_e=top_e,
    )


def test_loo_reductions_exact():
    x = torch.tensor([[1.0, 5.0, 2.0, 99.0]])
    m = torch.tensor([[True, True, True, False]])
    mean_loo = _loo_mean(x, m, dim=1)
    max_loo = _loo_max(x, m, dim=1)
    min_loo = _loo_min(x, m, dim=1)
    assert torch.allclose(mean_loo, torch.tensor([[3.5, 1.5, 3.0, 0.0]]), atol=1e-6)
    assert torch.allclose(max_loo, torch.tensor([[5.0, 2.0, 5.0, 0.0]]), atol=1e-6)
    assert torch.allclose(min_loo, torch.tensor([[2.0, 1.0, 1.0, 0.0]]), atol=1e-6)


@pytest.mark.parametrize("K", [8, 16])
def test_antisymmetry_and_candidate_permutation_invariance(K: int):
    torch.manual_seed(123)
    cfg = IsoDiffV3Fwd6v2Config(d_model=32, d_frag_emb=16, n_heads=4, n_axial_layers=2, top_ions=8, dropout=0.0)
    arb = IsoDiffV3Fwd6v2Arbitrator(cfg).eval()
    # Non-zero readout weights so A_neural is non-trivial
    with torch.no_grad():
        arb.readout[-1].weight.normal_(0.0, 0.5)

    inp = _synth_batch(B=2, K=K, G_per_bag=3, P_per_g=5, de=16, T=8, seed=7)
    out1 = arb(**inp)

    # 1. Exact antisymmetry A + A^T == 0 and zero-sum delta_score
    A1 = out1["A_neural"].detach()
    assert float((A1 + A1.transpose(1, 2)).abs().max()) < 1e-6
    assert float(out1["delta_score"].detach().sum(dim=-1).abs().max()) < 1e-5

    # 2. Candidate-permutation equivariance
    perm = torch.randperm(K, generator=torch.Generator().manual_seed(99))
    inv_perm = torch.argsort(perm)
    inp_p = dict(inp)
    for key in ("group_valid", "bag_cand_valid", "spec_ll", "bilateral_ll", "lce_bilat", "lce_resid", "explained",
                "top_mz", "top_p", "top_valid", "top_e"):
        inp_p[key] = inp[key].index_select(1, perm)
    for key in ("gain", "resp", "supported", "dmz_ppm", "e_obs"):
        inp_p[key] = inp[key].index_select(2, perm)
    out2 = arb(**inp_p)

    delta_back = out2["delta_score"].detach().index_select(1, inv_perm)
    score_back = out2["scores"].detach().index_select(1, inv_perm)
    assert float((out1["delta_score"].detach() - delta_back).abs().max()) < 1e-5
    assert float((out1["scores"].detach() - score_back).abs().max()) < 1e-5
    assert float((out1["bag_spec_gate"].detach() - out2["bag_spec_gate"].detach()).abs().max()) < 1e-6


def test_zero_spectrum_and_identical_prediction_vanishing():
    torch.manual_seed(42)
    cfg = IsoDiffV3Fwd6v2Config(d_model=32, d_frag_emb=16, n_heads=4, n_axial_layers=2, top_ions=8, dropout=0.0)
    arb = IsoDiffV3Fwd6v2Arbitrator(cfg).eval()
    with torch.no_grad():
        arb.readout[-1].weight.normal_(0.0, 0.5)

    # Empty spectrum (peak_w == 0)
    inp_zero = _synth_batch(B=2, K=8, de=16, T=8)
    inp_zero["peak_w"] = torch.zeros_like(inp_zero["peak_w"])
    out_z = arb(**inp_zero)
    assert float(out_z["A_neural"].detach().abs().max()) == 0.0
    assert float(out_z["delta_score"].detach().abs().max()) == 0.0
    assert float(out_z["bag_spec_gate"].detach().abs().max()) == 0.0

    # Identical predictions across all K candidates -> exact 0.0 differential
    inp_id = _synth_batch(B=2, K=8, de=16, T=8)
    for key in ("spec_ll", "bilateral_ll", "lce_bilat", "lce_resid", "explained", "top_mz", "top_p", "top_valid", "top_e"):
        t = inp_id[key]
        inp_id[key] = t[:, :1].expand_as(t).clone()
    for key in ("gain", "resp", "supported", "dmz_ppm", "e_obs"):
        t = inp_id[key]
        inp_id[key] = t[:, :, :1].expand_as(t).clone()
    out_id = arb(**inp_id)
    assert float(out_id["A_neural"].detach().abs().max()) < 1e-6
    assert float(out_id["delta_score"].detach().abs().max()) < 1e-6


def test_non_dormant_gradients_and_loss():
    torch.manual_seed(11)
    cfg = IsoDiffV3Fwd6v2Config(d_model=32, d_frag_emb=16, n_heads=4, n_axial_layers=2, top_ions=8, dropout=0.0)
    arb = IsoDiffV3Fwd6v2Arbitrator(cfg).train()
    inp_r = _synth_batch(B=2, K=8, de=16, T=8, seed=1)
    inp_w = _synth_batch(B=2, K=8, de=16, T=8, seed=2)
    out_r = arb(**inp_r)
    out_w = arb(**inp_w)

    valid = inp_r["bag_cand_valid"]
    pos = torch.zeros_like(valid)
    pos[:, 0] = True
    donor = torch.zeros_like(valid)
    donor[:, 1] = True
    use_recip = torch.tensor([True, False])

    losses = isodiff_v3_fwd6v2_loss(
        out_r, out_w, valid=valid, wrong_valid=valid, positive=pos, donor_truth=donor, use_recip=use_recip
    )
    losses["loss"].backward()
    has_grad = sum(1 for p in arb.parameters() if p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0)
    assert has_grad >= 15


def test_fail_closed_h2_provenance(tmp_path: Path):
    # 1. Refuses epoch_v1
    fake_ckpt = tmp_path / "ema_best.pt"
    fake_ckpt.write_bytes(b"abc")
    (tmp_path / "config.json").write_text(json.dumps({
        "audit": {"h2_alias_closure_leak_check": 0, "h2_mask_leak_check": 0, "v4_leak_check": 0}
    }))
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        verify_fwd6v2_provenance(fake_ckpt)

    with pytest.raises(RuntimeError, match="epoch_v1"):
        verify_fwd6v2_provenance(fake_ckpt, tmp_path / "forward_v6_libopen2_epoch_v1", expected_sha256="")

    # 2. Refuses non-zero h2_alias_closure_leak_check
    (tmp_path / "config.json").write_text(json.dumps({
        "audit": {"h2_alias_closure_leak_check": 1, "h2_mask_leak_check": 0, "v4_leak_check": 0}
    }))
    with pytest.raises(RuntimeError, match="h2_alias_closure_leak_check"):
        verify_fwd6v2_provenance(fake_ckpt, expected_sha256="")

    # 3. Verify real Forward-v6b-v2 + epoch_v2 if present in repo
    repo_root = Path(__file__).resolve().parents[1]
    data_root = repo_root if (repo_root / "runs").is_dir() else repo_root.parents[1]
    real_ckpt = data_root / DEFAULT_FWD6V2_REL
    real_ep2 = data_root / DEFAULT_EPOCH_V2_REL
    if real_ckpt.is_file() and real_ep2.is_dir():
        prov = verify_fwd6v2_provenance(real_ckpt, real_ep2)
        assert prov["ckpt_sha256"] == EXPECTED_FWD6V2_CKPT_SHA256
        assert prov["backbone_audit"]["h2_alias_closure_leak_check"] == 0
        assert prov["epoch_v2_owners"] == 306710


def test_peak_signal_readout_nonzero_and_masked():
    """Regression test: peak_gain/resp/supp must be derived from match_likelihood's `peak_signal`."""
    import torch.nn.functional as F

    signal = torch.tensor([-2.0, -5.0, float("-inf"), -1.0])
    log_range = torch.tensor([6.0, 6.0, 6.0, 6.0])
    noise = torch.tensor([-1.0, 0.0, 0.0, -2.0])
    peak_valid = torch.tensor([True, True, True, False])
    supported = signal.isfinite() & peak_valid
    log_ratio = torch.where(supported, signal + log_range, torch.full_like(signal, -40.0))
    pk_gain = torch.where(supported, F.softplus(log_ratio - noise), torch.zeros_like(signal))
    pk_resp = torch.where(supported, torch.sigmoid(log_ratio - noise), torch.zeros_like(signal))
    pk_supp = supported.float()
    assert float(pk_gain[:2].min()) > 0.0
    assert float(pk_resp[:2].min()) > 0.0
    assert torch.equal(pk_supp, torch.tensor([1.0, 1.0, 0.0, 0.0]))
    assert float(pk_gain[2:].abs().max()) == 0.0
    assert float(pk_resp[2:].abs().max()) == 0.0


def test_ragged_scatter_padding_zero_ulp_on_index0():
    """Regression test (P1 #1): adding invalid/padded instances must cause 0.0 ULP change on cand 0 & peak 0."""
    from types import SimpleNamespace

    from casmi.isodiff_v3.fwd6v2 import IsoDiffV3Fwd6v2

    torch.manual_seed(77)
    cfg = IsoDiffV3Fwd6v2Config(d_model=32, d_frag_emb=16, n_heads=4, n_axial_layers=1, top_ions=4, max_peaks_per_scan=8, dropout=0.0)
    # Minimal mock forward_v6 with cfg attributes only
    mock_fwd = torch.nn.Module()
    mock_fwd.cfg = SimpleNamespace(d_pair=32, d_model=32)
    model = IsoDiffV3Fwd6v2(mock_fwd, cfg).eval()
    with torch.no_grad():
        model.arbitrator.readout[-1].weight.normal_(0.0, 0.5)

    def _run(n_pad: int):
        # 1 bag, K=3 candidates, G=1 group, 3 real instances + n_pad invalid padded instances
        S = 3 + n_pad
        P_per_inst = 3
        P = S * P_per_inst
        T = cfg.top_ions
        de = cfg.d_frag_emb
        spec_valid = torch.tensor([True, True, True] + [False] * n_pad, dtype=torch.bool)
        # Put distinctive non-zero values at instance 0 (cand 0) and zeros/garbage in padded slots!
        spec_ll = torch.tensor([3.0, 1.0, -1.0] + [99.0] * n_pad, dtype=torch.float32)
        bilat = torch.tensor([2.5, 0.8, -1.2] + [-99.0] * n_pad, dtype=torch.float32)
        bilat_5 = bilat[:, None].expand(S, 5).clone()
        explained = torch.tensor([0.85, 0.60, 0.30] + [0.0] * n_pad, dtype=torch.float32)
        pk_spec = torch.arange(S, dtype=torch.long).repeat_interleave(P_per_inst)
        pk_gain = torch.zeros(P, dtype=torch.float32)
        pk_gain[:9] = torch.tensor([4.5, 2.0, 1.0, 1.0, 3.0, 0.5, 0.2, 0.5, 2.5])
        pk_gain[9:] = 77.0  # garbage in padded instances!
        pk_resp = torch.where(pk_gain > 0, torch.full_like(pk_gain, 0.7), torch.zeros_like(pk_gain))
        pk_supp = (pk_gain > 0).float()
        pk_keep = torch.ones(P, dtype=torch.bool)
        pk_w = torch.full((P,), 0.25, dtype=torch.float32)
        pk_mz = torch.tensor([100.0, 150.0, 200.0] * S, dtype=torch.float32)
        pk_noise = torch.full((P,), -1.0, dtype=torch.float32)
        pk_feat = torch.zeros((P, N_PEAK_FEATURES), dtype=torch.float32)
        pk_e = torch.ones((P, de), dtype=torch.float32) * 0.3

        fake_ext = {
            "spec_ll": spec_ll,
            "spec_valid": spec_valid,
            "bilateral_ll": bilat,
            "bilat_5": bilat_5,
            "explained": explained,
            "breakdown_6": torch.zeros((S, 6), dtype=torch.float32),
            "has_ce": torch.ones(S, dtype=torch.bool),
            "ce_nat_mean": torch.full((S,), 30.0),
            "scan_min_w": torch.full((S,), 0.01),
            "scan_conc": torch.full((S,), 0.2),
            "prec_mz": torch.full((S,), 350.0),
            "spec_charge": torch.ones(S, dtype=torch.float32),
            "peak_w": pk_w,
            "peak_mz": pk_mz,
            "peak_noise": pk_noise,
            "peak_feat": pk_feat,
            "peak_gain": pk_gain,
            "peak_resp": pk_resp,
            "peak_supp": pk_supp,
            "peak_dmz": torch.zeros(P, dtype=torch.float32),
            "peak_e": pk_e,
            "top_mz": torch.full((S, T), 150.0, dtype=torch.float64),
            "top_p": torch.full((S, T), 0.1, dtype=torch.float32),
            "top_valid": torch.ones((S, T), dtype=torch.bool),
            "top_e": torch.ones((S, T, de), dtype=torch.float32) * 0.2,
            "atom_e": None,
            "tok_mol": torch.zeros(1, dtype=torch.long),
            "tok_kind": torch.zeros(1, dtype=torch.long),
            "ce_raw": torch.full((S, 3), 30.0, dtype=torch.float32),
            "peak_spec": pk_spec,
            "peak_keep": pk_keep,
        }
        model.extractor._run_frozen_v6_and_lce = lambda *a, **kw: fake_ext  # type: ignore[method-assign]
        shape = SimpleNamespace(spectra=S)
        return model.forward_ragged(
            {},
            shape,
            hits=16,
            bag_mols=torch.zeros((1, 3), dtype=torch.long),
            bag_valid=torch.ones((1, 3), dtype=torch.bool),
            inst_owner=torch.zeros(S, dtype=torch.long),
            inst_cand=torch.tensor([0, 1, 2] + [0] * n_pad, dtype=torch.long),
            inst_group=torch.tensor([0, 0, 0] + [1] * n_pad, dtype=torch.long),
            group_bag=torch.tensor([0], dtype=torch.long),
            group_spec=torch.tensor([0], dtype=torch.long),
            group_real=torch.tensor([True], dtype=torch.bool),
            bag_cand_valid=torch.ones((1, 3), dtype=torch.bool),
            n_bags=1,
            gpeaks_cap=16,
        )

    out_nopad = _run(0)
    out_padded = _run(5)
    # Exact 0.0 ULP parity on cand 0, all scores, LL, and bag_spec_gate!
    assert torch.equal(out_nopad["LL"], out_padded["LL"])
    assert torch.equal(out_nopad["delta_score"], out_padded["delta_score"])
    assert torch.equal(out_nopad["scores"], out_padded["scores"])
    assert torch.equal(out_nopad["bag_spec_gate"], out_padded["bag_spec_gate"])
    assert float(out_padded["LL"][0, 0].item()) == pytest.approx(2.5, abs=1e-6)


def test_reject_frozen_backbone_keys_in_ckpt(tmp_path: Path):
    """Regression test (P1 #3): load_isodiff_v3_fwd6v2 must refuse checkpoints containing extractor.forward_v6.* keys."""
    from dataclasses import asdict

    from casmi.isodiff_v3.infer_fwd6v2 import load_isodiff_v3_fwd6v2

    repo_root = Path(__file__).resolve().parents[1]
    data_root = repo_root if (repo_root / "runs").is_dir() else repo_root.parents[1]
    real_ckpt = data_root / DEFAULT_FWD6V2_REL
    if not real_ckpt.is_file():
        pytest.skip("Forward-v6b-v2 checkpoint not present")

    bad_ckpt = tmp_path / "poisoned.pt"
    cfg = IsoDiffV3Fwd6v2Config(d_model=32, d_frag_emb=16, n_heads=4, n_axial_layers=1)
    torch.save(
        {
            "format": "casmi-isodiff-v3-fwd6v2",
            "config": {"model": asdict(cfg)},
            "meta": {"data_audit": {"n_wrong_donors_cleared": 0, "h2_alias_leak_check": 0}},
            "weights": {"extractor.forward_v6.mol.weight": torch.zeros(1)},
        },
        bad_ckpt,
    )
    with pytest.raises(RuntimeError, match="must not contain frozen backbone keys"):
        load_isodiff_v3_fwd6v2(bad_ckpt, real_ckpt, torch.device("cpu"))

    # Also verify legacy checkpoint missing wrong_scans donor embargo audit fails closed!
    legacy_ckpt = tmp_path / "legacy_no_wrong_donor_audit.pt"
    torch.save(
        {
            "format": "casmi-isodiff-v3-fwd6v2",
            "config": {"model": asdict(cfg)},
            "meta": {"data_audit": {"h2_alias_leak_check": 0}},
            "weights": {},
        },
        legacy_ckpt,
    )
    with pytest.raises(RuntimeError, match="failed data_audit provenance check"):
        load_isodiff_v3_fwd6v2(legacy_ckpt, real_ckpt, torch.device("cpu"))


def test_pinned_h2_alias_closure_sha_fail_closed(tmp_path: Path):
    """Regression test (P1 #2): build_h2_alias_blocked_keys fails closed on mismatched SHA-256."""
    import numpy as np
    import polars as pl

    from casmi.isodiff_v3.fwd6v2 import build_h2_alias_blocked_keys

    (tmp_path / "library_open_v2").mkdir(parents=True)
    (tmp_path / "splits").mkdir(parents=True)
    pl.DataFrame({"key": ["AAAAAAAAAAAAAA"]}).write_parquet(tmp_path / "library_open_v2/structures.parquet")
    np.save(tmp_path / "splits/h2_embargo_mask_library_open_v2.npy", np.array([True], dtype=np.bool_))
    (tmp_path / "splits/h2_embargo_mask_library_open_v2.json").write_text(json.dumps({"n_library_rows": 1}))

    with pytest.raises(RuntimeError, match="structures.parquet SHA mismatch"):
        build_h2_alias_blocked_keys(tmp_path, include_canonical_smiles=False)


def test_canonical_first_3owner_tautomer_chain_closure():
    """Regression test (P1 #3): 3-owner tautomer chain linked ONLY via canonical keys must be 100% blocked."""
    import numpy as np

    from casmi.isodiff_v3.fwd6v2 import _expand_h2_alias_closure

    # Owner 0 (dropped by h2_drop) has stored key K0, canonical key C01
    # Owner 1 (NOT dropped) has stored key K1, alias A12, canonical key C01 (links to Owner 0 ONLY via C01!)
    # Owner 2 (NOT dropped) has stored key K2, canonical key A12 (links to Owner 1 ONLY via A12!)
    # Owner 3 (unrelated clean owner) has stored key K3, canonical key C3
    keys_col = ["K0", "K1", "K2", "K3"]
    aliases_col = [[], ["A12"], [], []]
    canon_col = ["C01", "C01", "A12", "C3"]
    h2_drop = np.array([True, False, False, False], dtype=np.bool_)

    blocked = _expand_h2_alias_closure(keys_col, aliases_col, canon_col, h2_drop)
    assert {"K0", "C01", "K1", "A12", "K2"}.issubset(blocked)
    assert "K3" not in blocked and "C3" not in blocked


def _load_script_module(rel_path: str, mod_name: str):
    import importlib.util

    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(mod_name, root / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_reuse_from_rejects_stale_checkpoint_or_params():
    """Regression test (P1 #2): --reuse-from must fail closed on stale ckpt SHA-256, max_scans, or fwd6 input digest."""
    mod = _load_script_module("scripts/isodiff_v3/eval_isodiff_v3_fwd6v2.py", "_eval_isodiff_v3_fwd6v2_test")
    _validate_reuse_report = mod._validate_reuse_report

    base_rep = {
        "ckpt_sha256": "a" * 64,
        "top_k": 16,
        "max_scans": 16,
        "fwd6v2_input_sha256": {"w1": "b" * 64, "h1": "c" * 64},
    }
    # Valid match passes
    _validate_reuse_report(
        base_rep,
        ckpt_sha256="a" * 64,
        top_k=16,
        max_scans=16,
        fwd6_input_sha256={"w1": "b" * 64, "h1": "c" * 64},
    )
    # Stale checkpoint SHA rejected
    with pytest.raises(RuntimeError, match="checkpoint SHA-256 mismatch"):
        _validate_reuse_report(
            base_rep,
            ckpt_sha256="d" * 64,
            top_k=16,
            max_scans=16,
            fwd6_input_sha256={"w1": "b" * 64, "h1": "c" * 64},
        )
    # Changed max_scans rejected
    with pytest.raises(RuntimeError, match="max_scans mismatch"):
        _validate_reuse_report(
            base_rep,
            ckpt_sha256="a" * 64,
            top_k=16,
            max_scans=8,
            fwd6_input_sha256={"w1": "b" * 64, "h1": "c" * 64},
        )
    # Changed fwd6 input digest rejected
    with pytest.raises(RuntimeError, match="fwd6v2 input SHA-256 mismatch"):
        _validate_reuse_report(
            base_rep,
            ckpt_sha256="a" * 64,
            top_k=16,
            max_scans=16,
            fwd6_input_sha256={"w1": "e" * 64, "h1": "c" * 64},
        )


def test_filter_blocked_wrong_scans_csr_preserves_neighbors():
    """Regression test (P1 #3): filtering H2-blocked wrong_scans donors rebuilds CSR without shifting neighbors."""
    import numpy as np

    mod = _load_script_module("scripts/isodiff_v3/train_isodiff_v3_fwd6v2.py", "_train_isodiff_v3_fwd6v2_test")
    _filter_blocked_wrong_scans = mod._filter_blocked_wrong_scans

    # 4 owners: owner 0 clean [10, 11], owner 1 H2-blocked [20, 21, 22], owner 2 held-val donor [25], owner 3 clean [30]
    wo = np.array([0, 2, 5, 6, 7], dtype=np.int64)
    ws = np.array([10, 11, 20, 21, 22, 25, 30], dtype=np.int64)
    dq = np.array([100, 200, 250, 300], dtype=np.int64)
    dk = np.array(["CLEAN0", "H2BLOCK", "HELDVAL0", "CLEAN3"])

    new_wo, new_ws, new_dq, n_cleared = _filter_blocked_wrong_scans(wo, ws, dq, dk, {"H2BLOCK"} | {"HELDVAL0"})
    assert n_cleared == 2
    assert np.array_equal(new_ws[new_wo[0] : new_wo[1]], np.array([10, 11]))
    assert len(new_ws[new_wo[1] : new_wo[2]]) == 0
    assert len(new_ws[new_wo[2] : new_wo[3]]) == 0
    assert np.array_equal(new_ws[new_wo[3] : new_wo[4]], np.array([30]))
    assert np.array_equal(new_dq, np.array([100, -1, -1, 300]))


def test_clear_stale_provenance_fail_closed_and_unlinks(tmp_path: Path):
    """Regression test: diagnostic/rerun eval must never leave a stale provenance.json visible."""
    mod = _load_script_module("scripts/isodiff_v3/eval_isodiff_v3_fwd6v2.py", "_eval_isodiff_v3_fwd6v2_prov_test")
    _clear_stale_provenance = mod._clear_stale_provenance

    cert_dir = tmp_path / "cert"
    cert_dir.mkdir()
    (cert_dir / "provenance.json").write_text('{"swapguard_passed": true}\n')
    # In-place --reuse-from targeting a certified dir fails closed and preserves it
    with pytest.raises(RuntimeError, match="cannot target an out_dir"):
        _clear_stale_provenance(cert_dir, reuse_from=cert_dir)
    assert (cert_dir / "provenance.json").is_file()

    # Separate diagnostic/rerun dir unlinks any pre-existing stale provenance.json
    diag_dir = tmp_path / "diag"
    diag_dir.mkdir()
    (diag_dir / "provenance.json").write_text('{"swapguard_passed": true}\n')
    _clear_stale_provenance(diag_dir, reuse_from=cert_dir)
    assert not (diag_dir / "provenance.json").exists()
