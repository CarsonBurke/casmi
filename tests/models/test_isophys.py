from __future__ import annotations

import math
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch

from casmi.core.chem import ELEMENTS, adduct_carrier
from casmi.core.molstore import process_smiles_3cut_deduped
from casmi.core.spectra import SpectrumStore
from casmi.models.e2s.gpumatch import expand
from casmi.models.forward.data import MATCH_ABS, MATCH_PPM, peak_features
from casmi.models.forward.isotopes import isotopologue_reference
from casmi.models.isophys.bilateral import (
    BilateralBagHead,
    _unpack_frag_mask,
    extract_peak_edge_features,
    pack_bilateral_bag_tokens,
)
from casmi.models.isophys.config import DEFAULT_ADDUCTS, SCHEMA_VERSION, IsoPhysConfig, TrainConfig
from casmi.models.isophys.data import compute_eff_scan_weights, extract_bag_from_raw_scans, pack_records_and_scans
from casmi.models.isophys.model import IsoPhysModel, SlateDiffHead, listwise_loss, peak_contrast_loss, swap_variance_loss
from casmi.models.isophys.physics import (
    LANE64_CARRIER,
    LANE64_DC,
    LANE64_DH_LOSS,
    LANE64_DN,
    LANE64_DO,
    bernoulli_missing_score,
    isophys_denoise_keep_mask,
)
from casmi.models.isophys.score import load_isophys_checkpoint, score_raw_bags_candidates
from casmi.models.isophys.train import (
    _build_phase2_stitched_steps,
    _hidden_matrices,
    _hidden_matrices_and_blocks,
    _run_phase2_stitched_backward,
)
from casmi.nn.checkpoint import save_atomic
from casmi.nn.training import EMA, lr_at, make_optimizers, set_lr_scale
from casmi.pipeline.crossfit import ROOT


def _tiny_cfg(**overrides) -> IsoPhysConfig:
    base = dict(
        d_model=64,
        n_layers=2,
        n_heads=4,
        ffn_mult=2,
        attn_pool_heads=4,
        d_pair=64,
        frag_layers=1,
        frag_heads=4,
        n_energies=4,
        items_mode="v10_64",
        use_local_fg=True,
        use_nl_abs_sines=True,
        use_isotope_envelope=True,
        checkpoint_energies=False,
        checkpoint_cascade=False,
        bilat_enabled=True,
        bilat_d=64,
        bilat_layers=2,
        bilat_heads=4,
        bilat_p_obs=32,
        bilat_m_miss=8,
    )
    base.update(overrides)
    return IsoPhysConfig(**base)


def _synth_scan(pmz: float, mzs: list[float], ints: list[float], adduct_id: int = 6, ce: list[float] | None = None) -> dict:
    mz = np.asarray(mzs, dtype=np.float64)
    it = np.asarray(ints, dtype=np.float32)
    w = np.sqrt(it.astype(np.float64))
    w = (w / w.sum()).astype(np.float32)
    feat = peak_features(mz, it, pmz, MATCH_PPM, MATCH_ABS)
    ce_arr = np.full((1, 6), np.nan, dtype=np.float32)
    if ce:
        ce_arr[0, : len(ce)] = ce
    return {
        "mzs": [mz],
        "ws": [w],
        "feats": [feat],
        "adduct_id": np.array([adduct_id], dtype=np.int32),
        "charge": np.array([1], dtype=np.int8),
        "pmz": np.array([pmz], dtype=np.float64),
        "carrier_mass": np.array([np.nan], dtype=np.float64),
        "carrier_h": np.array([0], dtype=np.int8),
        "ce": ce_arr,
        "ce_true": ce_arr.copy(),
        "eff_w": np.array([1.0], dtype=np.float32),
    }


def test_config_rejects_bad_kernel_dims():
    with pytest.raises(ValueError):
        IsoPhysConfig(d_pair=160)
    with pytest.raises(ValueError):
        IsoPhysConfig(d_model=384, attn_pool_heads=4)
    with pytest.raises(ValueError):
        IsoPhysConfig(d_pair=128, frag_heads=3)


def test_bernoulli_missing_penalizes_bright_more_than_grass():
    log_p = torch.full((4, 64), -20.0, dtype=torch.float32, requires_grad=True)
    with torch.no_grad():
        log_p[0, 0] = math.log(0.40)
        log_p[1, 0] = math.log(0.0005)
        log_p[2, 0] = math.log(0.40)
        log_p[3, 0] = math.log(0.0005)
    iv = torch.ones((4, 64), dtype=torch.bool)
    e_item = torch.tensor([2 * 64 + 0], dtype=torch.int64)
    n_edges = torch.tensor(1, dtype=torch.int64)
    rs = torch.tensor([0, 0, 1, 1], dtype=torch.int32)
    sv = torch.tensor([True, True], dtype=torch.bool)
    log_f = torch.tensor([math.log(0.01), math.log(0.01)], dtype=torch.float32)
    sig = torch.tensor([0.5, 0.5], dtype=torch.float32)

    ll_miss, unm_lp, _ = bernoulli_missing_score(log_p, iv, e_item, n_edges, rs, sv, log_f, sig, eps=0.02, presorted=True)
    assert ll_miss[0] < -1.2
    assert ll_miss[1] > -0.01
    assert float(unm_lp[0].detach()) > -1.0 and float(unm_lp[2].detach()) < -10.0
    ll_miss.sum().backward()
    assert torch.isfinite(log_p.grad).all()
    assert log_p.grad[0, 0] < 0.0


def test_candidate_permutation_and_domain_invariance():
    torch.manual_seed(0)
    cfg = _tiny_cfg()
    model = IsoPhysModel(cfg)
    model.eval()

    smis = [
        "COc1ccc(C(=O)O)cc1",
        "COc1cccc(C(=O)O)c1",
        "COc1ccccc1C(=O)O",
    ]
    recs = [process_smiles_3cut_deduped(s) for s in smis]
    pmz = float(recs[0].formula_mass[-1]) + 1.007276
    sd = _synth_scan(pmz, [95.049, 109.028, 121.028, 135.044, pmz], [0.15, 0.3, 0.8, 0.5, 1.0], ce=[20.0, 40.0])

    def run_order(order: list[int], dom_val: int, lib_val: int) -> np.ndarray:
        r_ord = [recs[i] for i in order]
        nc = len(r_ord)
        tensors, shape = pack_records_and_scans(
            r_ord,
            [sd],
            np.arange(nc, dtype=np.int64),
            np.zeros(nc, dtype=np.int64),
            np.zeros(nc, dtype=np.int64),
            np.arange(nc, dtype=np.int64),
            np.ones(nc, dtype=np.float32),
        )
        tensors["s_domain"].fill_(dom_val)
        tensors["s_lib"].fill_(lib_val)
        with torch.no_grad():
            batch, matching = expand(tensors, shape)
            proj, fgb, _ = model.encode_molecules(batch)
            out = model.score_projected_bags(
                proj, fgb, batch, matching, tensors["i_bag"].long(), tensors["i_pair"].long(), tensors["i_weight"].float(),
                1, nc, edges=shape.edges, hits=16, use_bilateral=True,
            )
        return out["score"].numpy()

    s0 = run_order([0, 1, 2], dom_val=0, lib_val=0)
    s0_dom = run_order([0, 1, 2], dom_val=3, lib_val=7)
    s_perm = run_order([2, 0, 1], dom_val=0, lib_val=0)
    assert np.allclose(s0, s0_dom, atol=0.0, rtol=0.0)
    assert np.allclose(s_perm, s0[[2, 0, 1]], atol=1e-4, rtol=1e-4)


def test_bilateral_zero_on_precursor_only_match():
    torch.manual_seed(1)
    cfg = _tiny_cfg()
    model = IsoPhysModel(cfg)
    with torch.no_grad():
        torch.nn.init.normal_(model.bilateral.head[-1].weight, std=0.5)
        torch.nn.init.constant_(model.bilateral.head[-1].bias, 2.0)
    model.eval()

    rec = process_smiles_3cut_deduped("COc1ccc(C(=O)O)cc1")
    pmz = float(rec.formula_mass[-1]) + 1.007276
    sd = _synth_scan(pmz, [pmz], [1.0], ce=[20.0])
    tensors, shape = pack_records_and_scans(
        [rec], [sd], np.array([0]), np.array([0]), np.array([0]), np.array([0]), np.array([1.0], np.float32)
    )
    with torch.no_grad():
        batch, matching = expand(tensors, shape)
        proj, fgb, _ = model.encode_molecules(batch)
        out = model.score_projected_bags(
            proj, fgb, batch, matching, tensors["i_bag"].long(), tensors["i_pair"].long(), tensors["i_weight"].float(),
            1, 1, edges=shape.edges, hits=16, use_bilateral=True,
        )
    assert abs(float(out["r_bilat"][0].detach())) == 0.0


def test_full_forward_backward_finite():
    torch.manual_seed(2)
    cfg = _tiny_cfg()
    model = IsoPhysModel(cfg)
    smis = ["COc1ccc(C(=O)O)cc1", "COc1cccc(C(=O)O)c1"]
    recs = [process_smiles_3cut_deduped(s) for s in smis]
    pmz = float(recs[0].formula_mass[-1]) + 1.007276
    sd = _synth_scan(pmz, [95.049, 109.028, 121.028, 135.044, pmz], [0.2, 0.3, 0.9, 0.5, 1.0], ce=[30.0])
    tensors, shape = pack_records_and_scans(
        recs, [sd], np.array([0, 1]), np.array([0, 0]), np.array([0, 0]), np.array([0, 1]), np.array([1.0, 1.0], np.float32)
    )
    batch, matching = expand(tensors, shape)
    proj, fgb, _ = model.encode_molecules(batch)
    out = model.score_projected_bags(
        proj, fgb, batch, matching, tensors["i_bag"].long(), tensors["i_pair"].long(), tensors["i_weight"].float(),
        1, 2, edges=shape.edges, hits=16, use_bilateral=True,
    )
    cv = torch.ones((1, 2), dtype=torch.bool)
    loss = -out["ll_gen_bag"][0] + listwise_loss(out["score"].view(1, 2), cv) + swap_variance_loss(out["r_bilat"].view(1, 2), cv)
    assert torch.isfinite(loss)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert len(grads) > 20
    assert all(torch.isfinite(g).all() for g in grads)


def test_eff_scan_weights_downweight_duplicates():
    mz = np.array([100.0, 150.0, 200.0])
    w = np.array([0.2, 0.5, 0.3], dtype=np.float32)
    mz2 = np.array([75.0, 125.0, 175.0])
    eff = compute_eff_scan_weights([mz, mz, mz2], [w, w, w])
    assert abs(float(eff[0]) - 0.5) < 1e-4
    assert abs(float(eff[1]) - 0.5) < 1e-4
    assert abs(float(eff[2]) - 1.0) < 1e-4


def test_default_adducts_match_spectra_store():
    store_path = ROOT / "data/corpus/spectra_store"
    if not store_path.is_dir():
        pytest.skip("spectra_store not present")
    sp = SpectrumStore(store_path)
    assert tuple(sp.adducts.names) == DEFAULT_ADDUCTS


def test_bilateral_zero_on_precursor_isotope_only_and_padded_pairs():
    torch.manual_seed(3)
    cfg = _tiny_cfg()
    model = IsoPhysModel(cfg)
    with torch.no_grad():
        torch.nn.init.normal_(model.bilateral.head[-1].weight, std=0.5)
        torch.nn.init.constant_(model.bilateral.head[-1].bias, 2.0)
    rec = process_smiles_3cut_deduped("COc1ccc(C(=O)O)cc1")
    pmz = float(rec.formula_mass[-1]) + 1.007276
    sd = _synth_scan(pmz, [pmz, pmz + 1.00335, pmz + 2.0067], [1.0, 0.12, 0.02], ce=[20.0])
    tensors, shape = pack_records_and_scans(
        [rec], [sd], np.array([0]), np.array([0]), np.array([0]), np.array([0]), np.array([1.0], np.float32)
    )
    batch, matching = expand(tensors, shape)
    proj, fgb, _ = model.encode_molecules(batch)
    out = model.score_projected_bags(
        proj, fgb, batch, matching, tensors["i_bag"].long(), tensors["i_pair"].long(), tensors["i_weight"].float(),
        2, 3, edges=shape.edges, hits=16, use_bilateral=True,
    )
    assert abs(float(out["r_bilat"][0].detach())) == 0.0
    assert torch.isfinite(out["r_bilat"]).all()
    loss = out["score"].sum()
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_listwise_and_swap_loss_padded_rows_finite():
    scores = torch.tensor([[2.0, 1.0, 0.5], [1.0, 2.0, 3.0]], dtype=torch.float32, requires_grad=True)
    cv = torch.tensor([[True, True, False], [False, False, False]], dtype=torch.bool)
    loss = listwise_loss(scores, cv) + swap_variance_loss(scores, cv)
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(scores.grad).all()
    assert torch.all(scores.grad[1] == 0.0)


def test_no_nl_abs_sines_and_ce_aux_grad_on_known_ce():
    torch.manual_seed(4)
    cfg = _tiny_cfg(use_nl_abs_sines=False)
    model = IsoPhysModel(cfg)
    rec = process_smiles_3cut_deduped("COc1ccc(C(=O)O)cc1")
    pmz = float(rec.formula_mass[-1]) + 1.007276
    sd = _synth_scan(pmz, [95.049, 121.028, pmz], [0.2, 0.8, 1.0], ce=[45.0])
    tensors, shape = pack_records_and_scans(
        [rec], [sd], np.array([0]), np.array([0]), np.array([0]), np.array([0]), np.array([1.0], np.float32)
    )
    ce_true = tensors["s_ce_true"][tensors["i_spec"].long()]
    out = model.forward_ragged(tensors, shape, n_bags=1, n_pairs=1, ce_true=ce_true, use_bilateral=False)
    loss = -out["ll_gen"][0] + out["ce_aux_loss"][0]
    assert torch.isfinite(loss)
    loss.backward()
    g_ce = model.trunk.latent_ce.delta_ce_miss.weight.grad
    assert g_ce is not None and float(g_ce.abs().sum()) > 0.0


def test_bernoulli_missing_penalizes_unmatched_lanes_on_partially_matched_row():
    log_p = torch.full((2, 64), -20.0, dtype=torch.float32)
    log_p[0, 18] = math.log(0.45)
    log_p[0, 43] = math.log(0.02)
    log_p[1, 18] = math.log(0.0005)
    iv = torch.ones((2, 64), dtype=torch.bool)
    e_item = torch.tensor([0 * 64 + 43], dtype=torch.int64)
    n_edges = torch.tensor(1, dtype=torch.int64)
    rs = torch.tensor([0, 1], dtype=torch.int32)
    sv = torch.tensor([True, True], dtype=torch.bool)
    log_f = torch.tensor([math.log(0.01), math.log(0.01)], dtype=torch.float32)
    sig = torch.tensor([0.5, 0.5], dtype=torch.float32)
    ll_miss, unm_lp, _ = bernoulli_missing_score(log_p, iv, e_item, n_edges, rs, sv, log_f, sig, eps=0.02, presorted=True)
    assert ll_miss[0] < -1.4
    assert ll_miss[1] > -0.01
    assert torch.isfinite(unm_lp[0])


def test_optimizer_ema_and_checkpoint_strict_roundtrip(tmp_path: Path):
    torch.manual_seed(5)
    cfg = TrainConfig(model=_tiny_cfg(), lr=4e-4, muon_lr=5e-3)
    model = IsoPhysModel(cfg.model)
    opts = make_optimizers(model, _hidden_matrices(model), cfg)
    ema_params = [p for p in model.parameters() if p.requires_grad]
    ema = EMA(ema_params, decay=0.9)

    rec = process_smiles_3cut_deduped("COc1ccc(C(=O)O)cc1")
    pmz = float(rec.formula_mass[-1]) + 1.007276
    sd = _synth_scan(pmz, [95.049, 121.028, pmz], [0.2, 0.8, 1.0], ce=[30.0])
    tensors, shape = pack_records_and_scans(
        [rec], [sd], np.array([0]), np.array([0]), np.array([0]), np.array([0]), np.array([1.0], np.float32)
    )
    out = model.forward_ragged(tensors, shape, n_bags=1, n_pairs=1, use_bilateral=True)
    (-out["score"][0]).backward()
    scale = lr_at(5, 100, 10, cfg) / cfg.lr
    set_lr_scale(opts, scale)
    for opt in opts:
        opt.step()
        opt.zero_grad(set_to_none=True)
    ema.update()

    with ema.applied():
        ema_sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    ckpt_path = tmp_path / "ckpt.pt"
    save_atomic({"schema": SCHEMA_VERSION, "config": asdict(cfg.model), "model": model.state_dict(), "ema": ema_sd}, ckpt_path)
    loaded = load_isophys_checkpoint(ckpt_path, torch.device("cpu"), use_ema=True)
    assert loaded is not None


def test_isotope_shares_64_matches_reference():
    cfg = _tiny_cfg()
    model = IsoPhysModel(cfg)
    trunk = model.trunk
    rec = process_smiles_3cut_deduped("COc1ccc(C(=O)Nc2ccccc2)cc1")
    parent_vec = rec.formulas[-1]
    frag_idx = next(i for i in range(len(rec.formulas) - 1) if rec.formulas[i][0] >= 4 and rec.formulas[i][2] >= 1 and rec.formulas[i][3] >= 1)
    frag_vec = rec.formulas[frag_idx]
    t1, t2 = 0.72, 0.31
    lt1 = torch.tensor([math.log(t1)], dtype=torch.float32)
    lt2 = torch.tensor([math.log(t2)], dtype=torch.float32)

    for adduct_name, charge in (("[M+H]+", 1), ("[M+Na]+", 1), ("[M-H]-", -1)):
        aid = DEFAULT_ADDUCTS.index(adduct_name)
        _, car = adduct_carrier(adduct_name)
        ad_delta = trunk.adduct_delta[aid].numpy().astype(int)
        full = {
            "row_spec": torch.tensor([0], dtype=torch.int32),
            "row_formula": torch.tensor([frag_idx], dtype=torch.int32),
            "adduct_id": torch.tensor([aid], dtype=torch.int32),
            "spec_charge": torch.tensor([charge], dtype=torch.int8),
            "formula_vec": torch.as_tensor(rec.formulas, dtype=torch.int16),
            "inst_mol_formula": torch.tensor([len(rec.formulas) - 1], dtype=torch.int32),
            "row_h": torch.tensor([int(frag_vec[1])], dtype=torch.int16),
            "row_o": torch.tensor([int(frag_vec[3])], dtype=torch.int16),
        }
        got = trunk.isotope_shares_64(full, lt1, lt2)[0].detach().numpy()
        prec_counts = {e: int(parent_vec[i]) + int(ad_delta[i]) for i, e in enumerate(ELEMENTS) if int(parent_vec[i]) + int(ad_delta[i]) > 0}
        for lane in (0, 2, 18, 25, 36, 43, 47, 51, 56, 60):
            if LANE64_CARRIER[lane] > 0.5 and not car:
                continue
            car_on = bool(LANE64_CARRIER[lane] > 0.5)
            ion_vec = frag_vec.astype(int).copy()
            ion_vec[0] -= int(LANE64_DC[lane])
            ion_vec[2] -= int(LANE64_DN[lane])
            ion_vec[3] -= int(LANE64_DO[lane])
            if car_on:
                for el, cnt in car.items():
                    ion_vec[ELEMENTS.index(el)] += int(cnt)
            else:
                ion_vec[1] += int(charge)
            ion_vec[1] -= int(LANE64_DH_LOSS[lane])
            if (ion_vec < 0).any():
                continue
            loss_vec = np.array([prec_counts.get(e, 0) for e in ELEMENTS], dtype=int) - ion_vec
            if (loss_vec < 0).any():
                continue
            wi = isotopologue_reference({e: int(ion_vec[i]) for i, e in enumerate(ELEMENTS) if ion_vec[i] > 0}, 2)[:, 0]
            wl = isotopologue_reference({e: int(loss_vec[i]) for i, e in enumerate(ELEMENTS) if loss_vec[i] > 0}, 2)[:, 0]
            s0 = wi[0] * (wl[0] + t1 * wl[1] + t2 * wl[2])
            s1 = wi[1] * (t1 * wl[0] + t2 * wl[1])
            s2 = wi[2] * (t2 * wl[0])
            tot = s0 + s1 + s2
            exp_logs = np.log(np.array([s0 / tot, s1 / tot, s2 / tot]))
            assert np.allclose(got[lane], exp_logs, atol=1e-5, rtol=1e-5), (adduct_name, lane, got[lane], exp_logs)


def test_bilat_v2_cut_feats_bound_and_label_smoothing():
    torch.manual_seed(7)
    cfg = _tiny_cfg(bilat_cut_feats=True, bilat_bound=8.0)
    model = IsoPhysModel(cfg)
    with torch.no_grad():
        torch.nn.init.normal_(model.bilateral.head[-1].weight, std=2.0)
        torch.nn.init.constant_(model.bilateral.head[-1].bias, 50.0)
    smis = ["COc1ccc(C(=O)O)cc1", "COc1cccc(C(=O)O)c1"]
    recs = [process_smiles_3cut_deduped(s) for s in smis]
    pmz = float(recs[0].formula_mass[-1]) + 1.007276
    sd = _synth_scan(pmz, [95.049, 109.028, 121.028, 135.044, pmz], [0.2, 0.3, 0.9, 0.5, 1.0], ce=[30.0])
    tensors, shape = pack_records_and_scans(
        recs, [sd], np.array([0, 1]), np.array([0, 0]), np.array([0, 0]), np.array([0, 1]), np.array([1.0, 1.0], np.float32)
    )
    out = model.forward_ragged(tensors, shape, n_bags=1, n_pairs=2, use_bilateral=True)
    assert float(out["r_bilat"].abs().max().detach()) <= 8.01
    cv = torch.tensor([[True, True]], dtype=torch.bool)
    loss = listwise_loss(out["score"].view(1, 2), cv, label_smoothing=0.05) + 1e-3 * out["r_bilat"].square().mean()
    assert torch.isfinite(loss)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_denoise_abc_iso_preserves_precursor_isotopes_and_drops_ringing():
    pmz = 300.1234
    mzs = torch.tensor([100.05, 150.55, pmz - 0.20, pmz, pmz + 0.20, pmz + 1.00335, pmz + 2.0067, pmz + 5.0], dtype=torch.float64)
    ws = torch.ones_like(mzs, dtype=torch.float32) / len(mzs)
    ps = torch.zeros(len(mzs), dtype=torch.int32)
    spec_pmz = torch.tensor([pmz], dtype=torch.float64)
    spec_chg = torch.tensor([1], dtype=torch.int8)
    spec_val = torch.tensor([True])
    keep = isophys_denoise_keep_mask(mzs, ws, ps, spec_pmz, spec_chg, spec_val, "abc_iso", presorted=True)
    assert keep is not None
    expected = [True, False, False, True, False, True, True, False]
    assert keep.tolist() == expected


def test_unpack_frag_mask_handles_high_bits_and_sign_bit():
    lo = torch.from_numpy(np.array([1 | (1 << 63)], dtype=np.uint64).view(np.int64))
    hi = torch.from_numpy(np.array([1 | (1 << 10)], dtype=np.uint64).view(np.int64))
    mask = _unpack_frag_mask(lo, hi, 96)
    assert mask.shape == (1, 96)
    assert float(mask[0, 0]) == 1.0
    assert float(mask[0, 63]) == 1.0
    assert float(mask[0, 64]) == 1.0
    assert float(mask[0, 74]) == 1.0
    assert float(mask[0, 1]) == 0.0
    assert float(mask.sum()) == 4.0


def test_rich_bond_bias_differentiates_ring_and_conjugated_bonds():
    torch.manual_seed(11)
    cfg = _tiny_cfg(use_rich_bond_bias=True, zero_init=False)
    model = IsoPhysModel(cfg)
    with torch.no_grad():
        torch.nn.init.normal_(model.trunk.rich_bond_bias.weight, std=1.0)
    model.eval()

    rec = process_smiles_3cut_deduped("COc1ccc(C(=O)O)cc1")
    pmz = float(rec.formula_mass[-1]) + 1.007276
    sd = _synth_scan(pmz, [95.049, 121.028, pmz], [0.2, 0.8, 1.0], ce=[30.0])
    tensors, shape = pack_records_and_scans(
        [rec], [sd], np.array([0]), np.array([0]), np.array([0]), np.array([0]), np.array([1.0], np.float32)
    )
    batch1, _ = expand(tensors, shape)
    batch2 = dict(batch1)
    bf_flip = batch1["bond_feat"].clone()
    bf_flip[:, 1] = 1 - bf_flip[:, 1]
    bf_flip[:, 2] = 1 - bf_flip[:, 2]
    batch2["bond_feat"] = bf_flip

    with torch.no_grad():
        e1 = model.encode_molecules_full(batch1)
        e2 = model.encode_molecules_full(batch2)
    diff = float((e1["atom_h"] - e2["atom_h"]).abs().max())
    assert diff > 1e-3


def test_v3_full_stack_forward_backward_permutation_and_peak_contrast():
    torch.manual_seed(13)
    cfg = _tiny_cfg(
        use_rich_bond_bias=True,
        denoise_mode="abc_iso",
        grass_tau=0.001,
        richness_scan_weight=True,
        eval_max_peaks=192,
        bilat_heads=6,
        bilat_d=72,
        bilat_cut_feats=True,
        bilat_peak_atom=True,
        bilat_v3_pair_bias=True,
        bilat_scan_veto=True,
        bilat_bound=10.0,
    )
    model = IsoPhysModel(cfg)
    with torch.no_grad():
        torch.nn.init.normal_(model.bilateral.head[-1].weight, std=0.2)
        for cl in model.bilateral.cross_layers:
            torch.nn.init.normal_(cl.proj.weight, std=0.1)

    smis = [
        "COc1ccc(C(=O)O)cc1",
        "COc1cccc(C(=O)O)c1",
        "COc1ccccc1C(=O)O",
    ]
    recs = [process_smiles_3cut_deduped(s) for s in smis]
    pmz = float(recs[0].formula_mass[-1]) + 1.007276
    sd1 = _synth_scan(pmz, [95.049, 109.028, 121.028, 135.044, pmz], [0.15, 0.3, 0.8, 0.5, 1.0], ce=[20.0])
    sd2 = _synth_scan(pmz, [77.039, 95.049, 121.028, pmz], [0.6, 0.4, 0.9, 0.2], ce=[50.0])
    sd_bag = {
        "mzs": sd1["mzs"] + sd2["mzs"],
        "ws": sd1["ws"] + sd2["ws"],
        "feats": sd1["feats"] + sd2["feats"],
        "adduct_id": np.concatenate([sd1["adduct_id"], sd2["adduct_id"]]),
        "charge": np.concatenate([sd1["charge"], sd2["charge"]]),
        "pmz": np.concatenate([sd1["pmz"], sd2["pmz"]]),
        "carrier_mass": np.concatenate([sd1["carrier_mass"], sd2["carrier_mass"]]),
        "carrier_h": np.concatenate([sd1["carrier_h"], sd2["carrier_h"]]),
        "ce": np.concatenate([sd1["ce"], sd2["ce"]], axis=0),
        "ce_true": np.concatenate([sd1["ce_true"], sd2["ce_true"]], axis=0),
        "eff_w": compute_eff_scan_weights(
            sd1["mzs"] + sd2["mzs"],
            sd1["ws"] + sd2["ws"],
            pmzs=np.concatenate([sd1["pmz"], sd2["pmz"]]),
            richness_weight=True,
        ),
    }

    nc = len(recs)
    im = [k for k in range(nc) for _ in range(2)]
    is_ = [j for _ in range(nc) for j in range(2)]
    ib = [0] * (2 * nc)
    ip = [k for k in range(nc) for _ in range(2)]
    iw = [float(sd_bag["eff_w"][j]) for _ in range(nc) for j in range(2)]
    tensors, shape = pack_records_and_scans(
        recs, [sd_bag], np.asarray(im), np.asarray(is_), np.asarray(ib), np.asarray(ip), np.asarray(iw, np.float32)
    )
    batch, matching = expand(tensors, shape)
    enc = model.encode_molecules_full(batch)
    out = model.score_projected_bags(
        enc["projected"],
        enc["fg_slot_bias"],
        batch,
        matching,
        tensors["i_bag"].long(),
        tensors["i_pair"].long(),
        tensors["i_weight"].float(),
        1,
        nc,
        edges=shape.edges,
        hits=16,
        use_bilateral=True,
        atom_h=enc["atom_h"],
        return_peak_contrast=True,
    )
    cv = torch.ones((1, nc), dtype=torch.bool)
    l_pk = peak_contrast_loss(
        out["obs_q_lp_raw"],
        out["obs_q_has"],
        out["obs_q_valid"],
        out["obs_q_w"],
        out["obs_q_is_prec"],
        cv,
        margin=1.0,
    )
    loss = -out["ll_gen_bag"][0] + listwise_loss(out["score"].view(1, nc), cv) + 0.25 * l_pk
    assert torch.isfinite(loss)
    loss.backward()
    assert model.trunk.rich_bond_bias.weight.grad is not None
    assert model.bilateral.cross_layers[0].proj.weight.grad is not None
    assert model.bilateral.scan_veto_proj.weight.grad is not None
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)

    model.eval()
    raw_scans = [
        {"mz": sd1["mzs"][0], "intensity": np.array([0.15, 0.3, 0.8, 0.5, 1.0]), "precursor_mz": pmz, "adduct": "[M+H]+", "ce": [20.0]},
        {"mz": sd2["mzs"][0], "intensity": np.array([0.6, 0.4, 0.9, 0.2]), "precursor_mz": pmz, "adduct": "[M+H]+", "ce": [50.0]},
    ]
    raw_res = score_raw_bags_candidates(
        model, [raw_scans], [smis], torch.device("cpu"), use_cache=False, workers=1, use_bilateral=True
    )
    raw_perm = score_raw_bags_candidates(
        model, [raw_scans], [[smis[2], smis[0], smis[1]]], torch.device("cpu"), use_cache=False, workers=1, use_bilateral=True
    )
    assert np.allclose(raw_perm[0]["score"], raw_res[0]["score"][[2, 0, 1]], atol=1e-4, rtol=1e-4)


def test_richness_scan_weight_downweights_precursor_dominated_scan():
    pmz = 300.0
    mz_prec = np.array([150.0, pmz], dtype=np.float64)
    w_prec = np.array([0.05, 0.95], dtype=np.float32)
    mz_frag = np.array([120.0, 180.0, pmz], dtype=np.float64)
    w_frag = np.array([0.45, 0.45, 0.10], dtype=np.float32)
    eff = compute_eff_scan_weights([mz_prec, mz_frag], [w_prec, w_frag], pmzs=np.array([pmz, pmz]), richness_weight=True)
    assert float(eff[0]) < 0.25 * float(eff[1])


def test_differential_trunk_lr_scale():
    cfg = TrainConfig(model=_tiny_cfg(use_rich_bond_bias=True, bilat_peak_atom=True, bilat_heads=6, bilat_d=72), lr=3e-4, muon_lr=3e-3, trunk_lr_scale=0.1)
    model = IsoPhysModel(cfg.model)
    lr_scale = {id(p): cfg.trunk_lr_scale for p in model.trunk.parameters()}
    opts = make_optimizers(model, _hidden_matrices(model), cfg, lr_scale=lr_scale)
    lrs = sorted({round(float(g["base_lr"]), 8) for opt in opts for g in opt.param_groups})
    assert 3e-5 in lrs and 3e-4 in lrs and 3e-3 in lrs


def test_v1_checkpoint_strict_backward_compatibility():
    ckpt_p = ROOT / "runs/isophys/f0_p2/last.pt"
    if not ckpt_p.is_file():
        pytest.skip("v1 checkpoint not present")
    loaded = load_isophys_checkpoint(ckpt_p, torch.device("cpu"), use_ema=True)
    assert loaded.cfg.use_rich_bond_bias is False
    assert loaded.cfg.bilat_peak_atom is False
    assert loaded.cfg.denoise_mode == "raw"


def test_extract_bag_from_raw_scans_carrier_mass_and_edge_cases():
    raw = [
        {"mz": [100.0, 200.0], "intensity": [0.5, 1.0], "precursor_mz": 200.1, "adduct": "[M+H]+", "ce": np.float32(30.0)},
        {"mz": [100.0, 222.0], "intensity": [0.5, 1.0], "precursor_mz": 222.1, "adduct": "[M+Na]+", "ce": [20.0, 40.0]},
        {"mz": [100.0, 182.0], "intensity": [0.5, 1.0], "precursor_mz": 182.1, "adduct": "[M-H2O+H]+", "ce": None},
        {"mz": [100.0, 198.0], "intensity": [0.5, 1.0], "precursor_mz": 198.1, "adduct": "[M-H]-", "ce": 25.0},
        {"mz": [100.0, 278.0], "intensity": [0.5, 1.0], "precursor_mz": float("nan"), "adduct": "[M+Br]-", "ce": []},
        {"mz": [100.0, 278.0], "intensity": [0.5, 1.0], "precursor_mz": 278.1, "adduct": "UNKNOWN-", "ce": None},
    ]
    sd = extract_bag_from_raw_scans(raw, DEFAULT_ADDUCTS, max_peaks=128, richness_weight=True)
    assert sd["adduct_id"][0] == DEFAULT_ADDUCTS.index("[M+H]+")
    assert sd["adduct_id"][4] == -1
    assert sd["adduct_id"][5] == -1
    assert sd["charge"].tolist() == [1, 1, 1, -1, -1, -1]
    assert np.isnan(sd["carrier_mass"][0])
    assert abs(float(sd["carrier_mass"][1]) - 22.989769) < 1e-3
    assert np.isnan(sd["carrier_mass"][2])
    assert np.isnan(sd["carrier_mass"][3])
    assert abs(float(sd["carrier_mass"][4]) - 78.918338) < 1e-3
    assert np.isnan(sd["carrier_mass"][5])
    assert abs(float(sd["ce"][0, 0]) - 30.0) < 1e-4
    assert math.isfinite(float(sd["pmz"][4])) and float(sd["pmz"][4]) == 100.0


def test_fast_attention_bias_matches_molecule_encoder_exact():
    torch.manual_seed(17)
    cfg = _tiny_cfg()
    model = IsoPhysModel(cfg)
    rec = process_smiles_3cut_deduped("COc1ccc(C(=O)O)cc1")
    pmz = float(rec.formula_mass[-1]) + 1.007276
    sd = _synth_scan(pmz, [95.049, 121.028, pmz], [0.2, 0.8, 1.0], ce=[30.0])
    tensors, shape = pack_records_and_scans(
        [rec], [sd], np.array([0]), np.array([0]), np.array([0]), np.array([0]), np.array([1.0], np.float32)
    )
    batch, _ = expand(tensors, shape)
    pc = batch["pair_code"].long()
    ref = model.trunk.mol.attention_bias(pc, torch.float32)
    got = model.trunk._fast_attention_bias(pc, torch.float32)
    assert torch.equal(torch.isinf(ref), torch.isinf(got))
    fin = torch.isfinite(ref)
    assert torch.allclose(ref[fin], got[fin], atol=1e-6, rtol=1e-6)


def test_stitched_phase2_backward_matches_joint_backward():
    torch.manual_seed(19)
    m_cfg = _tiny_cfg(
        use_rich_bond_bias=True,
        bilat_heads=6,
        bilat_d=72,
        bilat_dropout=0.0,
        bilat_cut_feats=True,
        bilat_peak_atom=True,
        bilat_v3_pair_bias=True,
        bilat_scan_veto=True,
        bilat_checkpoint=False,
    )
    t_cfg = TrainConfig(
        model=m_cfg,
        phase=2,
        cands_per_bag=2,
        peak_contrast_weight=0.25,
        swap_var_weight=0.5,
        swap_gen_weight=0.25,
        compile_mode="eager",
    )
    model = IsoPhysModel(m_cfg)
    with torch.no_grad():
        torch.nn.init.normal_(model.bilateral.head[-1].weight, std=0.2)
        for cl in model.bilateral.cross_layers:
            torch.nn.init.normal_(cl.proj.weight, std=0.1)

    smis = ["COc1ccc(C(=O)O)cc1", "COc1cccc(C(=O)O)c1"]
    recs = [process_smiles_3cut_deduped(s) for s in smis]
    pmz = float(recs[0].formula_mass[-1]) + 1.007276
    sd = _synth_scan(pmz, [95.049, 109.028, 121.028, 135.044, pmz], [0.2, 0.3, 0.9, 0.5, 1.0], ce=[30.0])
    tensors, shape = pack_records_and_scans(
        recs, [sd], np.array([0, 1]), np.array([0, 0]), np.array([0, 0]), np.array([0, 1]), np.array([1.0, 1.0], np.float32)
    )
    cv = torch.tensor([[True, True]], dtype=torch.bool)
    sw_bag = tensors["i_bag"].long()
    sw_pair = tensors["i_pair"].long()
    sw_w = tensors["i_weight"].float()
    sw_scale = torch.ones(shape.spectra, dtype=torch.float64)
    swap_ok = torch.tensor(1.0, dtype=torch.float32)
    an_args = (
        torch.zeros(2, dtype=torch.float64),
        torch.full((2, 8), -1, dtype=torch.int32),
        torch.zeros((2, 8), dtype=torch.float32),
        torch.zeros((2, 8), dtype=torch.int64),
        torch.zeros((2, 8), dtype=torch.int64),
        torch.zeros((2, 8), dtype=torch.int16),
    )

    enc_fn, real_fn, swap_fn = _build_phase2_stitched_steps(model, shape, t_cfg, 1, 2)
    model.zero_grad(set_to_none=True)
    _run_phase2_stitched_backward(
        enc_fn,
        real_fn,
        swap_fn,
        tensors,
        cv,
        tensors,
        sw_bag,
        sw_pair,
        sw_w,
        sw_scale,
        swap_ok,
        an_args,
        do_swap_this=True,
        swap_mult=1.0,
        grad_accum=1,
        use_atom_h=True,
        amp_device_type="cpu",
    )
    g_stitched = {k: p.grad.detach().clone() for k, p in model.named_parameters() if p.grad is not None}

    model.zero_grad(set_to_none=True)
    proj, fgb, ah, batch, matching = enc_fn(tensors)
    l_r, _ = real_fn(proj, fgb, ah, batch, matching, tensors, cv, *an_args)
    l_s, _ = swap_fn(proj, fgb, ah, tensors, sw_bag, sw_pair, sw_w, sw_scale, swap_ok, cv, *an_args)
    (l_r + l_s).backward()
    g_joint = {k: p.grad.detach().clone() for k, p in model.named_parameters() if p.grad is not None}

    assert set(g_stitched.keys()) == set(g_joint.keys())
    for k in g_joint:
        assert torch.allclose(g_stitched[k], g_joint[k], atol=1e-4, rtol=1e-4), (k, (g_stitched[k] - g_joint[k]).abs().max().item())


def test_pre_denoise_abc_iso_preserves_fragments_under_artifact_flood():
    from casmi.models.isophys.analog import denoise_peaks_abc_iso_np

    pmz = 300.1234
    ring_mz = np.linspace(pmz - 0.50, pmz - 0.10, 220, dtype=np.float64)
    ring_it = np.full(220, 100.0, dtype=np.float32)
    real_mz = np.array([121.028, 152.047, pmz, pmz + 1.00335], dtype=np.float64)
    real_it = np.array([10.0, 8.0, 50.0, 12.0], dtype=np.float32)
    mz = np.concatenate([ring_mz, real_mz])
    it = np.concatenate([ring_it, real_it])
    dmz, dit = denoise_peaks_abc_iso_np(mz, it, pmz, charge=1)
    assert len(dmz) == 4
    assert np.allclose(np.sort(dmz), np.sort(real_mz))


def test_analog_alignment_regioisomer_and_swapguard_gate():
    from casmi.models.isophys.analog import compute_analog_alignment_gpu

    ref_mz = torch.zeros((2, 64), dtype=torch.float32)
    ref_w = torch.zeros((2, 64), dtype=torch.float16)
    ref_mz[0, :3] = torch.tensor([100.05, 150.08, 200.10])
    ref_w[0, :3] = torch.tensor([0.5, 0.7, 0.5], dtype=torch.float16)
    ref_mz[1, :3] = torch.tensor([500.05, 550.08, 600.10])
    ref_w[1, :3] = torch.tensor([0.5, 0.7, 0.5], dtype=torch.float16)
    tables = {
        "ref_mz": ref_mz,
        "ref_w": ref_w,
        "ref_pmz": torch.tensor([250.10, 650.10], dtype=torch.float64),
        "ref_mass": torch.tensor([249.09, 649.09], dtype=torch.float64),
        "ref_adduct": torch.tensor([6, 6], dtype=torch.int32),
        "ref_pol": torch.tensor([1, 1], dtype=torch.int8),
    }

    obs_mz = torch.tensor([[100.05, 164.09565, 264.11565, 0.0]] * 2, dtype=torch.float64)
    obs_w = torch.tensor([[0.5, 0.7, 0.5, 0.0]] * 2, dtype=torch.float32)
    obs_valid = torch.tensor([[True, True, True, False]] * 2)
    obs_is_prec = torch.tensor([[0.0, 0.0, 1.0, 0.0]] * 2)
    obs_charge = torch.ones((2, 4))
    obs_pmz = torch.full((2, 4), 264.11565, dtype=torch.float64)
    obs_add = torch.full((2, 4), 6, dtype=torch.int64)
    obs_frag_lo = torch.tensor(
        [
            [0b0011, 0b1100, 0b1111, 0],
            [0b1100, 0b0011, 0b1111, 0],
        ],
        dtype=torch.int64,
    )
    obs_frag_hi = torch.zeros((2, 4), dtype=torch.int64)
    obs_has_frag = torch.tensor([[True, True, True, False]] * 2)
    cand_mass = torch.full((2,), 263.10565, dtype=torch.float64)
    tmpl_ref = torch.tensor([[0, 1], [0, 1]], dtype=torch.int32)
    tmpl_tan = torch.tensor([[0.85, 0.90], [0.85, 0.90]], dtype=torch.float32)
    tmpl_ulo = torch.tensor([[0b1100, 0b1100], [0b1100, 0b1100]], dtype=torch.int64)
    tmpl_uhi = torch.zeros((2, 2), dtype=torch.int64)
    tmpl_nun = torch.full((2, 2), 2, dtype=torch.int16)

    p_an, t_feat, t_act, an_sc = compute_analog_alignment_gpu(
        obs_mz, obs_w, obs_valid, obs_is_prec, obs_charge, obs_pmz, obs_add,
        obs_frag_lo, obs_frag_hi, obs_has_frag, cand_mass,
        tmpl_ref, tmpl_tan, tmpl_ulo, tmpl_uhi, tmpl_nun, tables,
    )
    assert bool(t_act[0, 0]) and not bool(t_act[0, 1])
    assert float(t_feat[0, 1].abs().sum()) == 0.0
    assert float(p_an[0, 2].abs().sum()) == 0.0
    assert float(an_sc[0, :2].sum()) > float(an_sc[1, :2].sum()) + 0.1


def test_isophys_v4_full_forward_backward_slate_permutation_and_abstain():
    from casmi.models.isophys.model import SlateDiffHead

    torch.manual_seed(7)
    cfg = _tiny_cfg(
        frag_ssmax=True,
        frag_scale_invariant=True,
        use_rich_bond_bias=True,
        pre_denoise_abc_iso=True,
        freeze_floor_shift=True,
        miss_low_mz_cutoff=True,
        post_isotope_censor=True,
        cos_loss_weight=0.25,
        bilat_cut_feats=True,
        bilat_peak_atom=True,
        bilat_v3_pair_bias=True,
        bilat_scan_veto=True,
        bilat_rel_ppm=True,
        bilat_attn_gate=True,
        bilat_x0_resid=True,
        bilat_analog=True,
        bilat_m_tmpl=4,
        bilat_heads=6,
        bilat_d=72,
        bilat_layers=2,
        bilat_p_obs=24,
        bilat_m_miss=6,
        slate_diff_enabled=True,
        slate_diff_d=32,
        bilat_checkpoint=False,
    )
    model = IsoPhysModel(cfg)
    with torch.no_grad():
        torch.nn.init.normal_(model.bilateral.head[-1].weight, std=0.1)
        torch.nn.init.normal_(model.slate_diff.out_head[-1].weight, std=0.1)

    smis = ["COc1ccc(C(=O)O)cc1", "COc1cccc(C(=O)O)c1", "COc1ccccc1C(=O)O"]
    recs = [process_smiles_3cut_deduped(s) for s in smis]
    pmz = float(recs[0].formula_mass[-1]) + 1.007276
    sd = _synth_scan(pmz, [95.049, 109.028, 121.028, 135.044, pmz], [0.2, 0.3, 0.9, 0.5, 1.0], ce=[30.0])
    tensors, shape = pack_records_and_scans(
        recs, [sd], np.array([0, 1, 2]), np.array([0, 0, 0]), np.array([0, 0, 0]), np.array([0, 1, 2]), np.array([1.0, 1.0, 1.0], np.float32)
    )
    batch, matching = expand(tensors, shape)
    enc = model.encode_molecules_full(batch)
    out = model.score_projected_bags(
        enc["projected"],
        enc["fg_slot_bias"],
        batch,
        matching,
        tensors["i_bag"].long(),
        tensors["i_pair"].long(),
        tensors["i_weight"].float(),
        1,
        3,
        edges=shape.edges,
        hits=16,
        use_bilateral=True,
        atom_h=enc["atom_h"],
        return_slate_inputs=True,
    )
    cv = torch.ones((1, 3), dtype=torch.bool)
    r_sl = model.score_slate_diff(
        out["obs_u_cp"].view(1, 3, 24),
        out["obs_q_has"].view(1, 3, 24),
        out["obs_an_cp"].view(1, 3, 24),
        out["obs_q_w"].view(1, 3, 24),
        out["obs_q_valid"].view(1, 3, 24),
        out["obs_q_is_prec"].view(1, 3, 24),
        out["ll_gen_bag"].view(1, 3),
        cv,
    )
    score = out["ll_gen_bag"].view(1, 3) + out["r_bilat"].view(1, 3) + r_sl
    loss = -out["ll_gen_bag"][0] + 0.25 * out["cos_loss"].mean() + listwise_loss(score, cv) + 0.1 * swap_variance_loss(out["r_bilat_raw"].view(1, 3), cv)
    assert torch.isfinite(loss)
    loss.backward()
    assert model.trunk.obs.floor_shift.grad is None
    assert model.slate_diff.out_head[-1].weight.grad is not None
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)

    model.eval()
    raw_scans = [{"mz": sd["mzs"][0], "intensity": np.array([0.2, 0.3, 0.9, 0.5, 1.0]), "precursor_mz": pmz, "adduct": "[M+H]+", "ce": [30.0]}]
    r_a = score_raw_bags_candidates(model, [raw_scans], [smis], torch.device("cpu"), use_cache=False, workers=1, pair_budget=800_000)
    r_b = score_raw_bags_candidates(model, [raw_scans], [[smis[2], smis[0], smis[1]]], torch.device("cpu"), use_cache=False, workers=1, pair_budget=10_000)
    assert np.allclose(r_b[0]["score"], r_a[0]["score"][[2, 0, 1]], atol=1e-4, rtol=1e-4)

    r_ab = score_raw_bags_candidates(model, [raw_scans], [[smis[0], "INVALID_SMILES_XXX", smis[1]]], torch.device("cpu"), use_cache=False, workers=1)
    assert bool(r_ab[0]["valid"][0]) and (not bool(r_ab[0]["valid"][1])) and bool(r_ab[0]["valid"][2])
    assert r_ab[0]["score"][1] <= min(r_ab[0]["score"][0], r_ab[0]["score"][2]) + 1e-6

    r_none = score_raw_bags_candidates(model, [[]], [[smis[0], smis[1]]], torch.device("cpu"), use_cache=False, workers=1)
    assert not bool(r_none[0]["valid"].any())
    assert np.allclose(r_none[0]["score"], 0.0)

    sd_head = SlateDiffHead(d=16, tau=2.0).eval()
    with torch.no_grad():
        torch.nn.init.normal_(sd_head.out_head[-1].weight, std=0.2)
        u = torch.randn(1, 3, 8)
        u_pad = torch.cat([u, torch.full((1, 2, 8), 10.0)], dim=1)
        h = torch.ones((1, 3, 8), dtype=torch.bool)
        h_pad = torch.cat([h, torch.ones((1, 2, 8), dtype=torch.bool)], dim=1)
        an = torch.zeros(1, 3, 8)
        an_pad = torch.zeros(1, 5, 8)
        pw = torch.full((1, 3, 8), 0.125)
        pw_pad = torch.full((1, 5, 8), 0.125)
        pv = torch.ones((1, 3, 8), dtype=torch.bool)
        pv_pad = torch.ones((1, 5, 8), dtype=torch.bool)
        ip = torch.zeros(1, 3, 8)
        ip_pad = torch.zeros(1, 5, 8)
        ll = torch.tensor([[-5.0, -6.0, -7.0]])
        ll_pad = torch.tensor([[-5.0, -6.0, -7.0, 0.0, 0.0]])
        o1 = sd_head(u, h, an, pw, pv, ip, ll, torch.ones((1, 3), dtype=torch.bool))
        o2 = sd_head(u_pad, h_pad, an_pad, pw_pad, pv_pad, ip_pad, ll_pad, torch.tensor([[True, True, True, False, False]]))
        assert torch.allclose(o1, o2[:, :3], atol=1e-5)
        assert torch.allclose(o2[:, 3:], torch.zeros(1, 2), atol=1e-6)

        o_prec = sd_head(u, h, an, pw, pv, torch.ones_like(ip), ll, torch.ones((1, 3), dtype=torch.bool))
        assert torch.allclose(o_prec, torch.zeros(1, 3), atol=1e-6)

        u_dup = torch.cat([u, u[:, 1:2].repeat(1, 4, 1)], dim=1)
        h_dup = torch.cat([h, h[:, 1:2].repeat(1, 4, 1)], dim=1)
        an_dup = torch.cat([an, an[:, 1:2].repeat(1, 4, 1)], dim=1)
        pw_dup = torch.cat([pw, pw[:, 1:2].repeat(1, 4, 1)], dim=1)
        pv_dup = torch.cat([pv, pv[:, 1:2].repeat(1, 4, 1)], dim=1)
        ip_dup = torch.cat([ip, ip[:, 1:2].repeat(1, 4, 1)], dim=1)
        ll_dup = torch.cat([ll, ll[:, 1:2].repeat(1, 4)], dim=1)
        o_dup = sd_head(u_dup, h_dup, an_dup, pw_dup, pv_dup, ip_dup, ll_dup, torch.ones((1, 7), dtype=torch.bool))
        assert torch.allclose(o1[:, 0], o_dup[:, 0], atol=1e-5)
        assert torch.allclose(o1[:, 2], o_dup[:, 2], atol=1e-5)

    with torch.no_grad():
        torch.nn.init.normal_(model.bilateral.pair_bias[-1].weight, std=0.1)
        torch.nn.init.normal_(model.bilateral.head[-1].weight, std=0.1)
        batch_eq, matching_eq = expand(tensors, shape)
        enc_eq = model.encode_molecules_full(batch_eq)
        t_eq = model.trunk.score_from_projected(
            enc_eq["projected"],
            enc_eq["fg_slot_bias"],
            batch_eq,
            matching_eq,
            tensors["i_pair"].long(),
            3,
            edges=shape.edges,
            hits=16,
            presorted=True,
            return_bilateral_inputs=True,
        )
        pe_eq = extract_peak_edge_features(t_eq, batch_eq, matching_eq, model.trunk.n_items, model.trunk.lane_carrier, grad_scale=0.0)
        pk_dedup = pack_bilateral_bag_tokens(
            t_eq, pe_eq, batch_eq, matching_eq, tensors["i_pair"].long(), 3, 24, 6, 4,
            grad_scale=0.0, use_cut_feats=True, use_rel_ppm=True, use_analog=True, m_tmpl=4,
            need_frag_masks=True, need_scan_veto=True, inst_bag=tensors["i_bag"].long(), n_bags=1,
        )
        assert "pair_bag" in pk_dedup and "bag_rep" in pk_dedup
        pk_nod = {k: v for k, v in pk_dedup.items() if k not in ("pair_bag", "bag_rep")}
        r_dedup = model.bilateral(pk_dedup)
        r_nod = model.bilateral(pk_nod)
        assert torch.allclose(r_dedup, r_nod, atol=1e-5, rtol=1e-5)

        sd_nn = SlateDiffHead(d=16, tau=2.0, bound=3.0, nonneg_gate=True).eval()
        torch.nn.init.normal_(sd_nn.out_head[-1].weight, std=5.0)
        torch.nn.init.constant_(sd_nn.out_head[-1].bias, -20.0)
        h_mix = h.clone()
        h_mix[:, 2, :] = False
        o_nn = sd_nn(u, h_mix, an, pw, pv, ip, ll, torch.ones((1, 3), dtype=torch.bool))
        assert float(o_nn[0, 2]) == 0.0
        assert float(o_nn[0, 0]) >= 0.0 and float(o_nn[0, 0]) <= 3.0 + 1e-5
        assert float(o_nn[0, 1]) >= 0.0 and float(o_nn[0, 1]) <= 3.0 + 1e-5

        cfg_nn = _tiny_cfg(bilat_bound=3.0, bilat_nonneg_gate=True, bilat_cut_feats=True, bilat_rel_ppm=True, bilat_analog=True, bilat_m_tmpl=4, bilat_v3_pair_bias=True, bilat_scan_veto=True)
        bh_nn = BilateralBagHead(cfg_nn).eval()
        torch.nn.init.constant_(bh_nn.head[-1].bias, -20.0)
        pk_nn = dict(pk_dedup)
        pk_nn["w_matched_frag"] = torch.tensor([0.8, 0.5, 0.0])
        out_nn, raw_nn = bh_nn(pk_nn, return_raw=True)
        assert float(out_nn[2]) == 0.0
        assert float(out_nn[0]) >= 0.0 and float(out_nn[0]) <= 3.0 + 1e-5
        assert float(raw_nn[0]) < 0.0


def test_isophys_v6_mol_vres_attngate_aprotic_carrier_nl_and_bilat_v4():
    torch.manual_seed(31)
    cfg_v6 = _tiny_cfg(
        zero_init=False,
        mol_attn_gate=True,
        mol_resid_lambdas=True,
        mol_v_res=True,
        frag_scale_invariant=True,
        frag_ssmax=True,
        aprotic_carrier_nl=True,
        miss_low_mz_cutoff=True,
        post_isotope_censor=True,
        freeze_floor_shift=True,
        bilat_cut_feats=True,
        bilat_rel_ppm=True,
        bilat_v3_pair_bias=True,
        bilat_scan_veto=True,
        bilat_v4_norm=True,
        bilat_bound=2.5,
        bilat_nonneg_gate=True,
        slate_diff_enabled=True,
        slate_diff_v2=True,
        slate_diff_d=16,
        slate_diff_bound=2.0,
        slate_nonneg_gate=True,
    )
    model = IsoPhysModel(cfg_v6)
    hidden, blocks = _hidden_matrices_and_blocks(model)
    hidden_ids = {id(p) for p in hidden}
    for name, m in model.named_modules():
        if name.endswith(".attn_gate"):
            assert id(m.weight) not in hidden_ids

    rec = process_smiles_3cut_deduped("COc1ccc(C(=O)O)cc1")
    from casmi.core.chem import ELECTRON, MONOISOTOPIC
    from casmi.models.forward.data import LANE64_NL_MASS_DELTA, ITEMS_V8

    m_co2_loss = float(rec.formula_mass[-1]) + float(LANE64_NL_MASS_DELTA[ITEMS_V8 + 4])
    mz_na_co2 = m_co2_loss + MONOISOTOPIC["Na"] - ELECTRON
    pmz_na = float(rec.formula_mass[-1]) + MONOISOTOPIC["Na"] - ELECTRON
    raw_na = [{"mz": [mz_na_co2, pmz_na], "intensity": [0.7, 1.0], "precursor_mz": pmz_na, "adduct": "[M+Na]+", "ce": 30.0}]
    sd_na = extract_bag_from_raw_scans(raw_na, DEFAULT_ADDUCTS, max_peaks=64, richness_weight=True)
    tensors_na, sh_na = pack_records_and_scans(
        [rec], [sd_na], np.array([0]), np.array([0]), np.array([0]), np.array([0]), np.array([1.0], np.float32)
    )
    batch_na, match_na = expand(tensors_na, sh_na)
    enc = model.encode_molecules_full(batch_na)
    out_v6 = model.score_projected_bags(
        enc["projected"], enc["fg_slot_bias"], batch_na, match_na,
        tensors_na["i_bag"].long(), tensors_na["i_pair"].long(), tensors_na["i_weight"].float(),
        1, 1, edges=sh_na.edges, hits=32, presorted=True, use_bilateral=True, return_slate_inputs=True,
    )
    loss = out_v6["ll_gen_bag"].sum() + out_v6["r_bilat"].sum()
    loss.backward()
    v_lams = [p for n, p in model.trunk.mol.named_parameters() if n.endswith("v_lambda")]
    assert len(v_lams) == cfg_v6.n_layers - 1
    assert any(p.grad is not None and float(p.grad.abs().sum()) > 0.0 for p in v_lams)

    from casmi.models.e2s.gpumatch import match as cpu_match

    full_na = batch_na | match_na
    f_on, _ = cpu_match(full_na, sh_na.edges, hits=32, n_items=64, aprotic_carrier_nl=True)
    f_off, _ = cpu_match(full_na, sh_na.edges, hits=32, n_items=64, aprotic_carrier_nl=False)
    e_p_on = f_on["e_peak"][f_on["e_peak"] == 0]
    e_p_off = f_off["e_peak"][f_off["e_peak"] == 0]
    assert len(e_p_on) > len(e_p_off)

    for ad_str, d_m in [("[M+H]+", MONOISOTOPIC["H"] - ELECTRON), ("[M+Cl]-", MONOISOTOPIC["Cl"] + ELECTRON), ("[M]+", -ELECTRON)]:
        pmz_x = float(rec.formula_mass[-1]) + d_m
        raw_x = [{"mz": [pmz_x - 44.0, pmz_x], "intensity": [0.5, 1.0], "precursor_mz": pmz_x, "adduct": ad_str, "ce": 30.0}]
        sd_x = extract_bag_from_raw_scans(raw_x, DEFAULT_ADDUCTS, max_peaks=64, richness_weight=True)
        tx, shx = pack_records_and_scans([rec], [sd_x], np.array([0]), np.array([0]), np.array([0]), np.array([0]), np.array([1.0], np.float32))
        bx, mx = expand(tx, shx)
        fx = bx | mx
        a_on, _ = cpu_match(fx, shx.edges, hits=32, n_items=64, aprotic_carrier_nl=True)
        a_off, _ = cpu_match(fx, shx.edges, hits=32, n_items=64, aprotic_carrier_nl=False)
        assert torch.equal(a_on["item_valid"], a_off["item_valid"])
        assert torch.equal(a_on["e_item"], a_off["e_item"])


def test_slate_diff_v2_invariants_and_zero_saturation_bias():
    torch.manual_seed(37)
    sd2 = SlateDiffHead(d=16, tau=2.0, bound=2.0, nonneg_gate=True, v2=True).eval()
    with torch.no_grad():
        torch.nn.init.normal_(sd2.out_head[-1].weight, std=0.5)
        u = torch.tensor([[[14.14, 9.8, -10.0, 6.0], [14.39, 8.9, -11.0, 5.0], [14.39, 7.0, -12.0, 4.0]]])
        cal = torch.tensor([[[-0.02, -0.10, -0.50, -0.20], [-0.08, -0.35, -0.90, -0.60], [-0.15, -0.60, -1.20, -0.80]]])
        h = torch.tensor([[[True, True, True, True], [True, True, True, True], [True, True, True, True]]])
        an = torch.randn(1, 3, 4) * 0.2
        pw = torch.tensor([[[0.65, 0.15, 0.10, 0.10]]]).repeat(1, 3, 1)
        pv = torch.ones((1, 3, 4), dtype=torch.bool)
        ip = torch.zeros(1, 3, 4)
        ll = torch.tensor([[-2.0, -2.1, -2.5]])
        reg = torch.tensor([[[1.0, 0.0, 1.0, 0.0]]]).repeat(1, 3, 1)
        cv = torch.ones((1, 3), dtype=torch.bool)

        o1 = sd2(u, h, an, pw, pv, ip, ll, cv, cal_cp=cal, bag_regime=reg)
        o_scale = sd2(u, h, an, pw * 4.0, pv, ip, ll, cv, cal_cp=cal, bag_regime=reg)
        assert torch.allclose(o1, o_scale, atol=1e-5)

        o_prec = sd2(u, h, an, pw, pv, torch.ones_like(ip), ll, cv, cal_cp=cal, bag_regime=reg)
        assert torch.allclose(o_prec, torch.zeros(1, 3), atol=1e-6)

        o_same = sd2(u[:, :1].repeat(1, 3, 1), h[:, :1].repeat(1, 3, 1), an[:, :1].repeat(1, 3, 1), pw, pv, ip, ll[:, :1].repeat(1, 3), cv, cal_cp=cal[:, :1].repeat(1, 3, 1), bag_regime=reg)
        assert torch.allclose(o_same, torch.zeros(1, 3), atol=1e-6)

        u_dup = torch.cat([u, u[:, 1:2].repeat(1, 4, 1)], dim=1)
        cal_dup = torch.cat([cal, cal[:, 1:2].repeat(1, 4, 1)], dim=1)
        h_dup = torch.cat([h, h[:, 1:2].repeat(1, 4, 1)], dim=1)
        an_dup = torch.cat([an, an[:, 1:2].repeat(1, 4, 1)], dim=1)
        pw_dup = torch.cat([pw, pw[:, 1:2].repeat(1, 4, 1)], dim=1)
        pv_dup = torch.cat([pv, pv[:, 1:2].repeat(1, 4, 1)], dim=1)
        ip_dup = torch.cat([ip, ip[:, 1:2].repeat(1, 4, 1)], dim=1)
        ll_dup = torch.cat([ll, ll[:, 1:2].repeat(1, 4)], dim=1)
        reg_dup = torch.cat([reg, reg[:, 1:2].repeat(1, 4, 1)], dim=1)
        o_dup = sd2(u_dup, h_dup, an_dup, pw_dup, pv_dup, ip_dup, ll_dup, torch.ones((1, 7), dtype=torch.bool), cal_cp=cal_dup, bag_regime=reg_dup)
        assert torch.allclose(o1[:, 0], o_dup[:, 0], atol=1e-5)
        assert torch.allclose(o1[:, 2], o_dup[:, 2], atol=1e-5)

        u_pad = torch.cat([u, torch.zeros(1, 2, 4)], dim=1)
        cal_pad = torch.cat([cal, torch.zeros(1, 2, 4)], dim=1)
        h_pad = torch.cat([h, torch.zeros((1, 2, 4), dtype=torch.bool)], dim=1)
        an_pad = torch.cat([an, torch.zeros(1, 2, 4)], dim=1)
        pw_pad = torch.cat([pw, torch.zeros(1, 2, 4)], dim=1)
        pv_pad = torch.cat([pv, torch.zeros((1, 2, 4), dtype=torch.bool)], dim=1)
        ip_pad = torch.cat([ip, torch.zeros(1, 2, 4)], dim=1)
        ll_pad = torch.cat([ll, torch.zeros(1, 2)], dim=1)
        reg_pad = torch.cat([reg, torch.zeros(1, 2, 4)], dim=1)
        o_pad = sd2(u_pad, h_pad, an_pad, pw_pad, pv_pad, ip_pad, ll_pad, torch.tensor([[True, True, True, False, False]]), cal_cp=cal_pad, bag_regime=reg_pad)
        assert torch.allclose(o1, o_pad[:, :3], atol=1e-5)
        assert torch.allclose(o_pad[:, 3:], torch.zeros(1, 2), atol=1e-6)

        perm = [2, 0, 1]
        o_perm = sd2(u[:, perm], h[:, perm], an[:, perm], pw[:, perm], pv[:, perm], ip[:, perm], ll[:, perm], cv, cal_cp=cal[:, perm], bag_regime=reg[:, perm])
        assert torch.allclose(o_perm, o1[:, perm], atol=1e-5)

    sd3 = SlateDiffHead(d=16, tau=2.0, bound=2.0, nonneg_gate=True, v3=True).eval()
    with torch.no_grad():
        torch.nn.init.normal_(sd3.out_head[-1].weight, std=0.5)
        o3 = sd3(u, h, an, pw, pv, ip, ll, cv, cal_cp=cal, bag_regime=reg)
        o3_scale = sd3(u, h, an, pw * 4.0, pv, ip, ll, cv, cal_cp=cal, bag_regime=reg)
        assert torch.allclose(o3, o3_scale, atol=1e-5)
        o3_prec = sd3(u, h, an, pw, pv, torch.ones_like(ip), ll, cv, cal_cp=cal, bag_regime=reg)
        assert torch.allclose(o3_prec, torch.zeros(1, 3), atol=1e-6)
        o3_dup = sd3(u_dup, h_dup, an_dup, pw_dup, pv_dup, ip_dup, ll_dup, torch.ones((1, 7), dtype=torch.bool), cal_cp=cal_dup, bag_regime=reg_dup)
        assert torch.allclose(o3[:, 0], o3_dup[:, 0], atol=1e-5)
        assert torch.allclose(o3[:, 2], o3_dup[:, 2], atol=1e-5)
        o3_perm = sd3(u[:, perm], h[:, perm], an[:, perm], pw[:, perm], pv[:, perm], ip[:, perm], ll[:, perm], cv, cal_cp=cal[:, perm], bag_regime=reg[:, perm])
        assert torch.allclose(o3_perm, o3[:, perm], atol=1e-5)


def test_aprotic_carrier_nl_cuda_matches_cpu():
    import os

    if not torch.cuda.is_available() or not (
        os.environ.get("CASMI_ALLOW_LOCAL_GPU") == "1"
        or os.environ.get("MLQ_JOB_ID")
        or os.environ.get("MLQ_LEASE_ID")
    ):
        pytest.skip("GPU test skipped outside mlq/gpuscope")

    from casmi.core.chem import ELECTRON, MONOISOTOPIC
    from casmi.models.e2s.gpumatch import match as cpu_match
    from casmi.models.forward.data import ITEMS_V8, LANE64_NL_MASS_DELTA
    from casmi.models.kernels.match_lik import _compact_op

    rec = process_smiles_3cut_deduped("COc1ccc(C(=O)O)cc1")
    m_co2_loss = float(rec.formula_mass[-1]) + float(LANE64_NL_MASS_DELTA[ITEMS_V8 + 4])
    scans = [
        {"mz": [m_co2_loss + MONOISOTOPIC["Na"] - ELECTRON, float(rec.formula_mass[-1]) + MONOISOTOPIC["Na"] - ELECTRON], "intensity": [0.7, 1.0], "precursor_mz": float(rec.formula_mass[-1]) + MONOISOTOPIC["Na"] - ELECTRON, "adduct": "[M+Na]+", "ce": 30.0},
        {"mz": [m_co2_loss + MONOISOTOPIC["K"] - ELECTRON, float(rec.formula_mass[-1]) + MONOISOTOPIC["K"] - ELECTRON], "intensity": [0.7, 1.0], "precursor_mz": float(rec.formula_mass[-1]) + MONOISOTOPIC["K"] - ELECTRON, "adduct": "[M+K]+", "ce": 30.0},
        {"mz": [m_co2_loss + MONOISOTOPIC["H"] - ELECTRON, float(rec.formula_mass[-1]) + MONOISOTOPIC["H"] - ELECTRON], "intensity": [0.7, 1.0], "precursor_mz": float(rec.formula_mass[-1]) + MONOISOTOPIC["H"] - ELECTRON, "adduct": "[M+H]+", "ce": 30.0},
        {"mz": [float(rec.formula_mass[-1]) + MONOISOTOPIC["Cl"] + ELECTRON - 44.0, float(rec.formula_mass[-1]) + MONOISOTOPIC["Cl"] + ELECTRON], "intensity": [0.5, 1.0], "precursor_mz": float(rec.formula_mass[-1]) + MONOISOTOPIC["Cl"] + ELECTRON, "adduct": "[M+Cl]-", "ce": 30.0},
    ]
    sd = extract_bag_from_raw_scans(scans, DEFAULT_ADDUCTS, max_peaks=64, richness_weight=True)
    t, sh = pack_records_and_scans([rec], [sd], np.array([0]), np.array([0]), np.array([0]), np.array([0]), np.array([1.0], np.float32))
    b_cpu, m_cpu = expand(t, sh)
    full_cpu = b_cpu | m_cpu
    dev = torch.device("cuda")
    full_gpu = {k: v.to(dev) if isinstance(v, torch.Tensor) else v for k, v in full_cpu.items()}

    for ap_flag in (False, True):
        f_cpu, info_cpu = cpu_match(full_cpu, sh.edges, hits=32, n_items=64, aprotic_carrier_nl=ap_flag)
        iv_g, ep_g, ei_g, dm_g, emz_g, info_g = _compact_op(
            full_gpu["row_mass"], full_gpu["row_h"], full_gpu["row_o"], full_gpu["row_spec"],
            full_gpu["spec_charge"], full_gpu["spec_carrier_mass"], full_gpu["spec_carrier_h"],
            full_gpu["spec_pmz"], full_gpu["spec_valid"], full_gpu["peak_spec"], full_gpu["peak_mz"],
            sh.edges, 32, None, None, 64, full_gpu["row_c"], full_gpu["row_n"], ap_flag,
        )
        assert torch.equal(f_cpu["item_valid"], iv_g.cpu())
        n_e = int(info_cpu["edges"])
        assert n_e == int(info_g[0].cpu())
        c_pairs = sorted(zip(f_cpu["e_peak"][:n_e].tolist(), f_cpu["e_item"][:n_e].tolist()))
        g_pairs = sorted(zip(ep_g[:n_e].cpu().tolist(), ei_g[:n_e].cpu().tolist()))
        assert c_pairs == g_pairs

    cfg_v6 = _tiny_cfg(
        mol_attn_gate=True, mol_resid_lambdas=True, mol_v_res=True,
        frag_scale_invariant=True, frag_ssmax=True, aprotic_carrier_nl=True,
        miss_low_mz_cutoff=True, post_isotope_censor=True, freeze_floor_shift=True,
        bilat_cut_feats=True, bilat_rel_ppm=True, bilat_v3_pair_bias=True, bilat_scan_veto=True,
        bilat_v4_norm=True, bilat_bound=2.5, bilat_nonneg_gate=True,
        slate_diff_enabled=True, slate_diff_v2=True, slate_diff_d=16, slate_diff_bound=2.0, slate_nonneg_gate=True,
    )
    m_cpu_mod = IsoPhysModel(cfg_v6).eval()
    m_gpu_mod = IsoPhysModel(cfg_v6).to(dev).eval()
    m_gpu_mod.load_state_dict(m_cpu_mod.state_dict())
    with torch.no_grad():
        ec = m_cpu_mod.encode_molecules_full(b_cpu)
        oc = m_cpu_mod.score_projected_bags(
            ec["projected"], ec["fg_slot_bias"], b_cpu, m_cpu,
            t["i_bag"].long(), t["i_pair"].long(), t["i_weight"].float(),
            1, 1, edges=sh.edges, hits=32, presorted=True, use_bilateral=True, return_slate_inputs=True,
        )
        b_gpu = {k: v.to(dev) if isinstance(v, torch.Tensor) else v for k, v in b_cpu.items()}
        m_gpu = {k: v.to(dev) if isinstance(v, torch.Tensor) else v for k, v in m_cpu.items()}
        eg = m_gpu_mod.encode_molecules_full(b_gpu)
        og = m_gpu_mod.score_projected_bags(
            eg["projected"], eg["fg_slot_bias"], b_gpu, m_gpu,
            t["i_bag"].long().to(dev), t["i_pair"].long().to(dev), t["i_weight"].float().to(dev),
            1, 1, edges=sh.edges, hits=32, presorted=True, use_bilateral=True, return_slate_inputs=True,
        )
        assert torch.allclose(oc["ll_gen_bag"], og["ll_gen_bag"].cpu(), atol=1e-3, rtol=1e-3)
        assert torch.allclose(oc["r_bilat"], og["r_bilat"].cpu(), atol=1e-3, rtol=1e-3)


def test_featurise_ext_smiles_parity():
    from rdkit import Chem

    from casmi.core.structure.skeleton import skeleton_of
    from casmi.models.isophys.analog import (
        _featurise_ext_smiles,
        smiles_to_fp_u64,
        wl2_atom_hashes_from_record,
    )

    smis = [
        "COc1ccc(C(=O)O)cc1",
        "CC(=O)Oc1ccccc1C(=O)O",
        "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
        "",
        "INVALID_SMILES_XYZ",
    ]
    fps, bits, skels, wl2 = _featurise_ext_smiles(smis, workers=1)
    fps_fp, bits_fp, _, wl2_fp = _featurise_ext_smiles(smis, workers=1, fp_only=True)
    ref_fps, ref_bits = smiles_to_fp_u64(smis)
    assert np.array_equal(fps, ref_fps)
    assert np.array_equal(bits, ref_bits)
    assert np.array_equal(fps_fp, ref_fps)
    assert np.array_equal(bits_fp, ref_bits)
    assert wl2_fp == []
    assert len(wl2) == len(smis)
    for i in range(3):
        mol = Chem.MolFromSmiles(smis[i])
        assert int(skels[i]) == (int(skeleton_of(mol)) & ((1 << 64) - 1))
        rec = process_smiles_3cut_deduped(smis[i])
        b_type = np.asarray(rec.bond_feat[:, 0], dtype=np.int64) if len(rec.bond_feat) > 0 else np.zeros(0, dtype=np.int64)
        ref_w2 = np.sort(wl2_atom_hashes_from_record(np.asarray(rec.atom_feat), np.asarray(rec.bonds, dtype=np.int64), b_type))
        assert np.array_equal(wl2[i], ref_w2)
    assert int(bits[3]) == 0 and len(wl2[3]) == 0
    assert int(bits[4]) == 0 and len(wl2[4]) == 0


def test_isophys_v7_ion_mode_adduct_film_frag_kl_and_prob_attr():
    from casmi.core.chem import ELECTRON, MONOISOTOPIC

    cfg = _tiny_cfg(
        mol_attn_gate=True,
        mol_resid_lambdas=True,
        mol_v_res=True,
        frag_cascade_modes=3,
        frag_scale_invariant=True,
        frag_ssmax=True,
        adduct_energy_film=True,
        prob_subgraph_attr=True,
        aprotic_carrier_nl=True,
        frag_kl_weight=0.5,
        miss_low_mz_cutoff=True,
        post_isotope_censor=True,
        bilat_cut_feats=True,
        bilat_rel_ppm=True,
        bilat_v3_pair_bias=True,
        bilat_scan_veto=True,
        bilat_v4_norm=True,
        bilat_bound=2.5,
        bilat_nonneg_gate=True,
        slate_diff_enabled=True,
        slate_diff_v4=True,
        slate_diff_attn_layers=1,
        slate_diff_p_max=16,
        slate_diff_d=16,
        slate_diff_bound=2.0,
        slate_nonneg_gate=True,
    )
    model = IsoPhysModel(cfg).train()
    rec1 = process_smiles_3cut_deduped("COc1ccc(C(=O)O)cc1")
    rec2 = process_smiles_3cut_deduped("CC(=O)Oc1ccccc1")
    fm1 = sorted({float(m) for m in rec1.formula_mass if float(m) > 40.0 and float(m) < float(rec1.formula_mass[-1]) - 5.0})
    assert len(fm1) >= 3
    mzs_pos = [fm1[0] + MONOISOTOPIC["H"] - ELECTRON, fm1[1] + MONOISOTOPIC["H"] - ELECTRON, fm1[2] + MONOISOTOPIC["H"] - ELECTRON, float(rec1.formula_mass[-1]) + MONOISOTOPIC["H"] - ELECTRON]
    mzs_na = [fm1[0] + MONOISOTOPIC["Na"] - ELECTRON, fm1[1] + MONOISOTOPIC["Na"] - ELECTRON, float(rec1.formula_mass[-1]) + MONOISOTOPIC["Na"] - ELECTRON]
    mzs_neg = [fm1[0] - MONOISOTOPIC["H"] + ELECTRON, fm1[1] - MONOISOTOPIC["H"] + ELECTRON, float(rec1.formula_mass[-1]) - MONOISOTOPIC["H"] + ELECTRON]
    scans = [
        {"mz": mzs_pos, "intensity": [0.5, 0.8, 0.4, 1.0], "precursor_mz": mzs_pos[-1], "adduct": "[M+H]+", "ce": 30.0},
        {"mz": mzs_na, "intensity": [0.6, 0.7, 1.0], "precursor_mz": mzs_na[-1], "adduct": "[M+Na]+", "ce": 35.0},
        {"mz": mzs_neg, "intensity": [0.5, 0.9, 1.0], "precursor_mz": mzs_neg[-1], "adduct": "[M-H]-", "ce": 25.0},
    ]
    sd = extract_bag_from_raw_scans(scans, DEFAULT_ADDUCTS, max_peaks=64, richness_weight=True)
    t, sh = pack_records_and_scans(
        [rec1, rec2],
        [sd],
        np.array([0, 0, 0, 1, 1, 1]),
        np.array([0, 1, 2, 0, 1, 2]),
        np.array([0, 0, 0, 0, 0, 0]),
        np.array([0, 0, 0, 1, 1, 1]),
        np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0], np.float32),
    )
    b, m = expand(t, sh)
    enc = model.encode_molecules_full(b)
    assert enc["projected"].ndim == 3 and enc["projected"].shape[1] == 3
    assert enc["fg_slot_bias"].ndim == 3 and enc["fg_slot_bias"].shape[1] == 3
    out = model.score_projected_bags(
        enc["projected"],
        enc["fg_slot_bias"],
        b,
        m,
        t["i_bag"].long(),
        t["i_pair"].long(),
        t["i_weight"].float(),
        1,
        2,
        edges=sh.edges,
        hits=32,
        presorted=True,
        use_bilateral=True,
        return_slate_inputs=True,
        return_frag_cal=True,
    )
    assert out["frag_kl_valid"][:3].any()
    assert torch.isfinite(out["frag_kl"]).all()
    assert (out["frag_kl"] >= 0.0).all()
    assert out["frag_cal_valid"][0].item()
    P_obs = cfg.bilat_p_obs
    r_sl = model.score_slate_diff(
        out["obs_u_cp"].view(1, 2, P_obs),
        out["obs_q_has"].view(1, 2, P_obs),
        out["obs_an_cp"].view(1, 2, P_obs),
        out["obs_pw_eff"].view(1, 2, P_obs),
        out["obs_q_valid"].view(1, 2, P_obs),
        out["obs_q_is_prec"].view(1, 2, P_obs),
        out["ll_obs_bag"].view(1, 2),
        torch.ones((1, 2), dtype=torch.bool),
        cal_cp=out["obs_cal_cp"].view(1, 2, P_obs),
        bag_regime=out["bag_regime"].view(1, 2, 4),
        ek_cp=out["obs_ek_cp"].view(1, 2, P_obs, 4),
        cut_cp=out["obs_cut_cp"].view(1, 2, P_obs),
        ppm_cp=out["obs_ppm_cp"].view(1, 2, P_obs),
        mz_cp=out["obs_mz"].view(1, 2, P_obs),
        scan_cp=out["obs_scan"].view(1, 2, P_obs),
    )
    loss = out["frag_kl"].sum() - out["frag_cal_bag"][0] - out["score"][0] + r_sl.square().sum()
    loss.backward()
    assert model.trunk.ion_mode_head is not None and model.trunk.ion_mode_head.mlp_out.weight.grad is not None
    assert model.trunk.ion_mode_head.mlp_out.weight.grad.abs().sum() > 0
    assert model.trunk.adduct_energy_film is not None and model.trunk.adduct_energy_film.out.weight.grad is not None
    assert model.trunk.adduct_energy_film.out.weight.grad.abs().sum() > 0

    scans_nomatch = [
        {"mz": [77.1234, 91.2345, 113.3456, float(rec1.formula_mass[-1]) + MONOISOTOPIC["H"] - ELECTRON], "intensity": [0.5, 0.8, 0.4, 1.0], "precursor_mz": float(rec1.formula_mass[-1]) + MONOISOTOPIC["H"] - ELECTRON, "adduct": "[M+H]+", "ce": 30.0},
    ]
    sd_nm = extract_bag_from_raw_scans(scans_nomatch, DEFAULT_ADDUCTS, max_peaks=64, richness_weight=True)
    t_nm, sh_nm = pack_records_and_scans([rec1], [sd_nm], np.array([0]), np.array([0]), np.array([0]), np.array([0]), np.array([1.0], np.float32))
    b_nm, m_nm = expand(t_nm, sh_nm)
    with torch.no_grad():
        enc_nm = model.encode_molecules_full(b_nm)
        out_nm = model.score_projected_bags(
            enc_nm["projected"], enc_nm["fg_slot_bias"], b_nm, m_nm,
            t_nm["i_bag"].long(), t_nm["i_pair"].long(), t_nm["i_weight"].float(),
            1, 1, edges=sh_nm.edges, hits=32, presorted=True, use_bilateral=False, return_frag_cal=True,
        )
        assert not bool(out_nm["frag_kl_valid"][0].item())
        assert float(out_nm["frag_kl"][0].item()) == 0.0
        assert not bool(out_nm["frag_cal_valid"][0].item())


def test_slate_diff_v4_invariants():
    from casmi.models.isophys.model import SlateDiffHead

    torch.manual_seed(7)
    sd4 = SlateDiffHead(d=16, tau=2.0, bound=2.0, nonneg_gate=True, v4=True, attn_layers=1, p_max=4).eval()
    for p_ in sd4.parameters():
        if p_.ndim >= 2:
            torch.nn.init.normal_(p_, std=0.25)
    B, K, P = 1, 3, 6
    u = torch.tensor([[[8.0, 2.0, -5.0, 4.0, 1.0, 0.5], [1.0, 6.0, 3.0, -2.0, 2.0, -1.0], [18.0, 0.0, 2.0, 5.0, -3.0, 2.0]]])
    cal = torch.tensor([[[-0.2, -1.1, -3.0, -0.5, -1.0, -2.0], [-1.5, -0.3, -0.8, -2.5, -0.4, -3.0], [-0.1, -2.0, -1.0, -0.4, -2.5, -0.9]]])
    h = torch.tensor([[[True, True, False, True, True, True], [True, True, True, False, True, False], [True, True, True, True, False, True]]])
    an = torch.tensor([[[0.5, -0.1, 0.0, 0.3, 0.1, 0.0], [0.1, 0.4, 0.2, 0.0, -0.2, 0.0], [0.8, 0.0, -0.2, 0.4, 0.0, 0.2]]])
    ek = torch.randn(B, K, P, 4) * 0.5
    cut = torch.tensor([[[0.33, 0.67, 1.0, 0.33, 0.67, 1.0], [0.67, 0.33, 0.67, 1.0, 0.33, 1.0], [0.33, 1.0, 0.67, 0.33, 1.0, 0.67]]])
    ppm = torch.tensor([[[0.5, 1.2, 10.0, 0.8, 1.5, 2.0], [1.8, 0.4, 0.9, 10.0, 0.6, 10.0], [0.3, 2.1, 1.1, 0.4, 10.0, 0.7]]])
    mz_row = torch.tensor([121.05, 139.06, 165.07, 183.08, 211.09, 250.10])
    sc_row = torch.tensor([0, 0, 1, 1, 0, 1])
    mz = mz_row.view(1, 1, P).expand(B, K, P).clone()
    sc = sc_row.view(1, 1, P).expand(B, K, P).clone()
    pw = torch.tensor([[0.25, 0.20, 0.18, 0.17, 0.12, 0.08]]).unsqueeze(1).expand(B, K, P).clone()
    pv = torch.ones((B, K, P), dtype=torch.bool)
    ip = torch.zeros((B, K, P))
    ll = torch.tensor([[-2.0, -2.5, -1.8]])
    cv = torch.ones((B, K), dtype=torch.bool)
    reg = torch.tensor([[[1.0, 0.0, 1.0, 0.0]]]).expand(B, K, 4).clone()

    with torch.no_grad():
        o1 = sd4(u, h, an, pw, pv, ip, ll, cv, cal_cp=cal, bag_regime=reg, ek_cp=ek, cut_cp=cut, ppm_cp=ppm, mz_cp=mz, scan_cp=sc)
        o_scale = sd4(u, h, an, pw * 4.0, pv, ip, ll, cv, cal_cp=cal, bag_regime=reg, ek_cp=ek, cut_cp=cut, ppm_cp=ppm, mz_cp=mz, scan_cp=sc)
        assert torch.allclose(o1, o_scale, atol=1e-5)

        o_prec = sd4(u, h, an, pw, pv, torch.ones_like(ip), ll, cv, cal_cp=cal, bag_regime=reg, ek_cp=ek, cut_cp=cut, ppm_cp=ppm, mz_cp=mz, scan_cp=sc)
        assert torch.allclose(o_prec, torch.zeros(1, 3), atol=1e-6)

        o_same = sd4(
            u[:, :1].repeat(1, 3, 1), h[:, :1].repeat(1, 3, 1), an[:, :1].repeat(1, 3, 1), pw, pv, ip, ll[:, :1].repeat(1, 3), cv,
            cal_cp=cal[:, :1].repeat(1, 3, 1), bag_regime=reg, ek_cp=ek[:, :1].repeat(1, 3, 1, 1),
            cut_cp=cut[:, :1].repeat(1, 3, 1), ppm_cp=ppm[:, :1].repeat(1, 3, 1), mz_cp=mz, scan_cp=sc,
        )
        assert torch.allclose(o_same, torch.zeros(1, 3), atol=1e-6)

        u_dup = torch.cat([u, u[:, 1:2].repeat(1, 4, 1)], dim=1)
        cal_dup = torch.cat([cal, cal[:, 1:2].repeat(1, 4, 1)], dim=1)
        h_dup = torch.cat([h, h[:, 1:2].repeat(1, 4, 1)], dim=1)
        an_dup = torch.cat([an, an[:, 1:2].repeat(1, 4, 1)], dim=1)
        ek_dup = torch.cat([ek, ek[:, 1:2].repeat(1, 4, 1, 1)], dim=1)
        cut_dup = torch.cat([cut, cut[:, 1:2].repeat(1, 4, 1)], dim=1)
        ppm_dup = torch.cat([ppm, ppm[:, 1:2].repeat(1, 4, 1)], dim=1)
        mz_dup = torch.cat([mz, mz[:, 1:2].repeat(1, 4, 1)], dim=1)
        sc_dup = torch.cat([sc, sc[:, 1:2].repeat(1, 4, 1)], dim=1)
        pw_dup = torch.cat([pw, pw[:, 1:2].repeat(1, 4, 1)], dim=1)
        pv_dup = torch.cat([pv, pv[:, 1:2].repeat(1, 4, 1)], dim=1)
        ip_dup = torch.cat([ip, ip[:, 1:2].repeat(1, 4, 1)], dim=1)
        ll_dup = torch.cat([ll, ll[:, 1:2].repeat(1, 4)], dim=1)
        reg_dup = torch.cat([reg, reg[:, 1:2].repeat(1, 4, 1)], dim=1)
        o_dup = sd4(u_dup, h_dup, an_dup, pw_dup, pv_dup, ip_dup, ll_dup, torch.ones((1, 7), dtype=torch.bool), cal_cp=cal_dup, bag_regime=reg_dup, ek_cp=ek_dup, cut_cp=cut_dup, ppm_cp=ppm_dup, mz_cp=mz_dup, scan_cp=sc_dup)
        assert torch.allclose(o1[:, 0], o_dup[:, 0], atol=1e-5)
        assert torch.allclose(o1[:, 2], o_dup[:, 2], atol=1e-5)

        u_pad = torch.cat([u, torch.zeros(1, 2, P)], dim=1)
        cal_pad = torch.cat([cal, torch.zeros(1, 2, P)], dim=1)
        h_pad = torch.cat([h, torch.zeros((1, 2, P), dtype=torch.bool)], dim=1)
        an_pad = torch.cat([an, torch.zeros(1, 2, P)], dim=1)
        ek_pad = torch.cat([ek, torch.zeros(1, 2, P, 4)], dim=1)
        cut_pad = torch.cat([cut, torch.ones(1, 2, P)], dim=1)
        ppm_pad = torch.cat([ppm, torch.full((1, 2, P), 10.0)], dim=1)
        mz_pad = torch.cat([mz, torch.zeros(1, 2, P)], dim=1)
        sc_pad = torch.cat([sc, torch.zeros((1, 2, P), dtype=torch.long)], dim=1)
        pw_pad = torch.cat([pw, torch.zeros(1, 2, P)], dim=1)
        pv_pad = torch.cat([pv, torch.zeros((1, 2, P), dtype=torch.bool)], dim=1)
        ip_pad = torch.cat([ip, torch.zeros(1, 2, P)], dim=1)
        ll_pad = torch.cat([ll, torch.zeros(1, 2)], dim=1)
        reg_pad = torch.cat([reg, torch.zeros(1, 2, 4)], dim=1)
        o_pad = sd4(u_pad, h_pad, an_pad, pw_pad, pv_pad, ip_pad, ll_pad, torch.tensor([[True, True, True, False, False]]), cal_cp=cal_pad, bag_regime=reg_pad, ek_cp=ek_pad, cut_cp=cut_pad, ppm_cp=ppm_pad, mz_cp=mz_pad, scan_cp=sc_pad)
        assert torch.allclose(o1, o_pad[:, :3], atol=1e-5)
        assert torch.allclose(o_pad[:, 3:], torch.zeros(1, 2), atol=1e-6)

        perm = [2, 0, 1]
        o_perm = sd4(u[:, perm], h[:, perm], an[:, perm], pw[:, perm], pv[:, perm], ip[:, perm], ll[:, perm], cv, cal_cp=cal[:, perm], bag_regime=reg[:, perm], ek_cp=ek[:, perm], cut_cp=cut[:, perm], ppm_cp=ppm[:, perm], mz_cp=mz[:, perm], scan_cp=sc[:, perm])
        assert torch.allclose(o_perm, o1[:, perm], atol=1e-5)

        sd4_full = SlateDiffHead(d=16, tau=2.0, bound=2.0, nonneg_gate=True, v4=True, attn_layers=1, p_max=64).eval()
        for p_ in sd4_full.parameters():
            if p_.ndim >= 2:
                torch.nn.init.normal_(p_, std=0.25)
        ip0 = torch.zeros((B, K, P))
        ip0[:, :, 0] = 1.0
        p_swap = [1, 0, 2, 3, 4, 5]
        o_p0 = sd4_full(u, h, an, pw, pv, ip0, ll, cv, cal_cp=cal, bag_regime=reg, ek_cp=ek, cut_cp=cut, ppm_cp=ppm, mz_cp=mz, scan_cp=sc)
        o_p1 = sd4_full(
            u[:, :, p_swap], h[:, :, p_swap], an[:, :, p_swap], pw[:, :, p_swap], pv[:, :, p_swap], ip0[:, :, p_swap],
            ll, cv, cal_cp=cal[:, :, p_swap], bag_regime=reg, ek_cp=ek[:, :, p_swap], cut_cp=cut[:, :, p_swap],
            ppm_cp=ppm[:, :, p_swap], mz_cp=mz[:, :, p_swap], scan_cp=sc[:, :, p_swap],
        )
        assert torch.allclose(o_p0, o_p1, atol=1e-5)


def test_graphed_update_decoupled_anchors():
    from casmi.nn.training import EMA, GraphedUpdate, device_lrs

    p = torch.nn.Parameter(torch.tensor([2.0, -3.0]))
    p0 = torch.tensor([0.5, 0.5])
    opt = torch.optim.SGD([p], lr=0.1)
    device_lrs([opt])
    ema = EMA([p], decay=0.9, fused=False)
    upd = GraphedUpdate([p], [opt], ema, 10.0, enabled=False, anchors=[(p, p0, opt.param_groups[0]["lr"], 0.5)])
    p.grad = torch.zeros_like(p)
    upd(1.0)
    expected = torch.tensor([2.0, -3.0]) + 0.1 * 0.5 * (p0 - torch.tensor([2.0, -3.0]))
    assert torch.allclose(p.detach(), expected, atol=1e-6)


def test_bilateral_eval_peff_trim_and_chunked_bias_parity():
    from casmi.models.isophys.bilateral import BilateralBagHead

    torch.manual_seed(11)
    cfg = _tiny_cfg(
        bilat_d=32,
        bilat_layers=1,
        bilat_heads=4,
        bilat_dropout=0.0,
        bilat_p_obs=32,
        bilat_m_miss=4,
        bilat_cut_feats=True,
        bilat_rel_ppm=True,
        bilat_v3_pair_bias=True,
        bilat_scan_veto=True,
        bilat_v4_norm=True,
        bilat_bound=2.5,
        bilat_nonneg_gate=True,
    )
    head = BilateralBagHead(cfg)
    for p_ in head.parameters():
        if p_.ndim >= 2:
            torch.nn.init.normal_(p_, std=0.1)
    B, P, M = 12, 32, 4
    p_act = 7
    obs_v = torch.zeros((B, P), dtype=torch.bool)
    obs_v[:, :p_act] = True
    miss_v = torch.ones((B, M), dtype=torch.bool)
    packed = {
        "obs_feat": torch.randn(B, P, head.obs_in[0].in_features) * obs_v[..., None].float(),
        "obs_valid": obs_v,
        "obs_add": torch.zeros((B, P), dtype=torch.long),
        "obs_mz": torch.linspace(80.0, 260.0, P).view(1, P).expand(B, P).clone() * obs_v.float(),
        "obs_pmz": torch.full((B, P), 300.0),
        "obs_charge": torch.ones((B, P)),
        "obs_car_mass": torch.full((B, P), float("nan")),
        "obs_nl": (300.0 - torch.linspace(80.0, 260.0, P)).view(1, P).expand(B, P).clone() * obs_v.float(),
        "obs_scan": torch.arange(B).view(B, 1).expand(B, P).clone(),
        "obs_ce": torch.full((B, P), 30.0),
        "obs_q_is_prec": torch.zeros((B, P)),
        "miss_feat": torch.randn(B, M, 4),
        "miss_valid": miss_v,
        "miss_scan": torch.arange(B).view(B, 1).expand(B, M).clone(),
        "miss_ce": torch.full((B, M), 30.0),
        "miss_add": torch.zeros((B, M), dtype=torch.long),
        "tok_local_scan": (torch.arange(P + M) % 3).view(1, P + M).expand(B, P + M).clone(),
        "summary": torch.randn(B, 8),
        "w_matched_frag": torch.full((B,), 0.8),
        "pair_bag": torch.arange(B) // 4,
        "bag_rep": torch.tensor([0, 4, 8], dtype=torch.long),
    }
    head.train()
    with torch.no_grad():
        r_ref = head(packed)
    head.eval()
    with torch.no_grad():
        r_opt = head(packed)
    assert torch.allclose(r_ref, r_opt, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize(
    ("v2_flag", "v3_flag"),
    [(False, False), (True, False), (False, True)],
)
def test_batched_slate_diff_exact_parity_v1_v2_v3(monkeypatch, v2_flag: bool, v3_flag: bool):
    from casmi.models.isophys import score as iso_score

    torch.manual_seed(41 + int(v2_flag) * 2 + int(v3_flag) * 4)
    p_obs = 12
    cfg = _tiny_cfg(
        bilat_p_obs=p_obs,
        slate_diff_enabled=True,
        slate_diff_d=16,
        slate_diff_tau=2.0,
        slate_diff_bound=2.0,
        slate_nonneg_gate=True,
        slate_diff_v2=v2_flag,
        slate_diff_v3=v3_flag,
    )
    model = IsoPhysModel(cfg).eval()
    assert model.slate_diff is not None
    with torch.no_grad():
        torch.nn.init.normal_(model.slate_diff.out_head[-1].weight, std=0.4)
        torch.nn.init.normal_(model.slate_diff.out_head[-1].bias, std=0.1)

    rng = np.random.default_rng(100 + int(v2_flag) * 10 + int(v3_flag))
    is_v2 = bool(v2_flag or v3_flag)
    ks = [2, 5, 3, 1, 4, 6]
    slate_cache = []
    base_results = []
    cand_dummy = [[object()] * k for k in ks]
    for b, k in enumerate(ks):
        u = rng.normal(0.0, 4.0, size=(k, p_obs)).astype(np.float32)
        has = rng.random(size=(k, p_obs)) > 0.3
        an = rng.normal(0.0, 0.5, size=(k, p_obs)).astype(np.float32)
        pw = rng.uniform(0.05, 1.0, size=(k, p_obs)).astype(np.float32)
        pv = rng.random(size=(k, p_obs)) > 0.2
        ip = (rng.random(size=(k, p_obs)) > 0.85).astype(np.float32)
        sc_b = {
            "u_cp": u,
            "has_cp": has,
            "an_cp": an,
            "peak_w": pw,
            "peak_valid": pv,
            "is_prec": ip,
        }
        if is_v2:
            sc_b["cal_cp"] = rng.uniform(-5.0, 0.0, size=(k, p_obs)).astype(np.float32)
            sc_b["bag_regime"] = rng.uniform(0.0, 1.0, size=(k, 4)).astype(np.float32)
        slate_cache.append(sc_b)
        r_b = iso_score._empty_bag_result(k)
        r_b["ll_gen"] = rng.normal(-3.0, 1.0, size=(k,)).astype(np.float32)
        r_b["ll_obs"] = rng.normal(-2.0, 1.0, size=(k,)).astype(np.float32)
        r_b["r_bilat"] = rng.normal(0.0, 0.5, size=(k,)).astype(np.float32)
        r_b["valid"] = np.ones(k, dtype=np.bool_)
        if b == 1:
            r_b["valid"][-1] = False
        if b == 4:
            r_b["valid"][1] = False
            r_b["valid"][3] = False
        r_b["score"] = r_b["ll_gen"] + r_b["r_bilat"]
        base_results.append(r_b)

    ref_results = [{k_: v_.copy() for k_, v_ in r.items()} for r in base_results]
    dev = torch.device("cpu")
    with torch.no_grad():
        for b in range(len(ks)):
            v_b = ref_results[b]["valid"]
            if int(v_b.sum()) < 2:
                continue
            sc_b = slate_cache[b]
            ll_ref = ref_results[b]["ll_obs"] if is_v2 else ref_results[b]["ll_gen"]
            r_sl = (
                model.score_slate_diff(
                    torch.from_numpy(sc_b["u_cp"]).unsqueeze(0),
                    torch.from_numpy(sc_b["has_cp"]).unsqueeze(0),
                    torch.from_numpy(sc_b["an_cp"]).unsqueeze(0),
                    torch.from_numpy(sc_b["peak_w"]).unsqueeze(0),
                    torch.from_numpy(sc_b["peak_valid"]).unsqueeze(0),
                    torch.from_numpy(sc_b["is_prec"]).unsqueeze(0),
                    torch.from_numpy(ll_ref).unsqueeze(0),
                    torch.from_numpy(v_b).unsqueeze(0),
                    cal_cp=torch.from_numpy(sc_b["cal_cp"]).unsqueeze(0) if is_v2 else None,
                    bag_regime=torch.from_numpy(sc_b["bag_regime"]).unsqueeze(0) if is_v2 else None,
                )
                .squeeze(0)
                .float()
                .numpy()
            )
            ref_results[b]["r_slate"] = r_sl
            ref_results[b]["score"] = ref_results[b]["ll_gen"] + ref_results[b]["r_bilat"] + r_sl

    call_shapes: list[tuple[int, int]] = []
    orig_fn = model.score_slate_diff

    def _spy_slate(u_cp, *args, **kwargs):
        call_shapes.append((int(u_cp.shape[0]), int(u_cp.shape[1])))
        return orig_fn(u_cp, *args, **kwargs)

    monkeypatch.setattr(model, "score_slate_diff", _spy_slate)
    batched_results = [{k_: v_.copy() for k_, v_ in r.items()} for r in base_results]
    with torch.no_grad():
        iso_score._run_slate_diff_batched(model, slate_cache, batched_results, cand_dummy, dev, p_obs, is_v2)

    assert len(call_shapes) == 1
    assert call_shapes[0] == (5, 6)
    for b in range(len(ks)):
        assert np.allclose(batched_results[b]["r_slate"], ref_results[b]["r_slate"], atol=1e-5, rtol=1e-5)
        assert np.allclose(batched_results[b]["score"], ref_results[b]["score"], atol=1e-5, rtol=1e-5)

    call_shapes.clear()
    monkeypatch.setattr(iso_score, "_SLATE_BATCH_ELEM_BUDGET", 400)
    sub_results = [{k_: v_.copy() for k_, v_ in r.items()} for r in base_results]
    with torch.no_grad():
        iso_score._run_slate_diff_batched(model, slate_cache, sub_results, cand_dummy, dev, p_obs, is_v2)
    assert len(call_shapes) >= 2
    for b in range(len(ks)):
        assert np.allclose(sub_results[b]["r_slate"], ref_results[b]["r_slate"], atol=1e-5, rtol=1e-5)
        assert np.allclose(sub_results[b]["score"], ref_results[b]["score"], atol=1e-5, rtol=1e-5)


def test_score_raw_bags_ensemble_macro_staging_prefetch_and_pool_reuse(monkeypatch):
    from casmi.models.isophys import score as iso_score

    torch.manual_seed(53)
    cfg = _tiny_cfg(
        bilat_p_obs=16,
        bilat_m_miss=4,
        slate_diff_enabled=True,
        slate_diff_v3=True,
        slate_diff_d=16,
        slate_diff_bound=2.0,
        slate_nonneg_gate=True,
    )
    m1 = IsoPhysModel(cfg).eval()
    m2 = IsoPhysModel(cfg).eval()
    with torch.no_grad():
        for m in (m1, m2):
            assert m.bilateral is not None and m.slate_diff is not None
            torch.nn.init.normal_(m.bilateral.head[-1].weight, std=0.15)
            torch.nn.init.normal_(m.slate_diff.out_head[-1].weight, std=0.25)

    smis_pool = [
        "COc1ccc(C(=O)O)cc1",
        "COc1cccc(C(=O)O)c1",
        "COc1ccccc1C(=O)O",
        "Cc1ccc(C(=O)O)cc1",
        "Cc1cccc(C(=O)O)c1",
        "Cc1ccccc1C(=O)O",
        "Oc1ccc(C(=O)O)cc1",
        "Oc1cccc(C(=O)O)c1",
        "Oc1ccccc1C(=O)O",
        "Nc1ccc(C(=O)O)cc1",
        "Nc1cccc(C(=O)O)c1",
        "Nc1ccccc1C(=O)O",
        "Fc1ccc(C(=O)O)cc1",
        "Fc1cccc(C(=O)O)c1",
        "Fc1ccccc1C(=O)O",
        "Clc1ccc(C(=O)O)cc1",
        "Clc1cccc(C(=O)O)c1",
        "Clc1ccccc1C(=O)O",
        "CCc1ccc(C(=O)O)cc1",
        "CCc1cccc(C(=O)O)c1",
        "CCc1ccccc1C(=O)O",
        "CCOc1ccc(C(=O)O)cc1",
        "CCOc1cccc(C(=O)O)c1",
        "CCOc1ccccc1C(=O)O",
        "CC(=O)c1ccc(C(=O)O)cc1",
        "CC(=O)c1cccc(C(=O)O)c1",
        "CC(=O)c1ccccc1C(=O)O",
        "CNc1ccc(C(=O)O)cc1",
        "CNc1cccc(C(=O)O)c1",
        "CNc1ccccc1C(=O)O",
        "CSc1ccc(C(=O)O)cc1",
        "CSc1cccc(C(=O)O)c1",
        "CSc1ccccc1C(=O)O",
        "COc1cc(C)cc(C(=O)O)c1",
        "COc1ccc(C)cc1C(=O)O",
        "COc1cc(O)ccc1C(=O)O",
    ]
    rec0 = process_smiles_3cut_deduped(smis_pool[0])
    pmz0 = float(rec0.formula_mass[-1]) + 1.007276
    raw_scan = [{"mz": [95.049, 109.028, 121.028, 135.044, pmz0], "intensity": [0.2, 0.3, 0.9, 0.5, 1.0], "precursor_mz": pmz0, "adduct": "[M+H]+", "ce": [30.0]}]
    raw_bags = [raw_scan, raw_scan, [], raw_scan, raw_scan, raw_scan, raw_scan]
    cand_lists = [
        smis_pool[0:9],
        smis_pool[9:18],
        smis_pool[0:2],
        [smis_pool[18], "INVALID_SMILES_ZZZ", *smis_pool[19:24]],
        smis_pool[24:33],
        smis_pool[33:36] + smis_pool[0:6],
        smis_pool[10:15],
    ]

    dev = torch.device("cpu")
    res_micro = iso_score.score_raw_bags_candidates_ensemble(
        [m1, m2], raw_bags, cand_lists, dev, use_cache=False, workers=1, chunk_bags=2, stage_gpu=False
    )

    stage_events: list[int] = []
    orig_staged = iso_score._staged_iso_model

    def _spy_staged(model, device, stage_gpu):
        stage_events.append(id(model))
        return orig_staged(model, device, stage_gpu)

    pool_spawns = [0]
    orig_ppe = iso_score.ProcessPoolExecutor

    def _spy_ppe(*args, **kwargs):
        pool_spawns[0] += 1
        return orig_ppe(*args, **kwargs)

    monkeypatch.setattr(iso_score, "_staged_iso_model", _spy_staged)
    monkeypatch.setattr(iso_score, "ProcessPoolExecutor", _spy_ppe)

    res_macro = iso_score.score_raw_bags_candidates_ensemble(
        [m1, m2],
        raw_bags,
        cand_lists,
        dev,
        use_cache=False,
        workers=2,
        chunk_bags=2,
        macro_chunk_bags=4,
        stage_gpu=True,
    )

    assert len(stage_events) == 4
    assert pool_spawns[0] == 1
    for b in range(len(raw_bags)):
        assert np.array_equal(res_macro[b]["valid"], res_micro[b]["valid"])
        for col in ("ll_gen", "ll_obs", "ll_miss", "r_bilat", "r_slate", "score"):
            assert np.allclose(res_macro[b][col], res_micro[b][col], atol=1e-5, rtol=1e-5)

    res_single_1 = iso_score.score_raw_bags_candidates(
        m1, raw_bags, cand_lists, dev, use_cache=False, workers=1, chunk_bags=2
    )
    res_single_2 = iso_score.score_raw_bags_candidates(
        m2, raw_bags, cand_lists, dev, use_cache=False, workers=1, chunk_bags=64
    )
    res_single_1_full = iso_score.score_raw_bags_candidates(
        m1, raw_bags, cand_lists, dev, use_cache=False, workers=1, chunk_bags=64
    )
    for b in range(len(raw_bags)):
        assert np.array_equal(res_single_1[b]["valid"], res_single_1_full[b]["valid"])
        for col in ("ll_gen", "ll_obs", "ll_miss", "r_bilat", "r_slate", "score"):
            assert np.allclose(res_single_1[b][col], res_single_1_full[b][col], atol=1e-5, rtol=1e-5)
            if res_macro[b]["valid"].any():
                avg_ref = 0.5 * (res_single_1_full[b][col] + res_single_2[b][col])
                assert np.allclose(res_macro[b][col][res_macro[b]["valid"]], avg_ref[res_macro[b]["valid"]], atol=1e-5, rtol=1e-5)


def test_smiles_to_fp_u64_parallel_and_topk_tanimoto_gpu_streaming():
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator

    from casmi.models.isophys.analog import smiles_to_fp_u64, topk_tanimoto_cpu, topk_tanimoto_gpu

    base_smis = [
        "COc1ccc(C(=O)O)cc1",
        "COc1cccc(C(=O)O)c1",
        "COc1ccccc1C(=O)O",
        "CC(=O)Oc1ccccc1C(=O)O",
        "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
        "CCO",
        "",
        "INVALID_SMILES_999",
    ]
    smis = [base_smis[i % len(base_smis)] for i in range(600)]

    fps_ser, bits_ser = smiles_to_fp_u64(smis, workers=1)
    fps_par, bits_par = smiles_to_fp_u64(smis, workers=2)
    assert np.array_equal(fps_ser, fps_par)
    assert np.array_equal(bits_ser, bits_par)

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    for i, smi in enumerate(base_smis):
        if not smi or Chem.MolFromSmiles(smi) is None:
            assert int(bits_ser[i]) == 0 and int(fps_ser[i].sum()) == 0
            continue
        mol = Chem.MolFromSmiles(smi)
        arr = np.zeros((2048,), dtype=np.uint8)
        on = list(gen.GetFingerprint(mol).GetOnBits())
        arr[on] = 1
        ref_fp = np.packbits(arr, bitorder="little").view(np.uint64)
        assert np.array_equal(fps_ser[i], ref_fp)
        assert int(bits_ser[i]) == len(on)

    q_smis = base_smis[:6] + ["", "INVALID", "CCC(=O)O", "c1ccccc1", "CC(C)O", "CCN"]
    r_smis = [
        "COc1ccc(C(=O)O)cc1",
        "COc1cccc(C(=O)O)c1",
        "COc1ccccc1C(=O)O",
        "CC(=O)Oc1ccccc1C(=O)O",
        "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
        "CCO",
        "CCCO",
        "CCCCO",
        "CC(C)O",
        "CCN",
        "CCCN",
        "c1ccccc1",
        "Cc1ccccc1",
        "Oc1ccccc1",
        "Nc1ccccc1",
        "Fc1ccccc1",
        "Clc1ccccc1",
        "Brc1ccccc1",
        "CCC(=O)O",
        "CCCC(=O)O",
        "",
        "CC(=O)N",
        "CC(=O)C",
        "CCOC(=O)C",
        "c1ccncc1",
    ]
    q_fps, q_bits = smiles_to_fp_u64(q_smis, workers=1)
    r_fps, r_bits = smiles_to_fp_u64(r_smis, workers=1)

    k_val = 10
    cpu_idx, cpu_sim = topk_tanimoto_cpu(q_fps, q_bits, r_fps, r_bits, k_val)
    dev = torch.device("cpu")
    g1_idx, g1_sim = topk_tanimoto_gpu(q_fps, q_bits, r_fps, r_bits, k_val, dev, chunk_q=5, chunk_r=128)
    g2_idx, g2_sim = topk_tanimoto_gpu(q_fps, q_bits, r_fps, r_bits, k_val, dev, chunk_q=5, chunk_r=7)

    assert np.allclose(g1_sim, cpu_sim, atol=1e-6, rtol=1e-6)
    assert np.allclose(g2_sim, cpu_sim, atol=1e-6, rtol=1e-6)
    for qi in range(len(q_smis)):
        assert np.array_equal(g1_idx[qi] >= 0, cpu_idx[qi] >= 0)
        assert np.array_equal(g2_idx[qi] >= 0, cpu_idx[qi] >= 0)
        for pos in range(k_val):
            idx2 = int(g2_idx[qi, pos])
            if idx2 >= 0:
                inter = int(sum(int(x).bit_count() for x in (q_fps[qi] & r_fps[idx2]).tolist()))
                exp_s = float(inter) / float(int(q_bits[qi]) + int(r_bits[idx2]) - inter)
                assert abs(float(g2_sim[qi, pos]) - exp_s) < 1e-6


def test_isophys_v8_cut_chem_latent_ppm_unweighted_miss_and_slate_v5():
    torch.manual_seed(801)
    cfg = _tiny_cfg(
        cut_chem_feats=True,
        unweighted_bernoulli_miss=True,
        freeze_floor_shift=True,
        absence_weight=0.0,
        bernoulli_miss_weight=0.25,
        latent_ppm_grid=(-5.0, -2.5, 0.0, 2.5, 5.0),
        latent_ppm_two_regime=True,
        frag_cascade_modes=3,
        adduct_energy_film=True,
        prob_subgraph_attr=True,
        bilat_head_disabled=True,
        bilat_cut_feats=True,
        bilat_rel_ppm=True,
        bilat_v4_norm=True,
        slate_diff_enabled=True,
        slate_diff_v5=True,
        slate_diff_d=16,
        slate_diff_tau=2.0,
        slate_diff_bound=1.25,
        slate_nonneg_gate=False,
    )
    model = IsoPhysModel(cfg)
    assert model.bilateral is None
    assert model.slate_diff is not None
    with torch.no_grad():
        torch.nn.init.normal_(model.slate_diff.out_head[-1].weight, std=0.3)
        torch.nn.init.normal_(model.slate_diff.out_head[-1].bias, std=0.1)

    recs = [
        process_smiles_3cut_deduped("COc1ccc(C(=O)O)cc1"),
        process_smiles_3cut_deduped("COc1cccc(C(=O)O)c1"),
        process_smiles_3cut_deduped("CC(=O)Oc1ccccc1O"),
    ]
    pmz = float(recs[0].formula_mass[-1]) + 1.007276
    f_masses = sorted({round(float(m) + 1.007276, 4) for m in recs[0].formula_mass[:-1] if 60.0 < float(m) < pmz - 5.0})
    obs_mzs = [m * (1.0 + 5.0e-6) for m in f_masses[:4]] + [pmz * (1.0 + 5.0e-6)]
    obs_int = [0.25, 0.6, 0.4, 0.8, 1.0][: len(obs_mzs)]
    sd = _synth_scan(pmz * (1.0 + 5.0e-6), obs_mzs, obs_int, ce=[30.0])

    tensors, shape = pack_records_and_scans(
        recs,
        [sd],
        np.array([0, 1, 2]),
        np.array([0, 0, 0]),
        np.array([0, 0, 0]),
        np.array([0, 1, 2]),
        np.array([1.0, 1.0, 1.0], np.float32),
    )
    batch, matching = expand(tensors, shape)
    enc = model.encode_molecules_full(batch)
    out = model.score_projected_bags(
        enc["projected"],
        enc["fg_slot_bias"],
        batch,
        matching,
        tensors["i_bag"].long(),
        tensors["i_pair"].long(),
        tensors["i_weight"].float(),
        n_bags=1,
        n_pairs=3,
        edges=shape.edges,
        hits=32,
        presorted=True,
        use_bilateral=True,
        return_slate_inputs=True,
    )
    assert torch.all(out["r_bilat"] == 0.0)
    assert "miss_summary" in out and "scan_ll_cp" in out and "scan_w_cp" in out

    P_obs = cfg.bilat_p_obs
    cv = torch.ones((1, 3), dtype=torch.bool)
    r_sl, r_raw = model.score_slate_diff(
        out["obs_u_cp"].view(1, 3, P_obs),
        out["obs_q_has"].view(1, 3, P_obs),
        out["obs_an_cp"].view(1, 3, P_obs),
        out["obs_pw_eff"].view(1, 3, P_obs),
        out["obs_q_valid"].view(1, 3, P_obs),
        out["obs_q_is_prec"].view(1, 3, P_obs),
        out["ll_obs_bag"].view(1, 3),
        cv,
        cal_cp=out["obs_cal_cp"].view(1, 3, P_obs),
        bag_regime=out["bag_regime"].view(1, 3, 4),
        ek_cp=out["obs_ek_cp"].view(1, 3, P_obs, 4),
        cut_cp=out["obs_cut_cp"].view(1, 3, P_obs),
        ppm_cp=out["obs_ppm_cp"].view(1, 3, P_obs),
        mz_cp=out["obs_mz"].view(1, 3, P_obs),
        scan_cp=out["obs_scan"].view(1, 3, P_obs),
        ll_miss_c=out["ll_miss_bag"].view(1, 3),
        miss_summary=out["miss_summary"].view(1, 3, 2),
        scan_ll_cp=out["scan_ll_cp"].view(1, 3, 8),
        scan_w_cp=out["scan_w_cp"].view(1, 3, 8),
        return_raw=True,
    )
    assert torch.isfinite(r_sl).all() and torch.isfinite(r_raw).all()
    assert float(r_sl.detach().abs().max()) <= 1.25 * float(model.slate_diff.slate_scale.detach().abs()) + 1e-5

    perm = torch.tensor([2, 0, 1])
    r_sl_p = model.score_slate_diff(
        out["obs_u_cp"].view(1, 3, P_obs)[:, perm],
        out["obs_q_has"].view(1, 3, P_obs)[:, perm],
        out["obs_an_cp"].view(1, 3, P_obs)[:, perm],
        out["obs_pw_eff"].view(1, 3, P_obs)[:, perm],
        out["obs_q_valid"].view(1, 3, P_obs)[:, perm],
        out["obs_q_is_prec"].view(1, 3, P_obs)[:, perm],
        out["ll_obs_bag"].view(1, 3)[:, perm],
        cv[:, perm],
        cal_cp=out["obs_cal_cp"].view(1, 3, P_obs)[:, perm],
        bag_regime=out["bag_regime"].view(1, 3, 4)[:, perm],
        ek_cp=out["obs_ek_cp"].view(1, 3, P_obs, 4)[:, perm],
        cut_cp=out["obs_cut_cp"].view(1, 3, P_obs)[:, perm],
        ppm_cp=out["obs_ppm_cp"].view(1, 3, P_obs)[:, perm],
        mz_cp=out["obs_mz"].view(1, 3, P_obs)[:, perm],
        scan_cp=out["obs_scan"].view(1, 3, P_obs)[:, perm],
        ll_miss_c=out["ll_miss_bag"].view(1, 3)[:, perm],
        miss_summary=out["miss_summary"].view(1, 3, 2)[:, perm],
        scan_ll_cp=out["scan_ll_cp"].view(1, 3, 8)[:, perm],
        scan_w_cp=out["scan_w_cp"].view(1, 3, 8)[:, perm],
    )
    assert torch.allclose(r_sl[:, perm], r_sl_p, atol=1e-5, rtol=1e-5)

    r_sl_prec = model.score_slate_diff(
        out["obs_u_cp"].view(1, 3, P_obs),
        out["obs_q_has"].view(1, 3, P_obs),
        out["obs_an_cp"].view(1, 3, P_obs),
        out["obs_pw_eff"].view(1, 3, P_obs),
        out["obs_q_valid"].view(1, 3, P_obs),
        torch.ones((1, 3, P_obs)),
        out["ll_obs_bag"].view(1, 3),
        cv,
        cal_cp=out["obs_cal_cp"].view(1, 3, P_obs),
        bag_regime=out["bag_regime"].view(1, 3, 4),
        ek_cp=out["obs_ek_cp"].view(1, 3, P_obs, 4),
        cut_cp=out["obs_cut_cp"].view(1, 3, P_obs),
        ppm_cp=out["obs_ppm_cp"].view(1, 3, P_obs),
        mz_cp=out["obs_mz"].view(1, 3, P_obs),
        scan_cp=out["obs_scan"].view(1, 3, P_obs),
        ll_miss_c=out["ll_miss_bag"].view(1, 3),
        miss_summary=out["miss_summary"].view(1, 3, 2),
        scan_ll_cp=out["scan_ll_cp"].view(1, 3, 8),
        scan_w_cp=out["scan_w_cp"].view(1, 3, 8),
    )
    assert torch.all(r_sl_prec == 0.0)

    loss = -(out["ll_gen_bag"][0] + r_sl[0, 0]) + 0.01 * r_raw.square().mean()
    loss.backward()
    assert model.trunk.bond_chem_proj is not None and model.trunk.bond_chem_proj.weight.grad is not None
    assert model.trunk.cut_set_mlp is not None and model.trunk.cut_set_mlp[-1].weight.grad is not None
    assert model.trunk.obs.log_sigma_ppm_tight is not None and model.trunk.obs.log_sigma_ppm_tight.grad is not None
    assert model.trunk.obs.log_sigma_ppm_wide is not None and model.trunk.obs.log_sigma_ppm_wide.grad is not None
    for p_ in model.parameters():
        if p_.grad is not None:
            assert torch.isfinite(p_.grad).all()

    from casmi.models.isophys.physics import bernoulli_missing_score

    lp_rigid = torch.full((11, 2), -40.0)
    lp_rigid[0, 0] = math.log(0.30)
    lp_flex = torch.full((11, 2), -40.0)
    lp_flex[:10, 0] = math.log(0.03)
    iv_t = torch.zeros((11, 2), dtype=torch.bool)
    iv_t[:10, 0] = True
    rs_t = torch.zeros((11,), dtype=torch.long)
    sv_t = torch.tensor([True, False])
    lf_t = torch.tensor([math.log(0.005), math.log(0.005)])
    sd_t = torch.tensor([0.5, 0.5])
    pk_cnt = torch.tensor([10.0, 10.0])
    e_empty = torch.zeros((1,), dtype=torch.int64)
    n_empty = torch.tensor(0, dtype=torch.int64)
    ll_rig_u, _, _ = bernoulli_missing_score(lp_rigid, iv_t, e_empty, n_empty, rs_t, sv_t, lf_t, sd_t, unweighted=True, spec_peak_cnt=pk_cnt)
    ll_flx_u, _, _ = bernoulli_missing_score(lp_flex, iv_t, e_empty, n_empty, rs_t, sv_t, lf_t, sd_t, unweighted=True, spec_peak_cnt=pk_cnt)
    assert float(ll_flx_u[0]) < float(ll_rig_u[0])


def test_edge_multi_op_cuda_matches_cpu_forward_and_backward():
    import os

    if not torch.cuda.is_available() or not (
        os.environ.get("CASMI_ALLOW_LOCAL_GPU") == "1"
        or os.environ.get("MLQ_JOB_ID")
        or os.environ.get("MLQ_LEASE_ID")
    ):
        pytest.skip("GPU test skipped outside mlq/gpuscope")

    from casmi.models.e2s.gpumatch import match as cpu_match
    from casmi.models.forward.likelihood import mixture_likelihood
    from casmi.models.kernels.match_lik import _compact_op, _edge_multi_op

    torch.manual_seed(802)
    recs = [process_smiles_3cut_deduped("COc1ccc(C(=O)O)cc1")]
    pmz = float(recs[0].formula_mass[-1]) + 1.007276
    f_masses = sorted({round(float(m) + 1.007276, 4) for m in recs[0].formula_mass[:-1] if 60.0 < float(m) < pmz - 5.0})
    sd = _synth_scan(pmz, f_masses[:4] + [pmz], [0.2, 0.5, 0.3, 0.8, 1.0], ce=[30.0])
    tensors, shape = pack_records_and_scans(
        recs, [sd], np.array([0]), np.array([0]), np.array([0]), np.array([0]), np.array([1.0], np.float32)
    )
    batch, matching = expand(tensors, shape)
    full = batch | matching
    R, S, Q = full["row_spec"].shape[0], full["spec_valid"].shape[0], full["peak_mz"].shape[0]
    n_items = 64

    logits_cpu = (torch.randn(R, n_items) * 0.5).requires_grad_(True)
    t_cpu = (torch.randn(Q) * 0.2).requires_grad_(True)
    off_cpu = torch.tensor([[-3.0, -2.0], [0.0, 0.0], [3.0, 2.0]], dtype=torch.float32, requires_grad=True)
    lp_cpu = torch.tensor([math.log(1.3), math.log(3.0), math.log(5.0)], dtype=torch.float32, requires_grad=True)
    la_cpu = torch.tensor([math.log(5e-4)], dtype=torch.float32, requires_grad=True)

    fields_cpu, _ = cpu_match(full, shape.edges, 32, n_items=n_items)
    fields_cpu |= {"e_dmz": fields_cpu["e_dmz"].float(), "e_mz": fields_cpu["e_mz"].float()}
    dom_z = torch.zeros((S,), dtype=torch.int32)
    w_cpu = full["peak_w"].float()
    lik_in = (full | fields_cpu) | {"peak_w": w_cpu, "domain_id": dom_z}
    ref_ll, ref_ex, ref_u = [], [], []
    for m_i in range(3):
        lk = mixture_likelihood(lik_in, logits_cpu, t_cpu, off_cpu[m_i : m_i + 1], lp_cpu[m_i : m_i + 1], la_cpu, per_peak=True, peak_signal=True)
        ref_ll.append(lk["spec_ll"])
        ref_ex.append(lk["explained"])
        ref_u.append(lk["peak_signal"])
    ref_out = torch.stack((torch.stack(ref_ll, -1), torch.stack(ref_ex, -1)), -1)
    ref_u_m = torch.stack(ref_u, -1)
    g_w = torch.randn_like(ref_out)
    fin_u = torch.isfinite(ref_u_m[:-1])
    g_u = torch.randn_like(ref_u_m[:-1]) * fin_u.float()
    loss_cpu = (ref_out * g_w).sum() + (ref_u_m[:-1].masked_fill(~fin_u, 0.0) * g_u).sum()
    loss_cpu.backward()

    dev = torch.device("cuda")
    full_g = {k: v.to(dev) for k, v in full.items()}
    logits_g = logits_cpu.detach().to(dev).requires_grad_(True)
    t_g = t_cpu.detach().to(dev).requires_grad_(True)
    off_g = off_cpu.detach().to(dev).requires_grad_(True)
    lp_g = lp_cpu.detach().to(dev).requires_grad_(True)
    la_g = la_cpu.detach().to(dev).requires_grad_(True)
    iv_m, ep, ei, dm, emz, _ = _compact_op(
        full_g["row_mass"], full_g["row_h"], full_g["row_o"], full_g["row_spec"],
        full_g["spec_charge"], full_g["spec_carrier_mass"], full_g["spec_carrier_h"],
        full_g["spec_pmz"], full_g["spec_valid"], full_g["peak_spec"], full_g["peak_mz"],
        shape.edges, 32, None, None, n_items, full_g.get("row_c"), full_g.get("row_n"), False,
    )
    gpu_out, _, gpu_u_m, *_ = _edge_multi_op(
        logits_g.contiguous(), t_g.contiguous(), iv_m, full_g["row_spec"], full_g["peak_spec"],
        full_g["peak_w"].float().contiguous(), full_g["mode"], full_g["log_range"],
        ep, ei, dm, emz, off_g, lp_g, la_g, full_g["spec_valid"], True, True, True,
    )
    loss_gpu = (gpu_out * g_w.to(dev)).sum() + (gpu_u_m[:-1].masked_fill(~fin_u.to(dev), 0.0) * g_u.to(dev)).sum()
    loss_gpu.backward()

    assert torch.allclose(gpu_out.detach().cpu(), ref_out.detach(), atol=1e-4, rtol=1e-4)
    assert torch.equal(torch.isfinite(gpu_u_m[:-1].detach().cpu()), fin_u)
    if fin_u.any():
        assert torch.allclose(gpu_u_m[:-1].detach().cpu()[fin_u], ref_u_m[:-1].detach()[fin_u], atol=1e-4, rtol=1e-4)
    assert torch.allclose(logits_g.grad.cpu(), logits_cpu.grad, atol=1e-3, rtol=1e-3)
    assert torch.allclose(t_g.grad.cpu(), t_cpu.grad, atol=1e-3, rtol=1e-3)
    assert torch.allclose(off_g.grad.cpu(), off_cpu.grad, atol=1e-3, rtol=1e-3)
    assert torch.allclose(lp_g.grad.cpu(), lp_cpu.grad, atol=1e-3, rtol=1e-3)
    assert torch.allclose(la_g.grad.cpu(), la_cpu.grad, atol=1e-3, rtol=1e-3)
