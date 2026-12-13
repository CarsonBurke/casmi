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
from casmi.models.isophys.bilateral import BilateralBagHead
from casmi.models.isophys.config import DEFAULT_ADDUCTS, SCHEMA_VERSION, IsoPhysConfig, TrainConfig
from casmi.models.isophys.data import compute_eff_scan_weights, pack_records_and_scans
from casmi.models.isophys.model import IsoPhysModel, listwise_loss, swap_variance_loss
from casmi.models.isophys.physics import (
    LANE64_CARRIER,
    LANE64_DC,
    LANE64_DH_LOSS,
    LANE64_DN,
    LANE64_DO,
    bernoulli_missing_score,
)
from casmi.models.isophys.score import load_isophys_checkpoint
from casmi.models.isophys.train import _hidden_matrices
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
