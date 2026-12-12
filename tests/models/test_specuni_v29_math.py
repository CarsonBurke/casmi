"""Unit tests for SpecUni v29 clean Head-1 math (`clean_head1_math=True`) and 0.0 ULP legacy parity.

Verifies:
  1. Strict backward compatibility: `clean_head1_math` defaults to `False`, existing `v28` checkpoint schema
     matches strictly, and `clean_head1_math=False` reproduces pre-change legacy math (`all_bits` +
     `slot_max_logit`) at 0.0 ULP.
  2. Bug 1 (`all_bits` -> `iv` before `match_likelihood`): under `clean_head1_math=True`, `run_head1_forward`
     matches exact `combine_energies_and_observe(..., iv)` + `match_likelihood(log_p_det)` at 0.0 ULP on
     stepped-CE, Zero-CE quadrature, and `censored_floor=True` spectra; chunked eval and unchunked train
     branches match at 0.0 ULP; and `score_head1_delta_ppm_only` TTA cache matches at 0.0 ULP.
  3. Bug 2 (`slot_max_logit` cross-bag/perm leak + padding/dead-slot pollution + WL cap overflow): under
     `clean_head1_math=True`, `bq=1` vs `bq=4` AND `perm_b=0` vs `perm_b=2` (shared candidates across bags)
     have zero cross-bag leak in `e_obs`, `top_e`, `s_duel`, and `score`, zero padding-pair sensitivity,
     and zero dead-energy-slot sensitivity (while legacy exhibits the leak on the exact same batch).
  4. Bug 3 (`freeze_head1()` + `duel_frag_proj` gradients): when `latent_ce_est is None` and `freeze_head1()`
     is active, legacy yields `None` grads on `duel_frag_proj`, while `clean_head1_math=True` keeps
     `forward_v5` strictly frozen (0.0 weight diff after SGD step) and delivers finite, non-zero gradients
     to all `duel_frag_proj` parameters (both `use_attn_pooling=True` and `False`).
  5. Zero-CE (`CE=0.0` vs `CE=NaN`) exact 0.0 ULP parity under `clean_head1_math=True` across all outputs,
     plus finite gradients in full Stage-1 unfrozen training with `perm_b > 0`.
"""

from __future__ import annotations

import gc

import numpy as np
import pytest
import torch

from casmi.e2s.kpack import PackedSpectra, PackedStore
from casmi.forward.data import ITEMS
from casmi.forward.physics_v5 import grass_safe_weights, segment_lse_2d
from casmi.kernels.match_lik import match_likelihood
from casmi.spectra import MAX_CE_VALUES
from casmi.specuni.config import SpecUniConfig
from casmi.specuni.data import (
    ROOT,
    FastBagPacker,
    prepare_shared_chunk_gpu,
    run_unified_step_from_raw,
)
from casmi.specuni.losses import compute_specuni_loss
from casmi.specuni.model import SpecUni
from casmi.specuni.tta import run_specuni_tta_from_raw

_CACHED_PACKED_STORE: PackedStore | None = None


def _tiny_cfg(**overrides) -> SpecUniConfig:
    kw = dict(
        d_mol=32,
        mol_layers=1,
        mol_heads=4,
        mol_ffn_mult=2,
        d_pair=16,
        frag_layers=1,
        frag_heads=2,
        n_adducts=4,
        n_energies=3,
        noise_dim=16,
        noise_layers=1,
        noise_ffn=2,
        d_ion_phys=16,
        d_ion_trunk=32,
        ion_attn_heads=2,
        d_spec=32,
        spec_layers=1,
        spec_heads=4,
        spec_ffn_mult=2,
        n_fourier=4,
        s_max=2,
        p_max=6,
        a_max=8,
        d_cross=32,
        cross_layers=1,
        cross_heads=4,
        cross_ffn_mult=2,
        d_duel=16,
        d_frag_emb=8,
        d_h_proj=16,
        duel_axial_layers=1,
        duel_heads=2,
        top_ions=4,
        absent_per_cand=2,
        max_absent_channels=4,
        use_real_frag_atoms=True,
        use_nl_pair_bias=True,
        use_nl_triangle=False,
        use_attn_pooling=True,
        use_atom_peak=True,
        atom_peak_dim=16,
        atom_peak_heads=4,
        atom_peak_gate_init=0.05,
        use_peak_duel=False,
        use_latent_ce=True,
        use_mass_self_cal=True,
        use_bilat_unmatched=True,
        use_zeroce_multice_head1=False,
        use_frag_tree_pair_bias=True,
        use_peak_residual_duel=True,
        layerscale_init=0.28,
        grad_checkpoint_layers=False,
        checkpoint_energies=False,
        dropout=0.0,
        ion_dropout=0.0,
        clean_head1_math=False,
    )
    kw.update(overrides)
    return SpecUniConfig(**kw)


def _tiny_store_and_multi_spectra(ce_zero_mode: str = "mixed") -> tuple[PackedStore, PackedSpectra, list[int]]:
    """Build a small 4-scan PackedSpectra with stepped-CE, single-CE, and Zero-CE scans on real switch-pack mols."""
    global _CACHED_PACKED_STORE
    packed_dir = ROOT / "data/tmp/iso_unified_20261124/switch-pack/packed"
    if not packed_dir.is_dir():
        pytest.skip("switch-pack not present")
    if _CACHED_PACKED_STORE is None:
        _CACHED_PACKED_STORE = PackedStore(packed_dir)
    store = _CACHED_PACKED_STORE
    ok = np.where(store.status == 0)[0]
    nf = np.diff(store.frag_off)
    na = np.diff(store.atom_off)
    small = ok[(nf[ok] >= 25) & (nf[ok] <= 80) & (na[ok] >= 12) & (na[ok] <= 18)]
    rows = (small[:8] if len(small) >= 8 else ok[:8]).tolist()
    if len(rows) < 7:
        pytest.skip("not enough valid molecules in switch-pack")

    carrier_mass = np.array([1.007276, 22.989218, 1.007276, 1.007276], dtype=np.float64)
    peaks: list[tuple[np.ndarray, np.ndarray]] = []
    pmz_list: list[float] = []
    for si in range(4):
        r_idx = rows[si]
        f0, f1 = int(store.formula_off[r_idx]), int(store.formula_off[r_idx + 1])
        f_masses = np.sort(store.formula_mass[f0:f1].astype(np.float64))
        # Set precursor_mz near the 65th percentile so ~35% of items are invalid (matching real MS/MS censoring),
        # and place observed peaks directly on real valid fragment masses so match_likelihood has real hits.
        valid_cut = max(4, int(0.65 * len(f_masses)))
        pmz = float(f_masses[min(valid_cut, len(f_masses) - 1)]) + float(carrier_mass[si])
        pick = np.linspace(0, max(0, valid_cut - 1), num=min(5, valid_cut), dtype=np.int64)
        p_mz = np.unique(f_masses[pick] + float(carrier_mass[si]))
        p_w = np.full(len(p_mz), 1.0 / max(1, len(p_mz)), dtype=np.float32)
        peaks.append((p_mz, p_w))
        pmz_list.append(pmz)
    mz = np.concatenate([p[0] for p in peaks])
    w = np.concatenate([p[1] for p in peaks])
    off = np.concatenate([[0], np.cumsum([len(p[0]) for p in peaks])]).astype(np.int64)

    ce_arr = np.full((4, MAX_CE_VALUES), np.nan, dtype=np.float32)
    if ce_zero_mode == "mixed":
        ce_arr[0, :3] = [10.0, 25.0, 50.0]
        ce_arr[1, 0] = 35.0
        ce_arr[3, :2] = [15.0, 45.0]
    elif ce_zero_mode == "nan":
        pass
    elif ce_zero_mode == "zero":
        ce_arr[:, 0] = 0.0
    else:
        raise ValueError(ce_zero_mode)

    spectra = PackedSpectra(
        mz=mz,
        w=w,
        off=off,
        feat=None,
        adduct_id=np.array([0, 1, 0, 2], dtype=np.int32),
        lib_id=np.array([0, 0, 0, 0], dtype=np.int32),
        domain_id=np.array([0, 1, 0, 2], dtype=np.int32),
        ce=ce_arr,
        precursor_mz=np.array(pmz_list, dtype=np.float64),
        charge=np.array([1, 1, 1, 1], dtype=np.int8),
        carrier_mass=carrier_mass,
        carrier_h=np.array([1, 0, 1, 1], dtype=np.int8),
        kept=np.array([True, True, True, True], dtype=np.bool_),
    )
    return store, spectra, rows


def _make_4_bags(rows: list[int], *, shared_mol: bool = True) -> list[dict]:
    """Build 4 bags (2 scans each); when `shared_mol=True`, bags share candidate molecules."""
    return [
        {"id": 0, "qid": 0, "rows": [rows[0], rows[1], rows[2]], "formula_ids": [0, 0, 1], "spectra": [0, 1], "truth_idx": 0, "bag_has_truth": True},
        {"id": 1, "qid": 1, "rows": [rows[0] if shared_mol else rows[3], rows[4], rows[5]], "formula_ids": [0, 0, 1], "spectra": [2, 3], "truth_idx": 0, "bag_has_truth": True},
        {"id": 2, "qid": 2, "rows": [rows[1], rows[3], rows[4]], "formula_ids": [0, 1, 1], "spectra": [1, 2], "truth_idx": 1, "bag_has_truth": True},
        {"id": 3, "qid": 3, "rows": [rows[2], rows[5], rows[6]], "formula_ids": [0, 0, 1], "spectra": [3, 0], "truth_idx": 2, "bag_has_truth": True},
    ]


def _amplify_model_weights(model: SpecUni) -> None:
    """Give non-zero duel_mlp / cross_score_head / film / energy_cond weights so all heads are strongly sensitive."""
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("duel_mlp.5.weight") or name.endswith("cross_score_head.weight"):
                torch.nn.init.normal_(p, std=0.25)
            elif name.endswith("energy_cond.net.5.weight") or name.endswith("energy_cond.net.5.bias"):
                torch.nn.init.normal_(p, std=0.35)
            elif name in ("forward_v5.film.weight", "forward_v5.film.bias"):
                torch.nn.init.normal_(p, std=1.0)


def test_legacy_default_false_and_zero_ulp_parity():
    """`clean_head1_math` defaults to False, v28 checkpoint schema matches strictly, and legacy math is 0.0 ULP exact."""
    assert SpecUniConfig().clean_head1_math is False

    v28_ckpt = ROOT / "runs/specuni/v28_scratch_v26_sev2_pf3/ema_stage2b.pt"
    if v28_ckpt.is_file():
        ck = torch.load(v28_ckpt, map_location="cpu", weights_only=False, mmap=True)
        cfg_v28 = SpecUniConfig(**ck["config"])
        assert cfg_v28.clean_head1_math is False
        with torch.device("meta"):
            m_v28 = SpecUni(cfg_v28)
        exp_sd = m_v28.state_dict()
        ck_sd = ck["model"]
        assert set(exp_sd.keys()) == set(ck_sd.keys())
        for k, v in exp_sd.items():
            assert ck_sd[k].shape == v.shape
        del m_v28, ck, exp_sd, ck_sd
        gc.collect()

    torch.manual_seed(2901)
    store, spectra, rows = _tiny_store_and_multi_spectra("mixed")
    bags = _make_4_bags(rows, shared_mol=True)
    cfg = _tiny_cfg(clean_head1_math=False, use_latent_ce=False)
    model = SpecUni(cfg).eval()
    _amplify_model_weights(model)

    packer = FastBagPacker(store, spectra, p_max=cfg.p_max)
    raw, shape, meta = packer.pack(bags[:2], c_max=3, s_max=2)
    ctx = prepare_shared_chunk_gpu(raw, shape, meta, a_max=cfg.a_max, p_max=cfg.p_max, s_max=2, need_form_atoms=False)

    with torch.no_grad():
        mol_out = model.encode_molecules_once(ctx.batch, meta["physchem"])
        fwd_ev = model.run_head1_forward(
            mol_out, ctx.batch, ctx.physical, edges=shape.edges, hits=4,
            row_wl_u=ctx.row_wl_u, presorted=True, precomputed_match=ctx.precomputed_match,
        )

        fwd = model.forward_v5
        indexed = {k: v.long() if k in ("row_spec", "pair_row", "pair_frag", "peak_spec", "adduct_id", "mode", "domain_id") else v for k, v in ctx.batch.items()}
        full = ctx.batch | ctx.physical
        ce_eff, live, log_pi, has_ce = fwd.obs.calibrate_ce(indexed["ce"], indexed["precursor_mz"], indexed["domain_id"])
        w_safe, f_obs = grass_safe_weights(ctx.batch["peak_w"], ctx.batch["peak_spec"], ctx.batch["spec_valid"], fwd.cfg.grass_tau, presorted=True)
        cond_base = fwd.base_cond(indexed["adduct_id"], indexed["mode"], indexed["precursor_mz"])
        gb, bb = fwd.film(cond_base).chunk(2, dim=-1)
        ge, be = fwd.energy_cond(ce_eff, has_ce)
        row_spec = indexed["row_spec"]
        pair_row = indexed["pair_row"]
        pair_spec = row_spec[pair_row]
        R = row_spec.shape[0]
        sb = 1.0 + torch.tanh(gb)
        se = 1.0 + torch.tanh(ge)
        hp = mol_out.projected[indexed["pair_frag"]] * sb[pair_spec] + bb[pair_spec]
        hi = hp if fwd.cfg.energy_before_hidden else fwd.item_hidden_pre(hp)
        capped = torch.cat([fwd._energy_capped(hi, se[:, k], be[:, k], pair_spec, scale_precomputed=True) for k in range(ce_eff.shape[1])], dim=-1)
        rlk = segment_lse_2d(capped, pair_row, R, presorted=True, all_finite=True).view(R, ce_eff.shape[1], ITEMS).permute(1, 0, 2)
        noise = fwd.noise_logits(indexed, cond_base, ce_eff=ce_eff, live=live, has_ce=has_ce).contiguous()
        iv = ctx.precomputed_match[0]["item_valid"]
        lp_all, lp_det, item_valid = fwd.combine_energies_dual_observe(
            rlk, iv, full["row_mass"], full["spec_pmz"], row_spec, full["domain_id"], live, log_pi, f_obs, presorted=True
        )
        m_ref = match_likelihood(
            full | {"peak_w": w_safe}, lp_all.contiguous(), noise, fwd.obs.offset_ppm,
            fwd.obs.log_sigma_ppm, fwd.obs.log_sigma_abs,
            edges=shape.edges, hits=4, per_peak=True, peak_signal=True, edge_table=True,
            precomputed_match=ctx.precomputed_match,
        )
        sm_ref, _ = fwd.censored_absence_score(lp_det, item_valid, m_ref["e_item"].long(), m_ref["edges"], row_spec, full["spec_valid"], presorted=True)
        bilat_ref = m_ref["spec_ll"] + fwd.cfg.absence_weight * sm_ref

    assert torch.equal(fwd_ev["spec_ll"], m_ref["spec_ll"])
    assert torch.equal(fwd_ev["bilateral_ll"], bilat_ref)


@pytest.mark.parametrize("censored_floor", [False, True])
def test_bug1_clean_iv_matches_forward_v5_exact(censored_floor: bool):
    """Under `clean_head1_math=True`, Head-1 `spec_ll`/`bilateral_ll` match exact `iv` combine_energies at 0.0 ULP."""
    torch.manual_seed(2902)
    store, spectra, rows = _tiny_store_and_multi_spectra("mixed")
    bags = _make_4_bags(rows, shared_mol=False)
    cfg_clean = _tiny_cfg(clean_head1_math=True, use_latent_ce=False, censored_floor=censored_floor)
    cfg_legacy = _tiny_cfg(clean_head1_math=False, use_latent_ce=False, censored_floor=censored_floor)
    m_clean = SpecUni(cfg_clean).eval()
    _amplify_model_weights(m_clean)
    m_legacy = SpecUni(cfg_legacy).eval()
    m_legacy.load_state_dict(m_clean.state_dict(), strict=True)

    packer = FastBagPacker(store, spectra, p_max=cfg_clean.p_max)
    raw, shape, meta = packer.pack(bags[:2], c_max=3, s_max=2)
    ctx = prepare_shared_chunk_gpu(raw, shape, meta, a_max=cfg_clean.a_max, p_max=cfg_clean.p_max, s_max=2, need_form_atoms=False)

    with torch.no_grad():
        mol_out = m_clean.encode_molecules_once(ctx.batch, meta["physchem"])
        ev_clean_eval = m_clean.run_head1_forward(
            mol_out, ctx.batch, ctx.physical, edges=shape.edges, hits=4,
            row_wl_u=ctx.row_wl_u, presorted=True, precomputed_match=ctx.precomputed_match,
            return_tta_cache=True,
        )
        ev_legacy = m_legacy.run_head1_forward(
            mol_out, ctx.batch, ctx.physical, edges=shape.edges, hits=4,
            row_wl_u=ctx.row_wl_u, presorted=True, precomputed_match=ctx.precomputed_match,
        )
        fwd = m_clean.forward_v5
        indexed = {k: v.long() if k in ("row_spec", "pair_row", "pair_frag", "peak_spec", "adduct_id", "mode", "domain_id") else v for k, v in ctx.batch.items()}
        full = ctx.batch | ctx.physical
        ce_eff, live, log_pi, has_ce = fwd.obs.calibrate_ce(indexed["ce"], indexed["precursor_mz"], indexed["domain_id"])
        w_safe, f_obs = grass_safe_weights(ctx.batch["peak_w"], ctx.batch["peak_spec"], ctx.batch["spec_valid"], fwd.cfg.grass_tau, presorted=True)
        iv = ctx.precomputed_match[0]["item_valid"]
        rlk = ev_clean_eval["_tta_row_logits_k"]
        lp_det_ref, item_valid_ref = fwd.combine_energies_and_observe(
            rlk, iv, full["row_mass"], full["spec_pmz"], indexed["row_spec"],
            full["domain_id"], live, log_pi, f_obs, presorted=True,
        )
        m_det_ref = match_likelihood(
            full | {"peak_w": w_safe}, lp_det_ref.contiguous(), ev_clean_eval["noise"], fwd.obs.offset_ppm,
            fwd.obs.log_sigma_ppm, fwd.obs.log_sigma_abs,
            edges=shape.edges, hits=4, per_peak=True, peak_signal=True, edge_table=True,
            precomputed_match=ctx.precomputed_match,
        )
        sm_ref, _ = fwd.censored_absence_score(lp_det_ref, item_valid_ref, m_det_ref["e_item"].long(), m_det_ref["edges"], indexed["row_spec"], full["spec_valid"], presorted=True)
        bilat_ref = m_det_ref["spec_ll"] + fwd.cfg.absence_weight * sm_ref

        bilat_p5_fast = m_clean.score_head1_delta_ppm_only(
            ev_clean_eval, ctx.batch, ctx.physical, delta_ppm=5.0, edges=shape.edges, hits=4
        )
        ev_p5_full = m_clean.run_head1_forward(
            mol_out, ctx.batch, ctx.physical, edges=shape.edges, hits=4,
            row_wl_u=ctx.row_wl_u, presorted=True, delta_ppm=5.0, precomputed_match=ctx.precomputed_match,
        )

    with torch.enable_grad():
        ev_clean_grad = m_clean.run_head1_forward(
            mol_out, ctx.batch, ctx.physical, edges=shape.edges, hits=4,
            row_wl_u=ctx.row_wl_u, presorted=True, precomputed_match=ctx.precomputed_match,
        )
        grad_ll = ev_clean_grad["spec_ll"].detach().clone()
        grad_bi = ev_clean_grad["bilateral_ll"].detach().clone()
        grad_eo = ev_clean_grad["e_obs"].detach().clone()
        grad_te = ev_clean_grad["top_e"].detach().clone()
    del ev_clean_grad

    sv = ctx.batch["spec_valid"]
    assert torch.equal(ev_clean_eval["spec_ll"][sv], m_det_ref["spec_ll"][sv])
    assert torch.equal(ev_clean_eval["bilateral_ll"][sv], bilat_ref[sv])
    assert torch.equal(ev_clean_eval["spec_ll"][sv], grad_ll[sv])
    assert torch.equal(ev_clean_eval["bilateral_ll"][sv], grad_bi[sv])
    assert torch.allclose(ev_clean_eval["e_obs"], grad_eo, atol=1e-6, rtol=0.0)
    assert torch.allclose(ev_clean_eval["top_e"][sv], grad_te[sv], atol=1e-6, rtol=0.0)
    assert torch.equal(bilat_p5_fast[sv], ev_p5_full["bilateral_ll"][sv])
    multi_mask = sv & (live.sum(dim=1) >= 2)
    assert multi_mask.any()
    assert float((ev_legacy["spec_ll"][multi_mask] - ev_clean_eval["spec_ll"][multi_mask]).abs().max()) > 1e-4


@pytest.mark.slow(reason="packs and verifies bq=4+perm2 vs 4x bq=1 invariance on real switch-pack molecules")
@pytest.mark.parametrize("grad_mode", [False, True])
def test_bug2_bq1_vs_bq4_and_perm_invariance(grad_mode: bool):
    """Under `clean_head1_math=True`, bq=1 == bq=4 with shared candidates and `perm_b=2` (zero cross-bag/WL leak)."""
    torch.manual_seed(2903)
    store, spectra, rows = _tiny_store_and_multi_spectra("mixed")
    bags_shared = _make_4_bags(rows, shared_mol=True)

    cfg_clean = _tiny_cfg(clean_head1_math=True, use_latent_ce=True, use_attn_pooling=True)
    cfg_legacy = _tiny_cfg(clean_head1_math=False, use_latent_ce=True, use_attn_pooling=True)
    m_clean = SpecUni(cfg_clean).eval()
    _amplify_model_weights(m_clean)
    m_legacy = SpecUni(cfg_legacy).eval()
    m_legacy.load_state_dict(m_clean.state_dict(), strict=True)

    packer = FastBagPacker(store, spectra, p_max=cfg_clean.p_max)

    def _run_detached(m: SpecUni, bag_list: list[dict], *, perm_b: int = 0) -> dict[str, object]:
        raw, shape, meta = packer.pack(bag_list, c_max=3, s_max=2, perm_b=perm_b)
        captured_top_e: list[torch.Tensor] = []
        orig_rh1 = m.run_head1_forward

        def _capture_rh1(*args, **kwargs):
            ev = orig_rh1(*args, **kwargs)
            captured_top_e.append(ev["top_e"].detach().clone())
            return ev

        ctx_mgr = torch.enable_grad() if grad_mode else torch.no_grad()
        m.run_head1_forward = _capture_rh1  # type: ignore[method-assign]
        try:
            with ctx_mgr:
                sctx = None if grad_mode else prepare_shared_chunk_gpu(
                    raw, shape, meta, a_max=m.cfg.a_max, p_max=m.cfg.p_max, s_max=2, need_form_atoms=True
                )
                out, _ = run_unified_step_from_raw(m, raw, shape, meta, compute_perm=(perm_b > 0), shared_ctx=sctx)
                assert len(captured_top_e) == 1
                te_all = captured_top_e[0]
                res: dict[str, object] = {
                    "s_duel": out.s_duel[: len(bag_list)].detach().clone(),
                    "score": out.score[: len(bag_list)].detach().clone(),
                    "cand_valid": meta["cand_valid"][: len(bag_list)].clone(),
                    "top_e_by_bag": [
                        te_all[(meta["inst_to_bag"] == b_i) & meta["inst_valid"]].clone()
                        for b_i in range(len(bag_list))
                    ],
                }
                del out, sctx, te_all
        finally:
            m.run_head1_forward = orig_rh1  # type: ignore[method-assign]
        del raw, shape, meta
        gc.collect()
        return res

    r4_c = _run_detached(m_clean, bags_shared, perm_b=2)
    r4_l = _run_detached(m_legacy, bags_shared, perm_b=2)

    max_clean_sduel = 0.0
    max_clean_score = 0.0
    max_clean_tope = 0.0
    for bi, bag in enumerate(bags_shared):
        r1_c = _run_detached(m_clean, [bag], perm_b=0)
        cv = r1_c["cand_valid"][0]
        max_clean_sduel = max(max_clean_sduel, float((r4_c["s_duel"][bi, cv] - r1_c["s_duel"][0, cv]).abs().max()))
        max_clean_score = max(max_clean_score, float((r4_c["score"][bi, cv] - r1_c["score"][0, cv]).abs().max()))
        max_clean_tope = max(max_clean_tope, float((r4_c["top_e_by_bag"][bi] - r1_c["top_e_by_bag"][0]).abs().max()))

    max_leg_sduel = 0.0
    max_leg_tope = 0.0
    for bi in (1, 3):
        r1_l = _run_detached(m_legacy, [bags_shared[bi]], perm_b=0)
        cv_l = r1_l["cand_valid"][0]
        max_leg_sduel = max(max_leg_sduel, float((r4_l["s_duel"][bi, cv_l] - r1_l["s_duel"][0, cv_l]).abs().max()))
        max_leg_tope = max(max_leg_tope, float((r4_l["top_e_by_bag"][bi] - r1_l["top_e_by_bag"][0]).abs().max()))

    assert max_clean_tope < 1e-5, f"clean_head1_math bq=1 vs bq=4+perm2 leaked top_e: {max_clean_tope}"
    assert max_clean_sduel < 2e-5, f"clean_head1_math bq=1 vs bq=4+perm2 leaked s_duel: {max_clean_sduel}"
    assert max_clean_score < 2e-5, f"clean_head1_math bq=1 vs bq=4+perm2 leaked score: {max_clean_score}"
    assert max_leg_tope > 1e-4 and max_leg_tope > 20.0 * max(max_clean_tope, 1e-7), (
        f"expected legacy slot_max_logit top_e leak >> clean ({max_clean_tope}), got {max_leg_tope}"
    )
    assert max_leg_sduel > 1e-5 and max_leg_sduel > 10.0 * max(max_clean_sduel, 1e-7), (
        f"expected legacy slot_max_logit s_duel leak >> clean ({max_clean_sduel}), got {max_leg_sduel}"
    )


def test_bug2_padding_and_dead_energy_slot_invariance():
    """Under `clean_head1_math=True`, padding pairs and dead energy slots have 0.0 ULP effect on `e_obs`/`top_e`."""
    torch.manual_seed(2906)
    store, spectra, rows = _tiny_store_and_multi_spectra("mixed")
    cfg_clean = _tiny_cfg(clean_head1_math=True, use_latent_ce=False, use_attn_pooling=True)
    cfg_legacy = _tiny_cfg(clean_head1_math=False, use_latent_ce=False, use_attn_pooling=True)
    m_clean = SpecUni(cfg_clean).eval()
    _amplify_model_weights(m_clean)
    m_legacy = SpecUni(cfg_legacy).eval()
    m_legacy.load_state_dict(m_clean.state_dict(), strict=True)

    packer = FastBagPacker(store, spectra, p_max=cfg_clean.p_max)
    single_ce_bag = [{"id": 99, "qid": 99, "rows": [rows[0], rows[1], rows[2]], "formula_ids": [0, 0, 1], "spectra": [1], "truth_idx": 0, "bag_has_truth": True}]
    raw_s, shape_s, meta_s = packer.pack(single_ce_bag, c_max=3, s_max=1)
    sctx_s = prepare_shared_chunk_gpu(raw_s, shape_s, meta_s, a_max=cfg_clean.a_max, p_max=cfg_clean.p_max, s_max=1, need_form_atoms=False)

    with torch.no_grad():
        mol_out_s = m_clean.encode_molecules_once(sctx_s.batch, meta_s["physchem"])
        ev_base = m_clean.run_head1_forward(
            mol_out_s, sctx_s.batch, sctx_s.physical, edges=shape_s.edges, hits=4,
            row_wl_u=sctx_s.row_wl_u, presorted=True, precomputed_match=sctx_s.precomputed_match,
        )
        batch_pad = dict(sctx_s.batch)
        batch_pad["precursor_mz"] = batch_pad["precursor_mz"].clone()
        batch_pad["precursor_mz"][-1] = 999.0
        batch_pad["adduct_id"] = batch_pad["adduct_id"].clone()
        batch_pad["adduct_id"][-1] = 3
        ev_pad_clean = m_clean.run_head1_forward(
            mol_out_s, batch_pad, sctx_s.physical, edges=shape_s.edges, hits=4,
            row_wl_u=sctx_s.row_wl_u, presorted=True, precomputed_match=sctx_s.precomputed_match,
        )
        sv = sctx_s.batch["spec_valid"]
        assert torch.equal(ev_base["top_e"][sv], ev_pad_clean["top_e"][sv])
        assert torch.equal(ev_base["e_obs"], ev_pad_clean["e_obs"])

    def _corrupt_dead_energies(_mod, _inp, out):
        g, b = out
        g = g.clone()
        b = b.clone()
        g[:, 1:, :] = 50.0
        b[:, 1:, :] = 50.0
        return g, b

    h_clean = m_clean.forward_v5.energy_cond.register_forward_hook(_corrupt_dead_energies)
    h_leg = m_legacy.forward_v5.energy_cond.register_forward_hook(_corrupt_dead_energies)
    try:
        with torch.enable_grad():
            ev_dead_clean = m_clean.run_head1_forward(
                mol_out_s, sctx_s.batch, sctx_s.physical, edges=shape_s.edges, hits=4,
                row_wl_u=sctx_s.row_wl_u, presorted=True, precomputed_match=sctx_s.precomputed_match,
            )
            dead_te = ev_dead_clean["top_e"].detach().clone()
            dead_eo = ev_dead_clean["e_obs"].detach().clone()
            ev_leg_corrupt = m_legacy.run_head1_forward(
                mol_out_s, sctx_s.batch, sctx_s.physical, edges=shape_s.edges, hits=4,
                row_wl_u=sctx_s.row_wl_u, presorted=True, precomputed_match=sctx_s.precomputed_match,
            )
            leg_corrupt_te = ev_leg_corrupt["top_e"].detach().clone()
    finally:
        h_clean.remove()
        h_leg.remove()

    with torch.enable_grad():
        ev_leg_uncorrupt = m_legacy.run_head1_forward(
            mol_out_s, sctx_s.batch, sctx_s.physical, edges=shape_s.edges, hits=4,
            row_wl_u=sctx_s.row_wl_u, presorted=True, precomputed_match=sctx_s.precomputed_match,
        )
        leg_uncorrupt_te = ev_leg_uncorrupt["top_e"].detach().clone()

    assert torch.equal(ev_base["top_e"][sv], dead_te[sv])
    assert torch.equal(ev_base["e_obs"], dead_eo)
    assert float((leg_corrupt_te[sv] - leg_uncorrupt_te[sv]).abs().max()) > 1e-4


@pytest.mark.parametrize("use_attn_pooling", [True, False])
def test_bug3_freeze_head1_duel_frag_proj_gradients(use_attn_pooling: bool):
    """Under `freeze_head1()` with `latent_ce_est is None`, `clean_head1_math=True` trains `duel_frag_proj` while keeping `forward_v5` frozen."""
    torch.manual_seed(2904)
    store, spectra, rows = _tiny_store_and_multi_spectra("mixed")
    bags = _make_4_bags(rows, shared_mol=False)[:2]

    cfg_leg = _tiny_cfg(clean_head1_math=False, use_latent_ce=False, use_attn_pooling=use_attn_pooling)
    m_leg = SpecUni(cfg_leg)
    _amplify_model_weights(m_leg)
    m_leg.train()
    m_leg.freeze_head1()
    packer = FastBagPacker(store, spectra, p_max=cfg_leg.p_max)
    raw, shape, meta = packer.pack(bags, c_max=3, s_max=2)
    out_leg, _ = run_unified_step_from_raw(m_leg, raw, shape, meta, compute_perm=False)
    out_leg.s_duel.square().sum().backward()
    assert all(p.grad is None for p in m_leg.duel_frag_proj.parameters())
    sd_init = {k: v.clone() for k, v in m_leg.state_dict().items()}
    del m_leg, out_leg

    cfg_cln = _tiny_cfg(clean_head1_math=True, use_latent_ce=False, use_attn_pooling=use_attn_pooling)
    m_cln = SpecUni(cfg_cln)
    m_cln.load_state_dict(sd_init, strict=True)
    m_cln.train()
    m_cln.freeze_head1()
    fwd_before = {k: v.clone() for k, v in m_cln.forward_v5.state_dict().items()}
    dfp_before = {k: v.clone() for k, v in m_cln.duel_frag_proj.state_dict().items()}

    opt = torch.optim.SGD([p for p in m_cln.parameters() if p.requires_grad], lr=1e-2)
    opt.zero_grad(set_to_none=True)
    out_cln, _ = run_unified_step_from_raw(m_cln, raw, shape, meta, compute_perm=False)
    loss_out = compute_specuni_loss(
        out_cln,
        truth_idx=meta["truth_idx"],
        cand_valid=meta["cand_valid"],
        bag_has_truth=meta["bag_has_truth"],
        active=torch.ones(len(bags), dtype=torch.bool),
        truth_inst_mask=meta["inst_is_truth"],
    )
    loss_out.total.backward()

    assert all(p.grad is None for p in m_cln.forward_v5.parameters())
    for name, p in m_cln.duel_frag_proj.named_parameters():
        assert p.grad is not None, f"missing grad on duel_frag_proj.{name}"
        assert torch.isfinite(p.grad).all(), f"non-finite grad on duel_frag_proj.{name}"
        assert float(p.grad.norm()) > 0.0, f"zero grad on duel_frag_proj.{name}"

    opt.step()
    for k, v in m_cln.forward_v5.state_dict().items():
        assert torch.equal(v, fwd_before[k]), f"forward_v5.{k} mutated under freeze_head1"
    for k, v in m_cln.duel_frag_proj.state_dict().items():
        assert not torch.equal(v, dfp_before[k]), f"duel_frag_proj.{k} failed to update"


def test_clean_zeroce_zero_ulp_parity():
    """Under `clean_head1_math=True`, CE=0.0 == CE=NaN at exact 0.0 ULP across all `SpecUniOut` & TTA outputs."""
    torch.manual_seed(2905)
    store, sp_nan, rows = _tiny_store_and_multi_spectra("nan")
    _, sp_zero, _ = _tiny_store_and_multi_spectra("zero")
    bags = [
        {"id": 0, "qid": 0, "rows": [rows[0], rows[1]], "formula_ids": [0, 0], "spectra": [0, 1], "truth_idx": 0, "bag_has_truth": True},
        {"id": 1, "qid": 1, "rows": [rows[2], rows[3]], "formula_ids": [0, 0], "spectra": [2, 3], "truth_idx": 0, "bag_has_truth": True},
    ]

    cfg = _tiny_cfg(clean_head1_math=True, use_latent_ce=True, use_zeroce_multice_head1=True)
    model = SpecUni(cfg).eval()
    _amplify_model_weights(model)

    raw_n, shape_n, meta_n = FastBagPacker(store, sp_nan, p_max=cfg.p_max).pack(bags, c_max=2, s_max=2)
    raw_z, shape_z, meta_z = FastBagPacker(store, sp_zero, p_max=cfg.p_max).pack(bags, c_max=2, s_max=2)

    with torch.no_grad():
        out_n, _ = run_unified_step_from_raw(model, raw_n, shape_n, meta_n, compute_perm=False)
        out_z, _ = run_unified_step_from_raw(model, raw_z, shape_z, meta_z, compute_perm=False)
        tta_n = run_specuni_tta_from_raw(model, raw_n, shape_n, meta_n)
        tta_z = run_specuni_tta_from_raw(model, raw_z, shape_z, meta_z)

    for fld in ("ll_fwd", "r_cross", "s_duel", "score", "z_absent", "p_absent", "ce_hat"):
        tn = getattr(out_n, fld)
        tz = getattr(out_z, fld)
        assert tn is not None and tz is not None
        assert torch.isfinite(tn).all()
        assert torch.equal(tn, tz), f"Zero-CE 0.0 ULP mismatch on SpecUniOut.{fld}"

    assert torch.equal(tta_n.score_tta_norag, tta_z.score_tta_norag)
    assert torch.equal(tta_n.ll_fwd_tta, tta_z.ll_fwd_tta)


def test_clean_unfrozen_stage1_backward_finite():
    """Full unfrozen Stage-1 training step with `clean_head1_math=True` and `perm_b=1` has 100% finite grads."""
    torch.manual_seed(2907)
    store, sp_mix, rows = _tiny_store_and_multi_spectra("mixed")
    cfg_tr = _tiny_cfg(clean_head1_math=True, use_latent_ce=True, use_zeroce_multice_head1=False)
    m_tr = SpecUni(cfg_tr).train()
    _amplify_model_weights(m_tr)
    bags_4 = _make_4_bags(rows, shared_mol=True)
    # Pair bags[0] and bags[3]: share candidate rows[2] while having disjoint truths so perm swap is genuinely foreign.
    raw_m, shape_m, meta_m = FastBagPacker(store, sp_mix, p_max=cfg_tr.p_max).pack(
        [bags_4[0], bags_4[3]], c_max=3, s_max=2, perm_b=1
    )
    out_m, perm_m = run_unified_step_from_raw(m_tr, raw_m, shape_m, meta_m, compute_perm=True)
    loss_m = compute_specuni_loss(
        out_m,
        truth_idx=meta_m["truth_idx"][:2],
        cand_valid=meta_m["cand_valid"][:2],
        bag_has_truth=meta_m["bag_has_truth"][:2],
        active=torch.ones(2, dtype=torch.bool),
        truth_inst_mask=meta_m["inst_is_truth"],
        r_cross_perm=perm_m["r_cross_perm"],
        s_duel_perm=perm_m["s_duel_perm"],
        A_neural_perm=perm_m["A_neural_perm"],
        bag_spec_gate_perm=perm_m["bag_spec_gate_perm"],
        cand_valid_perm=perm_m["cand_valid_perm"],
        s3_perm_weight=0.25,
    )
    assert torch.isfinite(loss_m.total)
    loss_m.total.backward()
    for name, p in m_tr.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"non-finite grad in {name}"
    assert m_tr.duel_frag_proj[1].weight.grad is not None
    assert float(m_tr.duel_frag_proj[1].weight.grad.norm()) > 0.0
    gc.collect()


def test_clean_branch2_presorted_false_and_autocast_parity():
    """Branch 2 (`presorted=False`, forced chunking) matches Branch 1 & Branch 3, and autocast bf16 stays FP32."""
    torch.manual_seed(2908)
    store, spectra, rows = _tiny_store_and_multi_spectra("mixed")
    bags = _make_4_bags(rows, shared_mol=True)[:1]
    cfg = _tiny_cfg(clean_head1_math=True, use_latent_ce=True, use_attn_pooling=True)
    model = SpecUni(cfg).eval()
    _amplify_model_weights(model)

    packer = FastBagPacker(store, spectra, p_max=cfg.p_max)
    raw, shape, meta = packer.pack(bags, c_max=3, s_max=2)
    ctx = prepare_shared_chunk_gpu(raw, shape, meta, a_max=cfg.a_max, p_max=cfg.p_max, s_max=2, need_form_atoms=False)

    orig_chunk = model._INFER_PAIR_CHUNK
    try:
        model._INFER_PAIR_CHUNK = 8
        with torch.no_grad():
            mol_out = model.encode_molecules_once(ctx.batch, meta["physchem"])
            ev_b1 = model.run_head1_forward(
                mol_out, ctx.batch, ctx.physical, edges=shape.edges, hits=4,
                row_wl_u=ctx.row_wl_u, presorted=True, precomputed_match=ctx.precomputed_match,
            )
            ev_b2 = model.run_head1_forward(
                mol_out, ctx.batch, ctx.physical, edges=shape.edges, hits=4,
                row_wl_u=ctx.row_wl_u, presorted=False, precomputed_match=ctx.precomputed_match,
            )
        with torch.enable_grad():
            ev_b3 = model.run_head1_forward(
                mol_out, ctx.batch, ctx.physical, edges=shape.edges, hits=4,
                row_wl_u=ctx.row_wl_u, presorted=True, precomputed_match=ctx.precomputed_match,
            )
            b3_ll = ev_b3["spec_ll"].detach().clone()
            b3_bi = ev_b3["bilateral_ll"].detach().clone()
            b3_eo = ev_b3["e_obs"].detach().clone()
            b3_te = ev_b3["top_e"].detach().clone()
        del ev_b3

        sv = ctx.batch["spec_valid"]
        assert torch.allclose(ev_b2["spec_ll"][sv], ev_b1["spec_ll"][sv], atol=1e-6, rtol=0.0)
        assert torch.allclose(ev_b2["bilateral_ll"][sv], ev_b1["bilateral_ll"][sv], atol=1e-6, rtol=0.0)
        assert torch.allclose(ev_b2["e_obs"], ev_b1["e_obs"], atol=1e-6, rtol=0.0)
        assert torch.allclose(ev_b2["top_e"][sv], ev_b1["top_e"][sv], atol=1e-6, rtol=0.0)
        assert torch.allclose(ev_b2["spec_ll"][sv], b3_ll[sv], atol=1e-6, rtol=0.0)
        assert torch.allclose(ev_b2["bilateral_ll"][sv], b3_bi[sv], atol=1e-6, rtol=0.0)
        assert torch.allclose(ev_b2["e_obs"], b3_eo, atol=1e-6, rtol=0.0)
        assert torch.allclose(ev_b2["top_e"][sv], b3_te[sv], atol=1e-6, rtol=0.0)

        with torch.autocast("cpu", dtype=torch.bfloat16):
            with torch.no_grad():
                mol_bf = model.encode_molecules_once(ctx.batch, meta["physchem"])
                ev_b1_bf = model.run_head1_forward(
                    mol_bf, ctx.batch, ctx.physical, edges=shape.edges, hits=4,
                    row_wl_u=ctx.row_wl_u, presorted=True, precomputed_match=ctx.precomputed_match,
                )
            with torch.enable_grad():
                ev_b3_bf = model.run_head1_forward(
                    mol_bf, ctx.batch, ctx.physical, edges=shape.edges, hits=4,
                    row_wl_u=ctx.row_wl_u, presorted=True, precomputed_match=ctx.precomputed_match,
                )
                b3_bf_eo = ev_b3_bf["e_obs"].detach().clone()
                b3_bf_te = ev_b3_bf["top_e"].detach().clone()
            del ev_b3_bf

        assert ev_b1_bf["e_obs"].dtype == torch.float32
        assert ev_b1_bf["top_e"].dtype == torch.float32
        assert b3_bf_eo.dtype == torch.float32
        assert b3_bf_te.dtype == torch.float32
        assert torch.allclose(ev_b1_bf["e_obs"], b3_bf_eo, atol=5e-3, rtol=1e-3)
        assert torch.allclose(ev_b1_bf["top_e"][sv], b3_bf_te[sv], atol=5e-3, rtol=1e-3)
    finally:
        model._INFER_PAIR_CHUNK = orig_chunk


def test_clean_row_emb_grad_isolation():
    """Differentiating `e_obs`/`top_e` alone must NOT backprop into `latent_ce_est` or `forward_v5.obs`."""
    torch.manual_seed(2909)
    store, spectra, rows = _tiny_store_and_multi_spectra("mixed")
    bags = _make_4_bags(rows, shared_mol=False)[:2]
    cfg = _tiny_cfg(clean_head1_math=True, use_latent_ce=True, use_attn_pooling=True)
    model = SpecUni(cfg).train()
    _amplify_model_weights(model)

    packer = FastBagPacker(store, spectra, p_max=cfg.p_max)
    raw, shape, meta = packer.pack(bags, c_max=3, s_max=2)
    ctx = prepare_shared_chunk_gpu(raw, shape, meta, a_max=cfg.a_max, p_max=cfg.p_max, s_max=2, need_form_atoms=False)

    mol_out = model.encode_molecules_once(ctx.batch, meta["physchem"])
    ev = model.run_head1_forward(
        mol_out, ctx.batch, ctx.physical, edges=shape.edges, hits=4,
        row_wl_u=ctx.row_wl_u, presorted=True, precomputed_match=ctx.precomputed_match,
    )
    loss_emb = ev["e_obs"].square().sum() + ev["top_e"].square().sum()
    loss_emb.backward()

    assert model.latent_ce_est is not None
    for name, p in model.latent_ce_est.named_parameters():
        assert p.grad is None, f"row_emb weights leaked grad into latent_ce_est.{name}"
    for name, p in model.forward_v5.obs.named_parameters():
        assert p.grad is None, f"row_emb weights leaked grad into forward_v5.obs.{name}"
    for name, p in model.duel_frag_proj.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all() and float(p.grad.norm()) > 0.0, (
            f"expected finite non-zero grad on duel_frag_proj.{name}"
        )


def test_bug3_freeze_head1_with_latent_ce_and_eval_in_enable_grad():
    """Exact v29 Stage-2a config (`clean_head1_math=True`, `use_latent_ce=True`, `freeze_head1()`):
    keeps `forward_v5` frozen, trains `duel_frag_proj` + `latent_ce_est`, and works under `eval()` in `enable_grad()`.
    """
    torch.manual_seed(2910)
    store, spectra, rows = _tiny_store_and_multi_spectra("mixed")
    bags = _make_4_bags(rows, shared_mol=False)[:2]
    cfg = _tiny_cfg(clean_head1_math=True, use_latent_ce=True, use_attn_pooling=True)
    model = SpecUni(cfg).train()
    _amplify_model_weights(model)
    model.freeze_head1()

    packer = FastBagPacker(store, spectra, p_max=cfg.p_max)
    raw, shape, meta = packer.pack(bags, c_max=3, s_max=2)

    fwd_before = {k: v.clone() for k, v in model.forward_v5.state_dict().items()}
    dfp_before = {k: v.clone() for k, v in model.duel_frag_proj.state_dict().items()}
    assert model.latent_ce_est is not None
    lce_before = {k: v.clone() for k, v in model.latent_ce_est.state_dict().items()}

    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    opt.zero_grad(set_to_none=True)
    out, _ = run_unified_step_from_raw(model, raw, shape, meta, compute_perm=False)
    loss_out = compute_specuni_loss(
        out,
        truth_idx=meta["truth_idx"],
        cand_valid=meta["cand_valid"],
        bag_has_truth=meta["bag_has_truth"],
        active=torch.ones(len(bags), dtype=torch.bool),
        truth_inst_mask=meta["inst_is_truth"],
    )
    loss_out.total.backward()

    assert all(p.grad is None for p in model.forward_v5.parameters())
    for name, p in model.duel_frag_proj.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all() and float(p.grad.norm()) > 0.0, name
    lce_grad_norms = [float(p.grad.norm()) for p in model.latent_ce_est.parameters() if p.grad is not None]
    assert lce_grad_norms and max(lce_grad_norms) > 0.0

    opt.step()
    for k, v in model.forward_v5.state_dict().items():
        assert torch.equal(v, fwd_before[k]), f"forward_v5.{k} mutated under freeze_head1"
    for k, v in model.duel_frag_proj.state_dict().items():
        assert not torch.equal(v, dfp_before[k]), f"duel_frag_proj.{k} did not update"
    assert any(not torch.equal(v, lce_before[k]) for k, v in model.latent_ce_est.state_dict().items())

    # Also verify `eval()` inside `torch.enable_grad()` with `freeze_head1()`
    model.eval()
    model.zero_grad(set_to_none=True)
    with torch.enable_grad():
        out_ev, _ = run_unified_step_from_raw(model, raw, shape, meta, compute_perm=False)
        assert torch.isfinite(out_ev.score).all()
        out_ev.s_duel.square().sum().backward()
    assert all(p.grad is None for p in model.forward_v5.parameters())
    for name, p in model.duel_frag_proj.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all() and float(p.grad.norm()) > 0.0, name


def test_wl_cap_duplicate_cands_and_zero_scan_bag():
    """`compute_wl_for_unified_batch` handles heavy candidate duplication (`sum(slot_nf) >> 1.5*frags`) and 0-scan bags."""
    torch.manual_seed(2911)
    store, spectra, rows = _tiny_store_and_multi_spectra("mixed")
    cfg = _tiny_cfg(clean_head1_math=True, use_latent_ce=True, use_attn_pooling=True)
    model = SpecUni(cfg).eval()
    _amplify_model_weights(model)

    dup_bag = {
        "id": 10,
        "qid": 10,
        "rows": [rows[0], rows[0], rows[0], rows[1]],
        "formula_ids": [0, 0, 0, 1],
        "spectra": [0, 1],
        "truth_idx": 0,
        "bag_has_truth": True,
    }
    zero_scan_bag = {
        "id": 11,
        "qid": 11,
        "rows": [rows[0], rows[1]],
        "formula_ids": [0, 1],
        "spectra": [],
        "truth_idx": 0,
        "bag_has_truth": True,
    }
    dup_bag_2 = {
        "id": 12,
        "qid": 12,
        "rows": [rows[0], rows[0], rows[1], rows[1]],
        "formula_ids": [0, 0, 1, 1],
        "spectra": [2, 3],
        "truth_idx": 0,
        "bag_has_truth": True,
    }
    packer = FastBagPacker(store, spectra, p_max=cfg.p_max)
    raw_1, shape_1, meta_1 = packer.pack([dup_bag], c_max=4, s_max=2)
    raw_3, shape_3, meta_3 = packer.pack([dup_bag, zero_scan_bag, dup_bag_2], c_max=4, s_max=2)

    assert meta_3["wl_f_cap"] > int(shape_3.frags * 1.5)
    assert meta_3["wl_u_cap"] > int(shape_3.formulas * 1.5)

    with torch.no_grad():
        ctx_1 = prepare_shared_chunk_gpu(raw_1, shape_1, meta_1, a_max=cfg.a_max, p_max=cfg.p_max, s_max=2)
        ctx_3 = prepare_shared_chunk_gpu(raw_3, shape_3, meta_3, a_max=cfg.a_max, p_max=cfg.p_max, s_max=2)
        out_1, _ = run_unified_step_from_raw(model, raw_1, shape_1, meta_1, compute_perm=False, shared_ctx=ctx_1)
        out_3, _ = run_unified_step_from_raw(model, raw_3, shape_3, meta_3, compute_perm=False, shared_ctx=ctx_3)

    assert torch.isfinite(out_3.s_duel).all()
    assert torch.isfinite(out_3.score).all()
    cv = meta_1["cand_valid"][0]
    assert float((out_3.s_duel[0, cv] - out_1.s_duel[0, cv]).abs().max()) < 2e-5
    assert float((out_3.score[0, cv] - out_1.score[0, cv]).abs().max()) < 2e-5
