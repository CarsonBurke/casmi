"""Trunk-once GPU scorer & comprehensive paired evaluator for Forward-v5 Latent-CE Marginalization (Part A).

Computes the condition-independent `ForwardPhysicsV5` trunk (`MoleculeEncoder + FragmentCascadeBlock +
base FiLM + exact FP64 _compact_op + 4-DOF transmission`) ONCE per tile, then evaluates ONLY the
lightweight CE readout (`EnergyFiLM + _energy_capped + segment_lse_2d + observe + _edge_op + absence`)
for 10 hypotheses:
  0: native        — exact native Forward-v5 (true CE where present, built-in 3-node LatentCE where NaN)
  1: native_nan    — native Forward-v5 with ALL scan CEs forced to NaN (counterfactual Zero-CE!)
  2..7: g10..g75   — sharp single-energy CE_eff in [10, 20, 30, 40, 55, 75] eV with has_ce=1.0
  8: ehat_dom      — Part B domain-aware SpectrumCEPredictor e_hat_eff(S_s) with has_ce=1.0
  9: ehat_blind    — Part B domain-blind SpectrumCEPredictor e_hat_eff(S_s) with has_ce=1.0

Evaluates strictly paired on:
  - H1-K128 (154q, 100% Zero-CE Orbitrap),
  - NP500-K128 (500q: overall + 320 Zero-CE + 180 CE-present masked counterfactual + single/stepped/mixed),
  - Oracle CE recovery (MAE & Spearman rho on 2,119 CE-present NP500 scans),
  - Official SwapGuard NP500-K64 (table right / perm / med_rho).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import replace
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

from casmi import compile_cache, receipt, usage

_SIGNED_DATA = Path("/home/marvin/Documents/repositories/casmi/data/tmp/forward_data_scaling_20261128/forward_data_46d61740.py")
_SIGNED_DATA_DIGEST = {"bytes": 31020, "sha256": "bf6ef382a044f0cdab425aef267301ac7348ee15b1d6f6471b1982104e18d91a"}
if _SIGNED_DATA.is_file() and "casmi.forward.data" not in sys.modules:
    if receipt.file_digest(_SIGNED_DATA) != _SIGNED_DATA_DIGEST:
        raise ValueError("signed native14 peak law digest mismatch")
    _spec = spec_from_file_location("casmi.forward.data", _SIGNED_DATA)
    assert _spec is not None and _spec.loader is not None
    _mod = module_from_spec(_spec)
    sys.modules[_spec.name] = _mod
    _spec.loader.exec_module(_mod)

from casmi.cuda_graph import StaticBatch, use_expandable_segments  # noqa: E402
from casmi.data.domains import DOMAINS  # noqa: E402
from casmi.e2s.gpumatch import expand  # noqa: E402
from casmi.forward.data import ITEMS, N_PEAK_FEATURES  # noqa: E402
from casmi.forward.latent_ce import (  # noqa: E402
    CE_GRID_DEFAULT,
    infer_query_shared_ce_bag,
    marginalize_ce_bag_lse,
)
from casmi.forward.model import INDEX_FIELDS, LOGIT_CAP  # noqa: E402
from casmi.forward.physics_v5 import (  # noqa: E402
    ForwardPhysicsV5,
    PhysicsV5Config,
    grass_safe_weights,
    segment_lse_2d,
    spec_denoise_keep_mask,
)
from casmi.kernels.match_lik import _compact_op, _edge_op  # noqa: E402
from scripts.forward_tta.eval_tta import _bag_groups, _eval_rr_table, _eval_swapguard  # noqa: E402
from scripts.forward_tta.score_tta import open_sidecar_ro, open_staged_ro  # noqa: E402
from scripts.forward_v3 import report as native_report  # noqa: E402
from scripts.forward_v3 import score as scorer  # noqa: E402
from scripts.forward_v3.peak_features import packed_eval_path  # noqa: E402
from scripts.fwd_gap import fit_eval  # noqa: E402
from scripts.iso_unified.evaluate import paired  # noqa: E402
from scripts.path_ion_fit.replay import replay_buffers  # noqa: E402

HYP_NAMES: tuple[str, ...] = (
    "native",
    "native_nan",
    *(f"g{int(g)}" for g in CE_GRID_DEFAULT),
    "ehat_dom",
    "ehat_blind",
)
HYP_IDX = {n: i for i, n in enumerate(HYP_NAMES)}
PANELS: tuple[str, ...] = ("h1-k128", "np500-k128", "np500-table", "np500-table_perm")


@torch.inference_mode()
def _decode_ce_hyp(
    model: ForwardPhysicsV5,
    indexed: dict[str, torch.Tensor],
    full: dict[str, torch.Tensor],
    h_in: torch.Tensor,
    cond_base: torch.Tensor,
    pair_row: torch.Tensor,
    pair_spec: torch.Tensor,
    R: int,
    iv: torch.Tensor,
    ep: torch.Tensor,
    ei: torch.Tensor,
    dm: torch.Tensor,
    emz: torch.Tensor,
    n_edges: torch.Tensor,
    trans: torch.Tensor,
    w_safe: torch.Tensor,
    f_obs: torch.Tensor,
    peak_keep: torch.Tensor,
    denoise_on: bool,
    ce_eff: torch.Tensor,
    live: torch.Tensor,
    log_pi: torch.Tensor,
    has_ce: torch.Tensor,
    *,
    const_single_energy: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate ONE CE hypothesis reusing the cached trunk & matched edges -> `(bilateral_ll, spec_ll)`."""
    dev = h_in.device
    K = ce_eff.shape[1]
    with torch.autocast(dev.type, enabled=False):
        if const_single_energy:
            # All spectra share identical (ce_eff[0:1], has_ce[0:1]) — skip pair_spec gather!
            ge1, be1 = model.energy_cond(ce_eff[:1], has_ce[:1])  # (1, 1, dp)
            gk1 = (1.0 + torch.tanh(ge1[0, 0]))[None, :]
            bk1 = be1[0, 0][None, :]
        else:
            gamma_e, beta_e = model.energy_cond(ce_eff, has_ce)  # (S, K, dp)

    with torch.autocast(dev.type, dtype=torch.bfloat16):
        if const_single_energy:
            mod = h_in * gk1.to(h_in.dtype) + bk1.to(h_in.dtype)
            hk = F.gelu(model.item_hidden_pre(mod)) if model.cfg.energy_before_hidden else F.gelu(mod)
            with torch.autocast(dev.type, enabled=False):
                raw = model.item_out(hk.float())
                capped_all = LOGIT_CAP * torch.tanh(raw / LOGIT_CAP)
        else:
            per_k = [model._energy_capped(h_in, gamma_e[:, k], beta_e[:, k], pair_spec) for k in range(K)]
            capped_all = per_k[0] if K == 1 else torch.cat(per_k, dim=-1)

    with torch.autocast(dev.type, enabled=False):
        pooled = segment_lse_2d(capped_all.float(), pair_row, R, presorted=True, all_finite=True)
        row_logits_k = pooled.view(R, K, ITEMS).permute(1, 0, 2)
        t = model.noise_logits(
            indexed,
            cond_base,
            ce_eff=ce_eff,
            live=live,
            has_ce=has_ce,
            peak_valid=peak_keep if denoise_on else None,
        )
        log_p_det, item_valid = model.combine_energies_and_observe(
            row_logits_k,
            iv,
            full["row_mass"],
            full["spec_pmz"],
            full["row_spec"],
            full["domain_id"],
            live,
            log_pi,
            f_obs,
            presorted=True,
            trans=trans,
        )
        edge_out, *_ = _edge_op(
            log_p_det.contiguous(),
            t.contiguous(),
            iv,
            full["row_spec"],
            full["peak_spec"],
            w_safe.contiguous(),
            full["domain_id"],
            full["mode"],
            full["log_range"],
            ep,
            ei,
            dm,
            emz,
            model.obs.offset_ppm,
            model.obs.log_sigma_ppm,
            model.obs.log_sigma_abs,
            full["spec_valid"],
            None,
            True,
            False,
            False,
        )
        spec_ll = edge_out[:, 0]
        smooth_log_m, _ = model.censored_absence_score(
            log_p_det,
            item_valid,
            ei,
            n_edges,
            full["row_spec"],
            full["spec_valid"],
            presorted=True,
            e_peak=ep if denoise_on else None,
            peak_keep=peak_keep if denoise_on else None,
        )
        bilat_ll = spec_ll + model.cfg.absence_weight * smooth_log_m
    return bilat_ll, spec_ll


@torch.inference_mode()
def score_panel_grid(
    model: ForwardPhysicsV5,
    panel,
    sidecar,
    ehat_dom_scans: np.ndarray,
    ehat_blind_scans: np.ndarray,
    workers: int,
    device: torch.device,
    *,
    profile_tiles: int = 0,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Trunk-once GPU evaluation of all 10 CE hypotheses on one staged panel."""
    n_inst = len(panel.cell_index)
    M = len(HYP_NAMES)
    bilat_out = np.empty((n_inst, M), dtype=np.float32)
    spec_out = np.empty((n_inst, M), dtype=np.float32)

    denoise_on = model.cfg.denoise_mode.strip().lower() not in ("", "raw", "none", "off")
    ehat_dom_t = torch.from_numpy(ehat_dom_scans.astype(np.float32)).to(device)
    ehat_blind_t = torch.from_numpy(ehat_blind_scans.astype(np.float32)).to(device)

    aug_shapes = []
    statics = []
    peak_bufs = []
    for sh in panel.shapes:
        aug = replace(sh, peak_feats=N_PEAK_FEATURES)
        aug_shapes.append(aug)
        st = StaticBatch(sh, device)
        pb = scorer.PeakBuffer(sh, device)
        st.views["p_feat"] = pb.output
        statics.append(st)
        peak_bufs.append(pb)

    grid_vals = list(CE_GRID_DEFAULT)
    ev_t0 = torch.cuda.Event(enable_timing=True)
    ev_t1 = torch.cuda.Event(enable_timing=True)
    ev_t2 = torch.cuda.Event(enable_timing=True)
    ev_t3 = torch.cuda.Event(enable_timing=True)
    prof_trunk_ms: list[float] = []
    prof_native_ms: list[float] = []
    prof_grid6_ms: list[float] = []

    t_start = time.monotonic()
    e_ov_tot = 0
    h_ov_tot = 0

    for step, bucket, raw in replay_buffers(panel.steps, len(panel), workers):
        a, b = map(int, panel.inst_off[step : step + 2])
        n_b = b - a
        v_cpu = panel.shapes[bucket].views(raw)
        scans = scorer.physical_slots(v_cpu["i_spec"][:n_b].numpy(), panel.i_spec[a:b])
        counts = v_cpu["s_peaks"].numpy()
        statics[bucket].load(raw)
        peak_bufs[bucket].load(sidecar, scans, counts[: len(scans)])
        v = statics[bucket].views
        aug = aug_shapes[bucket]

        do_prof = profile_tiles > 0 and 10 <= step < (10 + profile_tiles)
        if do_prof:
            ev_t0.record()

        # --- TRUNK (ONCE PER TILE!) ---
        batch, matching = expand(v, aug)
        full = batch | matching
        indexed = {k: t.long() if k in INDEX_FIELDS else t for k, t in batch.items()}
        S = int(batch["spec_valid"].shape[0])
        R = int(indexed["row_spec"].shape[0])

        with torch.autocast(device.type, enabled=False):
            peak_keep = spec_denoise_keep_mask(
                full["peak_mz"],
                batch["peak_w"],
                batch["peak_spec"],
                full["spec_pmz"],
                full["spec_charge"],
                batch["spec_valid"],
                model.cfg.denoise_mode,
                presorted=True,
            )
            w_safe, f_obs = grass_safe_weights(
                batch["peak_w"],
                batch["peak_spec"],
                batch["spec_valid"],
                model.cfg.grass_tau,
                presorted=True,
                peak_keep=peak_keep if denoise_on else None,
            )
            iv, ep, ei, dm, emz, info = _compact_op(
                full["row_mass"],
                full["row_h"],
                full["row_o"],
                full["row_spec"],
                full["spec_charge"],
                full["spec_carrier_mass"],
                full["spec_carrier_h"],
                full["spec_pmz"],
                full["spec_valid"],
                full["peak_spec"],
                full["peak_mz"],
                aug.edges,
                panel.hits,
                None,
                None,
            )
            trans = model.obs.transmission(
                full["row_mass"], full["spec_pmz"], full["row_spec"], full["domain_id"], presorted=True
            )
            cond_base = model.base_cond(indexed["adduct_id"], indexed["mode"], indexed["precursor_mz"])
            gamma_base, beta_base = model.film(cond_base).chunk(2, dim=-1)

        with torch.autocast(device.type, dtype=torch.bfloat16):
            frag, glob = model.fragment_states(indexed)
            projected = model.frag_proj(frag)
            if model.cfg.frag_layers:
                projected = model.fragment_context(projected, indexed, glob)
            row_spec = indexed["row_spec"]
            pair_row = indexed["pair_row"]
            pair_spec = row_spec[pair_row]
            pair_x = projected[indexed["pair_frag"]]
            h_pair = pair_x * (1.0 + torch.tanh(gamma_base[pair_spec]).to(pair_x.dtype)) + beta_base[pair_spec].to(pair_x.dtype)
            h_in = h_pair if model.cfg.energy_before_hidden else model.item_hidden_pre(h_pair)

        if do_prof:
            ev_t1.record()

        # Prepare per-tile hypothesis outputs (S, M)
        b_tile = torch.empty((S, M), dtype=torch.float32, device=device)
        s_tile = torch.empty((S, M), dtype=torch.float32, device=device)

        # 0. native (exact stored CE + built-in LatentCEEstimator where NaN)
        with torch.autocast(device.type, enabled=False):
            ce_eff0, live0, lp0, has0 = model.obs.calibrate_ce(
                indexed["ce"], indexed["precursor_mz"], indexed["domain_id"]
            )
            ce_eff0, lp0, _ = model.apply_latent_ce(
                ce_eff0, lp0, has0, indexed["domain_id"], full["peak_mz"], w_safe, peak_keep,
                batch["peak_spec"], full["spec_pmz"], full["spec_charge"], batch["spec_valid"],
                ce_true=None, presorted=True,
            )
        bl0, sl0 = _decode_ce_hyp(
            model, indexed, full, h_in, cond_base, pair_row, pair_spec, R,
            iv, ep, ei, dm, emz, info[0], trans, w_safe, f_obs, peak_keep, denoise_on,
            ce_eff0, live0, lp0, has0,
        )
        b_tile[:, 0] = bl0
        s_tile[:, 0] = sl0

        if do_prof:
            ev_t2.record()

        # 2..7. Discrete CE_eff grid G = [10, 20, 30, 40, 55, 75] eV with has_ce = 1.0, K_E = 1!
        live_1 = torch.ones((S, 1), dtype=torch.bool, device=device)
        lp_1 = torch.zeros((S, 1), dtype=torch.float32, device=device)
        has_1 = torch.ones((S,), dtype=torch.float32, device=device)
        for g_i, g_val in enumerate(grid_vals):
            ce_g = torch.full((S, 1), float(g_val), dtype=torch.float32, device=device)
            bl_g, sl_g = _decode_ce_hyp(
                model, indexed, full, h_in, cond_base, pair_row, pair_spec, R,
                iv, ep, ei, dm, emz, info[0], trans, w_safe, f_obs, peak_keep, denoise_on,
                ce_g, live_1, lp_1, has_1, const_single_energy=True,
            )
            b_tile[:, 2 + g_i] = bl_g
            s_tile[:, 2 + g_i] = sl_g

        if do_prof:
            ev_t3.record()
            torch.cuda.synchronize()
            prof_trunk_ms.append(ev_t0.elapsed_time(ev_t1))
            prof_native_ms.append(ev_t1.elapsed_time(ev_t2))
            prof_grid6_ms.append(ev_t2.elapsed_time(ev_t3))

        # 1. native_nan (all CEs forced to NaN -> exact Zero-CE counterfactual!)
        if bool((has0[:n_b] > 0.5).any().item()):
            with torch.autocast(device.type, enabled=False):
                nan_ce = torch.full_like(indexed["ce"], float("nan"))
                ce_n, live_n, lp_n, has_n = model.obs.calibrate_ce(
                    nan_ce, indexed["precursor_mz"], indexed["domain_id"]
                )
                ce_n, lp_n, _ = model.apply_latent_ce(
                    ce_n, lp_n, has_n, indexed["domain_id"], full["peak_mz"], w_safe, peak_keep,
                    batch["peak_spec"], full["spec_pmz"], full["spec_charge"], batch["spec_valid"],
                    ce_true=None, presorted=True,
                )
            bl_n, sl_n = _decode_ce_hyp(
                model, indexed, full, h_in, cond_base, pair_row, pair_spec, R,
                iv, ep, ei, dm, emz, info[0], trans, w_safe, f_obs, peak_keep, denoise_on,
                ce_n, live_n, lp_n, has_n,
            )
            b_tile[:, 1] = bl_n
            s_tile[:, 1] = sl_n
        else:
            b_tile[:, 1] = bl0
            s_tile[:, 1] = sl0

        # 8 & 9. Part B spectrum-only e_hat plug-in (has_ce = 1.0, K_E = 1)
        inst_sids_t = torch.from_numpy(panel.i_spec[a:b].astype(np.int64)).to(device, non_blocking=True)
        for col_i, e_tbl in ((8, ehat_dom_t), (9, ehat_blind_t)):
            ce_p = torch.full((S, 1), 30.0, dtype=torch.float32, device=device)
            ce_p[:n_b, 0] = e_tbl[inst_sids_t]
            bl_p, sl_p = _decode_ce_hyp(
                model, indexed, full, h_in, cond_base, pair_row, pair_spec, R,
                iv, ep, ei, dm, emz, info[0], trans, w_safe, f_obs, peak_keep, denoise_on,
                ce_p, live_1, lp_1, has_1, const_single_energy=False,
            )
            b_tile[:, col_i] = bl_p
            s_tile[:, col_i] = sl_p

        bilat_out[a:b] = b_tile[:n_b].cpu().numpy()
        spec_out[a:b] = s_tile[:n_b].cpu().numpy()
        e_ov_tot += int(info[1].item())
        h_ov_tot += int(info[2].item())
        if (step + 1) % 300 == 0:
            print(f"[{panel.panel}] {step + 1}/{len(panel)} tiles ({time.monotonic() - t_start:.1f}s)", flush=True)

    wall_s = time.monotonic() - t_start
    if e_ov_tot or h_ov_tot:
        raise RuntimeError(f"{panel.panel}: matching overflow edges={e_ov_tot}, hits={h_ov_tot}")
    if not np.isfinite(bilat_out).all() or not np.isfinite(spec_out).all():
        raise RuntimeError(f"{panel.panel}: nonfinite score detected")

    stats = {
        "panel": panel.panel,
        "tiles": len(panel),
        "instances": n_inst,
        "wall_s": round(wall_s, 2),
        "peak_vram_gib": round(torch.cuda.max_memory_reserved(device) / 2**30, 3),
    }
    if prof_trunk_ms:
        tm = float(np.median(prof_trunk_ms))
        nm = float(np.median(prof_native_ms))
        gm = float(np.median(prof_grid6_ms))
        stats["profile_ms"] = {
            "n_tiles": len(prof_trunk_ms),
            "trunk_p50_ms": round(tm, 3),
            "native_3node_p50_ms": round(nm, 3),
            "grid6_readout_p50_ms": round(gm, 3),
            "native_total_p50_ms": round(tm + nm, 3),
            "grid6_total_p50_ms": round(tm + gm, 3),
            "overhead_grid6_vs_native": round((tm + gm) / max(tm + nm, 1e-6), 4),
            "overhead_grid6_plus_native_vs_native": round((tm + nm + gm) / max(tm + nm, 1e-6), 4),
        }
    return bilat_out, spec_out, stats


def compute_policies_for_panel(
    bilat: np.ndarray,
    spec: np.ndarray,
    rows: pl.DataFrame,
    cells: np.ndarray,
    i_spec: np.ndarray,
    sp,
    pred_dom: dict[str, np.ndarray],
    pred_blind: dict[str, np.ndarray],
    *,
    force_zero_ce: bool = False,
) -> tuple[dict[str, np.ndarray], dict]:
    """Compute all candidate-permutation-invariant latent-CE policies + oracle CE recovery diagnostics."""
    n_rows = rows.height
    groups = _bag_groups(rows, cells, i_spec)

    # Precompute N_eff(s) = 1 / sum(w^2) per scan (candidate-blind)
    used_scans = np.unique(i_spec)
    n_eff_map: dict[int, float] = {}
    for sid in used_scans:
        a, b = int(sp.off[sid]), int(sp.off[sid + 1])
        pw = sp.w[a:b].astype(np.float64)
        den = float(np.sum(pw * pw))
        n_eff_map[int(sid)] = float(np.clip(1.0 / den if den > 0 else 4.0, 2.0, 24.0))

    grid_cols = np.array([HYP_IDX[f"g{int(g)}"] for g in CE_GRID_DEFAULT], dtype=np.int64)  # (6,)
    grid7_cols = np.array([HYP_IDX["native_nan"], *grid_cols], dtype=np.int64)  # (7,) native_nan + 6 grid!
    grid_vals = np.array(CE_GRID_DEFAULT, dtype=np.float64)

    policy_names = (
        "stock",  # native (or native_nan if force_zero_ce)
        "native_true_ce",
        "native_nan",
        "ehat_dom_plug",
        "ehat_blind_plug",
        "blend50_nan_ehat_dom",
        "blend50_nan_ehat_blind",
        # Fixed single-energy sanity checks
        "fixed_g20",
        "fixed_g30",
        "fixed_g40",
        # Strictly query-shared per-scan posterior (uniform shortlist pi=1/K, 6 grid points)
        "qsh6_unif_b4",
        "qsh6_unif_b8",
        "qsh6_unif_neff",
        "qsh6_prior_b4",
        "qsh6_prior_b8",
        "qsh6_prior_neff",
        "qsh6_prior_map_b8",
        "qsh6_prior_spec_ll_b8",
        # Iterative EM (query-shared, cand_temp=1.0, 3 iters)
        "em6_unif_b8",
        "em6_prior_b8",
        "em6_prior_neff",
        # 7-hypothesis {native_nan (stepped/quad), g10..g75}: handles single AND stepped Zero-CE!
        "qsh7_unif_b4",
        "qsh7_unif_b8",
        "qsh7_prior_b4",
        "qsh7_prior_b8",
        "qsh7_prior_neff",
        "em7_prior_b8",
        "em7_prior_neff",
        # Soft blend of native_nan + qsh6_prior_b8 (testing complementarity of peak-mix vs scan-coherent!)
        "blend50_nan_qsh6_prior_b8",
        # Per-scan exact Bayesian marginalization LSE weighted by p(e|S_s) (check SwapGuard!)
        "lse6_unif_b1",
        "lse6_prior_b1",
        "lse6_prior_b4",
        "lse7_prior_b4",
    )
    methods = {k: np.full(n_rows, np.nan, dtype=np.float64) for k in policy_names}

    # Direct summed columns
    def _sum_col(col_idx: int) -> np.ndarray:
        return np.bincount(cells, weights=bilat[:, col_idx].astype(np.float64), minlength=n_rows)

    methods["native_true_ce"] = _sum_col(HYP_IDX["native"])
    methods["native_nan"] = _sum_col(HYP_IDX["native_nan"])
    methods["stock"] = methods["native_nan"].copy() if force_zero_ce else methods["native_true_ce"].copy()
    methods["fixed_g20"] = _sum_col(HYP_IDX["g20"])
    methods["fixed_g30"] = _sum_col(HYP_IDX["g30"])
    methods["fixed_g40"] = _sum_col(HYP_IDX["g40"])

    # For policies applied ONLY to missing-CE scans (or all scans if force_zero_ce=True),
    # keep native_true_ce untouched on scans that ALREADY have CE!
    lpg_dom = pred_dom["log_p_grid"].astype(np.float64)  # (N_sp, 6)

    # Track per-scan inferred E_q[e] on each unique scan (for oracle CE recovery check!)
    scan_e_unif_b8: dict[int, float] = {}
    scan_e_prior_b8: dict[int, float] = {}
    scan_e_em_b8: dict[int, float] = {}
    scan_e_em_unif_b8: dict[int, float] = {}
    scan_p_native7: dict[int, float] = {}

    for _bid, u_c, u_s, mat in groups:
        K, S = mat.shape
        if force_zero_ce:
            is_missing = np.ones(S, dtype=bool)
        else:
            nce_s = (np.isfinite(sp.ce[u_s]) & (sp.ce[u_s] > 0.0)).sum(axis=1)
            is_missing = nce_s == 0

        native_ks = bilat[mat, HYP_IDX["native"]].astype(np.float64)  # (K, S)
        nan_ks = bilat[mat, HYP_IDX["native_nan"]].astype(np.float64)  # (K, S)
        ehat_d_ks = bilat[mat, HYP_IDX["ehat_dom"]].astype(np.float64)
        ehat_b_ks = bilat[mat, HYP_IDX["ehat_blind"]].astype(np.float64)

        def _apply_only_missing(cand_ks: np.ndarray) -> np.ndarray:
            used = np.where(is_missing[None, :], cand_ks, native_ks)
            return np.sum(used, axis=1)

        methods["ehat_dom_plug"][u_c] = _apply_only_missing(ehat_d_ks)
        methods["ehat_blind_plug"][u_c] = _apply_only_missing(ehat_b_ks)
        methods["blend50_nan_ehat_dom"][u_c] = _apply_only_missing(0.5 * nan_ks + 0.5 * ehat_d_ks)
        methods["blend50_nan_ehat_blind"][u_c] = _apply_only_missing(0.5 * nan_ks + 0.5 * ehat_b_ks)

        if not is_missing.any():
            base_k = np.sum(native_ks, axis=1)
            for name in policy_names:
                if np.isnan(methods[name][u_c[0]]):
                    methods[name][u_c] = base_k
            continue

        # Slice strictly the missing-CE scans for latent-CE inference; add exact native_ks for known-CE scans
        m_idx = np.flatnonzero(is_missing)
        known_sum = np.sum(native_ks[:, ~is_missing], axis=1) if (~is_missing).any() else np.zeros(K, dtype=np.float64)
        mat_m = mat[:, m_idx]  # (K, S_m)
        sids_m = u_s[m_idx]

        L6 = bilat[mat_m[:, :, None], grid_cols[None, None, :]].astype(np.float64)  # (K, S_m, 6)
        L6_spec = spec[mat_m[:, :, None], grid_cols[None, None, :]].astype(np.float64)
        L7 = bilat[mat_m[:, :, None], grid7_cols[None, None, :]].astype(np.float64)  # (K, S_m, 7)

        lp6 = lpg_dom[sids_m]  # (S_m, 6)
        # 7-hyp prior: 0.30 prior mass on native_nan (stepped/quad), 0.70 distributed by p_grid(e|S_s)
        p6 = np.exp(lp6 - np.max(lp6, axis=-1, keepdims=True))
        p6 /= np.sum(p6, axis=-1, keepdims=True)
        p7 = np.concatenate([np.full((len(sids_m), 1), 0.30), 0.70 * p6], axis=1)
        lp7 = np.log(np.maximum(p7, 1e-12))

        neff_m = np.array([n_eff_map[int(s)] for s in sids_m], dtype=np.float64)  # (S_m,)

        # 6-grid query-shared posteriors
        sc, _ = infer_query_shared_ce_bag(L6, beta=4.0)
        methods["qsh6_unif_b4"][u_c] = known_sum + sc
        sc, q_u8 = infer_query_shared_ce_bag(L6, beta=8.0)
        methods["qsh6_unif_b8"][u_c] = known_sum + sc
        sc, _ = infer_query_shared_ce_bag(L6, beta=neff_m)
        methods["qsh6_unif_neff"][u_c] = known_sum + sc

        sc, _ = infer_query_shared_ce_bag(L6, log_prior_se=lp6, beta=4.0)
        methods["qsh6_prior_b4"][u_c] = known_sum + sc
        sc_qp8, q_p8 = infer_query_shared_ce_bag(L6, log_prior_se=lp6, beta=8.0)
        methods["qsh6_prior_b8"][u_c] = known_sum + sc_qp8
        sc, _ = infer_query_shared_ce_bag(L6, log_prior_se=lp6, beta=neff_m)
        methods["qsh6_prior_neff"][u_c] = known_sum + sc
        sc, _ = infer_query_shared_ce_bag(L6, log_prior_se=lp6, beta=8.0, score_mode="map")
        methods["qsh6_prior_map_b8"][u_c] = known_sum + sc
        sc, _ = infer_query_shared_ce_bag(L6_spec, log_prior_se=lp6, beta=8.0, L_score_kse=L6)
        methods["qsh6_prior_spec_ll_b8"][u_c] = known_sum + sc

        # Iterative EM (6-grid)
        sc, q_eu8 = infer_query_shared_ce_bag(L6, beta=8.0, cand_temp=1.0, n_iters=3)
        methods["em6_unif_b8"][u_c] = known_sum + sc
        sc, q_ep8 = infer_query_shared_ce_bag(L6, log_prior_se=lp6, beta=8.0, cand_temp=1.0, n_iters=3)
        methods["em6_prior_b8"][u_c] = known_sum + sc
        sc, _ = infer_query_shared_ce_bag(L6, log_prior_se=lp6, beta=neff_m, cand_temp=1.0, n_iters=3)
        methods["em6_prior_neff"][u_c] = known_sum + sc

        # 7-hypothesis (native_nan + 6 grid)
        sc, _ = infer_query_shared_ce_bag(L7, beta=4.0)
        methods["qsh7_unif_b4"][u_c] = known_sum + sc
        sc, _ = infer_query_shared_ce_bag(L7, beta=8.0)
        methods["qsh7_unif_b8"][u_c] = known_sum + sc
        sc, _ = infer_query_shared_ce_bag(L7, log_prior_se=lp7, beta=4.0)
        methods["qsh7_prior_b4"][u_c] = known_sum + sc
        sc, q_7p8 = infer_query_shared_ce_bag(L7, log_prior_se=lp7, beta=8.0)
        methods["qsh7_prior_b8"][u_c] = known_sum + sc
        sc, _ = infer_query_shared_ce_bag(L7, log_prior_se=lp7, beta=neff_m)
        methods["qsh7_prior_neff"][u_c] = known_sum + sc
        sc, _ = infer_query_shared_ce_bag(L7, log_prior_se=lp7, beta=8.0, cand_temp=1.0, n_iters=3)
        methods["em7_prior_b8"][u_c] = known_sum + sc
        sc, _ = infer_query_shared_ce_bag(L7, log_prior_se=lp7, beta=neff_m, cand_temp=1.0, n_iters=3)
        methods["em7_prior_neff"][u_c] = known_sum + sc

        # Soft 50/50 blend of native_nan + qsh6_prior_b8
        methods["blend50_nan_qsh6_prior_b8"][u_c] = known_sum + 0.5 * np.sum(nan_ks[:, m_idx], axis=1) + 0.5 * sc_qp8

        # Per-scan Bayesian marginalization LSE
        methods["lse6_unif_b1"][u_c] = known_sum + marginalize_ce_bag_lse(L6, beta=1.0)
        methods["lse6_prior_b1"][u_c] = known_sum + marginalize_ce_bag_lse(L6, log_prior_se=lp6, beta=1.0)
        methods["lse6_prior_b4"][u_c] = known_sum + marginalize_ce_bag_lse(L6, log_prior_se=lp6, beta=4.0)
        methods["lse7_prior_b4"][u_c] = known_sum + marginalize_ce_bag_lse(L7, log_prior_se=lp7, beta=4.0)

        # Record per-scan inferred CE expectation for oracle diagnostics
        for j_m, sid in enumerate(sids_m.tolist()):
            scan_e_unif_b8[sid] = float(q_u8[j_m] @ grid_vals)
            scan_e_prior_b8[sid] = float(q_p8[j_m] @ grid_vals)
            scan_e_em_b8[sid] = float(q_ep8[j_m] @ grid_vals)
            scan_e_em_unif_b8[sid] = float(q_eu8[j_m] @ grid_vals)
            scan_p_native7[sid] = float(q_7p8[j_m, 0])

    diag = {
        "scan_e_unif_b8": scan_e_unif_b8,
        "scan_e_prior_b8": scan_e_prior_b8,
        "scan_e_em_b8": scan_e_em_b8,
        "scan_e_em_unif_b8": scan_e_em_unif_b8,
        "scan_p_native7": scan_p_native7,
    }
    return methods, diag


def main() -> None:
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("/home/marvin/Documents/repositories/casmi/data"))
    ap.add_argument(
        "--fwd-ckpt",
        type=Path,
        default=Path("/home/marvin/Documents/repositories/casmi/runs/forward/v5_10x_zeroce/ema_fixed.pt"),
    )
    ap.add_argument(
        "--ce-est-dir",
        type=Path,
        default=Path("/home/marvin/Documents/repositories/casmi/data/tmp/latent_ce_zeroce_20261203/ce_estimator"),
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=Path("/home/marvin/Documents/repositories/casmi/data/tmp/latent_ce_zeroce_20261203/part_a"),
    )
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--skip-gpu", action="store_true", help="Reuse cached .npy arrays in --out for CPU analysis")
    args = ap.parse_args()

    t0 = time.monotonic()
    args.out.mkdir(parents=True, exist_ok=True)
    workers = compile_cache.pool_size(args.workers)
    use_expandable_segments()
    torch.set_float32_matmul_precision("high")

    inputs = native_report.Inputs()
    _, lanes, peaks, _ = fit_eval.registered_inputs(args.data, inputs)
    stages = {lane.name: lane for lane in lanes}
    v7_ckpt = receipt.file_digest(inputs.bind(args.data.resolve().parent / native_report.V7_CKPT, native_report.V7_SHA))

    st_ckpt = torch.load(args.fwd_ckpt, map_location="cpu", weights_only=False)
    mcfg = PhysicsV5Config(**st_ckpt["config"]["model"])

    gpu_stats: dict[str, dict] = {}
    with usage.Scope() as scope:
        if not args.skip_gpu:
            device = torch.device("cuda")
            model = ForwardPhysicsV5(mcfg).to(device).eval()
            model.load_state_dict(st_ckpt["weights"], strict=True)
            for pname in PANELS:
                torch.cuda.reset_peak_memory_stats(device)
                stage_path = stages[pname]
                panel = open_staged_ro(stage_path)
                sidecar = open_sidecar_ro(peaks[pname], packed_eval_path(stage_path))
                p_dom = dict(np.load(args.ce_est_dir / f"pred_histgbr_dom_aware_{pname}.npz"))
                p_bl = dict(np.load(args.ce_est_dir / f"pred_histgbr_dom_blind_{pname}.npz"))
                bilat, spec, st_p = score_panel_grid(
                    model,
                    panel,
                    sidecar,
                    p_dom["ce_eff_mu"],
                    p_bl["ce_eff_mu"],
                    workers,
                    device,
                    profile_tiles=100 if pname == "h1-k128" else 0,
                )
                np.save(args.out / f"{pname}_bilat.npy", bilat)
                np.save(args.out / f"{pname}_spec.npy", spec)
                gpu_stats[pname] = st_p
                print(f"[DONE {pname}] {json.dumps(st_p)}", flush=True)
                del panel, sidecar, bilat, spec
                torch.cuda.empty_cache()
            del model
            torch.cuda.empty_cache()
            (args.out / "gpu_stats.json").write_text(json.dumps(gpu_stats, indent=2))
        elif (args.out / "gpu_stats.json").is_file():
            gpu_stats = json.loads((args.out / "gpu_stats.json").read_text())

        # --- CPU EVALUATION & BOOTSTRAP ANALYSIS ---
        # Load obs on CPU for oracle calibrated CE_eff target check
        obs_model = ForwardPhysicsV5(mcfg).eval()
        obs_model.load_state_dict(st_ckpt["weights"], strict=True)
        obs = obs_model.obs

        report: dict = {"gpu_stats": gpu_stats, "parity": {}, "oracle_ce_recovery": {}, "panels": {}}

        # 1. H1-K128 (154q, 100% Zero-CE Orbitrap)
        h1_panel = open_staged_ro(stages["h1-k128"])
        h1_b = np.load(args.out / "h1-k128_bilat.npy", mmap_mode="r")
        h1_s = np.load(args.out / "h1-k128_spec.npy", mmap_mode="r")
        h1_pd = dict(np.load(args.ce_est_dir / "pred_histgbr_dom_aware_h1-k128.npz"))
        h1_pb = dict(np.load(args.ce_est_dir / "pred_histgbr_dom_blind_h1-k128.npz"))
        h1_methods, h1_diag = compute_policies_for_panel(
            h1_b, h1_s, h1_panel.rows, h1_panel.cell_index, h1_panel.i_spec, h1_panel.spectra,
            h1_pd, h1_pb, force_zero_ce=False,
        )
        # Check parity with archived Forward-v5 static scores
        arch_h1_p = args.data / "tmp/forward_v5_10x_zeroce_20261203/eval/static_scores/h1-k128.parquet"
        if arch_h1_p.is_file():
            arch_h1 = pl.read_parquet(arch_h1_p)
            d_h1 = np.abs(h1_methods["stock"] - arch_h1["bilateral_ll"].to_numpy())
            report["parity"]["h1-k128"] = {"max_abs": round(float(d_h1.max()), 6), "mean_abs": round(float(d_h1.mean()), 6)}

        arch_df = h1_panel.rows.select("panel", "bag_id", "qid", "row", "ik14").with_columns(
            pl.Series(native_report.LL, h1_methods["stock"]),
            pl.Series("scan_count", np.bincount(h1_panel.cell_index, minlength=h1_panel.rows.height).astype(np.uint32)),
        )
        h1_bags, h1_rows_base = native_report.native_panel(args.data, "h1-k128", arch_df, inputs, v7_ckpt)
        _, h1_sum = _eval_rr_table(h1_bags, h1_rows_base, h1_methods, h1_panel.rows)
        report["panels"]["h1-k128"] = {
            "overall": h1_sum,
            "mean_p_native7": round(float(np.mean(list(h1_diag["scan_p_native7"].values()))), 4),
            "inferred_ce_quantiles_em_b8": np.quantile(list(h1_diag["scan_e_em_b8"].values()), [0.1, 0.25, 0.5, 0.75, 0.9]).round(1).tolist(),
        }

        # 2. NP500-K128: BOTH native (320 Zero-CE + 180 true-CE) AND full-ZeroCE counterfactual (all 500 masked!)
        np_panel = open_staged_ro(stages["np500-k128"])
        np_b = np.load(args.out / "np500-k128_bilat.npy", mmap_mode="r")
        np_s = np.load(args.out / "np500-k128_spec.npy", mmap_mode="r")
        np_pd = dict(np.load(args.ce_est_dir / "pred_histgbr_dom_aware_np500-k128.npz"))
        np_pb = dict(np.load(args.ce_est_dir / "pred_histgbr_dom_blind_np500-k128.npz"))
        np_methods_nat, _ = compute_policies_for_panel(
            np_b, np_s, np_panel.rows, np_panel.cell_index, np_panel.i_spec, np_panel.spectra,
            np_pd, np_pb, force_zero_ce=False,
        )
        np_methods_zce, np_diag_zce = compute_policies_for_panel(
            np_b, np_s, np_panel.rows, np_panel.cell_index, np_panel.i_spec, np_panel.spectra,
            np_pd, np_pb, force_zero_ce=True,
        )
        arch_np_p = args.data / "tmp/forward_v5_10x_zeroce_20261203/eval/static_scores/np500-k128.parquet"
        if arch_np_p.is_file():
            arch_np = pl.read_parquet(arch_np_p)
            d_np = np.abs(np_methods_nat["stock"] - arch_np["bilateral_ll"].to_numpy())
            report["parity"]["np500-k128"] = {"max_abs": round(float(d_np.max()), 6), "mean_abs": round(float(d_np.mean()), 6)}

        # Oracle CE recovery check on 2,119 CE-present scans of NP500!
        sp_np = np_panel.spectra
        u_np = np.unique(np_panel.i_spec)
        ce_np = sp_np.ce[u_np]
        fin_np = np.isfinite(ce_np) & (ce_np > 0.0)
        nce_np = fin_np.sum(axis=1)
        with torch.no_grad():
            c_cal, _, lp_t, _ = obs.calibrate_ce(
                torch.from_numpy(ce_np.astype(np.float32)),
                torch.from_numpy(sp_np.precursor_mz[u_np].astype(np.float32)),
                torch.from_numpy(sp_np.domain_id[u_np].astype(np.int64)),
            )
            pi_t = torch.where(torch.isfinite(lp_t), torch.exp(lp_t.clamp(max=0.0)), torch.zeros_like(lp_t))
            y_eff_true = (pi_t * c_cal).sum(dim=-1).numpy()

        def _ce_rec(pred_map: dict[int, float] | np.ndarray, mask: np.ndarray) -> dict:
            if isinstance(pred_map, dict):
                yp = np.array([pred_map[int(s)] for s in u_np[mask]], dtype=np.float64)
            else:
                yp = pred_map[u_np[mask]].astype(np.float64)
            yt = y_eff_true[mask].astype(np.float64)
            err = yp - yt
            return {
                "n": int(len(yt)),
                "mae": round(float(np.abs(err).mean()), 3),
                "rmse": round(float(np.sqrt((err * err).mean())), 3),
                "rho": round(float(spearmanr(yp, yt).statistic), 4),
            }

        m_ce_all = nce_np > 0
        m_ce_single = nce_np == 1
        m_ce_qtof = m_ce_all & (sp_np.domain_id[u_np] == DOMAINS.index("qtof"))
        m_ce_tt = m_ce_all & (sp_np.domain_id[u_np] == DOMAINS.index("timstof"))
        for sl_name, sl_m in (("all_ce", m_ce_all), ("single_ce", m_ce_single), ("qtof_ce", m_ce_qtof), ("timstof_ce", m_ce_tt)):
            report["oracle_ce_recovery"][sl_name] = {
                "spec_only_mlp_dom": _ce_rec(np_pd["ce_eff_mu"], sl_m),
                "spec_only_mlp_blind": _ce_rec(np_pb["ce_eff_mu"], sl_m),
                "shortlist_qsh6_unif_b8": _ce_rec(np_diag_zce["scan_e_unif_b8"], sl_m),
                "shortlist_qsh6_prior_b8": _ce_rec(np_diag_zce["scan_e_prior_b8"], sl_m),
                "shortlist_em6_unif_b8": _ce_rec(np_diag_zce["scan_e_em_unif_b8"], sl_m),
                "shortlist_em6_prior_b8": _ce_rec(np_diag_zce["scan_e_em_b8"], sl_m),
            }

        # Evaluate NP500-K128 MRR@25 across overall & strata (both native and full-ZeroCE counterfactual!)
        arch_np_df = np_panel.rows.select("panel", "bag_id", "qid", "row", "ik14").with_columns(
            pl.Series(native_report.LL, np_methods_nat["stock"]),
            pl.Series("scan_count", np.bincount(np_panel.cell_index, minlength=np_panel.rows.height).astype(np.uint32)),
        )
        np_bags, np_rows_base = native_report.native_panel(args.data, "np500-k128", arch_np_df, inputs, v7_ckpt)

        def _eval_np_strata(methods_dict: dict[str, np.ndarray]) -> dict:
            rr_df, overall_sum = _eval_rr_table(np_bags, np_rows_base, methods_dict, np_panel.rows)
            meta = []
            for bid, sp_list in rr_df.select("bag_id", "spectra").iter_rows():
                nc = [(np.isfinite(sp_np.ce[s]) & (sp_np.ce[s] > 0.0)).sum() for s in sp_list]
                if all(x == 0 for x in nc):
                    cat = "all_nan"
                elif any(x == 0 for x in nc):
                    cat = "mixed"
                elif any(x >= 2 for x in nc):
                    cat = "stepped"
                else:
                    cat = "single"
                meta.append((bid, cat, DOMAINS[int(sp_np.domain_id[sp_list[0]])]))
            rr_df = rr_df.join(pl.DataFrame(meta, schema=["bag_id", "ce_cat", "dom_cat"], orient="row"), on="bag_id")
            strata = {}
            for sname, cond in (
                ("zeroce_320", pl.col("ce_cat") == "all_nan"),
                ("ce_present_180", pl.col("ce_cat") != "all_nan"),
                ("single_80", pl.col("ce_cat") == "single"),
                ("stepped_60", pl.col("ce_cat") == "stepped"),
                ("mixed_40", pl.col("ce_cat") == "mixed"),
                ("qtof", pl.col("dom_cat") == "qtof"),
                ("timstof", pl.col("dom_cat") == "timstof"),
            ):
                sub = rr_df.filter(cond)
                if sub.height == 0:
                    continue
                fam = sub["family"].to_numpy()
                st_a = sub["stock"].to_numpy()
                strata[sname] = {
                    "queries": int(sub.height),
                    "methods": {
                        arm: {
                            "mrr25": round(float(sub[arm].to_numpy().mean()), 5),
                            "vs_stock": paired(sub[arm].to_numpy() - st_a, fam, draws=5000) if arm != "stock" else {"delta": 0.0, "ci95": [0.0, 0.0]},
                        }
                        for arm in methods_dict
                    },
                }
            return {"overall": overall_sum, "strata": strata}

        report["panels"]["np500-k128_native"] = _eval_np_strata(np_methods_nat)
        report["panels"]["np500-k128_all_masked_zeroce"] = _eval_np_strata(np_methods_zce)

        # 3. Official SwapGuard NP500-K64 (both normal & all-masked-ZeroCE!)
        sg_r = open_staged_ro(stages["np500-table"])
        sg_p = open_staged_ro(stages["np500-table_perm"])
        sgr_b = np.load(args.out / "np500-table_bilat.npy", mmap_mode="r")
        sgr_s = np.load(args.out / "np500-table_spec.npy", mmap_mode="r")
        sgp_b = np.load(args.out / "np500-table_perm_bilat.npy", mmap_mode="r")
        sgp_s = np.load(args.out / "np500-table_perm_spec.npy", mmap_mode="r")
        sgr_pd = dict(np.load(args.ce_est_dir / "pred_histgbr_dom_aware_np500-table.npz"))
        sgr_pb = dict(np.load(args.ce_est_dir / "pred_histgbr_dom_blind_np500-table.npz"))
        sgp_pd = dict(np.load(args.ce_est_dir / "pred_histgbr_dom_aware_np500-table_perm.npz"))
        sgp_pb = dict(np.load(args.ce_est_dir / "pred_histgbr_dom_blind_np500-table_perm.npz"))

        for mode_label, f_zce in (("swapguard_k64_native", False), ("swapguard_k64_zeroce", True)):
            rm, _ = compute_policies_for_panel(
                sgr_b, sgr_s, sg_r.rows, sg_r.cell_index, sg_r.i_spec, sg_r.spectra, sgr_pd, sgr_pb, force_zero_ce=f_zce
            )
            pm, _ = compute_policies_for_panel(
                sgp_b, sgp_s, sg_p.rows, sg_p.cell_index, sg_p.i_spec, sg_p.spectra, sgp_pd, sgp_pb, force_zero_ce=f_zce
            )
            report["panels"][mode_label] = _eval_swapguard(args.data, sg_r.rows, sg_p.rows, rm, pm, inputs)

    report["total_wall_s"] = round(time.monotonic() - t0, 2)
    report["usage"] = scope.report()
    out_p = args.out / "part_a_report.json"
    out_p.write_text(json.dumps(report, indent=2))
    print(f"\nSaved Part A report to {out_p} (total {report['total_wall_s']}s)", flush=True)

    # Compact headline printout
    print("\n=== PARITY vs ARCHIVED FORWARD-V5 ===", report["parity"])
    print("\n=== ORACLE CE RECOVERY (NP500 CE-present, calibrated CE_eff) ===")
    for sl, d in report["oracle_ce_recovery"].items():
        print(f"  {sl}: " + " | ".join(f"{k}=MAE {v['mae']:.2f}/rho {v['rho']:.4f}" for k, v in d.items()))
    print("\n=== HEADLINE MRR@25 ===")
    key_arms = (
        "stock", "native_true_ce", "native_nan", "ehat_dom_plug", "blend50_nan_ehat_dom",
        "qsh6_unif_b4", "qsh6_unif_b8", "qsh6_prior_b4", "qsh6_prior_b8", "qsh6_prior_neff",
        "em6_unif_b8", "em6_prior_b8", "qsh7_prior_b8", "em7_prior_b8",
        "blend50_nan_qsh6_prior_b8", "lse6_prior_b1", "lse6_prior_b4",
    )
    print(f"{'arm':28s} | {'H1(154)':>9s} | {'NP500-Z320':>10s} | {'NP-CE180(z)':>11s} | {'NP-Sng80(z)':>11s} | {'SG-ZCE r/p/rho':>22s}")
    for arm in key_arms:
        h1v = report["panels"]["h1-k128"]["overall"][arm]["mrr25"]
        z320 = report["panels"]["np500-k128_native"]["strata"]["zeroce_320"]["methods"][arm]["mrr25"]
        ce180 = report["panels"]["np500-k128_all_masked_zeroce"]["strata"]["ce_present_180"]["methods"][arm]["mrr25"]
        s80 = report["panels"]["np500-k128_all_masked_zeroce"]["strata"]["single_80"]["methods"][arm]["mrr25"]
        sg = report["panels"]["swapguard_k64_zeroce"][arm]
        sg_str = f"{sg['right_mrr']:.4f}/{sg['perm_mrr']:.4f}/{sg['median_rho']:.3f}{'*' if not sg['pass_all'] else ''}"
        print(f"{arm:28s} | {h1v:9.5f} | {z320:10.5f} | {ce180:11.5f} | {s80:11.5f} | {sg_str:>22s}")


if __name__ == "__main__":
    main()
