"""Trunk-once GPU evaluation of Stepped-CE Physical Superposition & Dual-Polarity / Multi-Energy Consistency
on `W1 timsTOF` / `EnvNP` (`enveda-np-examples`, all 250 real timsTOF NPs) and locked `W1-1,181` using
`Forward-v5-10xData-ZeroCE` (`runs/forward/v5_10x_zeroce/ema_fixed.pt`).

Also validates every bag-level aggregation rule on official `SwapGuard NP500-k64` using cached Part A arrays.
Strictly unsealed: ZERO sealed H2, ZERO NIST, ZERO `pc_sids`.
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
from casmi.forward.data import N_PEAK_FEATURES  # noqa: E402
from casmi.forward.latent_ce import infer_query_shared_ce_bag, marginalize_ce_bag_lse  # noqa: E402
from casmi.forward.model import INDEX_FIELDS  # noqa: E402
from casmi.forward.physics_v5 import (  # noqa: E402
    ForwardPhysicsV5,
    PhysicsV5Config,
    grass_safe_weights,
    spec_denoise_keep_mask,
)
from casmi.kernels.match_lik import _compact_op  # noqa: E402
from casmi.metric import grouped_rr  # noqa: E402
from scripts.forward_tta.eval_tta import _bag_groups, _eval_swapguard  # noqa: E402
from scripts.forward_tta.score_tta import open_sidecar_ro, open_staged_ro  # noqa: E402
from scripts.forward_v3 import report as native_report  # noqa: E402
from scripts.forward_v3 import score as scorer  # noqa: E402
from scripts.forward_v3.peak_features import packed_eval_path  # noqa: E402
from scripts.forward_v5.eval_latent_ce_grid import _decode_ce_hyp  # noqa: E402
from scripts.fwd_gap import fit_eval  # noqa: E402
from scripts.iso_unified.evaluate import expected_rr, paired  # noqa: E402
from scripts.path_ion_fit.replay import replay_buffers  # noqa: E402
from scripts.w1_autopsy.inputs import load as load_w1_archive  # noqa: E402

W1_HYPS: tuple[str, ...] = (
    "native",          # 0: native Forward-v5 (learned step_pi_w peak-mix on stepped, cal single on single, 3-node LatentCE on NaN)
    "step_peak_unif",  # 1: uniform peak-level superposition (1/m) sum_k P(item|G,E_k) on stepped; native elsewhere
    "scalar_mean",     # 2: scalar collapsed mean(E_k) with K_E=1, has_ce=1.0 on stepped (simulates 40 eV collapse!); native elsewhere
    "step_low",        # 3: min(E_k) on stepped; E_0 - 10 eV on single-CE; g15 on NaN
    "step_mid",        # 4: mid(E_k) on stepped; E_0 on single-CE (=native); g30 on NaN
    "step_high",       # 5: max(E_k) on stepped; E_0 + 10 eV on single-CE; g65 on NaN
    "g15",             # 6: fixed CE_eff=15 eV, has_ce=1.0
    "g30",             # 7: fixed CE_eff=30 eV, has_ce=1.0
    "g45",             # 8: fixed CE_eff=45 eV, has_ce=1.0
    "g65",             # 9: fixed CE_eff=65 eV, has_ce=1.0
)
W1_HYP_IDX = {n: i for i, n in enumerate(W1_HYPS)}
FIXED_GRID_4 = (15.0, 30.0, 45.0, 65.0)


@torch.inference_mode()
def score_w1_panel_stepped(
    model: ForwardPhysicsV5,
    panel,
    sidecar,
    workers: int,
    device: torch.device,
    *,
    allowed_bag_ids: set[int] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Trunk-once GPU scoring of all 10 stepped/grid CE hypotheses on W1 (optionally restricted to `allowed_bag_ids`)."""
    n_inst = len(panel.cell_index)
    M = len(W1_HYPS)
    bilat_out = np.full((n_inst, M), np.nan, dtype=np.float32)
    spec_out = np.full((n_inst, M), np.nan, dtype=np.float32)
    scored_mask = np.zeros(n_inst, dtype=bool)

    row_bags = panel.rows["bag_id"].to_numpy()
    inst_bags = row_bags[panel.cell_index]
    keep_tiles: set[int] | None = None
    if allowed_bag_ids is not None:
        keep_tiles = set()
        for s_i in range(len(panel)):
            a, b = int(panel.inst_off[s_i]), int(panel.inst_off[s_i + 1])
            if any(int(x) in allowed_bag_ids for x in np.unique(inst_bags[a:b])):
                keep_tiles.add(s_i)

    denoise_on = model.cfg.denoise_mode.strip().lower() not in ("", "raw", "none", "off")
    aug_shapes, statics, peak_bufs = [], [], []
    for sh in panel.shapes:
        aug_shapes.append(replace(sh, peak_feats=N_PEAK_FEATURES))
        st = StaticBatch(sh, device)
        pb = scorer.PeakBuffer(sh, device)
        st.views["p_feat"] = pb.output
        statics.append(st)
        peak_bufs.append(pb)

    t_start = time.monotonic()
    tiles_run = 0
    e_ov_tot = 0
    h_ov_tot = 0

    for step, bucket, raw in replay_buffers(panel.steps, len(panel), workers):
        if keep_tiles is not None and step not in keep_tiles:
            continue
        tiles_run += 1
        a, b = map(int, panel.inst_off[step : step + 2])
        n_b = b - a
        v_cpu = panel.shapes[bucket].views(raw)
        scans = scorer.physical_slots(v_cpu["i_spec"][:n_b].numpy(), panel.i_spec[a:b])
        counts = v_cpu["s_peaks"].numpy()
        statics[bucket].load(raw)
        peak_bufs[bucket].load(sidecar, scans, counts[: len(scans)])
        v = statics[bucket].views
        aug = aug_shapes[bucket]

        # --- TRUNK ONCE PER TILE ---
        batch, matching = expand(v, aug)
        full = batch | matching
        indexed = {k: t.long() if k in INDEX_FIELDS else t for k, t in batch.items()}
        S = int(batch["spec_valid"].shape[0])
        R = int(indexed["row_spec"].shape[0])

        with torch.autocast(device.type, enabled=False):
            peak_keep = spec_denoise_keep_mask(
                full["peak_mz"], batch["peak_w"], batch["peak_spec"],
                full["spec_pmz"], full["spec_charge"], batch["spec_valid"],
                model.cfg.denoise_mode, presorted=True,
            )
            w_safe, f_obs = grass_safe_weights(
                batch["peak_w"], batch["peak_spec"], batch["spec_valid"],
                model.cfg.grass_tau, presorted=True, peak_keep=peak_keep if denoise_on else None,
            )
            iv, ep, ei, dm, emz, info = _compact_op(
                full["row_mass"], full["row_h"], full["row_o"], full["row_spec"],
                full["spec_charge"], full["spec_carrier_mass"], full["spec_carrier_h"],
                full["spec_pmz"], full["spec_valid"], full["peak_spec"], full["peak_mz"],
                aug.edges, panel.hits, None, None,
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

        b_tile = torch.empty((S, M), dtype=torch.float32, device=device)
        s_tile = torch.empty((S, M), dtype=torch.float32, device=device)

        # Build calibrated CE variants once
        with torch.autocast(device.type, enabled=False):
            raw_ce = indexed["ce"].float()
            known = torch.isfinite(raw_ce) & (raw_ce > 0.0)
            n_ce = known.sum(dim=1)  # (S,)
            is_step = n_ce >= 2
            is_single = n_ce == 1

            ce_eff0, live0, lp0, has0 = model.obs.calibrate_ce(raw_ce, indexed["precursor_mz"], indexed["domain_id"])
            ce_eff0, lp0, _ = model.apply_latent_ce(
                ce_eff0, lp0, has0, indexed["domain_id"], full["peak_mz"], w_safe, peak_keep,
                batch["peak_spec"], full["spec_pmz"], full["spec_charge"], batch["spec_valid"],
                ce_true=None, presorted=True,
            )

            # Uniform peak-level mixture weights on stepped scans (keep native on non-stepped!)
            n_live = live0.sum(dim=1).clamp(min=1).float()
            lp_unif_step = torch.where(live0, -torch.log(n_live)[:, None], torch.full_like(lp0, -torch.inf))
            lp_h1 = torch.where(is_step[:, None], lp_unif_step, lp0)

            # Scalar collapsed mean(E_k) on stepped scans!
            mean_raw = torch.where(known, raw_ce, torch.zeros_like(raw_ce)).sum(dim=1) / n_ce.clamp(min=1).float()
            ce_mean_in = torch.full_like(raw_ce, float("nan"))
            ce_mean_in[:, 0] = torch.where(is_step, mean_raw, float("nan"))
            ce_eff_m, _, _, _ = model.obs.calibrate_ce(ce_mean_in, indexed["precursor_mz"], indexed["domain_id"])

            # Individual low / mid / high calibrated component energies (with +/-10 eV shifts on single-CE!)
            # For stepped: ce_eff0 has sorted calibrated energies in slots [0 .. n_live-1]
            # low = slot 0, high = slot (n_live - 1), mid = slot ((n_live - 1) // 2) (for 2-step, mean(low, high))
            e_low = ce_eff0[:, 0].clone()
            hi_idx = (live0.sum(dim=1).clamp(min=1) - 1).long()
            e_high = ce_eff0.gather(1, hi_idx[:, None]).squeeze(1)
            mid_idx = (hi_idx // 2).long()
            e_mid = torch.where(
                live0.sum(dim=1) == 2,
                0.5 * (e_low + e_high),
                ce_eff0.gather(1, mid_idx[:, None]).squeeze(1),
            )
            # On single-CE: low = max(5, E0 - 10), mid = E0, high = min(160, E0 + 10)
            e0_single = ce_eff0[:, 0]
            e_low = torch.where(is_single, (e0_single - 10.0).clamp(min=5.0), torch.where(is_step, e_low, torch.full_like(e_low, 15.0)))
            e_mid = torch.where(is_single, e0_single, torch.where(is_step, e_mid, torch.full_like(e_mid, 30.0)))
            e_high = torch.where(is_single, (e0_single + 10.0).clamp(max=160.0), torch.where(is_step, e_high, torch.full_like(e_high, 65.0)))

        # 0: native
        bl0, sl0 = _decode_ce_hyp(
            model, indexed, full, h_in, cond_base, pair_row, pair_spec, R,
            iv, ep, ei, dm, emz, info[0], trans, w_safe, f_obs, peak_keep, denoise_on,
            ce_eff0, live0, lp0, has0,
        )
        b_tile[:, 0], s_tile[:, 0] = bl0, sl0

        # 1: step_peak_unif (only re-run if tile actually has any stepped scan!)
        has_any_step = bool(is_step[:n_b].any().item())
        if has_any_step:
            bl1, sl1 = _decode_ce_hyp(
                model, indexed, full, h_in, cond_base, pair_row, pair_spec, R,
                iv, ep, ei, dm, emz, info[0], trans, w_safe, f_obs, peak_keep, denoise_on,
                ce_eff0, live0, lp_h1, has0,
            )
            b_tile[:, 1], s_tile[:, 1] = bl1, sl1
        else:
            b_tile[:, 1], s_tile[:, 1] = bl0, sl0

        live_1 = torch.ones((S, 1), dtype=torch.bool, device=device)
        lp_1 = torch.zeros((S, 1), dtype=torch.float32, device=device)
        has_1 = torch.ones((S,), dtype=torch.float32, device=device)

        # 2: scalar_mean (only on stepped scans; native elsewhere!)
        if has_any_step:
            ce_smean = torch.where(is_step, ce_eff_m[:, 0], ce_eff0[:, 0])[:, None]
            bl2, sl2 = _decode_ce_hyp(
                model, indexed, full, h_in, cond_base, pair_row, pair_spec, R,
                iv, ep, ei, dm, emz, info[0], trans, w_safe, f_obs, peak_keep, denoise_on,
                ce_smean, live_1, lp_1, has_1,
            )
            b_tile[:, 2] = torch.where(is_step, bl2, bl0)
            s_tile[:, 2] = torch.where(is_step, sl2, sl0)
        else:
            b_tile[:, 2], s_tile[:, 2] = bl0, sl0

        # 3, 4, 5: step_low, step_mid, step_high (K_E=1, has_ce=1.0)
        for col_i, e_vec in ((3, e_low), (4, e_mid), (5, e_high)):
            bl_c, sl_c = _decode_ce_hyp(
                model, indexed, full, h_in, cond_base, pair_row, pair_spec, R,
                iv, ep, ei, dm, emz, info[0], trans, w_safe, f_obs, peak_keep, denoise_on,
                e_vec[:, None], live_1, lp_1, has_1,
            )
            b_tile[:, col_i], s_tile[:, col_i] = bl_c, sl_c

        # 6..9: fixed calibrated grid {15, 30, 45, 65} eV (const single energy, zero gather!)
        for g_i, g_val in enumerate(FIXED_GRID_4):
            ce_g = torch.full((S, 1), float(g_val), dtype=torch.float32, device=device)
            bl_g, sl_g = _decode_ce_hyp(
                model, indexed, full, h_in, cond_base, pair_row, pair_spec, R,
                iv, ep, ei, dm, emz, info[0], trans, w_safe, f_obs, peak_keep, denoise_on,
                ce_g, live_1, lp_1, has_1, const_single_energy=True,
            )
            b_tile[:, 6 + g_i], s_tile[:, 6 + g_i] = bl_g, sl_g

        bilat_out[a:b] = b_tile[:n_b].cpu().numpy()
        spec_out[a:b] = s_tile[:n_b].cpu().numpy()
        scored_mask[a:b] = True
        e_ov_tot += int(info[1].item())
        h_ov_tot += int(info[2].item())
        if tiles_run % 300 == 0:
            tot_t = len(keep_tiles) if keep_tiles is not None else len(panel)
            print(f"[{panel.panel}] {tiles_run}/{tot_t} tiles ({time.monotonic() - t_start:.1f}s)", flush=True)

    wall_s = time.monotonic() - t_start
    if e_ov_tot or h_ov_tot:
        raise RuntimeError(f"{panel.panel}: overflow edges={e_ov_tot}, hits={h_ov_tot}")
    return bilat_out, spec_out, scored_mask, {
        "panel": panel.panel,
        "tiles_run": tiles_run,
        "wall_s": round(wall_s, 2),
        "peak_vram_gib": round(torch.cuda.max_memory_reserved(device) / 2**30, 3),
    }


def _zscore_1d(x: np.ndarray) -> np.ndarray:
    sd = float(np.std(x))
    if sd <= 1e-12:
        return np.zeros_like(x, dtype=np.float64)
    return np.clip((x - float(np.mean(x))) / sd, -5.0, 5.0)


def _softmin_2(a: np.ndarray, b: np.ndarray, tau: float) -> np.ndarray:
    # Smooth soft-minimum: -tau * log(0.5 * exp(-a/tau) + 0.5 * exp(-b/tau))
    t = float(tau)
    x1, x2 = -a / t, -b / t
    m = np.maximum(x1, x2)
    return -t * (m + np.log(0.5 * (np.exp(x1 - m) + np.exp(x2 - m))))


def _aggregate_bag_consistency(
    L_ks: np.ndarray,
    charges_s: np.ndarray,
    ce_mat_s: np.ndarray,
    neff_s: np.ndarray,
) -> dict[str, np.ndarray]:
    """Candidate-permutation-invariant dual-polarity & multi-energy consistency bag aggregators.

    All operations are strictly symmetric across candidates `k = 0..K-1` (SwapGuard-safe).
    """
    K, S = L_ks.shape
    out: dict[str, np.ndarray] = {}
    raw_sum = np.sum(L_ks, axis=1)
    out["sum_all"] = raw_sum

    # 1. N_eff weighted sum
    w_neff = np.sqrt(np.clip(neff_s, 1.0, 36.0))
    w_neff = w_neff / np.mean(w_neff)
    out["neff_sqrt_sum"] = L_ks @ w_neff

    # 2. Per-scan within-bag z-score sum
    z_ks = np.column_stack([_zscore_1d(L_ks[:, j]) for j in range(S)])  # (K, S)
    out["scan_z_sum"] = np.sum(z_ks, axis=1)

    # 3. Dual-polarity balancing & cross-polarity consistency
    pos_m = charges_s > 0
    neg_m = charges_s < 0
    if pos_m.any() and neg_m.any():
        l_pos = np.mean(L_ks[:, pos_m], axis=1)
        l_neg = np.mean(L_ks[:, neg_m], axis=1)
        out["pol_balanced_mean"] = 0.5 * (l_pos + l_neg) * float(S)
        z_pos = _zscore_1d(np.sum(L_ks[:, pos_m], axis=1))
        z_neg = _zscore_1d(np.sum(L_ks[:, neg_m], axis=1))
        out["pol_z_balanced"] = 0.5 * (z_pos + z_neg)
        out["pol_z_consist_025"] = 0.5 * (z_pos + z_neg) - 0.25 * np.abs(z_pos - z_neg)
        out["pol_z_consist_050"] = 0.5 * (z_pos + z_neg) - 0.50 * np.abs(z_pos - z_neg)
        out["pol_softmin_t1"] = _softmin_2(z_pos, z_neg, tau=1.0)
        out["pol_softmin_t2"] = _softmin_2(z_pos, z_neg, tau=2.0)
    else:
        z_all = _zscore_1d(raw_sum)
        out["pol_balanced_mean"] = raw_sum
        out["pol_z_balanced"] = z_all
        out["pol_z_consist_025"] = z_all
        out["pol_z_consist_050"] = z_all
        out["pol_softmin_t1"] = z_all
        out["pol_softmin_t2"] = z_all

    # 4. Multi-(polarity, energy_bucket) cell balancing & consistency
    # Energy buckets: -1=NaN, 0=stepped, 1=low(<=25), 2=mid(25..45), 3=high(>45)
    cells_map: dict[tuple[int, int], list[int]] = {}
    for j in range(S):
        c = ce_mat_s[j]
        f = np.isfinite(c) & (c > 0.0)
        nc = int(f.sum())
        if nc == 0:
            eb = -1
        elif nc >= 2:
            eb = 0
        else:
            ev = float(c[f][0])
            eb = 1 if ev <= 25.0 else (2 if ev <= 45.0 else 3)
        pol_b = 1 if charges_s[j] > 0 else -1
        cells_map.setdefault((pol_b, eb), []).append(j)

    cell_means = [np.mean(L_ks[:, idxs], axis=1) for idxs in cells_map.values()]
    out["ce_cell_balanced"] = np.mean(cell_means, axis=0) * float(S)

    cell_zs = np.stack([_zscore_1d(np.mean(L_ks[:, idxs], axis=1)) for idxs in cells_map.values()], axis=1)  # (K, C)
    mean_cz = np.mean(cell_zs, axis=1)
    out["ce_cell_z_balanced"] = mean_cz
    if cell_zs.shape[1] >= 2:
        sd_cz = np.std(cell_zs, axis=1)
        out["ce_cell_z_consist_025"] = mean_cz - 0.25 * sd_cz
        out["ce_cell_z_consist_050"] = mean_cz - 0.50 * sd_cz
        # Smooth softmin across all (pol, ce) cells (tau=1.5)
        neg_c = -cell_zs / 1.5
        mx = np.max(neg_c, axis=1, keepdims=True)
        out["ce_cell_softmin_t15"] = -1.5 * (mx[:, 0] + np.log(np.mean(np.exp(neg_c - mx), axis=1)))
    else:
        out["ce_cell_z_consist_025"] = mean_cz
        out["ce_cell_z_consist_050"] = mean_cz
        out["ce_cell_softmin_t15"] = mean_cz

    return out


def compute_w1_policies(
    bilat: np.ndarray,
    rows: pl.DataFrame,
    cells: np.ndarray,
    i_spec: np.ndarray,
    sp,
    *,
    allowed_bag_ids: set[int] | None = None,
) -> dict[str, np.ndarray]:
    """Compute stepped-CE superposition + query-shared CE + dual-polarity/multi-energy consistency policies."""
    n_rows = rows.height
    groups = _bag_groups(rows, cells, i_spec)

    used_scans = np.unique(i_spec)
    n_eff_map: dict[int, float] = {}
    for sid in used_scans:
        a, b = int(sp.off[sid]), int(sp.off[sid + 1])
        pw = sp.w[a:b].astype(np.float64)
        den = float(np.sum(pw * pw))
        n_eff_map[int(sid)] = float(np.clip(1.0 / den if den > 0 else 4.0, 2.0, 24.0))

    step3_cols = np.array([W1_HYP_IDX["step_low"], W1_HYP_IDX["step_mid"], W1_HYP_IDX["step_high"]], dtype=np.int64)
    step4_cols = np.array([W1_HYP_IDX["native"], *step3_cols], dtype=np.int64)
    grid4_cols = np.array([W1_HYP_IDX[f"g{int(g)}"] for g in FIXED_GRID_4], dtype=np.int64)
    grid5_cols = np.array([W1_HYP_IDX["native"], *grid4_cols], dtype=np.int64)

    policy_names = (
        # Stepped-CE physical superposition comparisons (summed across bag scans)
        "stock",                 # native Forward-v5 (learned step_pi_w peak-mix)
        "step_peak_unif",        # uniform peak-level superposition on stepped
        "scalar_mean",           # scalar collapsed mean(E_k) on stepped (e.g. 40 eV!)
        "step_low_only",         # min(E_k) on stepped
        "step_high_only",        # max(E_k) on stepped
        "scan_mean_step3",       # arithmetic mean of (E_low, E_mid, E_high) on stepped
        "scan_lse_step3_b1",     # exact scan-level log(mean p(S|G,e)) beta=1.0 on stepped
        "scan_lse_step3_b4",     # scan-level LSE beta=4.0 on stepped
        "scan_lse_step3_neff",   # scan-level LSE beta=N_eff(s) on stepped
        "qsh_step3_b4",          # query-shared scan posterior over {E_low, E_mid, E_high} beta=4
        "qsh_step3_b8",          # query-shared scan posterior over {E_low, E_mid, E_high} beta=8
        "qsh_step3_neff",        # query-shared scan posterior over {E_low, E_mid, E_high} beta=N_eff
        "qsh_step4_b8",          # query-shared over {native_peak, E_low, E_mid, E_high} beta=8
        "qsh_step4_neff",        # query-shared over {native_peak, E_low, E_mid, E_high} beta=N_eff
        "blend50_peak_qsh3_b8",  # 50/50 peak-superposition + scan-coherent qsh_step3_b8 on stepped
        # Single-CE +/-10 eV shift & universal 5-hyp latent-CE
        "qsh_shift3_single_b8",  # query-shared {-10, 0, +10} eV on single-CE scans
        "qsh5_all_b8",           # query-shared {native, g15, g30, g45, g65} on ALL scans
        "qsh5_all_neff",         # query-shared {native, g15, g30, g45, g65} beta=N_eff on ALL scans
        # Dual-polarity & multi-energy consistency aggregators (on native per-scan scores!)
        "agg_neff_sqrt_sum",
        "agg_scan_z_sum",
        "agg_pol_balanced_mean",
        "agg_pol_z_balanced",
        "agg_pol_z_consist_025",
        "agg_pol_z_consist_050",
        "agg_pol_softmin_t1",
        "agg_pol_softmin_t2",
        "agg_ce_cell_balanced",
        "agg_ce_cell_z_balanced",
        "agg_ce_cell_z_consist_025",
        "agg_ce_cell_z_consist_050",
        "agg_ce_cell_softmin_t15",
        # Combined: qsh_step4_b8 per-scan + pol_z_balanced / ce_cell_z_balanced
        "comb_qsh4_pol_z",
        "comb_qsh4_ce_cell_z",
        "comb_qsh5_ce_cell_z",
    )
    methods = {k: np.full(n_rows, np.nan, dtype=np.float64) for k in policy_names}

    for bid, u_c, u_s, mat in groups:
        if allowed_bag_ids is not None and bid not in allowed_bag_ids:
            continue
        K, S = mat.shape
        ce_s = sp.ce[u_s]
        nce_s = (np.isfinite(ce_s) & (ce_s > 0.0)).sum(axis=1)
        is_step = nce_s >= 2
        is_single = nce_s == 1
        charges_s = sp.charge[u_s]
        neff_s = np.array([n_eff_map[int(s)] for s in u_s], dtype=np.float64)

        nat_ks = bilat[mat, W1_HYP_IDX["native"]].astype(np.float64)
        punif_ks = bilat[mat, W1_HYP_IDX["step_peak_unif"]].astype(np.float64)
        smean_ks = bilat[mat, W1_HYP_IDX["scalar_mean"]].astype(np.float64)
        L3 = bilat[mat[:, :, None], step3_cols[None, None, :]].astype(np.float64)  # (K, S, 3)
        L4 = bilat[mat[:, :, None], step4_cols[None, None, :]].astype(np.float64)  # (K, S, 4)
        L5 = bilat[mat[:, :, None], grid5_cols[None, None, :]].astype(np.float64)  # (K, S, 5)

        def _on_step(cand_ks: np.ndarray) -> np.ndarray:
            return np.where(is_step[None, :], cand_ks, nat_ks)

        methods["stock"][u_c] = np.sum(nat_ks, axis=1)
        methods["step_peak_unif"][u_c] = np.sum(punif_ks, axis=1)
        methods["scalar_mean"][u_c] = np.sum(smean_ks, axis=1)
        methods["step_low_only"][u_c] = np.sum(_on_step(L3[:, :, 0]), axis=1)
        methods["step_high_only"][u_c] = np.sum(_on_step(L3[:, :, 2]), axis=1)
        methods["scan_mean_step3"][u_c] = np.sum(_on_step(np.mean(L3, axis=2)), axis=1)

        # Scan-level LSE & query-shared posteriors strictly on stepped scans
        if is_step.any():
            st_i = np.flatnonzero(is_step)
            ns_sum = np.sum(nat_ks[:, ~is_step], axis=1) if (~is_step).any() else np.zeros(K, dtype=np.float64)
            L3_st = L3[:, st_i, :]
            L4_st = L4[:, st_i, :]
            neff_st = neff_s[st_i]

            methods["scan_lse_step3_b1"][u_c] = ns_sum + marginalize_ce_bag_lse(L3_st, beta=1.0)
            methods["scan_lse_step3_b4"][u_c] = ns_sum + marginalize_ce_bag_lse(L3_st, beta=4.0)
            # Per-scan N_eff LSE
            lse_neff = np.zeros(K, dtype=np.float64)
            for j_s in range(len(st_i)):
                lse_neff += marginalize_ce_bag_lse(L3_st[:, j_s : j_s + 1, :], beta=float(neff_st[j_s]))
            methods["scan_lse_step3_neff"][u_c] = ns_sum + lse_neff

            sc3_4, _ = infer_query_shared_ce_bag(L3_st, beta=4.0)
            sc3_8, q3_8 = infer_query_shared_ce_bag(L3_st, beta=8.0)
            sc3_n, _ = infer_query_shared_ce_bag(L3_st, beta=neff_st)
            sc4_8, q4_8 = infer_query_shared_ce_bag(L4_st, beta=8.0)
            sc4_n, _ = infer_query_shared_ce_bag(L4_st, beta=neff_st)

            methods["qsh_step3_b4"][u_c] = ns_sum + sc3_4
            methods["qsh_step3_b8"][u_c] = ns_sum + sc3_8
            methods["qsh_step3_neff"][u_c] = ns_sum + sc3_n
            methods["qsh_step4_b8"][u_c] = ns_sum + sc4_8
            methods["qsh_step4_neff"][u_c] = ns_sum + sc4_n
            methods["blend50_peak_qsh3_b8"][u_c] = ns_sum + 0.5 * np.sum(nat_ks[:, st_i], axis=1) + 0.5 * sc3_8

            qsh4_ks = nat_ks.copy()
            qsh4_ks[:, st_i] = np.sum(L4_st * q4_8[None, :, :], axis=2)
        else:
            base_k = np.sum(nat_ks, axis=1)
            for k in ("scan_lse_step3_b1", "scan_lse_step3_b4", "scan_lse_step3_neff",
                      "qsh_step3_b4", "qsh_step3_b8", "qsh_step3_neff",
                      "qsh_step4_b8", "qsh_step4_neff", "blend50_peak_qsh3_b8"):
                methods[k][u_c] = base_k
            qsh4_ks = nat_ks

        # Single-CE +/-10 eV shift adaptation
        if is_single.any():
            sg_i = np.flatnonzero(is_single)
            ns_sum = np.sum(nat_ks[:, ~is_single], axis=1) if (~is_single).any() else np.zeros(K, dtype=np.float64)
            sc_sh, _ = infer_query_shared_ce_bag(L3[:, sg_i, :], beta=8.0)
            methods["qsh_shift3_single_b8"][u_c] = ns_sum + sc_sh
        else:
            methods["qsh_shift3_single_b8"][u_c] = np.sum(nat_ks, axis=1)

        # Universal 5-hyp {native, g15, g30, g45, g65} on ALL scans
        sc5_8, q5_8 = infer_query_shared_ce_bag(L5, beta=8.0)
        sc5_n, _ = infer_query_shared_ce_bag(L5, beta=neff_s)
        methods["qsh5_all_b8"][u_c] = sc5_8
        methods["qsh5_all_neff"][u_c] = sc5_n
        qsh5_ks = np.sum(L5 * q5_8[None, :, :], axis=2)

        # Dual-polarity & multi-energy consistency aggregators on native per-scan scores
        agg = _aggregate_bag_consistency(nat_ks, charges_s, ce_s, neff_s)
        for ak, av in agg.items():
            if ak != "sum_all":
                methods[f"agg_{ak}"][u_c] = av

        agg_q4 = _aggregate_bag_consistency(qsh4_ks, charges_s, ce_s, neff_s)
        methods["comb_qsh4_pol_z"][u_c] = agg_q4["pol_z_balanced"]
        methods["comb_qsh4_ce_cell_z"][u_c] = agg_q4["ce_cell_z_balanced"]
        agg_q5 = _aggregate_bag_consistency(qsh5_ks, charges_s, ce_s, neff_s)
        methods["comb_qsh5_ce_cell_z"][u_c] = agg_q5["ce_cell_z_balanced"]

    return methods


def _eval_w1_table(
    panel,
    w1_full_rows: pl.DataFrame,
    methods: dict[str, np.ndarray],
    data: Path,
    inputs: native_report.Inputs,
    v7_ckpt: dict,
    arch,
    *,
    allowed_bag_ids: set[int] | None = None,
) -> dict:
    """Evaluate all methods with paired 5,000-draw family bootstrap CIs across W1 / EnvNP / timsTOF / dual-pol / stepped strata."""
    rows = panel.rows
    if allowed_bag_ids is not None:
        keep_r = rows["bag_id"].is_in(list(allowed_bag_ids)).to_numpy()
        rows_sub = rows.filter(pl.Series(keep_r))
        methods_sub = {k: v[keep_r] for k, v in methods.items()}
        eval_bags = allowed_bag_ids
    else:
        rows_sub = rows
        methods_sub = methods
        eval_bags = set(rows["bag_id"].unique().to_list())

    # `native_panel("w1", ...)` validates physical identity against the full W1 row set;
    # pass full W1 rows with dummy LL, then filter to `eval_bags` and join our exact method scores.
    arch_df = w1_full_rows.select("panel", "bag_id", "qid", "row", "ik14").with_columns(
        pl.lit(0.0, dtype=pl.Float64).alias(native_report.LL),
        pl.lit(1, dtype=pl.UInt32).alias("scan_count"),
    )
    bags, rows_base = native_report.native_panel(data, "w1", arch_df, inputs, v7_ckpt)
    bags = bags.filter(pl.col("bag_id").is_in(list(eval_bags)))
    rows_base = rows_base.filter(pl.col("bag_id").is_in(list(eval_bags)))
    bags = bags.join(arch.queries.select("bag_id", "guarded", "any_candidate_identity_donor"), on="bag_id", validate="1:1")

    phys_cols = ["bag_id", "qid", "row", "ik14"]
    score_df = rows_sub.select(
        *[pl.col(c).cast(rows_base.schema[c], strict=True) for c in phys_cols],
        *[pl.Series(name, vals) for name, vals in methods_sub.items()],
    )
    joined = rows_base.join(score_df, on=phys_cols, how="left", validate="1:1", maintain_order="left")
    # Restrict to scored candidates (e.g., locked 1,181 same-formula rows inside W1)
    if joined["stock"].is_null().any():
        joined = joined.filter(pl.col("stock").is_not_null())
        bags = bags.filter(pl.col("bag_id").is_in(joined["bag_id"].unique().implode()))
    arms = list(methods_sub.keys())
    rr = expected_rr(bags, joined, arms)

    # Annotate bag metadata: has_step, dual_pol, multi_ce, dom_cat
    sp = panel.spectra
    meta = []
    for bid, sp_list in rr.select("bag_id", "spectra").iter_rows():
        c = sp.ce[sp_list]
        f = np.isfinite(c) & (c > 0.0)
        nc = f.sum(axis=1)
        has_step = bool((nc >= 2).any())
        all_nan = bool((nc == 0).all())
        u_ce = set(round(float(v), 1) for rc, rf in zip(c, f) for v in rc[rf])
        multi_ce = len(u_ce) >= 2
        dual_pol = len(set(sp.charge[sp_list].tolist())) >= 2
        dom = DOMAINS[int(sp.domain_id[sp_list[0]])]
        meta.append((bid, has_step, all_nan, multi_ce, dual_pol, dom))
    rr = rr.join(
        pl.DataFrame(meta, schema=["bag_id", "has_step", "all_nan", "multi_ce", "dual_pol", "dom_cat"], orient="row"),
        on="bag_id",
    )

    slices = [
        ("all", pl.lit(True)),
        ("timstof", pl.col("dom_cat") == "timstof"),
        ("stepped", pl.col("has_step")),
        ("timstof_stepped", (pl.col("dom_cat") == "timstof") & pl.col("has_step")),
        ("timstof_single", (pl.col("dom_cat") == "timstof") & (~pl.col("has_step"))),
        ("dual_pol", pl.col("dual_pol")),
        ("multi_ce", pl.col("multi_ce")),
        ("np_pool", pl.col("pool") == "np"),
        ("np_stepped", (pl.col("pool") == "np") & pl.col("has_step")),
        ("np_dual_pol", (pl.col("pool") == "np") & pl.col("dual_pol")),
        ("e180_pool", pl.col("pool") == "e180"),
        ("e180_stepped", (pl.col("pool") == "e180") & pl.col("has_step")),
        ("pub_all_nan", (pl.col("pool") == "pub") & pl.col("all_nan")),
    ]
    out = {}
    for sname, cond in slices:
        sub = rr.filter(cond)
        if sub.height < 10:
            continue
        fam = sub["family"].to_numpy()
        st = sub["stock"].to_numpy()
        out[sname] = {
            "bags": int(sub.height),
            "methods": {
                arm: {
                    "mrr25": round(float(sub[arm].to_numpy().mean()), 5),
                    "vs_stock": paired(sub[arm].to_numpy() - st, fam, draws=5000) if arm != "stock" else {"delta": 0.0, "ci95": [0.0, 0.0]},
                }
                for arm in arms
            },
        }
    return out


def _eval_swapguard_consistency(data: Path, part_a_dir: Path, inputs: native_report.Inputs) -> dict:
    """Verify dual-polarity / multi-energy consistency aggregators on official SwapGuard NP500-k64 (zero GPU)."""
    _, lanes, _, _ = fit_eval.registered_inputs(data, inputs)
    stages = {lane.name: lane for lane in lanes}
    panels_sg = {}
    for pname in ("np500-table", "np500-table_perm"):
        b_p = part_a_dir / f"{pname}_bilat.npy"
        if not b_p.is_file():
            return {"skipped": f"missing {b_p}"}
        st = open_staged_ro(stages[pname])
        arr = np.load(b_p, mmap_mode="r")[:, 0]  # native Forward-v5 bilateral_ll
        sp = st.spectra
        groups = _bag_groups(st.rows, st.cell_index, st.i_spec)
        used = np.unique(st.i_spec)
        neff_map = {
            int(s): float(np.clip(1.0 / max(float(np.sum(sp.w[int(sp.off[s]):int(sp.off[s+1])].astype(np.float64)**2)), 1e-12), 2.0, 24.0))
            for s in used
        }
        m_dict: dict[str, np.ndarray] = {}
        for _bid, u_c, u_s, mat in groups:
            L_ks = arr[mat].astype(np.float64)
            agg = _aggregate_bag_consistency(L_ks, sp.charge[u_s], sp.ce[u_s], np.array([neff_map[int(s)] for s in u_s]))
            for k, v in agg.items():
                if k not in m_dict:
                    m_dict[k] = np.full(st.rows.height, np.nan, dtype=np.float64)
                m_dict[k][u_c] = v
        panels_sg[pname] = (st.rows, m_dict)
    return _eval_swapguard(
        data,
        panels_sg["np500-table"][0],
        panels_sg["np500-table_perm"][0],
        panels_sg["np500-table"][1],
        panels_sg["np500-table_perm"][1],
        inputs,
    )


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
        "--out",
        type=Path,
        default=Path("/home/marvin/Documents/repositories/casmi/data/tmp/latent_ce_zeroce_20261203/w1_stepped_dualpol"),
    )
    ap.add_argument(
        "--part-a-dir",
        type=Path,
        default=Path("/home/marvin/Documents/repositories/casmi/data/tmp/latent_ce_zeroce_20261203/part_a"),
    )
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--skip-gpu", action="store_true")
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
    arch = load_w1_archive(args.data)
    envnp_bag_ids = set(arch.queries.filter(pl.col("pool") == "np")["bag_id"].to_list())

    w1_locked_path = args.data / "tmp/forward_data_scaling_20261128/stock75-stage/w1"
    w1_full_path = stages["w1"]

    st_ckpt = torch.load(args.fwd_ckpt, map_location="cpu", weights_only=False)
    mcfg = PhysicsV5Config(**st_ckpt["config"]["model"])

    gpu_stats: dict = {}
    with usage.Scope() as scope:
        if not args.skip_gpu:
            device = torch.device("cuda")
            model = ForwardPhysicsV5(mcfg).to(device).eval()
            model.load_state_dict(st_ckpt["weights"], strict=True)

            # 1. EnvNP all-250 bags from W1 full (741 tiles!)
            torch.cuda.reset_peak_memory_stats(device)
            p_full = open_staged_ro(w1_full_path)
            sc_full = open_sidecar_ro(peaks["w1"], packed_eval_path(w1_full_path))
            b_np, s_np, _, st_np = score_w1_panel_stepped(
                model, p_full, sc_full, workers, device, allowed_bag_ids=envnp_bag_ids
            )
            np.save(args.out / "envnp250_bilat.npy", b_np)
            np.save(args.out / "envnp250_spec.npy", s_np)
            gpu_stats["envnp250"] = st_np
            print(f"[DONE envnp250] {json.dumps(st_np)}", flush=True)
            del p_full, sc_full, b_np, s_np
            torch.cuda.empty_cache()

            # 2. Locked W1-1,181 (2,230 tiles: 489 e180 + 62 np + 630 pub)
            torch.cuda.reset_peak_memory_stats(device)
            p_lk = open_staged_ro(w1_locked_path)
            sc_lk = open_sidecar_ro(peaks["w1"], packed_eval_path(w1_locked_path))
            b_lk, s_lk, _, st_lk = score_w1_panel_stepped(
                model, p_lk, sc_lk, workers, device, allowed_bag_ids=None
            )
            np.save(args.out / "w1_locked1181_bilat.npy", b_lk)
            np.save(args.out / "w1_locked1181_spec.npy", s_lk)
            gpu_stats["w1_locked1181"] = st_lk
            print(f"[DONE w1_locked1181] {json.dumps(st_lk)}", flush=True)
            del p_lk, sc_lk, b_lk, s_lk, model
            torch.cuda.empty_cache()
            (args.out / "gpu_stats.json").write_text(json.dumps(gpu_stats, indent=2))
        elif (args.out / "gpu_stats.json").is_file():
            gpu_stats = json.loads((args.out / "gpu_stats.json").read_text())

        report: dict = {"gpu_stats": gpu_stats, "panels": {}}

        # Evaluate EnvNP all-250
        p_full = open_staged_ro(w1_full_path)
        w1_full_rows = p_full.rows
        b_np = np.load(args.out / "envnp250_bilat.npy", mmap_mode="r")
        m_np = compute_w1_policies(b_np, p_full.rows, p_full.cell_index, p_full.i_spec, p_full.spectra, allowed_bag_ids=envnp_bag_ids)
        report["panels"]["envnp_all250"] = _eval_w1_table(
            p_full, w1_full_rows, m_np, args.data, inputs, v7_ckpt, arch, allowed_bag_ids=envnp_bag_ids
        )
        del p_full, b_np

        # Evaluate W1-locked-1181
        p_lk = open_staged_ro(w1_locked_path)
        b_lk = np.load(args.out / "w1_locked1181_bilat.npy", mmap_mode="r")
        m_lk = compute_w1_policies(b_lk, p_lk.rows, p_lk.cell_index, p_lk.i_spec, p_lk.spectra, allowed_bag_ids=None)
        report["panels"]["w1_locked_1181"] = _eval_w1_table(
            p_lk, w1_full_rows, m_lk, args.data, inputs, v7_ckpt, arch, allowed_bag_ids=None
        )
        del p_lk, b_lk

        # SwapGuard check for all bag-level consistency aggregators
        report["swapguard_k64_agg"] = _eval_swapguard_consistency(args.data, args.part_a_dir, inputs)

    report["total_wall_s"] = round(time.monotonic() - t0, 2)
    report["usage"] = scope.report()
    out_p = args.out / "w1_stepped_dualpol_report.json"
    out_p.write_text(json.dumps(report, indent=2))
    print(f"\nSaved report to {out_p} ({report['total_wall_s']}s)", flush=True)

    # Compact headline printout
    for pname, sls in (
        ("envnp_all250", ("all", "stepped", "dual_pol", "multi_ce")),
        ("w1_locked_1181", ("all", "timstof", "timstof_stepped", "dual_pol", "e180_stepped", "pub_all_nan")),
    ):
        print(f"\n=== {pname.upper()} ===")
        avail = [s for s in sls if s in report["panels"][pname]]
        hdr = f"{'arm':26s} | " + " | ".join(f"{s}({report['panels'][pname][s]['bags']})" for s in avail)
        print(hdr)
        arms = list(report["panels"][pname][avail[0]]["methods"].keys())
        for arm in arms:
            vals = []
            for s in avail:
                d = report["panels"][pname][s]["methods"][arm]
                dl = d["vs_stock"]["delta"]
                ci = d["vs_stock"]["ci95"]
                sig = "*" if (ci[0] > 0 or ci[1] < 0) else ""
                vals.append(f"{d['mrr25']:.5f}({dl:+.4f}{sig})")
            print(f"{arm:26s} | " + " | ".join(vals))


if __name__ == "__main__":
    main()
