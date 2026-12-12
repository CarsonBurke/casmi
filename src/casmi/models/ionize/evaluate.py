"""Full evaluation, cross-library calibration, mandatory SwapGuard proof, and paired additive fusion lifts.

Evaluates:
1. Held-out predictive calibration (R^2, Spearman r, Pearson r, MAE, NLL, presence AUROC) on:
   - `enveda-np-examples` (250 real timsTOF NPs — zero exposure!)
   - clean `gnps` held-out transfer (for `e180-only` -> pure cross-library transfer proof!)
   - `H1` (154 Orbitrap queries — adduct/polarity presence AUROC)
2. Mandatory SwapGuard Proof (`perm_mrr <= 0.100` AND `median_rho <= 0.05`):
   - Within-formula / cross-query ionization/BPI vector permutation on `NP500-table` & `W1 np` (`enveda-np-examples`)
   - Official `NP500` `table` vs `table_perm` SwapGuard (standalone AND blended with `Forward-v4.0` & `E2E v10.2`)
3. Standalone same-formula MRR@25 (expected ties, `casmi.metric.grouped_rr`) across `W1`, `W1 disjoint`,
   `W1 np` (`enveda-np-examples`), `NP500-table`, `NP500-k128`, `H1-k128`, overall + multi-view strata!
4. Paired additive lift (95% family-bootstrap CI, OOF family-CV weight `alpha` AND fixed canonical `alpha=1.0`)
   on top of `Forward-v4.0`, `E2E v10.2` (with exact `E2E_HIT` hurt vs `E2E_MISS` gain), and exact `v7-fix` issuance!
5. T4-FP16 safety & throughput check (0 NaNs, mols/s, peak VRAM).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import roc_auc_score

from casmi import receipt, usage
from casmi.ionize.features import PackedGraphs, WL_DIM, extract_physchem_and_wl
from casmi.ionize.model import (
    ADDUCT_POLARITY,
    IonizeBayesConfig,
    IonizeBayesNet,
    PARAM_DIM,
    SLICE_ALPHA,
    SLICE_CE_BPI,
    SLICE_PREC_BPI,
    SLICE_PREC_LOGIT,
    SLICE_PRESENCE,
    TRAIN_LIB_TO_IDX,
)
from casmi.ionize.score import (
    BagObservation,
    ScanInput,
    _adduct_ce_term_np,
    _ce_curve_np,
    _step_curve_np,
    extract_bag_observation,
    score_bag,
)
from casmi.ionize.sidecar import CORPUS_MOLSTORE, CORPUS_SPECTRA, compute_prec_tic_numba
from casmi.ionize.train import predict_molecules_batched
from casmi.metric import grouped_rr
from casmi.spectra import SpectrumStore

# Fixed evaluation panel paths
W1_EVAL = Path("data/tmp/iso_unified_20261124/eval/w1")
W1_PACKED = Path("data/tmp/iso_unified_20261124/w1-packed/packed")
NP500_K128_EVAL = Path("data/tmp/iso_unified_20261124/eval/np500-k128")
NP500_PACKED = Path("data/tmp/omni_np_20261124/eval/np500-db/right/packed")
NP500_ROOT = Path("data/tmp/verifier_20261122/np500")
H1_K128_EVAL = Path("data/tmp/iso_unified_20261124/eval/h1-k128")
H1_PACKED = Path("data/tmp/omni_np_20261124/eval/h1/packed")
H1_SPECTRA = Path("data/tmp/lead/h1e2e/run/tree/data/test/spectra.parquet")
FWD_V4_DIR = Path("data/tmp/codex_fwd_cascade_20261127/held-scores")
E2E_V102_DIR = Path("data/tmp/e2e_v10_2_20261127/eval")
ROSTER_V2 = Path("data/roster/v2/queries.parquet")
ISO_RAG_BASE = Path("data/tmp/iso_rag_20261125")


def load_checkpoint(ckpt_path: Path, device: torch.device) -> tuple[IonizeBayesNet, dict]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = IonizeBayesConfig(**ckpt["config"])
    model = IonizeBayesNet(cfg).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


def family_bootstrap_ci(
    diff: np.ndarray,
    families: np.ndarray,
    draws: int = 4000,
    seed: int = 0,
) -> dict[str, float]:
    """Paired molecular-family block bootstrap mean and 95% CI."""
    diff = np.asarray(diff, dtype=np.float64)
    n = len(diff)
    if n == 0:
        return {"n": 0, "n_fam": 0, "mean": 0.0, "lo": 0.0, "hi": 0.0, "p_gt0": 0.0}
    _, inv = np.unique(families, return_inverse=True)
    n_fam = int(inv.max()) + 1
    fam_sum = np.bincount(inv, weights=diff, minlength=n_fam)
    fam_cnt = np.bincount(inv, minlength=n_fam).astype(np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_fam, size=(draws, n_fam))
    boot = fam_sum[idx].sum(axis=1) / fam_cnt[idx].sum(axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return {
        "n": int(n),
        "n_fam": int(n_fam),
        "mean": round(float(diff.mean()), 5),
        "lo": round(float(lo), 5),
        "hi": round(float(hi), 5),
        "p_gt0": round(float((boot > 0.0).mean()), 4),
    }


def _reg_metrics(y: np.ndarray, mu: np.ndarray) -> dict[str, float]:
    y = np.asarray(y, dtype=np.float64)
    mu = np.asarray(mu, dtype=np.float64)
    m = np.isfinite(y) & np.isfinite(mu)
    y, mu = y[m], mu[m]
    if len(y) < 5:
        return {"n": int(len(y))}
    ss_res = float(np.sum((y - mu) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-8)
    # Offset-invariant R^2 (after removing single constant instrument shift b)
    mu_c = mu - mu.mean() + y.mean()
    r2_centered = 1.0 - float(np.sum((y - mu_c) ** 2)) / max(ss_tot, 1e-8)
    sp = float(spearmanr(y, mu).statistic)
    pr = float(pearsonr(y, mu).statistic)
    mae = float(np.mean(np.abs(y - mu)))
    return {
        "n": int(len(y)),
        "r2": round(r2, 4),
        "r2_centered": round(r2_centered, 4),
        "spearman": round(sp, 4),
        "pearson": round(pr, 4),
        "mae": round(mae, 4),
        "mean_y": round(float(y.mean()), 4),
        "mean_pred": round(float(mu.mean()), 4),
        "bias": round(float(mu.mean() - y.mean()), 4),
    }


def eval_calibration_on_dir(
    model: IonizeBayesNet,
    ckpt: dict,
    data_dir: Path,
    graphs: PackedGraphs,
    device: torch.device,
    lib_filter: int | None = None,
    use_lib_offset: bool = False,
) -> dict:
    """Evaluate zero-shot regression & presence calibration on a sidecar directory (`enveda_np_held` or `gnps`)."""
    mols_df = pl.read_parquet(data_dir / "molecules.parquet")
    mol_ids = mols_df["mol_id"].to_numpy().astype(np.int64)
    phys = np.load(data_dir / "physchem.npy")
    wo = np.load(data_dir / "wl_off.npy")
    wi = np.load(data_dir / "wl_idx.npy")
    wv = np.load(data_dir / "wl_val.npy")

    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    params = predict_molecules_batched(model, graphs, mol_ids, phys, wo, wi, wv, device, batch_size=1024, amp_dtype=amp_dtype)
    k = len(params)
    alpha_full = np.zeros((k, 6), dtype=np.float64)
    alpha_full[:, 1:] = params[:, SLICE_ALPHA]
    ce_p = params[:, SLICE_CE_BPI].astype(np.float64)
    pl_p = params[:, SLICE_PREC_LOGIT].astype(np.float64)
    pb_p = params[:, SLICE_PREC_BPI].astype(np.float64)
    pr_l = params[:, SLICE_PRESENCE].astype(np.float64)
    lib_a_off = np.asarray(ckpt["lib_alpha_off"], dtype=np.float64)
    lib_p_off = np.asarray(ckpt["lib_prec_off"], dtype=np.float64)

    out = {}

    # 1. Dual-polarity BPI log-ratio
    df = pl.read_parquet(data_dir / "pol_obs.parquet")
    if lib_filter is not None and len(df) > 0:
        df = df.filter(pl.col("lib_idx") == lib_filter)
    if len(df) >= 5:
        idxs = df["idx"].to_numpy()
        preds = np.empty(len(df), dtype=np.float64)
        for i, row in enumerate(df.iter_rows(named=True)):
            j = int(row["idx"])
            af = alpha_full[j : j + 1] + (lib_a_off[int(row["lib_idx"])][None, :] if use_lib_offset else 0.0)
            tp = _adduct_ce_term_np(af, ce_p[j : j + 1], int(row["add_pos"]), float(row["ce_pos"]), bool(row["step_pos"]))[0]
            tn = _adduct_ce_term_np(af, ce_p[j : j + 1], int(row["add_neg"]), float(row["ce_neg"]), bool(row["step_neg"]))[0]
            preds[i] = tp - tn
        out["pol_bpi"] = _reg_metrics(df["y_pol"].to_numpy(), preds)

    # 2. Adduct BPI log-ratios (all + per pair)
    df = pl.read_parquet(data_dir / "adduct_obs.parquet")
    if lib_filter is not None and len(df) > 0:
        df = df.filter(pl.col("lib_idx") == lib_filter)
    if len(df) >= 5:
        preds = np.empty(len(df), dtype=np.float64)
        for i, row in enumerate(df.iter_rows(named=True)):
            j = int(row["idx"])
            af = alpha_full[j : j + 1] + (lib_a_off[int(row["lib_idx"])][None, :] if use_lib_offset else 0.0)
            ta = _adduct_ce_term_np(af, ce_p[j : j + 1], int(row["add_a"]), float(row["ce_a"]), bool(row["step_a"]))[0]
            tb = _adduct_ce_term_np(af, ce_p[j : j + 1], int(row["add_b"]), float(row["ce_b"]), bool(row["step_b"]))[0]
            preds[i] = ta - tb
        y_all = df["y_ratio"].to_numpy()
        out["adduct_all"] = _reg_metrics(y_all, preds)
        for name, a_id in [("Na_H", 2), ("NH4_H", 3), ("Form_MH", 4)]:
            m = df["add_a"].to_numpy() == a_id
            if m.sum() >= 5:
                out[f"adduct_{name}"] = _reg_metrics(y_all[m], preds[m])

    # 3. Single-CE BPI decay
    df = pl.read_parquet(data_dir / "ce_obs.parquet")
    if lib_filter is not None and len(df) > 0:
        df = df.filter(pl.col("lib_idx") == lib_filter)
    if len(df) >= 5:
        idxs = df["idx"].to_numpy()
        pol = df["pol"].to_numpy()
        clo = df["ce_lo"].to_numpy()
        chi = df["ce_hi"].to_numpy()
        c1 = np.where(pol == 0, ce_p[idxs, 0], ce_p[idxs, 3])
        c2 = np.where(pol == 0, ce_p[idxs, 1], ce_p[idxs, 4])
        xlo = (np.clip(clo, 5.0, 120.0) - 20.0) / 40.0
        xhi = (np.clip(chi, 5.0, 120.0) - 20.0) / 40.0
        preds = (c1 * xhi + c2 * xhi * xhi) - (c1 * xlo + c2 * xlo * xlo)
        out["ce_bpi"] = _reg_metrics(df["y_ce"].to_numpy(), preds)

    # 4. Stepped-vs-single CE BPI
    df = pl.read_parquet(data_dir / "step_obs.parquet")
    if lib_filter is not None and len(df) > 0:
        df = df.filter(pl.col("lib_idx") == lib_filter)
    if len(df) >= 5:
        idxs = df["idx"].to_numpy()
        pol = df["pol"].to_numpy()
        cs = df["ce_sgl"].to_numpy()
        c1 = np.where(pol == 0, ce_p[idxs, 0], ce_p[idxs, 3])
        c2 = np.where(pol == 0, ce_p[idxs, 1], ce_p[idxs, 4])
        ds = np.where(pol == 0, ce_p[idxs, 2], ce_p[idxs, 5])
        x = (np.clip(cs, 5.0, 120.0) - 20.0) / 40.0
        preds = _step_curve_np(c1, c2, ds) - (c1 * x + c2 * x * x)
        out["step_bpi"] = _reg_metrics(df["y_step"].to_numpy(), preds)

    # 5. Precursor survival logit & BPI-weighted precursor survival
    df = pl.read_parquet(data_dir / "prec_obs.parquet")
    if lib_filter is not None and len(df) > 0:
        df = df.filter(pl.col("lib_idx") == lib_filter)
    if len(df) >= 5:
        idxs = df["idx"].to_numpy()
        pol = df["pol"].to_numpy()
        ce = df["ce"].to_numpy()
        p0 = np.where(pol == 0, pl_p[idxs, 0], pl_p[idxs, 3])
        p1 = np.where(pol == 0, pl_p[idxs, 1], pl_p[idxs, 4])
        p2 = np.where(pol == 0, pl_p[idxs, 2], pl_p[idxs, 5])
        x = (np.clip(ce, 5.0, 120.0) - 20.0) / 40.0
        off = lib_p_off[df["lib_idx"].to_numpy(), pol] if use_lib_offset else 0.0
        preds = p0 + p1 * x + p2 * x * x + off
        out["prec_logit"] = _reg_metrics(df["y_logit"].to_numpy(), preds)

    df = pl.read_parquet(data_dir / "prec_bpi_obs.parquet")
    if lib_filter is not None and len(df) > 0:
        df = df.filter(pl.col("lib_idx") == lib_filter)
    if len(df) >= 5:
        idxs = df["idx"].to_numpy()
        pol = df["pol"].to_numpy()
        clo = df["ce_lo"].to_numpy()
        chi = df["ce_hi"].to_numpy()
        q1 = np.where(pol == 0, pb_p[idxs, 0], pb_p[idxs, 2])
        q2 = np.where(pol == 0, pb_p[idxs, 1], pb_p[idxs, 3])
        xlo = (np.clip(clo, 5.0, 120.0) - 20.0) / 40.0
        xhi = (np.clip(chi, 5.0, 120.0) - 20.0) / 40.0
        preds = (q1 * xhi + q2 * xhi * xhi) - (q1 * xlo + q2 * xlo * xlo)
        out["prec_bpi"] = _reg_metrics(df["y_pbpi"].to_numpy(), preds)

    # 6. Systematic polarity & adduct presence AUROC
    df = pl.read_parquet(data_dir / "presence.parquet")
    if lib_filter is not None and len(df) > 0:
        df = df.filter(pl.col("lib_idx") == lib_filter)
    if len(df) >= 10:
        idxs = df["idx"].to_numpy()
        pres_auroc = {}
        for ci, col in enumerate(("has_pos", "has_neg", "has_Na", "has_NH4", "has_Form", "has_Cl")):
            yt = df[col].to_numpy()
            if yt.min() < yt.max():
                pres_auroc[col] = {
                    "n_pos": int(yt.sum()),
                    "n": int(len(yt)),
                    "auroc": round(float(roc_auc_score(yt, pr_l[idxs, ci])), 4),
                }
        out["presence_auroc"] = pres_auroc

    return out


class CorpusScanLookup:
    """Fast lookup of corpus `ScanInput` by corpus row index `0..2184775` (includes precomputed `prec_tic`)."""

    def __init__(self, needed_rows: np.ndarray):
        uniq = np.unique(needed_rows.astype(np.int64))
        meta = pl.read_parquet(
            CORPUS_SPECTRA,
            columns=["lib", "adduct", "mode", "base_peak_intensity", "ce"],
        ).with_row_index("row_idx")
        sub = meta.filter(pl.col("row_idx").is_in(uniq.tolist()))
        store = SpectrumStore()
        r_arr = sub["row_idx"].to_numpy().astype(np.int64)
        pt_arr = compute_prec_tic_numba(store.mz, store.intensity, store.peak_off, store.precursor_mz, r_arr)

        self.by_row: dict[int, ScanInput] = {}
        libs = sub["lib"].to_list()
        adducts = sub["adduct"].to_list()
        modes = sub["mode"].to_list()
        bpis = sub["base_peak_intensity"].to_numpy()
        ces = sub["ce"].to_list()
        for i, r in enumerate(r_arr):
            self.by_row[int(r)] = ScanInput(
                adduct=adducts[i],
                mode=modes[i],
                bpi=float(bpis[i]) if bpis[i] is not None else float("nan"),
                ce=tuple(ces[i]) if ces[i] is not None else (),
                prec_tic=float(pt_arr[i]),
                is_gnps=(libs[i] == "gnps"),
            )

    def bag_obs(self, scan_rows: list[int]) -> BagObservation:
        scans = [self.by_row[int(s)] for s in scan_rows if int(s) in self.by_row]
        return extract_bag_observation(scans)


def predict_unique_pack_rows(
    model: IonizeBayesNet,
    packed_dir: Path,
    rows_needed: np.ndarray,
    device: torch.device,
) -> tuple[dict[int, int], np.ndarray]:
    """Predict `(U, 33)` parameters once per unique row in `packed_dir`."""
    uniq = np.unique(rows_needed.astype(np.int64))
    graphs = PackedGraphs.open(packed_dir)
    phys, wo, wi, wv = extract_physchem_and_wl(graphs, uniq, wl_dim=WL_DIM)
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    params = predict_molecules_batched(model, graphs, uniq, phys, wo, wi, wv, device, batch_size=1024, amp_dtype=amp_dtype)
    row_to_u = {int(r): i for i, r in enumerate(uniq)}
    return row_to_u, params


def score_panel_table(
    cand_df: pl.DataFrame,  # must have bag_col, row, key, is_true
    bag_col: str,
    obs_by_bag: dict[int, BagObservation],
    row_to_u: dict[int, int],
    u_params: np.ndarray,
    lsb: np.ndarray,
    nu: np.ndarray,
    use_hetero: bool = False,
) -> dict[str, np.ndarray]:
    """Score every row in `cand_df` (assumed sorted by `bag_col`), returning dict of score arrays."""
    bags = cand_df[bag_col].to_numpy()
    rows = cand_df["row"].to_numpy()
    n = len(rows)
    begins = np.flatnonzero(np.r_[True, np.diff(bags) != 0])
    ends = np.r_[begins[1:], n]

    ch_names = (
        "ll_pol", "ll_adduct", "ll_ce_bpi", "ll_step_bpi", "ll_bpi_only",
        "ll_prec_logit", "ll_prec_bpi", "ll_prec_surv",
        "ll_pres_full", "ll_pres_obs", "ll_pres_minor",
    )
    out = {c: np.zeros(n, dtype=np.float64) for c in ch_names}
    u_idx = np.fromiter((row_to_u[int(r)] for r in rows), dtype=np.int64, count=n)

    for b0, b1 in zip(begins, ends):
        bid = int(bags[b0])
        obs = obs_by_bag.get(bid)
        if obs is None:
            continue
        p = u_params[u_idx[b0:b1]]
        sc = score_bag(p, obs, lsb, nu, use_hetero=use_hetero)
        for c in ch_names:
            out[c][b0:b1] = sc[c]
    out["ll_bpi_prec"] = out["ll_bpi_only"] + 0.5 * out["ll_prec_surv"]
    out["ll_bpi_pres_minor"] = out["ll_bpi_only"] + 0.5 * out["ll_pres_minor"]
    out["ll_full"] = out["ll_bpi_only"] + 0.5 * out["ll_prec_surv"] + 0.5 * out["ll_pres_full"]
    return out


def compute_bag_rr(
    bags: np.ndarray,
    is_true: np.ndarray,
    scores: np.ndarray,
    keys: np.ndarray,
    all_bag_ids: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    begins = np.flatnonzero(np.r_[True, np.diff(bags) != 0])
    uniq_b = bags[begins]
    rr = np.nan_to_num(grouped_rr(begins, is_true, scores, keys), nan=0.0)
    if all_bag_ids is None:
        return uniq_b, rr
    rr_map = dict(zip(uniq_b.tolist(), rr.tolist()))
    full_rr = np.array([rr_map.get(int(b), 0.0) for b in all_bag_ids], dtype=np.float64)
    return all_bag_ids, full_rr


def oof_blend_lift(
    bags: np.ndarray,
    is_true: np.ndarray,
    keys: np.ndarray,
    base_scores: np.ndarray,
    add_scores: np.ndarray,
    bag_ids_meta: np.ndarray,
    families_meta: np.ndarray,
    alphas: tuple[float, ...] = (0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0),
    n_folds: int = 5,
) -> dict:
    """Strict 5-fold family-grouped OOF weight selection + canonical fixed alpha=1.0 read."""
    _, base_rr = compute_bag_rr(bags, is_true, base_scores, keys, all_bag_ids=bag_ids_meta)
    # Precompute RR grid for all alphas
    grid_rr = {}
    for a in alphas:
        _, grid_rr[a] = compute_bag_rr(bags, is_true, base_scores + a * add_scores, keys, all_bag_ids=bag_ids_meta)

    # Family-grouped deterministic folds
    uniq_fams = np.unique(families_meta)
    fam_to_fold = {f: i % n_folds for i, f in enumerate(uniq_fams)}
    folds = np.array([fam_to_fold[f] for f in families_meta], dtype=np.int64)

    oof_rr = np.zeros_like(base_rr)
    fold_alphas = []
    for k in range(n_folds):
        tr = folds != k
        te = folds == k
        best_a = max(alphas, key=lambda a: float(grid_rr[a][tr].mean()))
        fold_alphas.append(best_a)
        oof_rr[te] = grid_rr[best_a][te]

    fixed1_rr = grid_rr[1.0] if 1.0 in grid_rr else grid_rr[alphas[len(alphas) // 2]]
    best_fixed_a = max(alphas, key=lambda a: float(grid_rr[a].mean()))

    # Exact HIT hurt vs MISS gain breakdown (using OOF blend)
    base_hit = base_rr >= 0.9999
    base_miss = ~base_hit
    diff_oof = oof_rr - base_rr
    hit_hurt = float(diff_oof[base_hit].sum() / len(base_rr)) if base_hit.any() else 0.0
    miss_gain = float(diff_oof[base_miss].sum() / len(base_rr)) if base_miss.any() else 0.0

    return {
        "base_mrr25": round(float(base_rr.mean()), 5),
        "oof_mrr25": round(float(oof_rr.mean()), 5),
        "oof_delta": family_bootstrap_ci(diff_oof, families_meta),
        "oof_fold_alphas": fold_alphas,
        "fixed1_mrr25": round(float(fixed1_rr.mean()), 5),
        "fixed1_delta": family_bootstrap_ci(fixed1_rr - base_rr, families_meta),
        "best_in_sample_alpha": best_fixed_a,
        "hit_hurt": round(hit_hurt, 5),
        "miss_gain": round(miss_gain, 5),
        "n_improved": int((diff_oof > 1e-9).sum()),
        "n_hurt": int((diff_oof < -1e-9).sum()),
        "_base_rr": base_rr,
        "_oof_rr": oof_rr,
    }


def _spearman_per_bag(
    bags: np.ndarray,
    s_right: np.ndarray,
    s_perm: np.ndarray,
    active_only: bool = False,
) -> dict[str, float]:
    begins = np.flatnonzero(np.r_[True, np.diff(bags) != 0])
    ends = np.r_[begins[1:], len(bags)]
    rhos = []
    rhos_active = []
    for b0, b1 in zip(begins, ends):
        a = s_right[b0:b1]
        b = s_perm[b0:b1]
        sa = float(np.std(a))
        sb = float(np.std(b))
        if sa > 1e-12 and sb > 1e-12:
            r = float(spearmanr(a, b).statistic)
            if math.isfinite(r):
                rhos.append(r)
                rhos_active.append(r)
        elif not active_only:
            # One or both constant zero -> zero rank correlation!
            rhos.append(0.0)
    return {
        "n_all": int(len(rhos)),
        "n_both_active": int(len(rhos_active)),
        "median_rho_all": round(float(np.median(rhos)) if rhos else 0.0, 5),
        "mean_rho_all": round(float(np.mean(rhos)) if rhos else 0.0, 5),
        "median_rho_both_active": round(float(np.median(rhos_active)) if rhos_active else 0.0, 5),
    }


def run_within_formula_swapguard(
    cand_df: pl.DataFrame,
    bag_col: str,
    bag_meta: pl.DataFrame,  # bag_col, truth_formula
    obs_by_bag: dict[int, BagObservation],
    row_to_u: dict[int, int],
    u_params: np.ndarray,
    lsb: np.ndarray,
    nu: np.ndarray,
    channels: tuple[str, ...],
    n_seeds: int = 10,
    use_hetero: bool = False,
) -> dict:
    """Permute observed ionization/BPI vectors across same-formula (fallback: active-pool derangement) queries."""
    bags_arr = cand_df[bag_col].to_numpy()
    is_true = cand_df["is_true"].to_numpy()
    keys = cand_df["key"].to_numpy()
    right_sc = score_panel_table(cand_df, bag_col, obs_by_bag, row_to_u, u_params, lsb, nu, use_hetero=use_hetero)

    meta_bids = bag_meta[bag_col].to_list()
    meta_forms = bag_meta["truth_formula"].to_list()
    by_form: dict[str, list[int]] = {}
    for b, f in zip(meta_bids, meta_forms):
        by_form.setdefault(f, []).append(int(b))

    # Build derangements: within-formula wherever len >= 2, else across remaining queries
    multi_form_bids = [b for f, lst in by_form.items() if len(lst) >= 2 for b in lst]
    single_form_bids = [b for f, lst in by_form.items() if len(lst) == 1 for b in lst]

    out = {c: {"perm_mrrs": [], "median_rhos": [], "median_rhos_active": []} for c in channels}
    for c in channels:
        _, rr_r = compute_bag_rr(bags_arr, is_true, right_sc[c], keys)
        out[c]["right_mrr25"] = round(float(rr_r.mean()), 5)

    for seed in range(n_seeds):
        rng = np.random.default_rng(1000 + seed)
        perm_obs: dict[int, BagObservation] = {}
        # Within-formula derangements
        for f, lst in by_form.items():
            if len(lst) >= 2:
                # Guaranteed derangement via random cycle
                p = list(rng.permutation(lst))
                for i, src_b in enumerate(p):
                    dst_b = p[(i + 1) % len(p)]
                    perm_obs[int(dst_b)] = obs_by_bag[int(src_b)]
        # Derangement across single-formula queries
        if len(single_form_bids) >= 2:
            p = list(rng.permutation(single_form_bids))
            for i, src_b in enumerate(p):
                dst_b = p[(i + 1) % len(p)]
                perm_obs[int(dst_b)] = obs_by_bag[int(src_b)]
        elif len(single_form_bids) == 1 and multi_form_bids:
            perm_obs[int(single_form_bids[0])] = obs_by_bag[int(multi_form_bids[0])]

        perm_sc = score_panel_table(cand_df, bag_col, perm_obs, row_to_u, u_params, lsb, nu, use_hetero=use_hetero)
        for c in channels:
            _, rr_p = compute_bag_rr(bags_arr, is_true, perm_sc[c], keys)
            sp = _spearman_per_bag(bags_arr, right_sc[c], perm_sc[c])
            out[c]["perm_mrrs"].append(float(rr_p.mean()))
            out[c]["median_rhos"].append(sp["median_rho_all"])
            out[c]["median_rhos_active"].append(sp["median_rho_both_active"])

    summary = {"n_queries": len(meta_bids), "n_same_formula_swapped": len(multi_form_bids), "n_seeds": n_seeds, "channels": {}}
    for c in channels:
        pm = np.array(out[c]["perm_mrrs"])
        mr = np.array(out[c]["median_rhos"])
        mra = np.array(out[c]["median_rhos_active"])
        pass_guard = bool((pm.mean() <= 0.100) and (mr.mean() <= 0.05))
        summary["channels"][c] = {
            "right_mrr25": out[c]["right_mrr25"],
            "perm_mrr25_mean": round(float(pm.mean()), 5),
            "perm_mrr25_max": round(float(pm.max()), 5),
            "median_rho_mean": round(float(mr.mean()), 5),
            "median_rho_max": round(float(mr.max()), 5),
            "median_rho_active_mean": round(float(mra.mean()), 5),
            "pass_swapguard": pass_guard,
        }
    return summary


def bench_fp16_t4_safety(model: IonizeBayesNet, packed_dir: Path, device: torch.device, n_mols: int = 25000) -> dict:
    """Benchmark FP16 inference speed, VRAM, and numerical safety (0 NaNs) on real W1 candidates."""
    graphs = PackedGraphs.open(packed_dir)
    n = min(n_mols, len(graphs))
    rows = np.arange(n, dtype=np.int64)
    t_feat0 = time.perf_counter()
    phys, wo, wi, wv = extract_physchem_and_wl(graphs, rows, wl_dim=WL_DIM)
    t_feat = time.perf_counter() - t_feat0

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    pred = predict_molecules_batched(model, graphs, rows, phys, wo, wi, wv, device, batch_size=1024, amp_dtype=torch.float16)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t_gpu = time.perf_counter() - t0
    peak_vram = (torch.cuda.max_memory_allocated(device) / (1024**3)) if device.type == "cuda" else 0.0
    n_nonfinite = int((~np.isfinite(pred)).sum())
    return {
        "n_mols": int(n),
        "n_nonfinite": n_nonfinite,
        "feat_cpu_s": round(t_feat, 3),
        "gpu_fp16_s": round(t_gpu, 3),
        "mols_per_s_gpu": round(n / max(t_gpu, 1e-6), 1),
        "peak_vram_gib": round(peak_vram, 3),
    }


def evaluate_all(
    sidecar_dir: Path,
    v4_ckpt: Path,
    e180_ckpt: Path,
    out_dir: Path,
    use_hetero: bool = False,
) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    corpus_graphs = PackedGraphs.open(CORPUS_MOLSTORE)

    results: dict = {"use_hetero": use_hetero}

    # --- 1. Cross-library & Held-Out Calibration (BOTH e180-only and v4-full!) ---
    e180_model, e180_meta = load_checkpoint(e180_ckpt, device)
    v4_model, v4_meta = load_checkpoint(v4_ckpt, device)

    results["calibration"] = {
        "e180_only_to_enveda_np": eval_calibration_on_dir(
            e180_model, e180_meta, sidecar_dir / "enveda_np_held", corpus_graphs, device, use_lib_offset=False
        ),
        "e180_only_to_gnps_clean": eval_calibration_on_dir(
            e180_model, e180_meta, sidecar_dir, corpus_graphs, device,
            lib_filter=TRAIN_LIB_TO_IDX["gnps"], use_lib_offset=False,
        ),
        "v4_full_to_enveda_np": eval_calibration_on_dir(
            v4_model, v4_meta, sidecar_dir / "enveda_np_held", corpus_graphs, device, use_lib_offset=False
        ),
    }
    print("=== Calibration on enveda-np-examples (v4-full) ===", flush=True)
    print(json.dumps(results["calibration"]["v4_full_to_enveda_np"], indent=2), flush=True)
    print("=== Pure Cross-Library Transfer (e180-only -> gnps & enveda-np) ===", flush=True)
    print(json.dumps(results["calibration"]["e180_only_to_gnps_clean"], indent=2), flush=True)

    # Use v4-full as primary model for full panel scoring, SwapGuard, and additive lifts
    lsb = np.asarray(v4_meta["log_sigma_base"], dtype=np.float64)
    nu = np.asarray(v4_meta["nu"], dtype=np.float64)

    # Collect all corpus scan indices needed across W1 and NP500 (right & perm)
    w1_bags = pl.read_parquet(W1_EVAL / "bags.parquet").filter(pl.col("variant") == "primary").sort("bag_id")
    ql = pl.read_parquet(NP500_ROOT / "query_list.parquet")
    qr = pl.read_parquet(NP500_ROOT / "queries.parquet")
    qp = pl.read_parquet(NP500_ROOT / "queries_perm.parquet")
    rq = pl.read_parquet(ROSTER_V2, columns=["qid", "scans"])
    ql_j = ql.join(rq, left_on="roster_qid", right_on="qid", how="left")
    # Build exact local->corpus spectrum mapping for NP500 (verified 3618/3618 exact match!)
    local_to_corpus: dict[int, int] = {}
    for loc_list, corp_list in zip(qr["spectra"].to_list(), ql_j["scans"].to_list()):
        for ls, cs in zip(loc_list, corp_list):
            local_to_corpus[int(ls)] = int(cs)

    needed_corpus_scans = set()
    for sids in w1_bags["spectra"].to_list():
        needed_corpus_scans.update(int(s) for s in sids)
    for sids in ql_j["scans"].to_list():
        needed_corpus_scans.update(int(s) for s in sids)
    for sids in qp["spectra"].to_list():
        for ls in sids:
            if int(ls) in local_to_corpus:
                needed_corpus_scans.add(local_to_corpus[int(ls)])

    scan_lookup = CorpusScanLookup(np.array(sorted(needed_corpus_scans), dtype=np.int64))

    # --- 2. W1 Panel (2,750 bags: W1 all, W1 disjoint, W1 np = enveda-np-examples, W1 pub, W1 e180) ---
    # Note: `lists_s3.parquet`'s `row` indexes eval_v2g, whereas `w1-packed/packed` is indexed by `w1_fwd["row"]` (0..341524)!
    w1_lists = pl.read_parquet(W1_EVAL / "lists_s3.parquet").drop("row").sort(["bag_id", "qid", "ik14"])
    w1_fwd = pl.read_parquet(FWD_V4_DIR / "w1.parquet", columns=["bag_id", "qid", "ik14", "row", "forward_v3_ll"])
    w1_e2e = pl.read_parquet(E2E_V102_DIR / "w1.parquet", columns=["bag_id", "qid", "ik14", "score"]).rename({"score": "e2e_v10_2"})
    w1_base = pl.read_parquet(W1_EVAL / "baselines.parquet", columns=["bag_id", "qid", "ik14", "w1_e_m1_2q", "w1_e_m1_noprov_2q"])
    w1_df = (
        w1_lists.join(w1_fwd, on=["bag_id", "qid", "ik14"], how="left", validate="1:1")
        .join(w1_e2e, on=["bag_id", "qid", "ik14"], how="left", validate="1:1")
        .join(w1_base, on=["bag_id", "qid", "ik14"], how="left", validate="1:1")
        .sort(["bag_id", "qid", "ik14"])
    )
    w1_obs = {int(r["bag_id"]): scan_lookup.bag_obs(r["spectra"]) for r in w1_bags.iter_rows(named=True)}

    # Quarantine & exact_donor flags for W1 disjoint (matching e2e_v10_2/read.py)
    from scripts.iso_rag.donor_signal_audit import quarantine, read as read_json
    w1_spec = read_json(W1_EVAL / "eval.json")
    quar_mask, _ = quarantine(
        ISO_RAG_BASE / "wide-donors", w1_bags, w1_spec["outputs"]["bags.parquet"], receipt.file_digest(W1_EVAL / "eval.json")
    )
    sc_side = ISO_RAG_BASE / "v4-flash-sidecars/w1-r25"
    pres_d = np.load(sc_side / "same_key.npy", mmap_mode="r")
    keys_d = np.load(sc_side / "candidate_keys.npy", mmap_mode="r")
    exact_bids = set(np.unique(keys_d[pres_d.any(1), 0]).tolist())

    w1_r2u, w1_params = predict_unique_pack_rows(v4_model, W1_PACKED, w1_df["row"].to_numpy(), device)
    w1_scores = score_panel_table(w1_df, "bag_id", w1_obs, w1_r2u, w1_params, lsb, nu, use_hetero=use_hetero)
    w1_scores["ll_bpi_prec"] = w1_scores["ll_bpi_only"] + 0.5 * w1_scores["ll_prec_surv"]
    w1_scores["ll_bpi_pres_minor"] = w1_scores["ll_bpi_only"] + 0.5 * w1_scores["ll_pres_minor"]
    w1_scores["ll_full"] = w1_scores["ll_bpi_only"] + 0.5 * w1_scores["ll_prec_surv"] + 0.5 * w1_scores["ll_pres_full"]

    # Build W1 per-bag stratum masks
    w1_bids = w1_bags["bag_id"].to_numpy()
    w1_fams = w1_bags["family"].to_numpy()
    w1_pools = w1_bags["pool"].to_numpy()
    w1_is_disj = (~quar_mask.to_numpy()) & np.array([int(b) not in exact_bids for b in w1_bids])
    w1_has_pol_bpi = np.array([w1_obs[int(b)].pol_obs is not None for b in w1_bids])
    w1_has_add_bpi = np.array([len(w1_obs[int(b)].adduct_obs) > 0 for b in w1_bids])
    w1_has_ce_bpi = np.array([len(w1_obs[int(b)].ce_bpi_obs) > 0 for b in w1_bids])
    w1_has_any_bpi = np.array([w1_obs[int(b)].has_bpi_ratio for b in w1_bids])

    w1_strata = {
        "all": np.ones(len(w1_bids), dtype=bool),
        "disjoint": w1_is_disj,
        "w1_np_all": (w1_pools == "np"),
        "w1_np_dual_pol_bpi": (w1_pools == "np") & w1_has_pol_bpi,
        "w1_np_multi_ce_bpi": (w1_pools == "np") & w1_has_ce_bpi,
        "w1_np_any_bpi": (w1_pools == "np") & w1_has_any_bpi,
        "w1_pub_all": (w1_pools == "pub"),
        "w1_e180_all": (w1_pools == "e180"),
        "dual_pol_bpi": w1_has_pol_bpi,
        "multi_adduct_bpi": w1_has_add_bpi,
        "multi_ce_bpi": w1_has_ce_bpi,
        "any_bpi_ratio": w1_has_any_bpi,
        "disjoint_any_bpi": w1_is_disj & w1_has_any_bpi,
        "disjoint_dual_pol_bpi": w1_is_disj & w1_has_pol_bpi,
    }

    w1_bag_arr = w1_df["bag_id"].to_numpy()
    w1_true = w1_df["is_true"].to_numpy()
    w1_keys = w1_df["key"].to_numpy()
    w1_res: dict = {"standalone": {}, "additive": {}}
    for ch in ("ll_bpi_only", "ll_pol", "ll_ce_bpi", "ll_adduct", "ll_prec_surv", "ll_pres_minor", "ll_pres_full", "ll_bpi_prec", "ll_bpi_pres_minor", "ll_full"):
        _, rr = compute_bag_rr(w1_bag_arr, w1_true, w1_scores[ch], w1_keys, all_bag_ids=w1_bids)
        w1_res["standalone"][ch] = {st: {"n": int(m.sum()), "mrr25": round(float(rr[m].mean()), 5)} for st, m in w1_strata.items() if m.sum() > 0}

    for base_col, base_name in [
        ("forward_v3_ll", "forward_v4_0"),
        ("e2e_v10_2", "e2e_v10_2"),
        ("w1_e_m1_2q", "v7_fix"),
        ("w1_e_m1_noprov_2q", "v7_fix_noprov"),
    ]:
        b_arr = w1_df[base_col].fill_null(-1e9).to_numpy().astype(np.float64)
        w1_res["additive"][base_name] = {}
        for ch in ("ll_bpi_only", "ll_bpi_prec", "ll_bpi_pres_minor", "ll_full"):
            bl = oof_blend_lift(w1_bag_arr, w1_true, w1_keys, b_arr, w1_scores[ch], w1_bids, w1_fams)
            base_rr, oof_rr = bl.pop("_base_rr"), bl.pop("_oof_rr")
            bl["strata"] = {}
            for st, m in w1_strata.items():
                if m.sum() >= 5:
                    bl["strata"][st] = {
                        "base_mrr25": round(float(base_rr[m].mean()), 5),
                        "oof_mrr25": round(float(oof_rr[m].mean()), 5),
                        "delta": family_bootstrap_ci((oof_rr - base_rr)[m], w1_fams[m]),
                    }
            w1_res["additive"][base_name][ch] = bl
    results["w1"] = w1_res

    # SwapGuard on W1 np (enveda-np-examples, n=250!)
    w1_np_bids = set(w1_bags.filter(pl.col("pool") == "np")["bag_id"].to_list())
    w1_np_df = w1_df.filter(pl.col("bag_id").is_in(list(w1_np_bids))).sort(["bag_id", "qid", "ik14"])
    w1_np_meta = w1_bags.filter(pl.col("pool") == "np").select("bag_id", "truth_formula")
    results["swapguard_enveda_np"] = run_within_formula_swapguard(
        w1_np_df, "bag_id", w1_np_meta, w1_obs, w1_r2u, w1_params, lsb, nu,
        channels=("ll_bpi_only", "ll_pol", "ll_ce_bpi", "ll_bpi_prec", "ll_pres_minor", "ll_pres_full"),
        n_seeds=10, use_hetero=use_hetero,
    )

    # --- 3. NP500-table & NP500-table_perm (Official SwapGuard + Additive Lifts!) + NP500-k128 ---
    np_tbl_r = pl.read_parquet(FWD_V4_DIR / "np500-table.parquet")
    np_tbl_p = pl.read_parquet(FWD_V4_DIR / "np500-table_perm.parquet")
    np_truth_r = pl.read_parquet(NP500_ROOT / "table/table.parquet", columns=["qid", "ik14", "is_true"]).unique(["qid", "ik14"])
    np_truth_p = pl.read_parquet(NP500_ROOT / "table_perm/table.parquet", columns=["qid", "ik14", "is_true"]).unique(["qid", "ik14"])
    np_e2e_r = pl.read_parquet(E2E_V102_DIR / "np500-table-k64.parquet", columns=["qid", "ik14", "score"]).rename({"score": "e2e_v10_2"})
    np_e2e_p = pl.read_parquet(E2E_V102_DIR / "np500-table_perm-k64.parquet", columns=["qid", "ik14", "score"]).rename({"score": "e2e_v10_2"})

    np_r_df = (
        np_tbl_r.join(np_truth_r, on=["qid", "ik14"], how="left", validate="1:1")
        .join(np_e2e_r, on=["qid", "ik14"], how="left", validate="1:1")
        .with_columns(pl.col("ik14").alias("key"))
        .sort(["qid", "ik14"])
    )
    np_p_df = (
        np_tbl_p.join(np_truth_p, on=["qid", "ik14"], how="left", validate="1:1")
        .join(np_e2e_p, on=["qid", "ik14"], how="left", validate="1:1")
        .with_columns(pl.col("ik14").alias("key"))
        .sort(["qid", "ik14"])
    )

    # Build NP500 right & perm observations
    np500_obs_r: dict[int, BagObservation] = {}
    for row in ql_j.iter_rows(named=True):
        np500_obs_r[int(row["qid"])] = scan_lookup.bag_obs(row["scans"])
    np500_obs_p: dict[int, BagObservation] = {}
    for row in qp.iter_rows(named=True):
        corp_scans = [local_to_corpus[int(s)] for s in row["spectra"] if int(s) in local_to_corpus]
        np500_obs_p[int(row["qid"])] = scan_lookup.bag_obs(corp_scans)

    # Also load NP500-k128
    npk_bags = pl.read_parquet(NP500_K128_EVAL / "bags.parquet").filter(pl.col("variant") == "primary").sort("bag_id")
    npk_lists = pl.read_parquet(NP500_K128_EVAL / "lists_s3.parquet").filter(
        pl.col("bag_id").is_in(npk_bags["bag_id"].implode())
    )
    npk_fwd = pl.read_parquet(FWD_V4_DIR / "np500-k128.parquet", columns=["bag_id", "qid", "ik14", "forward_v3_ll"])
    npk_e2e = pl.read_parquet(E2E_V102_DIR / "np500-k128.parquet", columns=["bag_id", "qid", "ik14", "score"]).rename({"score": "e2e_v10_2"})
    npk_df = (
        npk_lists.join(npk_fwd, on=["bag_id", "qid", "ik14"], how="left", validate="1:1")
        .join(npk_e2e, on=["bag_id", "qid", "ik14"], how="left", validate="1:1")
        .sort(["bag_id", "qid", "ik14"])
    )

    all_np_rows = np.concatenate([np_r_df["row"].to_numpy(), np_p_df["row"].to_numpy(), npk_df["row"].to_numpy()])
    np_r2u, np_params = predict_unique_pack_rows(v4_model, NP500_PACKED, all_np_rows, device)

    np_r_sc = score_panel_table(np_r_df, "qid", np500_obs_r, np_r2u, np_params, lsb, nu, use_hetero=use_hetero)
    np_p_sc = score_panel_table(np_p_df, "qid", np500_obs_p, np_r2u, np_params, lsb, nu, use_hetero=use_hetero)
    for sc in (np_r_sc, np_p_sc):
        sc["ll_bpi_prec"] = sc["ll_bpi_only"] + 0.5 * sc["ll_prec_surv"]
        sc["ll_bpi_pres_minor"] = sc["ll_bpi_only"] + 0.5 * sc["ll_pres_minor"]
        sc["ll_full"] = sc["ll_bpi_only"] + 0.5 * sc["ll_prec_surv"] + 0.5 * sc["ll_pres_full"]

    # Official NP500 table vs table_perm SwapGuard (standalone + blended!)
    np_qids = np_r_df["qid"].to_numpy()
    np_r_true = np_r_df["is_true"].to_numpy()
    np_r_keys = np_r_df["key"].to_numpy()
    np_p_qids = np_p_df["qid"].to_numpy()
    np_p_true = np_p_df["is_true"].to_numpy()
    np_p_keys = np_p_df["key"].to_numpy()

    # Common (qid, ik14) join for exact Spearman rho between right and perm
    r_idx_df = np_r_df.with_row_index("ri").select("qid", "ik14", "ri")
    p_idx_df = np_p_df.with_row_index("pi").select("qid", "ik14", "pi")
    common_rp = r_idx_df.join(p_idx_df, on=["qid", "ik14"], how="inner").sort("qid")
    c_qids = common_rp["qid"].to_numpy()
    c_ri = common_rp["ri"].to_numpy()
    c_pi = common_rp["pi"].to_numpy()

    np_fam_map = dict(zip(npk_bags["qid"].to_list(), npk_bags["family"].to_list()))
    np_uniq_qids = np.unique(np_qids)
    np_fams = np.array([np_fam_map[int(q)] for q in np_uniq_qids])
    np_has_pol = np.array([np500_obs_r[int(q)].pol_obs is not None for q in np_uniq_qids])
    np_has_add = np.array([len(np500_obs_r[int(q)].adduct_obs) > 0 for q in np_uniq_qids])
    np_has_ce = np.array([len(np500_obs_r[int(q)].ce_bpi_obs) > 0 for q in np_uniq_qids])
    np_has_any = np.array([np500_obs_r[int(q)].has_bpi_ratio for q in np_uniq_qids])
    np_strata = {
        "all": np.ones(len(np_uniq_qids), dtype=bool),
        "dual_pol_bpi": np_has_pol,
        "multi_adduct_bpi": np_has_add,
        "multi_ce_bpi": np_has_ce,
        "any_bpi_ratio": np_has_any,
    }

    sg_official = {}
    for ch in ("ll_bpi_only", "ll_pol", "ll_ce_bpi", "ll_bpi_prec", "ll_pres_minor", "ll_pres_obs", "ll_pres_full", "ll_bpi_pres_minor", "ll_full"):
        _, rr_r = compute_bag_rr(np_qids, np_r_true, np_r_sc[ch], np_r_keys)
        _, rr_p = compute_bag_rr(np_p_qids, np_p_true, np_p_sc[ch], np_p_keys)
        sp = _spearman_per_bag(c_qids, np_r_sc[ch][c_ri], np_p_sc[ch][c_pi])
        sg_official[ch] = {
            "right_mrr25": round(float(rr_r.mean()), 5),
            "right_strata": {st: {"n": int(m.sum()), "mrr25": round(float(rr_r[m].mean()), 5)} for st, m in np_strata.items() if m.sum() > 0},
            "perm_mrr25": round(float(rr_p.mean()), 5),
            **sp,
            "pass_swapguard": bool((rr_p.mean() <= 0.100) and (sp["median_rho_all"] <= 0.05)),
        }
    results["swapguard_np500_official"] = sg_official

    # Within-formula ionization permutation SwapGuard on NP500-table
    np_meta_f = ql.select(pl.col("qid"), pl.col("formula").alias("truth_formula")).sort("qid")
    results["swapguard_np500_within_formula"] = run_within_formula_swapguard(
        np_r_df, "qid", np_meta_f, np500_obs_r, np_r2u, np_params, lsb, nu,
        channels=("ll_bpi_only", "ll_pol", "ll_ce_bpi", "ll_bpi_prec", "ll_pres_minor", "ll_pres_full"),
        n_seeds=10, use_hetero=use_hetero,
    )

    # NP500-table additive lifts on Forward-v4.0 and E2E v10.2 (plus blended SwapGuard!)
    np_tbl_add = {}
    for base_col, base_name in [("forward_v3_ll", "forward_v4_0"), ("e2e_v10_2", "e2e_v10_2")]:
        br = np_r_df[base_col].fill_null(-1e9).to_numpy().astype(np.float64)
        bp = np_p_df[base_col].fill_null(-1e9).to_numpy().astype(np.float64)
        np_tbl_add[base_name] = {}
        for ch in ("ll_bpi_only", "ll_bpi_prec", "ll_bpi_pres_minor", "ll_full"):
            bl = oof_blend_lift(np_qids, np_r_true, np_r_keys, br, np_r_sc[ch], np_uniq_qids, np_fams)
            base_rr, oof_rr = bl.pop("_base_rr"), bl.pop("_oof_rr")
            a_med = float(np.median(bl["oof_fold_alphas"]))
            _, rr_p_base = compute_bag_rr(np_p_qids, np_p_true, bp, np_p_keys)
            _, rr_p_bl = compute_bag_rr(np_p_qids, np_p_true, bp + a_med * np_p_sc[ch], np_p_keys)
            sp_base = _spearman_per_bag(c_qids, br[c_ri], bp[c_pi])
            sp_bl = _spearman_per_bag(c_qids, (br + a_med * np_r_sc[ch])[c_ri], (bp + a_med * np_p_sc[ch])[c_pi])
            bl["blended_swapguard"] = {
                "alpha": a_med,
                "base_perm_mrr25": round(float(rr_p_base.mean()), 5),
                "blend_perm_mrr25": round(float(rr_p_bl.mean()), 5),
                "base_median_rho": sp_base["median_rho_all"],
                "blend_median_rho": sp_bl["median_rho_all"],
            }
            bl["strata"] = {
                st: {
                    "base_mrr25": round(float(base_rr[m].mean()), 5),
                    "oof_mrr25": round(float(oof_rr[m].mean()), 5),
                    "delta": family_bootstrap_ci((oof_rr - base_rr)[m], np_fams[m]),
                }
                for st, m in np_strata.items() if m.sum() >= 5
            }
            np_tbl_add[base_name][ch] = bl
    results["np500_table_additive"] = np_tbl_add

    # NP500-k128 standalone & additive lifts
    npk_obs = {int(r["bag_id"]): np500_obs_r[int(r["qid"])] for r in npk_bags.iter_rows(named=True)}
    npk_sc = score_panel_table(npk_df, "bag_id", npk_obs, np_r2u, np_params, lsb, nu, use_hetero=use_hetero)
    npk_sc["ll_bpi_prec"] = npk_sc["ll_bpi_only"] + 0.5 * npk_sc["ll_prec_surv"]
    npk_sc["ll_bpi_pres_minor"] = npk_sc["ll_bpi_only"] + 0.5 * npk_sc["ll_pres_minor"]
    npk_sc["ll_full"] = npk_sc["ll_bpi_only"] + 0.5 * npk_sc["ll_prec_surv"] + 0.5 * npk_sc["ll_pres_full"]

    npk_bids = npk_bags["bag_id"].to_numpy()
    npk_fams = npk_bags["family"].to_numpy()
    npk_bag_arr = npk_df["bag_id"].to_numpy()
    npk_true = npk_df["is_true"].to_numpy()
    npk_keys = npk_df["key"].to_numpy()
    npk_strata = {
        "all": np.ones(len(npk_bids), dtype=bool),
        "dual_pol_bpi": np.array([npk_obs[int(b)].pol_obs is not None for b in npk_bids]),
        "multi_adduct_bpi": np.array([len(npk_obs[int(b)].adduct_obs) > 0 for b in npk_bids]),
        "multi_ce_bpi": np.array([len(npk_obs[int(b)].ce_bpi_obs) > 0 for b in npk_bids]),
        "any_bpi_ratio": np.array([npk_obs[int(b)].has_bpi_ratio for b in npk_bids]),
    }
    npk_res: dict = {"standalone": {}, "additive": {}}
    for ch in ("ll_bpi_only", "ll_bpi_prec", "ll_pres_minor", "ll_bpi_pres_minor", "ll_full"):
        _, rr = compute_bag_rr(npk_bag_arr, npk_true, npk_sc[ch], npk_keys, all_bag_ids=npk_bids)
        npk_res["standalone"][ch] = {st: {"n": int(m.sum()), "mrr25": round(float(rr[m].mean()), 5)} for st, m in npk_strata.items() if m.sum() > 0}
    for base_col, base_name in [("forward_v3_ll", "forward_v4_0"), ("e2e_v10_2", "e2e_v10_2")]:
        ba = npk_df[base_col].fill_null(-1e9).to_numpy().astype(np.float64)
        npk_res["additive"][base_name] = {}
        for ch in ("ll_bpi_only", "ll_bpi_prec", "ll_bpi_pres_minor", "ll_full"):
            bl = oof_blend_lift(npk_bag_arr, npk_true, npk_keys, ba, npk_sc[ch], npk_bids, npk_fams)
            base_rr, oof_rr = bl.pop("_base_rr"), bl.pop("_oof_rr")
            bl["strata"] = {
                st: {
                    "base_mrr25": round(float(base_rr[m].mean()), 5),
                    "oof_mrr25": round(float(oof_rr[m].mean()), 5),
                    "delta": family_bootstrap_ci((oof_rr - base_rr)[m], npk_fams[m]),
                }
                for st, m in npk_strata.items() if m.sum() >= 5
            }
            npk_res["additive"][base_name][ch] = bl
    results["np500_k128"] = npk_res

    # --- 4. H1-k128 (154 Orbitrap queries — adduct/polarity presence signal!) ---
    h1_bags = pl.read_parquet(H1_K128_EVAL / "bags.parquet").filter(pl.col("variant") == "primary").sort("bag_id")
    h1_lists = pl.read_parquet(H1_K128_EVAL / "lists_s3.parquet").filter(
        pl.col("bag_id").is_in(h1_bags["bag_id"].implode())
    )
    h1_fwd = pl.read_parquet(FWD_V4_DIR / "h1-k128.parquet", columns=["bag_id", "qid", "ik14", "forward_v3_ll"])
    h1_e2e = pl.read_parquet(E2E_V102_DIR / "h1-k128.parquet", columns=["bag_id", "qid", "ik14", "score"]).rename({"score": "e2e_v10_2"})
    h1_base = pl.read_parquet(H1_K128_EVAL / "baselines.parquet", columns=["bag_id", "qid", "ik14", "h1_release_stage2_2q", "stage2_score"])
    h1_df = (
        h1_lists.join(h1_fwd, on=["bag_id", "qid", "ik14"], how="left", validate="1:1")
        .join(h1_e2e, on=["bag_id", "qid", "ik14"], how="left", validate="1:1")
        .join(h1_base, on=["bag_id", "qid", "ik14"], how="left", validate="1:1")
        .sort(["bag_id", "qid", "ik14"])
    )
    h1_spec_df = pl.read_parquet(H1_SPECTRA, columns=["mol_id", "adduct", "mode", "base_peak_intensity", "ce"])
    h1_scans_by_mol: dict[int, list[ScanInput]] = {}
    for row in h1_spec_df.iter_rows(named=True):
        h1_scans_by_mol.setdefault(int(row["mol_id"]), []).append(
            ScanInput(
                adduct=row["adduct"],
                mode=row["mode"],
                bpi=float("nan"),
                ce=tuple(row["ce"]) if row["ce"] is not None else (),
            )
        )
    h1_obs = {int(r["bag_id"]): extract_bag_observation(h1_scans_by_mol.get(int(r["mol_id"]), [])) for r in h1_bags.iter_rows(named=True)}
    h1_r2u, h1_params = predict_unique_pack_rows(v4_model, H1_PACKED, h1_df["row"].to_numpy(), device)
    h1_sc = score_panel_table(h1_df, "bag_id", h1_obs, h1_r2u, h1_params, lsb, nu, use_hetero=use_hetero)

    # H1 truth presence AUROC (how well does IonizeBayes predict which adduct/polarity an H1 molecule ionized in?)
    h1_truth_rows = h1_df.filter(pl.col("is_true")).unique("bag_id").sort("bag_id")
    h1_auroc = {}
    if len(h1_truth_rows) >= 20:
        t_u = np.array([h1_r2u[int(r)] for r in h1_truth_rows["row"].to_list()])
        t_logits = h1_params[t_u][:, SLICE_PRESENCE]
        t_bits = np.array([h1_obs[int(b)].presence_bits for b in h1_truth_rows["bag_id"].to_list()])
        for ci, col in enumerate(("has_pos", "has_neg", "has_Na", "has_NH4", "has_Form", "has_Cl")):
            yt = t_bits[:, ci]
            if yt.min() < yt.max():
                h1_auroc[col] = {"n_pos": int(yt.sum()), "n": int(len(yt)), "auroc": round(float(roc_auc_score(yt, t_logits[:, ci])), 4)}

    h1_bids = h1_bags["bag_id"].to_numpy()
    h1_fams = h1_bags["family"].to_numpy()
    h1_bag_arr = h1_df["bag_id"].to_numpy()
    h1_true = h1_df["is_true"].to_numpy()
    h1_keys = h1_df["key"].to_numpy()
    h1_neg = np.array([h1_obs[int(b)].presence_bits[1] == 1 for b in h1_bids])
    h1_minor = np.array([sum(h1_obs[int(b)].presence_bits[2:]) > 0 for b in h1_bids])
    h1_strata = {"all": np.ones(len(h1_bids), dtype=bool), "neg_mode": h1_neg, "minor_adduct": h1_minor}

    h1_res: dict = {"truth_presence_auroc": h1_auroc, "standalone": {}, "additive": {}}
    for ch in ("ll_pres_obs", "ll_pres_minor", "ll_pres_full"):
        _, rr = compute_bag_rr(h1_bag_arr, h1_true, h1_sc[ch], h1_keys, all_bag_ids=h1_bids)
        h1_res["standalone"][ch] = {st: {"n": int(m.sum()), "mrr25": round(float(rr[m].mean()), 5)} for st, m in h1_strata.items() if m.sum() > 0}
    for base_col, base_name in [
        ("forward_v3_ll", "forward_v4_0"),
        ("e2e_v10_2", "e2e_v10_2"),
        ("h1_release_stage2_2q", "v7_fix_release"),
        ("stage2_score", "v7_fix_stage2"),
    ]:
        ba = h1_df[base_col].fill_null(-1e9).to_numpy().astype(np.float64)
        h1_res["additive"][base_name] = {}
        for ch in ("ll_pres_obs", "ll_pres_minor", "ll_pres_full"):
            bl = oof_blend_lift(h1_bag_arr, h1_true, h1_keys, ba, h1_sc[ch], h1_bids, h1_fams)
            base_rr, oof_rr = bl.pop("_base_rr"), bl.pop("_oof_rr")
            bl["strata"] = {
                st: {
                    "base_mrr25": round(float(base_rr[m].mean()), 5),
                    "oof_mrr25": round(float(oof_rr[m].mean()), 5),
                    "delta": family_bootstrap_ci((oof_rr - base_rr)[m], h1_fams[m]),
                }
                for st, m in h1_strata.items() if m.sum() >= 5
            }
            h1_res["additive"][base_name][ch] = bl
    results["h1_k128"] = h1_res

    # --- 5. T4-FP16 Safety & Speed Check ---
    results["fp16_bench"] = bench_fp16_t4_safety(v4_model, W1_PACKED, device, n_mols=25000)

    # Save per-panel score parquets for downstream Stage-2 integration
    w1_df.select("bag_id", "qid", "ik14", "row").with_columns(
        *[pl.Series(c, w1_scores[c].astype(np.float32)) for c in ("ll_pol", "ll_adduct", "ll_ce_bpi", "ll_bpi_only", "ll_prec_surv", "ll_pres_minor", "ll_pres_obs", "ll_pres_full", "ll_bpi_prec", "ll_bpi_pres_minor", "ll_full")]
    ).write_parquet(out_dir / "w1_ionize_scores.parquet")

    npk_df.select("bag_id", "qid", "ik14", "row").with_columns(
        *[pl.Series(c, npk_sc[c].astype(np.float32)) for c in ("ll_pol", "ll_adduct", "ll_ce_bpi", "ll_bpi_only", "ll_prec_surv", "ll_pres_minor", "ll_pres_obs", "ll_pres_full", "ll_bpi_prec", "ll_bpi_pres_minor", "ll_full")]
    ).write_parquet(out_dir / "np500_k128_ionize_scores.parquet")

    h1_df.select("bag_id", "qid", "ik14", "row").with_columns(
        *[pl.Series(c, h1_sc[c].astype(np.float32)) for c in ("ll_pres_minor", "ll_pres_obs", "ll_pres_full")]
    ).write_parquet(out_dir / "h1_k128_ionize_scores.parquet")

    receipt.write(out_dir / "eval_summary.json", results)
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate IonizeBayes across calibration, SwapGuard, and additive lifts.")
    ap.add_argument("--sidecar", type=Path, default=Path("data/tmp/ionize_bayes_20261129/sidecar"))
    ap.add_argument("--v4-ckpt", type=Path, default=Path("data/tmp/ionize_bayes_20261129/runs/v4-full/ema_best.pt"))
    ap.add_argument("--e180-ckpt", type=Path, default=Path("data/tmp/ionize_bayes_20261129/runs/e180-only/ema_best.pt"))
    ap.add_argument("--out", type=Path, default=Path("data/tmp/ionize_bayes_20261129/eval"))
    ap.add_argument("--use-hetero", action="store_true")
    args = ap.parse_args()
    with usage.Scope() as scope:
        res = evaluate_all(args.sidecar, args.v4_ckpt, args.e180_ckpt, args.out, use_hetero=args.use_hetero)
    res["usage"] = scope.report()
    receipt.write(args.out / "eval_summary.json", res)
    print("\n=== DONE. Summary written to", args.out / "eval_summary.json", "===", flush=True)


if __name__ == "__main__":
    main()
