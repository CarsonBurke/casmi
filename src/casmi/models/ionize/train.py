"""Train IonizeBayesNet on V4-clean within-molecule observations (e180-only or v4-full arms).

Architecture & efficiency:
- Each molecule runs through IonizeBayesNet ONCE per step; all attached observation channels
  (dual-polarity BPI ratio, adduct BPI ratios, CE BPI decay, stepped-vs-single BPI, precursor survival,
  systematic polarity/adduct presence) are evaluated in a single vectorized GPU pass.
- Formula-disjoint 5% internal validation selects the best EMA checkpoint (zero eval-panel exposure!).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

from casmi import receipt, usage
from casmi.ionize.features import PackedGraphs, collate_graphs_numba
from casmi.ionize.model import (
    ADDUCT_POLARITY,
    CONT_CHANNELS,
    IonizeBayesConfig,
    IonizeBayesNet,
    N_CONT,
    N_PRESENCE,
    SLICE_ALPHA,
    SLICE_CE_BPI,
    SLICE_DLOGSIG,
    SLICE_PREC_BPI,
    SLICE_PREC_LOGIT,
    SLICE_PRESENCE,
    TRAIN_LIB_TO_IDX,
    eval_ce_curve_torch,
    eval_step_curve_torch,
    student_t_log_prob,
)

CORPUS_MOLSTORE = Path("data/molstore/corpus")


class ChannelCSR:
    """CSR-indexed observation table attached to molecule ordinals `0..M-1` for O(1) batch gather."""

    def __init__(self, n_mols: int, idx: np.ndarray, arrays: dict[str, np.ndarray]):
        order = np.argsort(idx, kind="stable")
        s_idx = idx[order]
        counts = np.bincount(s_idx, minlength=n_mols)
        self.off = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
        self.arrays = {k: v[order] for k, v in arrays.items()}
        self.total = int(len(idx))

    def gather(self, mol_batch: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Gather all observations for `mol_batch`, returning `(local_mol_idx, field_dict)`."""
        starts = self.off[mol_batch]
        lens = self.off[mol_batch + 1] - starts
        tot = int(lens.sum())
        if tot == 0:
            return np.zeros(0, np.int64), {k: v[:0] for k, v in self.arrays.items()}
        local_mol = np.repeat(np.arange(len(mol_batch), dtype=np.int64), lens)
        pos = np.repeat(starts, lens) + np.arange(tot, dtype=np.int64) - np.repeat(
            np.cumsum(lens) - lens, lens
        )
        return local_mol, {k: v[pos] for k, v in self.arrays.items()}


def _load_csr(path: Path, n_mols: int, arm: str, cols: dict[str, np.dtype]) -> ChannelCSR:
    df = pl.read_parquet(path)
    if arm == "e180-only" and len(df) > 0:
        df = df.filter(pl.col("lib_idx") == TRAIN_LIB_TO_IDX["enveda-180"])
    if len(df) == 0:
        return ChannelCSR(n_mols, np.zeros(0, np.int64), {k: np.zeros(0, dt) for k, dt in cols.items()})
    idx = df["idx"].to_numpy().astype(np.int64)
    arrs = {k: df[k].to_numpy().astype(dt) for k, dt in cols.items()}
    return ChannelCSR(n_mols, idx, arrs)


def _adduct_ce_term_torch(
    alpha_full: torch.Tensor,  # (N, 6)
    ce_p: torch.Tensor,        # (N, 6)
    add_idx: torch.Tensor,     # (N,) int64
    ce_val: torch.Tensor,      # (N,) fp32
    is_step: torch.Tensor,     # (N,) bool
    pol_table: torch.Tensor,   # (6,) int64 (0=pos, 1=neg)
) -> torch.Tensor:
    n = add_idx.shape[0]
    ar = torch.arange(n, device=alpha_full.device)
    base = alpha_full[ar, add_idx]
    pol = pol_table[add_idx]
    c1 = torch.where(pol == 0, ce_p[:, 0], ce_p[:, 3])
    c2 = torch.where(pol == 0, ce_p[:, 1], ce_p[:, 4])
    ds = torch.where(pol == 0, ce_p[:, 2], ce_p[:, 5])
    finite_ce = torch.isfinite(ce_val)
    ce_safe = torch.where(finite_ce, ce_val, torch.full_like(ce_val, 20.0))
    g_sgl = eval_ce_curve_torch(ce_safe, c1, c2)
    g_stp = eval_step_curve_torch(c1, c2, ds)
    ce_term = torch.where(is_step, g_stp, torch.where(finite_ce, g_sgl, torch.zeros_like(g_sgl)))
    return base + ce_term


def _within_formula_pair_nll(
    y: torch.Tensor,
    mu: torch.Tensor,
    form_id: torch.Tensor,
    lib_id: torch.Tensor,
    log_sigma: torch.Tensor,
    nu: torch.Tensor,
) -> torch.Tensor | None:
    """Exact within-formula, same-library pairwise difference Student-t NLL `(y_i - y_j) | (mu_i - mu_j)`.

    Cancels 100% of formula/mass baselines and library offsets, forcing pure isomer discrimination.
    """
    n = y.shape[0]
    if n < 2:
        return None
    # Sort by (lib_id, form_id) so adjacent elements sharing both form & lib form clean same-formula pairs!
    key = lib_id.long() * 1_000_000 + form_id.long()
    order = torch.argsort(key)
    k_s = key[order]
    same = k_s[1:] == k_s[:-1]
    if not same.any():
        return None
    i0 = order[:-1][same]
    i1 = order[1:][same]
    dy = y[i1] - y[i0]
    dmu = mu[i1] - mu[i0]
    ls_pair = log_sigma + float(0.5 * math.log(2.0))
    return (-student_t_log_prob(dy, dmu, ls_pair, nu)).mean()


def compute_batch_loss(
    model: IonizeBayesNet,
    params: torch.Tensor,
    obs: dict[str, tuple[np.ndarray, dict[str, np.ndarray]]],
    device: torch.device,
    np_weight: float = 2.0,
    cho_weight: float = 1.0,
    pair_weight: float = 0.0,
    batch_is_cho: torch.Tensor | None = None,
    batch_form_id: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute weighted multi-channel Student-t + Bernoulli NLL on a single batch of molecules."""
    pol_table = torch.tensor([0 if p > 0 else 1 for p in ADDUCT_POLARITY], device=device, dtype=torch.long)
    B = params.shape[0]
    alpha_full = torch.cat([torch.zeros((B, 1), device=device, dtype=params.dtype), params[:, SLICE_ALPHA]], dim=-1)
    ce_p = params[:, SLICE_CE_BPI]
    pl_p = params[:, SLICE_PREC_LOGIT]
    pb_p = params[:, SLICE_PREC_BPI]
    pr_l = params[:, SLICE_PRESENCE]
    dls = params[:, SLICE_DLOGSIG]

    lsb = model.log_sigma_base
    nu = model.get_nu()
    lib_a_off = model.get_lib_alpha_off()
    lib_p_off = model.get_lib_prec_off()
    lib_pr_off = model.get_lib_pres_off()

    def _w(lib_idx_t: torch.Tensor, lm_t: torch.Tensor) -> torch.Tensor:
        w = torch.where(
            lib_idx_t == 0,
            torch.ones_like(lib_idx_t, dtype=torch.float32),
            torch.full_like(lib_idx_t, np_weight, dtype=torch.float32),
        )
        if cho_weight > 1.0 and batch_is_cho is not None:
            w = torch.where(batch_is_cho[lm_t], w * cho_weight, w)
        return w

    losses = {}
    total = torch.zeros((), device=device, dtype=torch.float32)

    # Channel weights: balance BPI ratios (primary physical breakthroughs!) alongside CE decay, prec_surv, presence
    w_ch = {"pol": 2.0, "adduct": 1.5, "ce": 1.5, "step": 0.5, "prec": 0.75, "pbpi": 0.75, "pres": 1.0}

    # 1. Dual-polarity BPI log-ratio
    lm, d = obs["pol"]
    if len(lm) > 0:
        lm_t = torch.as_tensor(lm, device=device, dtype=torch.long)
        lib_t = torch.as_tensor(d["lib_idx"], device=device, dtype=torch.long)
        ap = torch.as_tensor(d["add_pos"], device=device, dtype=torch.long)
        an = torch.as_tensor(d["add_neg"], device=device, dtype=torch.long)
        cp = torch.as_tensor(d["ce_pos"], device=device, dtype=torch.float32)
        cn = torch.as_tensor(d["ce_neg"], device=device, dtype=torch.float32)
        sp = torch.as_tensor(d["step_pos"], device=device, dtype=torch.bool)
        sn = torch.as_tensor(d["step_neg"], device=device, dtype=torch.bool)
        y = torch.as_tensor(d["y_pol"], device=device, dtype=torch.float32)
        af_b = alpha_full[lm_t] + lib_a_off[lib_t]
        mu = _adduct_ce_term_torch(af_b, ce_p[lm_t], ap, cp, sp, pol_table) - _adduct_ce_term_torch(
            af_b, ce_p[lm_t], an, cn, sn, pol_table
        )
        nll = -student_t_log_prob(y, mu, lsb[0] + dls[lm_t, 0], nu[0])
        wt = _w(lib_t, lm_t)
        lv = (nll * wt).sum() / wt.sum().clamp(min=1.0)
        losses["pol"] = float(lv.detach().item())
        total = total + w_ch["pol"] * lv
        if pair_weight > 0.0 and batch_form_id is not None:
            pl_nll = _within_formula_pair_nll(y, mu, batch_form_id[lm_t], lib_t, lsb[0], nu[0])
            if pl_nll is not None:
                total = total + pair_weight * pl_nll

    # 2. Same-polarity adduct BPI log-ratios
    lm, d = obs["adduct"]
    if len(lm) > 0:
        lm_t = torch.as_tensor(lm, device=device, dtype=torch.long)
        lib_t = torch.as_tensor(d["lib_idx"], device=device, dtype=torch.long)
        aa = torch.as_tensor(d["add_a"], device=device, dtype=torch.long)
        ab = torch.as_tensor(d["add_b"], device=device, dtype=torch.long)
        ca = torch.as_tensor(d["ce_a"], device=device, dtype=torch.float32)
        cb = torch.as_tensor(d["ce_b"], device=device, dtype=torch.float32)
        sa = torch.as_tensor(d["step_a"], device=device, dtype=torch.bool)
        sb = torch.as_tensor(d["step_b"], device=device, dtype=torch.bool)
        y = torch.as_tensor(d["y_ratio"], device=device, dtype=torch.float32)
        af_b = alpha_full[lm_t] + lib_a_off[lib_t]
        mu = _adduct_ce_term_torch(af_b, ce_p[lm_t], aa, ca, sa, pol_table) - _adduct_ce_term_torch(
            af_b, ce_p[lm_t], ab, cb, sb, pol_table
        )
        nll = -student_t_log_prob(y, mu, lsb[1] + dls[lm_t, 1], nu[1])
        wt = _w(lib_t, lm_t)
        lv = (nll * wt).sum() / wt.sum().clamp(min=1.0)
        losses["adduct"] = float(lv.detach().item())
        total = total + w_ch["adduct"] * lv

    # 3. Within-adduct single-CE BPI decay
    lm, d = obs["ce"]
    if len(lm) > 0:
        lm_t = torch.as_tensor(lm, device=device, dtype=torch.long)
        lib_t = torch.as_tensor(d["lib_idx"], device=device, dtype=torch.long)
        pol = torch.as_tensor(d["pol"], device=device, dtype=torch.long)
        clo = torch.as_tensor(d["ce_lo"], device=device, dtype=torch.float32)
        chi = torch.as_tensor(d["ce_hi"], device=device, dtype=torch.float32)
        y = torch.as_tensor(d["y_ce"], device=device, dtype=torch.float32)
        cp_b = ce_p[lm_t]
        c1 = torch.where(pol == 0, cp_b[:, 0], cp_b[:, 3])
        c2 = torch.where(pol == 0, cp_b[:, 1], cp_b[:, 4])
        mu = eval_ce_curve_torch(chi, c1, c2) - eval_ce_curve_torch(clo, c1, c2)
        nll = -student_t_log_prob(y, mu, lsb[2] + dls[lm_t, 2], nu[2])
        wt = _w(lib_t, lm_t)
        lv = (nll * wt).sum() / wt.sum().clamp(min=1.0)
        losses["ce"] = float(lv.detach().item())
        total = total + w_ch["ce"] * lv
        if pair_weight > 0.0 and batch_form_id is not None:
            # Match same (formula, pol, ce_lo, ce_hi) pairs
            ce_key = batch_form_id[lm_t] * 100 + pol * 50 + (chi - clo).round().long().clamp(0, 49)
            pl_nll = _within_formula_pair_nll(y, mu, ce_key, lib_t, lsb[2], nu[2])
            if pl_nll is not None:
                total = total + 0.5 * pair_weight * pl_nll

    # 4. Stepped-vs-single CE BPI ratio
    lm, d = obs["step"]
    if len(lm) > 0:
        lm_t = torch.as_tensor(lm, device=device, dtype=torch.long)
        pol = torch.as_tensor(d["pol"], device=device, dtype=torch.long)
        cs = torch.as_tensor(d["ce_sgl"], device=device, dtype=torch.float32)
        y = torch.as_tensor(d["y_step"], device=device, dtype=torch.float32)
        cp_b = ce_p[lm_t]
        c1 = torch.where(pol == 0, cp_b[:, 0], cp_b[:, 3])
        c2 = torch.where(pol == 0, cp_b[:, 1], cp_b[:, 4])
        ds = torch.where(pol == 0, cp_b[:, 2], cp_b[:, 5])
        mu = eval_step_curve_torch(c1, c2, ds) - eval_ce_curve_torch(cs, c1, c2)
        nll = -student_t_log_prob(y, mu, lsb[3] + dls[lm_t, 3], nu[3])
        lv = nll.mean()
        losses["step"] = float(lv.detach().item())
        total = total + w_ch["step"] * lv

    # 5. Precursor survival logit (BPI-free!)
    lm, d = obs["prec"]
    if len(lm) > 0:
        lm_t = torch.as_tensor(lm, device=device, dtype=torch.long)
        lib_t = torch.as_tensor(d["lib_idx"], device=device, dtype=torch.long)
        pol = torch.as_tensor(d["pol"], device=device, dtype=torch.long)
        ce = torch.as_tensor(d["ce"], device=device, dtype=torch.float32)
        y = torch.as_tensor(d["y_logit"], device=device, dtype=torch.float32)
        pl_b = pl_p[lm_t]
        p0 = torch.where(pol == 0, pl_b[:, 0], pl_b[:, 3])
        p1 = torch.where(pol == 0, pl_b[:, 1], pl_b[:, 4])
        p2 = torch.where(pol == 0, pl_b[:, 2], pl_b[:, 5])
        off = lib_p_off[lib_t, pol]
        mu = p0 + eval_ce_curve_torch(ce, p1, p2) + off
        nll = -student_t_log_prob(y, mu, lsb[4] + dls[lm_t, 4], nu[4])
        wt = _w(lib_t, lm_t)
        lv = (nll * wt).sum() / wt.sum().clamp(min=1.0)
        losses["prec"] = float(lv.detach().item())
        total = total + w_ch["prec"] * lv

    # 6. BPI-weighted precursor survival ratio
    lm, d = obs["pbpi"]
    if len(lm) > 0:
        lm_t = torch.as_tensor(lm, device=device, dtype=torch.long)
        pol = torch.as_tensor(d["pol"], device=device, dtype=torch.long)
        clo = torch.as_tensor(d["ce_lo"], device=device, dtype=torch.float32)
        chi = torch.as_tensor(d["ce_hi"], device=device, dtype=torch.float32)
        y = torch.as_tensor(d["y_pbpi"], device=device, dtype=torch.float32)
        pb_b = pb_p[lm_t]
        q1 = torch.where(pol == 0, pb_b[:, 0], pb_b[:, 2])
        q2 = torch.where(pol == 0, pb_b[:, 1], pb_b[:, 3])
        mu = eval_ce_curve_torch(chi, q1, q2) - eval_ce_curve_torch(clo, q1, q2)
        nll = -student_t_log_prob(y, mu, lsb[5] + dls[lm_t, 5], nu[5])
        lv = nll.mean()
        losses["pbpi"] = float(lv.detach().item())
        total = total + w_ch["pbpi"] * lv

    # 7. Systematic dual-polarity & adduct presence
    lm, d = obs["pres"]
    if len(lm) > 0:
        lm_t = torch.as_tensor(lm, device=device, dtype=torch.long)
        lib_t = torch.as_tensor(d["lib_idx"], device=device, dtype=torch.long)
        y = torch.as_tensor(d["y_bits"], device=device, dtype=torch.float32)
        logits = pr_l[lm_t] + lib_pr_off[lib_t]
        bce = F.binary_cross_entropy_with_logits(logits, y, reduction="none").mean(dim=-1)
        wt = _w(lib_t, lm_t)
        lv = (bce * wt).sum() / wt.sum().clamp(min=1.0)
        losses["pres"] = float(lv.detach().item())
        total = total + w_ch["pres"] * lv

    # Gentle L2 regularization on heteroscedastic delta_log_sigma & coupled-latent residuals
    total = total + 0.05 * (dls * dls).mean()
    if getattr(model, "_last_res_reg", None) is not None:
        total = total + model._last_res_reg
    return total, losses


@torch.no_grad()
def predict_molecules_batched(
    model: IonizeBayesNet,
    graphs: PackedGraphs,
    mol_rows: np.ndarray,
    physchem: np.ndarray,
    wl_off: np.ndarray,
    wl_idx: np.ndarray,
    wl_val: np.ndarray,
    device: torch.device,
    batch_size: int = 1024,
    amp_dtype: torch.dtype = torch.bfloat16,
) -> np.ndarray:
    """Run IonizeBayesNet once per unique molecule row, returning `(N, 33)` float32 parameters."""
    model.eval()
    n = len(mol_rows)
    out = np.empty((n, 33), dtype=np.float32)
    for s in range(0, n, batch_size):
        e = min(n, s + batch_size)
        sub_rows = mol_rows[s:e]
        af, ab, es, ed, ef = collate_graphs_numba(
            graphs.atom_feat, graphs.atom_off, graphs.bonds, graphs.bond_feat, graphs.bond_off, sub_rows
        )
        # Slice CSR WL arrays for [s:e]
        w0 = int(wl_off[s])
        w1 = int(wl_off[e])
        sub_wo = (wl_off[s:e] - w0).astype(np.int64)
        sub_wi = wl_idx[w0:w1].astype(np.int64)
        sub_wv = wl_val[w0:w1].astype(np.float32)
        sub_ph = physchem[s:e]

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            p = model(
                torch.as_tensor(af, device=device),
                torch.as_tensor(ab, device=device, dtype=torch.long),
                torch.as_tensor(es, device=device, dtype=torch.long),
                torch.as_tensor(ed, device=device, dtype=torch.long),
                torch.as_tensor(ef, device=device),
                torch.as_tensor(sub_wi, device=device, dtype=torch.long),
                torch.as_tensor(sub_wv, device=device, dtype=torch.float32),
                torch.as_tensor(sub_wo, device=device, dtype=torch.long),
                torch.as_tensor(sub_ph, device=device, dtype=torch.float32),
            )
        out[s:e] = p.float().cpu().numpy()
    return out


def eval_calibration_split(
    model: IonizeBayesNet,
    params_all: np.ndarray,
    val_indices: np.ndarray,
    csrs: dict[str, ChannelCSR],
    device: torch.device,
) -> dict[str, float]:
    """Compute held-out R^2, Spearman r, and NLL on formula-disjoint internal validation set."""
    val_map = {int(v): i for i, v in enumerate(val_indices)}
    p_val = torch.as_tensor(params_all[val_indices], device=device, dtype=torch.float32)
    pol_table = torch.tensor([0 if p > 0 else 1 for p in ADDUCT_POLARITY], device=device, dtype=torch.long)

    # Gather val observations
    obs = {k: c.gather(val_indices) for k, c in csrs.items()}
    with torch.no_grad():
        val_loss, ch_losses = compute_batch_loss(model, p_val, obs, device, np_weight=1.0)
        # Also compute R^2 and Spearman r for pol, adduct, ce_bpi, prec_logit
        B = p_val.shape[0]
        alpha_full = torch.cat([torch.zeros((B, 1), device=device), p_val[:, SLICE_ALPHA]], dim=-1)
        ce_p = p_val[:, SLICE_CE_BPI]
        lib_a_off = model.get_lib_alpha_off()

        metrics = {"val_loss": float(val_loss.item())}
        for k, v in ch_losses.items():
            metrics[f"nll_{k}"] = v

        # Pol R^2 & Spearman
        lm, d = obs["pol"]
        if len(lm) >= 10:
            lm_t = torch.as_tensor(lm, device=device, dtype=torch.long)
            lib_t = torch.as_tensor(d["lib_idx"], device=device, dtype=torch.long)
            af_b = alpha_full[lm_t] + lib_a_off[lib_t]
            mu = (
                _adduct_ce_term_torch(
                    af_b, ce_p[lm_t],
                    torch.as_tensor(d["add_pos"], device=device, dtype=torch.long),
                    torch.as_tensor(d["ce_pos"], device=device, dtype=torch.float32),
                    torch.as_tensor(d["step_pos"], device=device, dtype=torch.bool),
                    pol_table,
                )
                - _adduct_ce_term_torch(
                    af_b, ce_p[lm_t],
                    torch.as_tensor(d["add_neg"], device=device, dtype=torch.long),
                    torch.as_tensor(d["ce_neg"], device=device, dtype=torch.float32),
                    torch.as_tensor(d["step_neg"], device=device, dtype=torch.bool),
                    pol_table,
                )
            ).cpu().numpy()
            y = d["y_pol"]
            ss_res = float(np.sum((y - mu) ** 2))
            ss_tot = float(np.sum((y - np.mean(y)) ** 2))
            metrics["pol_r2"] = 1.0 - ss_res / max(ss_tot, 1e-8)
            metrics["pol_spearman"] = float(spearmanr(y, mu).statistic)

        # CE decay R^2 & Spearman
        lm, d = obs["ce"]
        if len(lm) >= 10:
            lm_t = torch.as_tensor(lm, device=device, dtype=torch.long)
            pol = torch.as_tensor(d["pol"], device=device, dtype=torch.long)
            clo = torch.as_tensor(d["ce_lo"], device=device, dtype=torch.float32)
            chi = torch.as_tensor(d["ce_hi"], device=device, dtype=torch.float32)
            cp_b = ce_p[lm_t]
            c1 = torch.where(pol == 0, cp_b[:, 0], cp_b[:, 3])
            c2 = torch.where(pol == 0, cp_b[:, 1], cp_b[:, 4])
            mu = (eval_ce_curve_torch(chi, c1, c2) - eval_ce_curve_torch(clo, c1, c2)).cpu().numpy()
            y = d["y_ce"]
            ss_res = float(np.sum((y - mu) ** 2))
            ss_tot = float(np.sum((y - np.mean(y)) ** 2))
            metrics["ce_r2"] = 1.0 - ss_res / max(ss_tot, 1e-8)
            metrics["ce_spearman"] = float(spearmanr(y, mu).statistic)

        # Adduct R^2 & Spearman
        lm, d = obs["adduct"]
        if len(lm) >= 10:
            lm_t = torch.as_tensor(lm, device=device, dtype=torch.long)
            lib_t = torch.as_tensor(d["lib_idx"], device=device, dtype=torch.long)
            af_b = alpha_full[lm_t] + lib_a_off[lib_t]
            mu = (
                _adduct_ce_term_torch(
                    af_b, ce_p[lm_t],
                    torch.as_tensor(d["add_a"], device=device, dtype=torch.long),
                    torch.as_tensor(d["ce_a"], device=device, dtype=torch.float32),
                    torch.as_tensor(d["step_a"], device=device, dtype=torch.bool),
                    pol_table,
                )
                - _adduct_ce_term_torch(
                    af_b, ce_p[lm_t],
                    torch.as_tensor(d["add_b"], device=device, dtype=torch.long),
                    torch.as_tensor(d["ce_b"], device=device, dtype=torch.float32),
                    torch.as_tensor(d["step_b"], device=device, dtype=torch.bool),
                    pol_table,
                )
            ).cpu().numpy()
            y = d["y_ratio"]
            ss_res = float(np.sum((y - mu) ** 2))
            ss_tot = float(np.sum((y - np.mean(y)) ** 2))
            metrics["adduct_r2"] = 1.0 - ss_res / max(ss_tot, 1e-8)
            metrics["adduct_spearman"] = float(spearmanr(y, mu).statistic)

    return metrics


def train(
    sidecar_dir: Path,
    out_dir: Path,
    arm: str = "v4-full",
    epochs: int = 10,
    batch_size: int = 512,
    lr: float = 1.5e-3,
    weight_decay: float = 2e-3,
    dropout: float = 0.12,
    wl_drop: float = 0.05,
    ema_decay: float = 0.994,
    np_weight: float = 2.0,
    cho_weight: float = 1.0,
    pair_weight: float = 0.0,
    coupled_latent: bool = False,
    patience: int = 3,
    seed: int = 0,
) -> dict:
    assert arm in ("e180-only", "v4-full")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    mols_df = pl.read_parquet(sidecar_dir / "molecules.parquet")
    n_mols = len(mols_df)
    mol_ids = mols_df["mol_id"].to_numpy().astype(np.int64)
    is_val = mols_df["is_val"].to_numpy()
    _, form_ids = np.unique(mols_df["formula"].to_numpy(), return_inverse=True)
    form_ids = form_ids.astype(np.int64)
    physchem = np.load(sidecar_dir / "physchem.npy")
    is_cho_all = (physchem[:, 15] * 10.0) < 0.5
    wl_off = np.load(sidecar_dir / "wl_off.npy")
    wl_idx = np.load(sidecar_dir / "wl_idx.npy")
    wl_val = np.load(sidecar_dir / "wl_val.npy")

    # Preload corpus molstore graph arrays into RAM (~113 MB) for zero-stall collation
    graphs = PackedGraphs.open(CORPUS_MOLSTORE)
    graphs_ram = PackedGraphs(
        atom_feat=np.array(graphs.atom_feat, copy=True),
        atom_off=np.array(graphs.atom_off, copy=True),
        bonds=np.array(graphs.bonds, copy=True),
        bond_feat=np.array(graphs.bond_feat, copy=True),
        bond_off=np.array(graphs.bond_off, copy=True),
    )

    csrs = {
        "pol": _load_csr(
            sidecar_dir / "pol_obs.parquet", n_mols, arm,
            {"lib_idx": np.int8, "add_pos": np.int8, "ce_pos": np.float32, "step_pos": np.int8,
             "add_neg": np.int8, "ce_neg": np.float32, "step_neg": np.int8, "y_pol": np.float32},
        ),
        "adduct": _load_csr(
            sidecar_dir / "adduct_obs.parquet", n_mols, arm,
            {"lib_idx": np.int8, "add_a": np.int8, "ce_a": np.float32, "step_a": np.int8,
             "add_b": np.int8, "ce_b": np.float32, "step_b": np.int8, "y_ratio": np.float32},
        ),
        "ce": _load_csr(
            sidecar_dir / "ce_obs.parquet", n_mols, arm,
            {"lib_idx": np.int8, "pol": np.int8, "ce_lo": np.float32, "ce_hi": np.float32, "y_ce": np.float32},
        ),
        "step": _load_csr(
            sidecar_dir / "step_obs.parquet", n_mols, arm,
            {"lib_idx": np.int8, "pol": np.int8, "ce_sgl": np.float32, "y_step": np.float32},
        ),
        "prec": _load_csr(
            sidecar_dir / "prec_obs.parquet", n_mols, arm,
            {"lib_idx": np.int8, "pol": np.int8, "ce": np.float32, "y_logit": np.float32},
        ),
        "pbpi": _load_csr(
            sidecar_dir / "prec_bpi_obs.parquet", n_mols, arm,
            {"lib_idx": np.int8, "pol": np.int8, "ce_lo": np.float32, "ce_hi": np.float32, "y_pbpi": np.float32},
        ),
    }
    # Presence CSR packs 6 binary cols into a single (N, 6) uint8 array
    pres_df = pl.read_parquet(sidecar_dir / "presence.parquet")
    if arm == "e180-only" and len(pres_df) > 0:
        pres_df = pres_df.filter(pl.col("lib_idx") == TRAIN_LIB_TO_IDX["enveda-180"])
    if len(pres_df) > 0:
        y_bits = np.stack(
            [pres_df[c].to_numpy().astype(np.float32) for c in ("has_pos", "has_neg", "has_Na", "has_NH4", "has_Form", "has_Cl")],
            axis=1,
        )
        csrs["pres"] = ChannelCSR(
            n_mols,
            pres_df["idx"].to_numpy().astype(np.int64),
            {"lib_idx": pres_df["lib_idx"].to_numpy().astype(np.int8), "y_bits": y_bits},
        )
    else:
        csrs["pres"] = ChannelCSR(
            n_mols, np.zeros(0, np.int64), {"lib_idx": np.zeros(0, np.int8), "y_bits": np.zeros((0, 6), np.float32)}
        )

    # Active molecules: have at least one observation in this arm
    has_obs = np.zeros(n_mols, dtype=bool)
    for c in csrs.values():
        has_obs |= (c.off[1:] - c.off[:-1]) > 0

    train_idx = np.flatnonzero(has_obs & (~is_val))
    val_idx = np.flatnonzero(has_obs & is_val)
    print(f"[IonizeBayes arm={arm}] active train={len(train_idx)}, val={len(val_idx)}, obs={ {k: c.total for k, c in csrs.items()} }", flush=True)

    cfg = IonizeBayesConfig(dropout=dropout, wl_drop=wl_drop, coupled_latent=coupled_latent)
    model = IonizeBayesNet(cfg).to(device)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)

    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay, betas=(0.9, 0.98))
    steps_per_epoch = max(1, (len(train_idx) + batch_size - 1) // batch_size)
    total_steps = epochs * steps_per_epoch
    warmup_steps = min(300, total_steps // 10)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    rng = np.random.default_rng(seed)
    best_val = float("inf")
    best_epoch = -1
    stale = 0
    history = []
    t0 = time.perf_counter()
    step = 0

    # Precompute packed val slice arrays once for fast end-of-epoch validation
    val_mol_ids = mol_ids[val_idx]
    val_phys = physchem[val_idx]
    val_wo_lens = wl_off[val_idx + 1] - wl_off[val_idx]
    val_wo = np.concatenate([[0], np.cumsum(val_wo_lens)]).astype(np.int64)
    val_w_pos = np.repeat(wl_off[val_idx], val_wo_lens) + np.arange(int(val_wo[-1]), dtype=np.int64) - np.repeat(
        val_wo[:-1], val_wo_lens
    )
    val_wi = wl_idx[val_w_pos]
    val_wv = wl_val[val_w_pos]

    # Pre-group train_idx by formula so formula-grouped batching exposes rich same-formula pairs when pair_weight > 0!
    form_groups: list[np.ndarray] = []
    if pair_weight > 0.0:
        tf = form_ids[train_idx]
        ord_f = np.argsort(tf, kind="stable")
        s_tr = train_idx[ord_f]
        s_tf = tf[ord_f]
        splits = np.flatnonzero(np.r_[True, np.diff(s_tf) != 0])
        ends = np.r_[splits[1:], len(s_tr)]
        form_groups = [s_tr[a:b] for a, b in zip(splits, ends)]

    for ep in range(1, epochs + 1):
        model.train()
        if pair_weight > 0.0:
            # Shuffle formulas AND molecules within each formula -> batches contain full same-formula groups!
            g_ord = rng.permutation(len(form_groups))
            perm = np.concatenate([rng.permutation(form_groups[g]) if len(form_groups[g]) > 1 else form_groups[g] for g in g_ord])
        else:
            perm = rng.permutation(train_idx)
        ep_loss = 0.0
        ep_batches = 0
        ep_t0 = time.perf_counter()

        for s in range(0, len(perm), batch_size):
            batch_idx = perm[s : s + batch_size]
            batch_mids = mol_ids[batch_idx]
            af, ab, es, ed, ef = collate_graphs_numba(
                graphs_ram.atom_feat, graphs_ram.atom_off, graphs_ram.bonds, graphs_ram.bond_feat, graphs_ram.bond_off, batch_mids
            )
            # Gather WL entries for batch_idx
            b_starts = wl_off[batch_idx]
            b_lens = wl_off[batch_idx + 1] - b_starts
            b_off = np.concatenate([[0], np.cumsum(b_lens)]).astype(np.int64)
            b_tot = int(b_off[-1])
            b_pos = np.repeat(b_starts, b_lens) + np.arange(b_tot, dtype=np.int64) - np.repeat(b_off[:-1], b_lens)
            b_wi = wl_idx[b_pos].astype(np.int64)
            b_wv = wl_val[b_pos].astype(np.float32)
            b_ph = physchem[batch_idx]

            obs = {k: c.gather(batch_idx) for k, c in csrs.items()}
            b_cho = torch.as_tensor(is_cho_all[batch_idx], device=device, dtype=torch.bool)
            b_fid = torch.as_tensor(form_ids[batch_idx], device=device, dtype=torch.long)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                params = model(
                    torch.as_tensor(af, device=device),
                    torch.as_tensor(ab, device=device, dtype=torch.long),
                    torch.as_tensor(es, device=device, dtype=torch.long),
                    torch.as_tensor(ed, device=device, dtype=torch.long),
                    torch.as_tensor(ef, device=device),
                    torch.as_tensor(b_wi, device=device, dtype=torch.long),
                    torch.as_tensor(b_wv, device=device, dtype=torch.float32),
                    torch.as_tensor(b_off[:-1], device=device, dtype=torch.long),
                    torch.as_tensor(b_ph, device=device, dtype=torch.float32),
                )
            loss, _ = compute_batch_loss(
                model, params, obs, device,
                np_weight=np_weight, cho_weight=cho_weight, pair_weight=pair_weight,
                batch_is_cho=b_cho, batch_form_id=b_fid,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            step += 1

            # EMA update
            d_eff = min(ema_decay, (1.0 + step) / (10.0 + step))
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(d_eff).add_(pm, alpha=1.0 - d_eff)

            ep_loss += float(loss.detach().item())
            ep_batches += 1

        # Evaluate EMA on formula-disjoint internal validation split
        val_pred = predict_molecules_batched(
            ema, graphs_ram, val_mol_ids, val_phys, val_wo, val_wi, val_wv, device, batch_size=1024, amp_dtype=amp_dtype
        )
        # Map into full-sized placeholder for eval_calibration_split
        p_full = np.zeros((n_mols, 33), dtype=np.float32)
        p_full[val_idx] = val_pred
        vm = eval_calibration_split(ema, p_full, val_idx, csrs, device)
        ep_s = time.perf_counter() - ep_t0
        rec = {"epoch": ep, "train_loss": round(ep_loss / max(1, ep_batches), 5), "ep_s": round(ep_s, 2), **{k: round(v, 5) for k, v in vm.items()}}
        history.append(rec)
        print(
            f"ep {ep:2d}/{epochs} ({ep_s:4.1f}s) tr={rec['train_loss']:.4f} val={rec['val_loss']:.4f} "
            f"pol_r2={rec.get('pol_r2', float('nan')):.4f} (r={rec.get('pol_spearman', float('nan')):.4f}) "
            f"ce_r2={rec.get('ce_r2', float('nan')):.4f} (r={rec.get('ce_spearman', float('nan')):.4f}) "
            f"add_r2={rec.get('adduct_r2', float('nan')):.4f}",
            flush=True,
        )

        if vm["val_loss"] < best_val:
            best_val = vm["val_loss"]
            best_epoch = ep
            stale = 0
            ckpt = {
                "config": cfg.to_dict(),
                "arm": arm,
                "epoch": ep,
                "step": step,
                "state_dict": ema.state_dict(),
                "log_sigma_base": ema.log_sigma_base.detach().cpu().numpy().tolist(),
                "nu": ema.get_nu().detach().cpu().numpy().tolist(),
                "lib_alpha_off": ema.get_lib_alpha_off().detach().cpu().numpy().tolist(),
                "lib_prec_off": ema.get_lib_prec_off().detach().cpu().numpy().tolist(),
                "lib_pres_off": ema.get_lib_pres_off().detach().cpu().numpy().tolist(),
                "val_metrics": vm,
            }
            torch.save(ckpt, out_dir / "ema_best.pt")
        else:
            stale += 1
            if patience > 0 and stale >= patience:
                print(f"[IonizeBayes arm={arm}] Early stopping at epoch {ep} (best_epoch={best_epoch}, best_val={best_val:.5f})", flush=True)
                break

    wall_s = time.perf_counter() - t0
    peak_vram_gib = (torch.cuda.max_memory_allocated() / (1024**3)) if device.type == "cuda" else 0.0
    summary = {
        "arm": arm,
        "n_params": n_params,
        "epochs": epochs,
        "batch_size": batch_size,
        "steps": step,
        "wall_s": round(wall_s, 2),
        "ms_per_step": round(1000.0 * wall_s / max(1, step), 3),
        "peak_vram_gib": round(peak_vram_gib, 3),
        "best_epoch": best_epoch,
        "best_val_loss": round(best_val, 5),
        "best_metrics": history[best_epoch - 1] if best_epoch > 0 else {},
        "sigma_base": [round(float(math.exp(x)), 4) for x in ema.log_sigma_base.detach().cpu().tolist()],
        "nu": [round(float(x), 3) for x in ema.get_nu().detach().cpu().tolist()],
        "history": history,
    }
    receipt.write(out_dir / "train_summary.json", summary)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Train IonizeBayesNet.")
    ap.add_argument("--sidecar", type=Path, default=Path("data/tmp/ionize_bayes_20261129/sidecar"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--arm", choices=("e180-only", "v4-full"), default="v4-full")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--weight-decay", type=float, default=2e-3)
    ap.add_argument("--dropout", type=float, default=0.12)
    ap.add_argument("--wl-drop", type=float, default=0.05)
    ap.add_argument("--np-weight", type=float, default=2.0)
    ap.add_argument("--cho-weight", type=float, default=1.0)
    ap.add_argument("--pair-weight", type=float, default=0.0)
    ap.add_argument("--coupled-latent", action="store_true")
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    with usage.Scope() as scope:
        summary = train(
            sidecar_dir=args.sidecar,
            out_dir=args.out,
            arm=args.arm,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            dropout=args.dropout,
            wl_drop=args.wl_drop,
            np_weight=args.np_weight,
            cho_weight=args.cho_weight,
            pair_weight=args.pair_weight,
            coupled_latent=args.coupled_latent,
            patience=args.patience,
            seed=args.seed,
        )
    summary["usage"] = scope.report()
    receipt.write(args.out / "train_summary.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "history"}, indent=2))


if __name__ == "__main__":
    main()
