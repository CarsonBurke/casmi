"""CasReadout-v1: V4 zero-exposure per-peak cross-candidate neural readout over frozen Forward-v4 models.

Supports 3 single-model Stage-1 arms AND Stage-2 dual-physics (`v4.0` + `v4.5-hybrid-dag`) peak arbitration:
  - `v40_classic8`       : Exact 8-feature legacy architecture (`tanh(d/8), sig(d), tanh((d-best)/8), reach, desc4`)
  - `v40_rich`           : Rich cross-candidate contrast (`best`, unique-explainer `second_best`, `z_peak`,
                           within-formula `fbest`/`f_reach`, `log_idf`, `PeakNoise` logit, + adduct/mass `desc8`)
  - `v40_rich_contrast`  : Strictly contrast-centered / complexity-invariant variant (drops uncentered `sig(d)` and
                           `tanh(d/8)` so `n_frags` cannot leak on `NP500/table_perm`!)
  - `dual_v40_v45_rich`  : Peak-by-peak arbitration over BOTH `v4.0` continuous-geo and `v4.5` exact-DAG densities
  - `dual_v40_v45_contrast`: Contrast-centered dual-physics arbitration

Strictly zero-exposure: trains 5-fold scaffold-family OOF CV on W1 K128 ONLY (matching `Stage2-v5` exact family folds),
evaluates standalone on W1 disjoint/clean, `NP500/table`, `NP500/table_perm` (<=0.100 gate), `Spearman rho` (<=0.25),
`NP500/k128`, and `H1-154`. NEVER touches H2!
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from scipy.stats import spearmanr
from torch import nn

from casmi import receipt
from casmi.metric import grouped_rr
from scripts.iso_unified.evaluate import paired
from scripts.modifinder_align.read import family_folds

DEFAULT_REBIND = Path("/home/marvin/Documents/repositories/casmi/data/tmp/codex_fwd_cascade_20261127/device-rebind.json")
if DEFAULT_REBIND.is_file():
    os.environ.setdefault("CASMI_FILE_IDENTITY_REBIND", str(DEFAULT_REBIND))

FORMAT = "casreadout-v1-v1"
ARMS = (
    "v40_classic8",
    "v40_rich",
    "v40_rich_contrast",
    "v40_rich_reg",
    "v40_rich_posonly",
    "v40_rich_hitorth",
    "v40_rich_selfperm",
    "v40_rich_selfperm_hi",
    "v40_minor_sqrt_posonly",
    "v40_minor_sqrt_selfperm_hi",
    "v40_minor_log_posonly",
    "v40_minor_log_selfperm_hi",
    "v40_minor_idf_posonly",
    "v40_minor_idf_selfperm_hi",
    "dual_v40_v45_rich",
    "dual_v40_v45_contrast",
    "dual_v40_v45_hitorth",
    "dual_v40_v45_selfperm",
    "dual_v40_v45_posonly",
    "dual_v40_v45_posonly_l2",
    "dual_v40_v45_selfperm_hi",
    "dual_v40_v45_posperm",
)


def _second_best_excluding_self(d: torch.Tensor, supported: torch.Tensor) -> torch.Tensor:
    """For each candidate `c` and peak `p`, return `max_{c' != c} d[c', p]` (`-inf` if no other candidate reaches `p`).

    `d` shape: `(B, C, P)` with unsupported entries already set to `-inf`. Strictly permutation-equivariant in `C`!
    """
    C = d.shape[1]
    if C < 2:
        return torch.full_like(d, -torch.inf)
    top2_val, top2_idx = torch.topk(d, k=2, dim=1)
    is_top1 = torch.arange(C, device=d.device)[None, :, None] == top2_idx[:, 0:1, :]
    sec = torch.where(is_top1, top2_val[:, 1:2, :], top2_val[:, 0:1, :])
    return sec.masked_fill(~supported, -torch.inf)


def _within_formula_contrast(
    d: torch.Tensor,
    supported: torch.Tensor,
    formula_id: torch.Tensor,
    valid: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-peak within-formula best (`fbest`) and within-formula reach (`f_reach`) cleanly without Python loops.

    `d`: `(B, C, P)`, `formula_id`: `(B, C)` int64 (`>= 0`, `-1` for padding). Strictly permutation-equivariant in `C`!
    """
    # Pairwise same-formula mask: (B, C, C) where [b, i, j] = valid[j] & (fid[i] == fid[j]) & (fid[i] >= 0)
    same_f = (formula_id[:, :, None] == formula_id[:, None, :]) & (formula_id[:, :, None] >= 0) & valid[:, None, :]
    f_count = same_f.float().sum(dim=2, keepdim=True).clamp_min(1.0)  # (B, C, 1)
    # Within-formula reach: (B, C, P) = (same_f @ supported) / f_count
    sup_f = supported.float()  # (B, C, P)
    f_reach = torch.bmm(same_f.float(), sup_f) / f_count

    # Within-formula max density per peak: scatter over unique formula groups (vectorized via masked max per formula slot)
    # Max distinct formulas per K=128 bag is small, and `(B, C, C)` is tiny (e.g. B=16, C=128), so chunked max or scatter_reduce works!
    B, C, P = d.shape
    max_f = int(formula_id.max().item()) + 1
    if max_f <= 0:
        return torch.full_like(d, -torch.inf), f_reach
    fid_clamped = formula_id.clamp(min=0)
    # Use scatter_reduce("amax") over formula dimension: O(B * C * P) — 100x faster than O(B * C^2 * P)!
    fmax = torch.full((B, max_f, P), -torch.inf, device=d.device, dtype=d.dtype)
    idx = fid_clamped[:, :, None].expand(B, C, P)
    d_valid = torch.where(supported & (formula_id[:, :, None] >= 0), d, torch.full_like(d, -torch.inf))
    fmax.scatter_reduce_(1, idx, d_valid, reduce="amax", include_self=True)
    fbest = torch.gather(fmax, 1, idx)
    return fbest, f_reach


def build_peak_features(
    arm: str,
    dens: torch.Tensor,
    noise: torch.Tensor,
    desc: torch.Tensor,
    valid: torch.Tensor,
    peak_valid: torch.Tensor,
    formula_id: torch.Tensor,
    dens2: torch.Tensor | None = None,
    noise2: torch.Tensor | None = None,
    peak_w: torch.Tensor | None = None,
) -> torch.Tensor:
    """Build strictly permutation-equivariant per-`(candidate, peak)` features `(B, C, P, F)`."""
    valid_cp = valid[:, :, None] & peak_valid[:, None, :]
    n_cand = valid.float().sum(dim=1, keepdim=True).clamp_min(1.0)  # (B, 1)

    def _model_block(raw_d: torch.Tensor, raw_n: torch.Tensor, include_abs: bool) -> list[torch.Tensor]:
        sup = torch.isfinite(raw_d) & valid_cp
        d = raw_d.float().masked_fill(~sup, -torch.inf)
        best = d.amax(dim=1, keepdim=True)
        has_best = torch.isfinite(best)
        rel_best = torch.where(sup, d - torch.where(has_best, best, 0.0), -torch.inf)
        reach = (sup.float().sum(dim=1, keepdim=True) / n_cand[:, :, None]).expand_as(d)

        if arm == "v40_classic8":
            return [torch.tanh(d / 8.0), torch.sigmoid(d), torch.tanh(rel_best / 8.0), reach]

        # Unique-explainer runner-up margin: `d - max_{c' != c} d_{c'p}`
        sec = _second_best_excluding_self(d, sup)
        # If candidate c is the ONLY explainer (sec == -inf, sup == True), cap margin cleanly at +8.0 (tanh(1.0) ~ 0.76)
        raw_margin = torch.where(
            sup,
            torch.where(torch.isfinite(sec), d - sec, torch.full_like(d, 8.0)),
            torch.where(has_best, -8.0 - torch.clamp(best, -8.0, 8.0) * 0.0, torch.zeros_like(d)),
        )
        # Zero-center margin cleanly when unsupported and no rival explains peak
        margin = torch.where(has_best, torch.tanh(raw_margin / 8.0), torch.zeros_like(d))

        # Finite-explainer mean & z-score on peak p (robust against single outlier decoy!)
        cnt_f = sup.float().sum(dim=1, keepdim=True).clamp_min(1.0)
        d_zero = torch.where(sup, d, torch.zeros_like(d))
        mean_f = d_zero.sum(dim=1, keepdim=True) / cnt_f
        var_f = (torch.where(sup, (d - mean_f).square(), torch.zeros_like(d)).sum(dim=1, keepdim=True) / cnt_f)
        std_f = torch.sqrt(var_f + 1.0)
        z_peak = torch.where(sup, ((d - mean_f) / std_f).clamp(-4.0, 4.0) / 4.0, torch.full_like(d, -1.0))
        z_peak = torch.where(has_best, z_peak, torch.zeros_like(d))

        # Within-formula contrast (separates true isomers with identical molecular formula!)
        fbest, f_reach = _within_formula_contrast(d, sup, formula_id, valid)
        has_fbest = torch.isfinite(fbest)
        rel_fbest = torch.where(sup & has_fbest, d - torch.where(has_fbest, fbest, 0.0), -torch.inf)
        f_gap = torch.where(has_fbest, torch.tanh(rel_fbest / 8.0), torch.zeros_like(d))

        # Continuous IDF specificity (`-log(reach + 1/K) / 5`, bounded in [0, 1])
        log_idf = (-torch.log(reach + (1.0 / n_cand[:, :, None])).clamp(-6.0, 0.0)) / 6.0

        # Per-peak learned `PeakNoise` logit from Forward-v4 (`noise.npy`)
        nl = raw_n.float().clamp(-10.0, 10.0)
        n_tanh = torch.tanh(nl / 4.0)
        n_sig = torch.sigmoid(nl)

        feats = [
            torch.tanh(rel_best / 8.0),
            margin,
            z_peak,
            f_gap,
            reach,
            f_reach,
            log_idf,
            n_tanh,
            n_sig,
        ]
        if include_abs:
            feats = [torch.tanh(d / 8.0), torch.sigmoid(d), *feats]
        return feats

    include_abs = arm in (
        "v40_classic8",
        "v40_rich",
        "v40_rich_reg",
        "v40_rich_posonly",
        "v40_rich_hitorth",
        "v40_rich_selfperm",
        "v40_rich_selfperm_hi",
        "v40_minor_sqrt_posonly",
        "v40_minor_sqrt_selfperm_hi",
        "v40_minor_log_posonly",
        "v40_minor_log_selfperm_hi",
        "v40_minor_idf_posonly",
        "v40_minor_idf_selfperm_hi",
        "dual_v40_v45_rich",
        "dual_v40_v45_hitorth",
        "dual_v40_v45_selfperm",
        "dual_v40_v45_posonly",
        "dual_v40_v45_posonly_l2",
        "dual_v40_v45_selfperm_hi",
        "dual_v40_v45_posperm",
    )
    parts = _model_block(dens, noise, include_abs=include_abs)

    if arm.startswith("v40_minor_"):
        if peak_w is None:
            raise ValueError(f"{arm} requires `peak_w` tensor for log(rel_w + 1e-5) feature")
        log_w = ((torch.log(peak_w.float().clamp_min(0.0) + 1e-5) + 5.0) / 5.0)[:, None, :].expand(-1, dens.shape[1], -1)
        parts.append(log_w)

    if arm.startswith("dual_"):
        if dens2 is None or noise2 is None:
            raise ValueError(f"{arm} requires second-model `dens2` and `noise2` tensors")
        parts.extend(_model_block(dens2, noise2, include_abs=include_abs))
        # Direct peak-by-peak dual-physics comparison: `max(d40, d45)` contrast + `tanh((d45 - d40)/8)`
        s1 = torch.isfinite(dens) & valid_cp
        s2 = torch.isfinite(dens2) & valid_cp
        d1 = dens.float().masked_fill(~s1, -torch.inf)
        d2 = dens2.float().masked_fill(~s2, -torch.inf)
        dmax = torch.maximum(d1, d2)
        bmax = dmax.amax(dim=1, keepdim=True)
        rel_max = torch.where(s1 | s2, dmax - torch.where(torch.isfinite(bmax), bmax, 0.0), -torch.inf)
        diff_45_40 = torch.where(s1 & s2, torch.tanh((d2 - d1) / 8.0), torch.where(s2, torch.ones_like(d1), torch.where(s1, -torch.ones_like(d1), torch.zeros_like(d1))))
        parts.extend([torch.tanh(rel_max / 8.0), diff_45_40])

    d_use = desc[:, None, :, :4] if arm == "v40_classic8" else desc[:, None, :, :8]
    d_exp = d_use.expand(-1, dens.shape[1], -1, -1)
    return torch.cat([torch.stack(parts, dim=-1), d_exp], dim=-1)


def feature_dim_for_arm(arm: str) -> int:
    if arm == "v40_classic8":
        return 8
    if arm in (
        "v40_rich",
        "v40_rich_reg",
        "v40_rich_posonly",
        "v40_rich_hitorth",
        "v40_rich_selfperm",
        "v40_rich_selfperm_hi",
    ):
        return 11 + 8  # 19
    if arm.startswith("v40_minor_"):
        return 11 + 8 + 1  # 20 (+ log(rel_w + 1e-5))
    if arm == "v40_rich_contrast":
        return 9 + 8  # 17
    if arm in (
        "dual_v40_v45_rich",
        "dual_v40_v45_hitorth",
        "dual_v40_v45_selfperm",
        "dual_v40_v45_posonly",
        "dual_v40_v45_posonly_l2",
        "dual_v40_v45_selfperm_hi",
        "dual_v40_v45_posperm",
    ):
        return 11 + 11 + 2 + 8  # 32
    if arm == "dual_v40_v45_contrast":
        return 9 + 9 + 2 + 8  # 28
    raise ValueError(f"Unknown CasReadout arm: {arm}")


class CasReadoutModel(nn.Module):
    """Lightweight permutation-equivariant per-peak cross-candidate residual readout (`< 10k` params)."""

    def __init__(self, arm: str, hidden: int = 48):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(f"Unknown arm {arm!r}; expected one of {ARMS}")
        self.arm = arm
        self.hidden = hidden
        in_dim = feature_dim_for_arm(arm)
        h_dim = 32 if arm == "v40_classic8" else hidden
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, h_dim),
            nn.GELU(),
            nn.Linear(h_dim, h_dim),
            nn.GELU(),
            nn.Linear(h_dim, 1),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)
        self.a1 = nn.Parameter(torch.tensor(0.5 if arm.startswith("dual_") else 1.0))
        self.a2 = nn.Parameter(torch.tensor(0.5 if arm.startswith("dual_") else 0.0))

    def forward(
        self,
        dens: torch.Tensor,
        noise: torch.Tensor,
        desc: torch.Tensor,
        peak_w: torch.Tensor,
        ll1: torch.Tensor,
        valid: torch.Tensor,
        peak_valid: torch.Tensor,
        formula_id: torch.Tensor,
        dens2: torch.Tensor | None = None,
        noise2: torch.Tensor | None = None,
        ll2: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = build_peak_features(
            self.arm,
            dens,
            noise,
            desc,
            valid,
            peak_valid,
            formula_id,
            dens2=dens2,
            noise2=noise2,
            peak_w=peak_w,
        )
        corr = self.mlp(x).squeeze(-1).float()
        # For `posonly`/`posperm` arms, restrict residual to nonnegative credit on finite-hit peaks only
        if self.arm.endswith(("_posonly", "_posonly_l2", "_posperm")):
            sup_any = torch.isfinite(dens) & valid[:, :, None] & peak_valid[:, None, :]
            if dens2 is not None:
                sup_any = sup_any | (torch.isfinite(dens2) & valid[:, :, None] & peak_valid[:, None, :])
            corr = torch.nn.functional.softplus(corr) * sup_any.float()
        # For strictly contrast-centered arms, center per-peak correction across valid candidates at EVERY peak p!
        if self.arm.endswith("_contrast"):
            v_cp = valid[:, :, None].float()
            n_v = v_cp.sum(dim=1, keepdim=True).clamp_min(1.0)
            corr = corr - (corr * v_cp).sum(dim=1, keepdim=True) / n_v
        pv_f = peak_valid.float()
        pw = peak_w.float().clamp_min(0.0) * pv_f
        if self.arm.startswith("v40_minor_"):
            pw_sum = pw.sum(dim=-1, keepdim=True)
            if "_minor_sqrt_" in self.arm:
                u = pw.pow(0.35) * pv_f
            elif "_minor_log_" in self.arm:
                u = torch.log1p(pw / 0.002) * pv_f
            elif "_minor_idf_" in self.arm:
                sup_cp = torch.isfinite(dens) & valid[:, :, None] & peak_valid[:, None, :]
                reach_p = sup_cp.float().sum(dim=1) / valid.float().sum(dim=1, keepdim=True).clamp_min(1.0)
                u = torch.log1p(pw / 0.002) * torch.rsqrt(reach_p + 0.05) * pv_f
            else:
                raise ValueError(f"Unknown minor-peak weighting in arm {self.arm!r}")
            w_eff = u * (pw_sum / u.sum(dim=-1, keepdim=True).clamp_min(1e-8))
        else:
            w_eff = pw
        corr = corr * w_eff[:, None, :]
        base = self.a1.float() * ll1.float()
        if self.arm.startswith("dual_") and ll2 is not None:
            base = base + self.a2.float() * ll2.float()
        return base + corr.sum(dim=-1)


def listwise_ce_loss(scores: torch.Tensor, truth: torch.Tensor, valid: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    present = (truth & valid).any(dim=-1) & (weights > 0)
    sc = scores.float().masked_fill(~valid, -torch.inf)
    pos = torch.logsumexp(torch.where(present[:, None], sc.masked_fill(~truth, -torch.inf), 0.0), dim=-1)
    norm = torch.logsumexp(torch.where(present[:, None], sc, 0.0), dim=-1)
    w = torch.where(present, weights.float(), torch.zeros_like(weights.float()))
    return ((norm - pos) * w).sum() / w.sum().clamp_min(1e-30)


class PeakPanelTable:
    """Resident GPU table for one exported peak panel (supports optional second model for dual-physics)."""

    def __init__(
        self,
        peaks_dir: Path,
        device: torch.device,
        *,
        peaks_dir2: Path | None = None,
        truth_df: pl.DataFrame | None = None,
    ):
        cands = pl.read_parquet(peaks_dir / "cands.parquet").sort("bag_id", "ik14")
        if truth_df is not None:
            cands = cands.join(truth_df.select("qid", "ik14", "is_true"), on=["qid", "ik14"], how="left")
        elif "is_true" not in cands.columns:
            cands = cands.with_columns(pl.lit(False).alias("is_true"))
        cands = cands.with_columns(pl.col("is_true").fill_null(False))
        qlayout = pl.read_parquet(peaks_dir / "queries.parquet").sort("bag_id")

        cands2 = None
        if peaks_dir2 is not None:
            cands2 = (
                pl.read_parquet(peaks_dir2 / "cands.parquet")
                .select("bag_id", "ik14", pl.col("fwd_ll").alias("fwd_ll2"), pl.col("peak_off").alias("peak_off2"))
                .sort("bag_id", "ik14")
            )
            cands = cands.join(cands2, on=["bag_id", "ik14"], how="left", validate="1:1")

        self.cands = cands
        self.queries = qlayout
        self.device = device

        qmap = {int(r["bag_id"]): r for r in qlayout.iter_rows(named=True)}
        grouped = {int(b): f for (b,), f in cands.group_by("bag_id", maintain_order=True)}
        bag_ids = [int(b) for b in qlayout["bag_id"].to_list() if int(b) in grouped]
        self.bag_ids = np.asarray(bag_ids, dtype=np.int64)
        self.qids = np.asarray([int(qmap[b]["qid"]) for b in bag_ids], dtype=np.int64)

        C = max(len(grouped[b]) for b in bag_ids)
        P = max(int(qmap[b]["n_peaks"]) for b in bag_ids)
        Q = len(bag_ids)
        self.C, self.P, self.Q = C, P, Q

        off = np.zeros((Q, C), dtype=np.int64)
        off2 = np.zeros((Q, C), dtype=np.int64)
        ll1 = np.zeros((Q, C), dtype=np.float32)
        ll2 = np.zeros((Q, C), dtype=np.float32)
        valid = np.zeros((Q, C), dtype=bool)
        label = np.zeros((Q, C), dtype=bool)
        fid = np.full((Q, C), -1, dtype=np.int64)
        qo = np.zeros(Q, dtype=np.int64)
        npk = np.zeros(Q, dtype=np.int64)
        row_idx = np.full((Q, C), -1, dtype=np.int64)

        cands_idx = cands.with_row_index("_ridx")
        grouped_idx = {int(b): f for (b,), f in cands_idx.group_by("bag_id", maintain_order=True)}
        for i, b in enumerate(bag_ids):
            f = grouped_idx[b]
            n = len(f)
            qo[i] = int(qmap[b]["peak_off"])
            npk[i] = int(qmap[b]["n_peaks"])
            off[i, :n] = f["peak_off"].to_numpy()
            vals = f["fwd_ll"].fill_null(float("nan")).to_numpy()
            ll1[i, :n] = np.where(np.isfinite(vals), vals, 0.0)
            valid[i, :n] = np.isfinite(vals) & (npk[i] > 0)
            label[i, :n] = f["is_true"].to_numpy()
            row_idx[i, :n] = f["_ridx"].to_numpy()
            # Map distinct formulas in this bag to compact 0..F-1 integers
            forms = f["formula"].fill_null("").to_list()
            fmap: dict[str, int] = {}
            for j, fm in enumerate(forms):
                if fm not in fmap:
                    fmap[fm] = len(fmap)
                fid[i, j] = fmap[fm]
            if peaks_dir2 is not None:
                off2[i, :n] = f["peak_off2"].fill_null(0).to_numpy()
                v2 = f["fwd_ll2"].fill_null(float("nan")).to_numpy()
                ll2[i, :n] = np.where(np.isfinite(v2), v2, 0.0)
                valid[i, :n] &= np.isfinite(v2)

        self.row_idx = row_idx
        self.off = torch.as_tensor(off, device=device)
        self.ll1 = torch.as_tensor(ll1, device=device)
        self.valid = torch.as_tensor(valid, device=device)
        self.label = torch.as_tensor(label, device=device)
        self.fid = torch.as_tensor(fid, device=device)
        self.qo = torch.as_tensor(qo, device=device)
        self.npk = torch.as_tensor(npk, device=device)
        self.pos = torch.arange(P, device=device)

        d_arr = np.load(peaks_dir / "dens.npy")
        n_arr = np.load(peaks_dir / "noise.npy")
        self.dens = torch.as_tensor(np.r_[d_arr, np.float16(-np.inf)], device=device)
        self.noise = torch.as_tensor(np.r_[n_arr, np.float16(0.0)], device=device)
        self.desc = torch.as_tensor(
            np.concatenate([np.load(peaks_dir / "desc.npy"), np.zeros((1, 8), dtype=np.float32)], axis=0),
            device=device,
        )
        self.w = torch.as_tensor(np.r_[np.load(peaks_dir / "w.npy"), np.float32(0.0)], device=device)

        if peaks_dir2 is not None:
            self.off2 = torch.as_tensor(off2, device=device)
            self.ll2 = torch.as_tensor(ll2, device=device)
            self.dens2 = torch.as_tensor(np.r_[np.load(peaks_dir2 / "dens.npy"), np.float16(-np.inf)], device=device)
            self.noise2 = torch.as_tensor(np.r_[np.load(peaks_dir2 / "noise.npy"), np.float16(0.0)], device=device)
        else:
            self.off2 = self.ll2 = self.dens2 = self.noise2 = None

    def batch(self, idx: torch.Tensor) -> dict[str, torch.Tensor]:
        pv = self.pos[None, :] < self.npk[idx, None]  # (B, P)
        valid = self.valid[idx]  # (B, C)
        mask = valid[:, :, None] & pv[:, None, :]
        dp = torch.where(mask, self.off[idx, :, None] + self.pos[None, None, :], len(self.dens) - 1)
        qp = torch.where(pv, self.qo[idx, None] + self.pos[None, :], len(self.w) - 1)
        out = {
            "dens": self.dens[dp],
            "noise": self.noise[dp],
            "desc": self.desc[qp],
            "peak_w": self.w[qp],
            "ll1": self.ll1[idx],
            "valid": valid,
            "peak_valid": pv,
            "formula_id": self.fid[idx],
        }
        if self.dens2 is not None:
            dp2 = torch.where(mask, self.off2[idx, :, None] + self.pos[None, None, :], len(self.dens2) - 1)
            out["dens2"] = self.dens2[dp2]
            out["noise2"] = self.noise2[dp2]
            out["ll2"] = self.ll2[idx]
        return out


@torch.inference_mode()
def predict_table(
    models: list[CasReadoutModel],
    table: PeakPanelTable,
    *,
    fold_idx: np.ndarray | None = None,
    batch_size: int = 16,
) -> np.ndarray:
    """Predict scores for every row in `table.cands` (OOF by `fold_idx` if provided, else 5-fold mean)."""
    out = np.full(len(table.cands), np.nan, dtype=np.float64)
    for start in range(0, table.Q, batch_size):
        end = min(start + batch_size, table.Q)
        idx = torch.arange(start, end, device=table.device)
        b = table.batch(idx)
        val_np = b["valid"].cpu().numpy()
        if fold_idx is None:
            preds = torch.stack([m(**b) for m in models], dim=0).mean(dim=0)
        else:
            all_p = torch.stack([m(**b) for m in models], dim=0)  # (F, B, C)
            f_t = torch.as_tensor(fold_idx[start:end], device=table.device, dtype=torch.long)
            preds = all_p[f_t, torch.arange(end - start, device=table.device)]
        p_np = preds.cpu().numpy()
        for loc in range(end - start):
            qi = start + loc
            v = val_np[loc]
            if not v.any():
                continue
            ridx = table.row_idx[qi, v]
            sc = p_np[loc, v]
            sc = sc - np.max(sc)
            out[ridx] = sc
    return out


def _anti_sparse_penalty(
    scores: torch.Tensor,
    base_ll: torch.Tensor,
    dens: torch.Tensor,
    valid: torch.Tensor,
    peak_valid: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Principled W1-only residual L2 + one-sided negative hit-rate correlation penalty.

    Prevents the readout from learning a negative `hit_rate` (sparse-fragmenter `1/N_frags`) shortcut
    without touching positive real-spectrum matching or any held panel.
    """
    res = scores.float() - base_ll.float()
    v_f = valid.float()
    n_v = v_f.sum(dim=1, keepdim=True).clamp_min(1.0)
    res_mean = (res * v_f).sum(dim=1, keepdim=True) / n_v
    res_c = (res - res_mean) * v_f
    res_var = (res_c.square().sum(dim=1) / n_v.squeeze(1)).clamp_min(1e-6)
    corr_l2 = res_var.mean()

    # Candidate hit_rate = fraction of valid query peaks with finite density
    pv_f = peak_valid[:, None, :].float()
    n_p = pv_f.sum(dim=2).clamp_min(1.0)
    hr = (torch.isfinite(dens).float() * pv_f).sum(dim=2) / n_p  # (B, C)
    hr_mean = (hr * v_f).sum(dim=1, keepdim=True) / n_v
    hr_c = (hr - hr_mean) * v_f
    hr_var = (hr_c.square().sum(dim=1) / n_v.squeeze(1)).clamp_min(1e-6)
    cov = (res_c * hr_c).sum(dim=1) / n_v.squeeze(1)
    r_corr = cov / torch.sqrt(res_var * hr_var)
    # One-sided penalty: ONLY penalize NEGATIVE correlation between readout residual and hit_rate!
    neg_pen = torch.relu(-r_corr).square().mean()
    return corr_l2, neg_pen


def _selfperm_residual_var(
    model: CasReadoutModel,
    b: dict[str, torch.Tensor],
    *,
    device: torch.device,
) -> torch.Tensor:
    """In-batch per-candidate peak-permutation residual variance penalty (100% W1-only).

    Independently permutes valid peaks `0..npk-1` per candidate `c` (preserving each candidate's
    exact `hit_rate`, `N_frags`, and marginal density distribution while breaking cross-candidate
    peak alignment) and penalizes candidate-level residual variance `Var_c(res_perm)`.
    """
    dens = b["dens"]
    noise = b["noise"]
    pv = b["peak_valid"]
    valid = b["valid"]
    rand = torch.rand(dens.shape, device=device, dtype=torch.float32).masked_fill(~pv[:, None, :], 2.0)
    perm = rand.argsort(dim=-1)
    bp = dict(b)
    bp["dens"] = torch.gather(dens, -1, perm)
    bp["noise"] = torch.gather(noise, -1, perm)
    if "dens2" in b:
        bp["dens2"] = torch.gather(b["dens2"], -1, perm)
        bp["noise2"] = torch.gather(b["noise2"], -1, perm)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        sc_p = model(**bp)
    base_ll = model.a1.float() * b["ll1"].float()
    if model.arm.startswith("dual_") and "ll2" in b:
        base_ll = base_ll + model.a2.float() * b["ll2"].float()
    res_p = sc_p.float() - base_ll
    v_f = valid.float()
    n_v = v_f.sum(dim=1, keepdim=True).clamp_min(1.0)
    res_mean = (res_p * v_f).sum(dim=1, keepdim=True) / n_v
    res_c = (res_p - res_mean) * v_f
    return (res_c.square().sum(dim=1) / n_v.squeeze(1)).mean()


def fit_5fold_oof(
    arm: str,
    w1_table: PeakPanelTable,
    folds: np.ndarray,
    weights: np.ndarray,
    *,
    epochs: int = 20,
    lr: float = 2e-3,
    weight_decay: float = 1e-4,
    batch_queries: int = 16,
    hidden: int = 48,
) -> tuple[list[CasReadoutModel], np.ndarray]:
    """Train 5-fold scaffold-family OOF `CasReadoutModel` on W1 K128 (strictly zero leakage)."""
    device = w1_table.device
    w_t = torch.as_tensor(weights, device=device, dtype=torch.float32)
    eligible = (w1_table.label & w1_table.valid).any(dim=1).cpu().numpy() & (weights > 0)
    reg_arm = arm.endswith(("_reg", "_posonly", "_posonly_l2", "_hitorth", "_selfperm", "_selfperm_hi", "_posperm"))
    arm_epochs = 12 if reg_arm else epochs
    arm_wd = 1e-2 if reg_arm else weight_decay
    models: list[CasReadoutModel] = []
    for f in range(5):
        torch.manual_seed(f)
        model = CasReadoutModel(arm, hidden=hidden).to(device).train()
        if reg_arm:
            # Keep scalar likelihood gauge fixed (1.0 single, 0.5/0.5 dual) so residual/selfperm penalties stay well-conditioned
            model.a1.requires_grad_(False)
            model.a2.requires_grad_(False)
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=arm_wd)
        tr = np.flatnonzero(eligible & (folds != f))
        steps = max(1, arm_epochs * ((len(tr) + batch_queries - 1) // batch_queries))
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
        rng = np.random.default_rng(f)
        for _ in range(arm_epochs):
            order = rng.permutation(tr)
            for start in range(0, len(order), batch_queries):
                idx = torch.as_tensor(order[start : start + batch_queries], device=device, dtype=torch.long)
                b = w1_table.batch(idx)
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    sc = model(**b)
                loss = listwise_ce_loss(sc, w1_table.label[idx], b["valid"], w_t[idx])
                if reg_arm:
                    base_ll = model.a1.float() * b["ll1"].float()
                    if arm.startswith("dual_") and "ll2" in b:
                        base_ll = base_ll + model.a2.float() * b["ll2"].float()
                    corr_l2, neg_pen = _anti_sparse_penalty(sc, base_ll, b["dens"], b["valid"], b["peak_valid"])
                    l2_w = 0.03 if arm.endswith("_l2") else 0.005
                    loss = loss + l2_w * corr_l2
                    if arm.endswith("_hitorth"):
                        loss = loss + 1.5 * neg_pen
                    elif arm.endswith("_selfperm"):
                        loss = loss + 0.15 * _selfperm_residual_var(model, b, device=device)
                    elif arm.endswith("_selfperm_hi"):
                        loss = loss + 0.50 * _selfperm_residual_var(model, b, device=device)
                    elif arm.endswith("_posperm"):
                        loss = loss + 0.25 * _selfperm_residual_var(model, b, device=device)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                sched.step()
        models.append(model.eval())
    oof = predict_table(models, w1_table, fold_idx=folds, batch_size=batch_queries)
    return models, oof


def _bag_mrr(df: pl.DataFrame, score_col: str) -> tuple[np.ndarray, np.ndarray]:
    """Return `(bag_ids, rr)` using canonical expected-ties `casmi.metric.grouped_rr` with tautomer `key` dedupe."""
    ordered = df.sort("bag_id", "ik14")
    bids = ordered["bag_id"].to_numpy()
    uniq_b, starts = np.unique(bids, return_index=True)
    is_true = ordered["is_true"].fill_null(False).to_numpy()
    sc = ordered[score_col].cast(pl.Float64).fill_null(np.nan).to_numpy()
    keys = ordered["key"].to_list() if "key" in ordered.columns else ordered["ik14"].to_list()
    rr = grouped_rr(starts, is_true, sc, keys=keys)
    return uniq_b, np.where(np.isnan(rr), 0.0, rr)


def run_stage1_ablation(
    peaks_v40: Path,
    out_dir: Path,
    *,
    data: Path = Path("/home/marvin/Documents/repositories/casmi/data"),
    peaks_v45: Path | None = None,
    arms: list[str] | None = None,
    epochs: int = 20,
) -> dict:
    """Train & evaluate Stage-1 (and optional Stage-2 dual-physics) `CasReadout-v1` arms on W1 / NP500 / H1."""
    from scripts.four_engine_regime import inputs as regime_inputs
    from scripts.w1_autopsy import inputs as w1_inputs

    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load exact canonical W1 / NP500 / H1 truth labels & scaffold-family folds (ZERO H2 touch!)
    raw = {p.name: p for p in regime_inputs.panels(data)}
    w1a = w1_inputs.load(data, include_v3=False)
    w1_q = w1a.queries.filter("guarded").sort("qid")
    w1_rows = w1a.rows.join(w1_q.select("qid"), on="qid", how="semi").select("qid", "ik14", "is_true")
    w1_disj_qids = set(raw["w1-disjoint"].queries["qid"].to_list())
    h1_rows = raw["h1-k128"].rows.select("qid", "ik14", "is_true")
    h1_q = raw["h1-k128"].queries.sort("qid")
    np_table_rows = raw["np500-table"].rows.select("qid", "ik14", "is_true")
    np_perm_rows = raw["np500-table_perm"].rows.select("qid", "ik14", "is_true")
    # NP500-k128 truth labeling via canonical `truth_key` from `np500-table.queries`
    np_truth_map = raw["np500-table"].queries.select("qid", "truth_key")
    np_k128_cands = pl.read_parquet(peaks_v40 / "np500-k128/cands.parquet").select("qid", "ik14", "key")
    np_k128_rows = (
        np_k128_cands.join(np_truth_map, on="qid", how="left")
        .with_columns((pl.col("key") == pl.col("truth_key")).fill_null(False).alias("is_true"))
        .select("qid", "ik14", "is_true")
    )

    # Exact Stage2-v5 scaffold-family folds on W1
    w1_f_arr, fold_src = family_folds(w1_q)
    qid_to_fold = dict(zip(w1_q["qid"].to_list(), w1_f_arr.tolist(), strict=True))
    qid_to_fam = dict(zip(w1_q["qid"].to_list(), w1_q["family"].to_list(), strict=True))
    qid_to_pool = (
        dict(zip(w1_q["qid"].to_list(), w1_q["pool"].to_list(), strict=True))
        if "pool" in w1_q.columns
        else {}
    )
    # Keep ONLY guarded W1 queries (matching Stage2-v5 strict_2736!)
    guarded_qids = set(w1_q["qid"].to_list())

    # Load GPU peak tables ONCE (fits in < 0.8 GiB VRAM!)
    def _p2(name: str) -> Path | None:
        return (peaks_v45 / name) if peaks_v45 is not None and (peaks_v45 / name / "cands.parquet").is_file() else None

    t_w1 = PeakPanelTable(peaks_v40 / "w1", device, peaks_dir2=_p2("w1"), truth_df=w1_rows)
    t_npt = PeakPanelTable(peaks_v40 / "np500-table", device, peaks_dir2=_p2("np500-table"), truth_df=np_table_rows)
    t_npp = PeakPanelTable(peaks_v40 / "np500-table_perm", device, peaks_dir2=_p2("np500-table_perm"), truth_df=np_perm_rows)
    t_npk = PeakPanelTable(peaks_v40 / "np500-k128", device, peaks_dir2=_p2("np500-k128"), truth_df=np_k128_rows)
    t_h1 = PeakPanelTable(peaks_v40 / "h1-k128", device, peaks_dir2=_p2("h1-k128"), truth_df=h1_rows)

    w1_is_guarded = np.array([int(q) in guarded_qids for q in t_w1.qids], dtype=bool)
    w1_folds = np.array([qid_to_fold.get(int(q), 0) for q in t_w1.qids], dtype=np.int64)
    w1_weights = w1_is_guarded.astype(np.float32)

    if arms is None:
        arms = ["v40_classic8", "v40_rich", "v40_rich_contrast"]
        if peaks_v45 is not None:
            arms.extend(["dual_v40_v45_rich", "dual_v40_v45_contrast"])

    # Baseline scalar `fwd_ll` on all panels
    _, w1_base_rr = _bag_mrr(t_w1.cands, "fwd_ll")
    _, npt_base_rr = _bag_mrr(t_npt.cands, "fwd_ll")
    _, npp_base_rr = _bag_mrr(t_npp.cands, "fwd_ll")
    _, npk_base_rr = _bag_mrr(t_npk.cands, "fwd_ll")
    _, h1_base_rr = _bag_mrr(t_h1.cands, "fwd_ll")

    # Masks on W1 & H1
    w1_is_disj = np.array([int(q) in w1_disj_qids for q in t_w1.qids], dtype=bool)
    w1_fams = np.array([qid_to_fam.get(int(q), f"q{q}") for q in t_w1.qids])
    w1_pools = np.array([qid_to_pool.get(int(q), "") for q in t_w1.qids])
    h1_qmap = {int(r["qid"]): r for r in h1_q.iter_rows(named=True)}
    h1_heavy = np.array([float(h1_qmap[int(q)].get("mass", 0.0) or 0.0) >= 550.0 for q in t_h1.qids])
    h1_adds = [h1_qmap[int(q)].get("adducts") or [] for q in t_h1.qids]
    h1_na = np.array([any("Na" in str(a) for a in al) for al in h1_adds], dtype=bool)
    h1_neg = np.array([any(str(a).endswith("-") for a in al) for al in h1_adds], dtype=bool)
    h1_fams = np.array([str(h1_qmap[int(q)].get("family", f"h{q}")) for q in t_h1.qids])

    base_cols = ["bag_id", "qid", "ik14", "fwd_ll"] + (["fwd_ll2"] if peaks_v45 is not None else [])
    w1_out = t_w1.cands.select(base_cols)
    npt_out = t_npt.cands.select(base_cols)
    npp_out = t_npp.cands.select(base_cols)
    npk_out = t_npk.cands.select(base_cols)
    h1_out = t_h1.cands.select(base_cols)

    report: dict = {
        "format": FORMAT,
        "fold_src": fold_src,
        "baseline_fwd_ll": {
            "w1_strict": round(float(w1_base_rr[w1_is_guarded].mean()), 5),
            "w1_disjoint": round(float(w1_base_rr[w1_is_disj].mean()), 5),
            "w1_np": round(float(w1_base_rr[w1_is_guarded & (w1_pools == "np")].mean()), 5)
            if (w1_is_guarded & (w1_pools == "np")).any()
            else None,
            "np500_table": round(float(npt_base_rr.mean()), 5),
            "np500_table_perm": round(float(npp_base_rr.mean()), 5),
            "np500_k128": round(float(npk_base_rr.mean()), 5),
            "h1_all": round(float(h1_base_rr.mean()), 5),
            "h1_heavy": round(float(h1_base_rr[h1_heavy].mean()), 5),
            "h1_na": round(float(h1_base_rr[h1_na].mean()), 5) if h1_na.any() else None,
        },
        "arms": {},
    }
    if peaks_v45 is not None:
        for bname, expr in [
            ("baseline_fwd_ll2", pl.col("fwd_ll2")),
            ("baseline_blend50", 0.5 * pl.col("fwd_ll") + 0.5 * pl.col("fwd_ll2")),
        ]:
            _, rw1 = _bag_mrr(t_w1.cands.with_columns(expr.alias("_b")), "_b")
            _, rnpt = _bag_mrr(t_npt.cands.with_columns(expr.alias("_b")), "_b")
            _, rnpp = _bag_mrr(t_npp.cands.with_columns(expr.alias("_b")), "_b")
            _, rnpk = _bag_mrr(t_npk.cands.with_columns(expr.alias("_b")), "_b")
            _, rh1 = _bag_mrr(t_h1.cands.with_columns(expr.alias("_b")), "_b")
            report[bname] = {
                "w1_strict": round(float(rw1[w1_is_guarded].mean()), 5),
                "w1_disjoint": round(float(rw1[w1_is_disj].mean()), 5),
                "w1_np": round(float(rw1[w1_is_guarded & (w1_pools == "np")].mean()), 5)
                if (w1_is_guarded & (w1_pools == "np")).any()
                else None,
                "np500_table": round(float(rnpt.mean()), 5),
                "np500_table_perm": round(float(rnpp.mean()), 5),
                "np500_k128": round(float(rnpk.mean()), 5),
                "h1_all": round(float(rh1.mean()), 5),
                "h1_heavy": round(float(rh1[h1_heavy].mean()), 5),
                "h1_na": round(float(rh1[h1_na].mean()), 5) if h1_na.any() else None,
            }

    for arm in arms:
        ta = time.monotonic()
        models, w1_oof = fit_5fold_oof(arm, t_w1, w1_folds, w1_weights, epochs=epochs)
        p_npt = predict_table(models, t_npt)
        p_npp = predict_table(models, t_npp)
        p_npk = predict_table(models, t_npk)
        p_h1 = predict_table(models, t_h1)

        # Save lightweight 5-fold checkpoint (< 50 KB!)
        torch.save(
            {
                "format": FORMAT,
                "arm": arm,
                "hidden": models[0].hidden,
                "folds": [m.state_dict() for m in models],
            },
            out_dir / f"casreadout_{arm}.pt",
        )

        col = f"ro_{arm}"
        w1_out = w1_out.with_columns(pl.Series(col, w1_oof, dtype=pl.Float64))
        npt_out = npt_out.with_columns(pl.Series(col, p_npt, dtype=pl.Float64))
        npp_out = npp_out.with_columns(pl.Series(col, p_npp, dtype=pl.Float64))
        npk_out = npk_out.with_columns(pl.Series(col, p_npk, dtype=pl.Float64))
        h1_out = h1_out.with_columns(pl.Series(col, p_h1, dtype=pl.Float64))

        _, r_w1 = _bag_mrr(w1_out.with_columns(t_w1.cands["is_true"], t_w1.cands["key"]), col)
        _, r_npt = _bag_mrr(npt_out.with_columns(t_npt.cands["is_true"], t_npt.cands["key"]), col)
        _, r_npp = _bag_mrr(npp_out.with_columns(t_npp.cands["is_true"], t_npp.cands["key"]), col)
        _, r_npk = _bag_mrr(npk_out.with_columns(t_npk.cands["is_true"], t_npk.cands["key"]), col)
        _, r_h1 = _bag_mrr(h1_out.with_columns(t_h1.cands["is_true"], t_h1.cands["key"]), col)

        # Per-query median Spearman(right, perm) shortcut correlation on NP500/table!
        rhos = []
        npt_join = (
            npt_out.select("qid", "ik14", pl.col(col).alias("r"))
            .join(npp_out.select("qid", "ik14", pl.col(col).alias("p")), on=["qid", "ik14"], how="inner")
            .filter(pl.col("r").is_finite() & pl.col("p").is_finite())
        )
        for (_,), grp in npt_join.group_by("qid"):
            if len(grp) >= 5:
                rv = spearmanr(grp["r"].to_numpy(), grp["p"].to_numpy()).statistic
                if np.isfinite(rv):
                    rhos.append(float(rv))
        med_rho = float(np.median(rhos)) if rhos else float("nan")

        perm_mrr = float(r_npp.mean())
        sec = {
            "wall_s": round(time.monotonic() - ta, 2),
            "n_params_per_fold": int(sum(p.numel() for p in models[0].parameters())),
            "a1_mean": round(float(np.mean([float(m.a1.item()) for m in models])), 4),
            "w1_strict": round(float(r_w1[w1_is_guarded].mean()), 5),
            "w1_disjoint": round(float(r_w1[w1_is_disj].mean()), 5),
            "w1_disjoint_vs_ll": paired((r_w1 - w1_base_rr)[w1_is_disj], w1_fams[w1_is_disj]),
            "w1_np": round(float(r_w1[w1_is_guarded & (w1_pools == "np")].mean()), 5)
            if (w1_is_guarded & (w1_pools == "np")).any()
            else None,
            "np500_table": round(float(r_npt.mean()), 5),
            "np500_table_perm": round(perm_mrr, 5),
            "np500_spearman_rho": round(med_rho, 4),
            "swapguard_pass": bool(perm_mrr <= 0.100 and med_rho <= 0.25),
            "np500_k128": round(float(r_npk.mean()), 5),
            "h1_all": round(float(r_h1.mean()), 5),
            "h1_vs_ll": paired(r_h1 - h1_base_rr, h1_fams),
            "h1_heavy": round(float(r_h1[h1_heavy].mean()), 5),
            "h1_na": round(float(r_h1[h1_na].mean()), 5) if h1_na.any() else None,
            "h1_neg": round(float(r_h1[h1_neg].mean()), 5) if h1_neg.any() else None,
        }
        report["arms"][arm] = sec
        print(f"[{arm}] {json.dumps(sec)}", flush=True)

    w1_out.write_parquet(out_dir / "w1_oof_readout.parquet")
    npt_out.write_parquet(out_dir / "np500-table_readout.parquet")
    npp_out.write_parquet(out_dir / "np500-table_perm_readout.parquet")
    npk_out.write_parquet(out_dir / "np500-k128_readout.parquet")
    h1_out.write_parquet(out_dir / "h1-k128_readout.parquet")
    report["total_wall_s"] = round(time.monotonic() - t0, 2)
    receipt.write(out_dir / "casreadout_report.json", report)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--peaks-v40", type=Path, required=True)
    ap.add_argument("--peaks-v45", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--arms", default=None, help="Comma-separated arms")
    ap.add_argument("--epochs", type=int, default=20)
    args = ap.parse_args()
    arm_list = [s.strip() for s in args.arms.split(",") if s.strip()] if args.arms else None
    run_stage1_ablation(args.peaks_v40, args.out, peaks_v45=args.peaks_v45, arms=arm_list, epochs=args.epochs)


if __name__ == "__main__":
    main()
