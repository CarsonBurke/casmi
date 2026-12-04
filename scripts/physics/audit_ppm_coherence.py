"""Part 2 Track D: Zero-Training Correlated Per-Scan Sub-ppm Mass-Error Coherence on v11/v12 Top-8 Finalists.

Tests whether per-scan systematic mass-calibration drift `delta_scan` (estimated strictly without
per-candidate cheating via MS1 precursor `delta_prec` OR candidate-consensus `delta_cons`, plus
diagnostic `delta_self` and negative-control `-delta_scan` sign-reversal placebo!) separates truth
from rivals on:
  - W1 EnvNP (250q, 100% timsTOF), W1 C2/C3 timsTOF, W1 ALL (2,736q)
  - H1 (154q, Orbitrap)
  - NP500 (500q, timsTOF/QTOF/Orbitrap)
  - SwapGuard (NP500 table vs table_perm: strict perm <= 0.100, med_rho <= 0.250 gate)

Evaluates BOTH:
  - Mode A: Same-formula Top-8 finalists (exact sub-fragment elemental coherence)
  - Mode B: Overall Top-8 finalists (including cross-formula MS1-MS2 calibration coherence `|delta_prod - delta_prec|`)
  - Paired MRR@25 lifts on live v11-Unify and v12-Unify (5-fold family-grouped W1 OOF + 5,000-draw paired bootstrap).

Strict compliance: ZERO sealed H2, ZERO NIST, ZERO `pc_sids`, zero-RDKit hotpath via MolStore memmaps.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from functools import lru_cache
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from casmi.chem import ELEMENT_INDEX, ELEMENT_MASSES, formula_mass, parse_adduct, parse_formula  # noqa: E402
from casmi.molstore import MolStore, mol_cache  # noqa: E402
from casmi.spectra import SpectrumStore  # noqa: E402
from casmi.specworld.data import check_unsealed  # noqa: E402
from casmi.usage import Scope  # noqa: E402
from casmi.v8_unify.decision import make_family_folds  # noqa: E402
from casmi.v8_unify.replay import (  # noqa: E402
    SWAPGUARD_PERM_CAP,
    SWAPGUARD_RHO_CAP,
    load_h1_panel,
    load_np500_panel,
    load_w1_held_panel,
    paired_family_bootstrap,
)

DATA = check_unsealed(_REPO_ROOT / "data")
H_MASS = float(ELEMENT_MASSES[ELEMENT_INDEX["H"]])
HI = int(ELEMENT_INDEX["H"])
H_SHIFTS = np.arange(-2, 3, dtype=np.int64)

SUPPORTED_ADDUCTS = {
    "[M+H]+",
    "[M-H]-",
    "[M+Na]+",
    "[M+NH4]+",
    "[M+CH2O2-H]-",
    "[M+Cl]-",
    "[M-H2O+H]+",
}

_ADDUCT_OBJ_CACHE = {a: parse_adduct(a) for a in SUPPORTED_ADDUCTS}


def _weighted_median(vals: np.ndarray, weights: np.ndarray) -> float:
    if len(vals) == 0:
        return 0.0
    if len(vals) == 1:
        return float(vals[0])
    order = np.argsort(vals)
    v = vals[order]
    w = weights[order]
    cw = np.cumsum(w)
    half = 0.5 * cw[-1]
    idx = int(np.searchsorted(cw, half))
    idx = min(idx, len(v) - 1)
    return float(v[idx])


def _weighted_mad(vals: np.ndarray, weights: np.ndarray, center: float) -> float:
    if len(vals) == 0:
        return float("nan")
    dev = np.abs(vals - center)
    return _weighted_median(dev, weights)


def _theoretical_ions(counts: np.ndarray, masses: np.ndarray, adduct: str) -> np.ndarray:
    """Sorted unique monoisotopic product ion m/z values for a candidate's fragment table under `adduct`."""
    if len(masses) == 0 or adduct not in _ADDUCT_OBJ_CACHE:
        return np.empty(0, dtype=np.float64)
    a = _ADDUCT_OBJ_CACHE[adduct]
    h_add = dict(a.delta).get("H", 0)
    h_cnt = counts[:, HI : HI + 1]
    valid = (h_cnt + H_SHIFTS[None, :] + h_add) >= 0
    ions_list = [(masses[:, None] + H_SHIFTS[None, :] * H_MASS + a.ion_mz(0.0))[valid]]
    # Neutral-carrier loss routes (standard physical ESI-MS/MS dissociation)
    if adduct in ("[M+NH4]+", "[M+Na]+", "[M-H2O+H]+"):
        ah = _ADDUCT_OBJ_CACHE["[M+H]+"]
        vh = (h_cnt + H_SHIFTS[None, :] + 1) >= 0
        ions_list.append((masses[:, None] + H_SHIFTS[None, :] * H_MASS + ah.ion_mz(0.0))[vh])
    elif adduct in ("[M+CH2O2-H]-", "[M+Cl]-"):
        am = _ADDUCT_OBJ_CACHE["[M-H]-"]
        vm = (h_cnt + H_SHIFTS[None, :] - 1) >= 0
        ions_list.append((masses[:, None] + H_SHIFTS[None, :] * H_MASS + am.ion_mz(0.0))[vm])
    ions = np.concatenate(ions_list)
    ions = ions[ions > 20.0]
    return np.unique(ions)


def _nearest_ppm(ions: np.ndarray, obs_mz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return `(nearest_ion_mz, signed_ppm)` where `signed_ppm = 1e6 * (obs_mz - ion_mz) / obs_mz`."""
    if len(ions) == 0 or len(obs_mz) == 0:
        return np.full(len(obs_mz), -1.0, dtype=np.float64), np.full(len(obs_mz), np.nan, dtype=np.float64)
    idx = np.searchsorted(ions, obs_mz, side="left")
    r_idx = np.minimum(idx, len(ions) - 1)
    l_idx = np.maximum(idx - 1, 0)
    r_m = ions[r_idx]
    l_m = ions[l_idx]
    best = np.where(np.abs(l_m - obs_mz) <= np.abs(r_m - obs_mz), l_m, r_m)
    ppm = (obs_mz - best) / obs_mz * 1e6
    return best, ppm


@lru_cache(maxsize=8192)
def _exact_prec_mz(formula: str, adduct: str) -> float:
    if not formula or adduct not in _ADDUCT_OBJ_CACHE:
        return float("nan")
    try:
        nm = formula_mass(parse_formula(formula))
        return float(_ADDUCT_OBJ_CACHE[adduct].ion_mz(nm))
    except Exception:
        return float("nan")


class FragmentLookup:
    """Fast zero-RDKit-hotpath fragment table lookup from MolStore or packed directory."""

    def __init__(self, *, molstore: MolStore | None = None, packed_dir: Path | None = None):
        self.molstore = molstore
        self.packed = None
        if packed_dir is not None:
            p = check_unsealed(packed_dir)
            self.packed = {
                "formula_off": np.load(p / "formula_off.npy", mmap_mode="r"),
                "formulas": np.load(p / "formulas.npy", mmap_mode="r"),
                "formula_mass": np.load(p / "formula_mass.npy", mmap_mode="r"),
                "status": np.load(p / "status.npy", mmap_mode="r"),
            }
        self._cache: dict[tuple[int, str], np.ndarray] = {}

    def ions(self, row_id: int, adduct: str) -> np.ndarray:
        if row_id < 0 or adduct not in _ADDUCT_OBJ_CACHE:
            return np.empty(0, dtype=np.float64)
        key = (row_id, adduct)
        v = self._cache.get(key)
        if v is not None:
            return v
        if self.packed is not None:
            if int(self.packed["status"][row_id]) != 0:
                arr = np.empty(0, dtype=np.float64)
            else:
                s = slice(int(self.packed["formula_off"][row_id]), int(self.packed["formula_off"][row_id + 1]))
                arr = _theoretical_ions(self.packed["formulas"][s], self.packed["formula_mass"][s], adduct)
        else:
            assert self.molstore is not None
            if int(self.molstore.status[row_id]) != 0:
                arr = np.empty(0, dtype=np.float64)
            else:
                cnts, masses = self.molstore.formula_table(row_id)
                arr = _theoretical_ions(cnts, masses, adduct)
        if len(self._cache) > 120_000:
            self._cache.clear()
        self._cache[key] = arr
        return arr


def score_panel_ppm_coherence(
    cand_df: pl.DataFrame,  # must have qid, ik14, formula, is_true, base_score, frag_row
    queries_df: pl.DataFrame,  # qid, spectra
    st: SpectrumStore,
    frag_lookup: FragmentLookup,
    *,
    top_k: int = 8,
    same_formula_only: bool = False,
    tol_ppm: float = 15.0,
    sigma_ppm: float = 2.0,
) -> tuple[pl.DataFrame, dict]:
    """Compute candidate-independent & self-calibrated sub-ppm coherence features on Top-K finalists."""
    # Deduplicate per (qid, ik14) and pick Top-K finalists per query (by base_score)
    df = cand_df.sort(["qid", "base_score", "ik14"], descending=[False, True, False], nulls_last=True).unique(
        ["qid", "ik14"], keep="first", maintain_order=True
    )
    if same_formula_only:
        # Pick top-1 formula per query and take top_k candidates within that formula
        top_f = df.group_by("qid", maintain_order=True).agg(pl.col("formula").first().alias("__top_f"))
        df = df.join(top_f, on="qid", how="left", maintain_order="left").filter(pl.col("formula") == pl.col("__top_f")).drop("__top_f")

    df = df.with_columns(rk_base=pl.int_range(1, pl.len() + 1).over("qid")).filter(pl.col("rk_base") <= top_k)

    q_to_scans = {int(q): [int(s) for s in sps] for q, sps in queries_df.select("qid", "spectra").iter_rows()}
    adducts = st.meta["adduct"].to_list()
    high_res = st.meta["high_res"].to_numpy() if "high_res" in st.meta.columns else np.ones(len(adducts), dtype=bool)
    prec_mzs = st.precursor_mz
    peak_off = st.peak_off
    all_mz = st.mz
    all_int = st.intensity

    feat_names = (
        "s_mad_cons",       # -weighted_MAD(ppm - delta_cons)  [candidate-independent consensus!]
        "s_mad_prec",       # -weighted_MAD(ppm - delta_prec)  [MS1 precursor lock-mass!]
        "s_mad_self",       # -weighted_MAD(ppm - delta_self)  [internal peak coherence]
        "s_mad_raw",        # -weighted_MAD(ppm - 0)           [uncalibrated 0-ppm control]
        "s_mad_flip",       # -weighted_MAD(ppm + delta_cons)  [sign-reversed placebo!]
        "s_ll_cons",        # narrow-kernel calibrated match around +delta_cons
        "s_ll_prec",        # narrow-kernel calibrated match around +delta_prec
        "s_ll_raw",         # narrow-kernel uncalibrated match around 0 ppm
        "s_ll_flip",        # narrow-kernel placebo match around -delta_cons
        "s_ll_prec_flip",   # narrow-kernel placebo match around -delta_prec
        "s_prec_prod_coh",  # -|delta_self - delta_prec| (MS1-MS2 calibration coherence!)
        "s_cal_gain_cons",  # MAD_raw - MAD_cons
        "n_cal_scans",      # number of scans with >=3 matched peaks
    )
    n = df.height
    out = {fn: np.full(n, np.nan, dtype=np.float64) for fn in feat_names}
    out["n_cal_scans"] = np.zeros(n, dtype=np.float64)

    # Scan-level calibration telemetry
    scan_deltas_cons: list[float] = []
    scan_deltas_prec: list[float] = []
    scan_mad_raw: list[float] = []
    scan_mad_cal: list[float] = []
    scan_prec_prod_corr_pairs: list[tuple[float, float]] = []

    qids = df["qid"].to_numpy()
    frows = df["frag_row"].to_numpy()
    forms = df["formula"].fill_null("").to_list()
    begins = np.flatnonzero(np.r_[True, np.diff(qids) != 0])
    ends = np.r_[begins[1:], n]

    for b0, b1 in zip(begins, ends, strict=True):
        qid = int(qids[b0])
        scans = q_to_scans.get(qid, [])
        if not scans:
            continue
        K = b1 - b0
        c_rows = frows[b0:b1]
        c_forms = forms[b0:b1]

        acc = {fn: np.zeros(K, dtype=np.float64) for fn in feat_names if fn != "n_cal_scans"}
        cnt = {fn: np.zeros(K, dtype=np.float64) for fn in feat_names if fn != "n_cal_scans"}

        for sid in scans:
            if sid < 0 or sid >= len(adducts) or not bool(high_res[sid]):
                continue
            add = str(adducts[sid] or "")
            if add not in SUPPORTED_ADDUCTS:
                continue
            p0, p1 = int(peak_off[sid]), int(peak_off[sid + 1])
            if p1 <= p0:
                continue
            mz_s = all_mz[p0:p1].astype(np.float64)
            in_s = all_int[p0:p1].astype(np.float64)
            pmz = float(prec_mzs[sid])
            good = (mz_s >= 45.0) & (mz_s <= pmz - 2.0) & (in_s >= 0.01)
            if int(good.sum()) < 3:
                continue
            x = mz_s[good]
            w = np.sqrt(in_s[good])
            w_tot = float(w.sum())
            if w_tot <= 0.0:
                continue
            P = len(x)
            # Dynamic per-peak match tolerance: max(tol_ppm, 2.5 mDa in ppm)
            tol_p = np.maximum(tol_ppm, 2.5e-3 / x * 1e6)
            sig_p = np.maximum(sigma_ppm, 0.5e-3 / x * 1e6)

            # Match each candidate c in 0..K-1 against scan peaks
            ppm_mat = np.full((K, P), np.nan, dtype=np.float64)
            ion_mat = np.full((K, P), -1.0, dtype=np.float64)
            match_mat = np.zeros((K, P), dtype=bool)
            d_prec = np.full(K, np.nan, dtype=np.float64)

            for ci in range(K):
                exact_p = _exact_prec_mz(c_forms[ci], add)
                if math.isfinite(exact_p) and exact_p > 0:
                    dp = (pmz - exact_p) / exact_p * 1e6
                    if abs(dp) <= 25.0:
                        d_prec[ci] = dp
                ions = frag_lookup.ions(int(c_rows[ci]), add)
                if len(ions) == 0:
                    continue
                near_m, near_ppm = _nearest_ppm(ions, x)
                m = np.isfinite(near_ppm) & (np.abs(near_ppm) <= tol_p)
                ppm_mat[ci] = near_ppm
                ion_mat[ci] = near_m
                match_mat[ci] = m

            # Candidate-independent consensus calibration shift `delta_cons(s)`:
            # Use peaks matched by >= max(2, ceil(K/2)) candidates with identical nearest ion mass (within 1e-5 Da)
            # or median across all matched candidates on each consensus peak.
            match_cnt = match_mat.sum(axis=0)
            min_agree = 2 if K >= 2 else 1
            cons_mask = match_cnt >= max(min_agree, (K + 1) // 2)
            cons_ppms = []
            cons_ws = []
            for pi in np.flatnonzero(cons_mask):
                ms = match_mat[:, pi]
                vals = ppm_mat[ms, pi]
                # Require modal ion mass consistency (spread < 2 ppm across agreeing candidates)
                if float(np.median(np.abs(vals - np.median(vals)))) <= 2.0:
                    cons_ppms.append(float(np.median(vals)))
                    cons_ws.append(float(w[pi]))

            has_cons = len(cons_ppms) >= 3
            if has_cons:
                cp_arr = np.asarray(cons_ppms, dtype=np.float64)
                cw_arr = np.asarray(cons_ws, dtype=np.float64)
                d_cons = _weighted_median(cp_arr, cw_arr)
                scan_deltas_cons.append(d_cons)
                scan_mad_raw.append(_weighted_mad(cp_arr, cw_arr, 0.0))
                scan_mad_cal.append(_weighted_mad(cp_arr, cw_arr, d_cons))
                # Record precursor vs consensus product shift correlation (using top-1 candidate formula)
                if math.isfinite(d_prec[0]):
                    scan_deltas_prec.append(float(d_prec[0]))
                    scan_prec_prod_corr_pairs.append((float(d_prec[0]), d_cons))
            else:
                d_cons = float("nan")

            # Score each candidate on this scan
            for ci in range(K):
                m = match_mat[ci]
                nm = int(m.sum())
                if nm < 2:
                    continue
                ppms_c = ppm_mat[ci, m]
                ws_c = w[m]
                sigs_c = sig_p[m]

                d_self = _weighted_median(ppms_c, ws_c)
                mad_raw = _weighted_mad(ppms_c, ws_c, 0.0)
                mad_self = _weighted_mad(ppms_c, ws_c, d_self)
                ll_raw = float((ws_c * np.exp(-0.5 * (ppms_c / sigs_c) ** 2)).sum() / w_tot)

                acc["s_mad_raw"][ci] += -mad_raw
                cnt["s_mad_raw"][ci] += 1.0
                acc["s_mad_self"][ci] += -mad_self
                cnt["s_mad_self"][ci] += 1.0
                acc["s_ll_raw"][ci] += ll_raw
                cnt["s_ll_raw"][ci] += 1.0

                if has_cons:
                    mad_cons = _weighted_mad(ppms_c, ws_c, d_cons)
                    mad_flip = _weighted_mad(ppms_c, ws_c, -d_cons)
                    ll_cons = float((ws_c * np.exp(-0.5 * ((ppms_c - d_cons) / sigs_c) ** 2)).sum() / w_tot)
                    ll_flip = float((ws_c * np.exp(-0.5 * ((ppms_c + d_cons) / sigs_c) ** 2)).sum() / w_tot)
                    acc["s_mad_cons"][ci] += -mad_cons
                    cnt["s_mad_cons"][ci] += 1.0
                    acc["s_mad_flip"][ci] += -mad_flip
                    cnt["s_mad_flip"][ci] += 1.0
                    acc["s_ll_cons"][ci] += ll_cons
                    cnt["s_ll_cons"][ci] += 1.0
                    acc["s_ll_flip"][ci] += ll_flip
                    cnt["s_ll_flip"][ci] += 1.0
                    acc["s_cal_gain_cons"][ci] += mad_raw - mad_cons
                    cnt["s_cal_gain_cons"][ci] += 1.0

                if math.isfinite(d_prec[ci]):
                    dp = float(d_prec[ci])
                    mad_p = _weighted_mad(ppms_c, ws_c, dp)
                    ll_p = float((ws_c * np.exp(-0.5 * ((ppms_c - dp) / sigs_c) ** 2)).sum() / w_tot)
                    ll_pf = float((ws_c * np.exp(-0.5 * ((ppms_c + dp) / sigs_c) ** 2)).sum() / w_tot)
                    acc["s_mad_prec"][ci] += -mad_p
                    cnt["s_mad_prec"][ci] += 1.0
                    acc["s_ll_prec"][ci] += ll_p
                    cnt["s_ll_prec"][ci] += 1.0
                    acc["s_ll_prec_flip"][ci] += ll_pf
                    cnt["s_ll_prec_flip"][ci] += 1.0
                    acc["s_prec_prod_coh"][ci] += -abs(d_self - dp)
                    cnt["s_prec_prod_coh"][ci] += 1.0

        for fn in feat_names:
            if fn == "n_cal_scans":
                out[fn][b0:b1] = cnt["s_mad_cons"]
            else:
                ok = cnt[fn] > 0
                vals = np.full(K, np.nan, dtype=np.float64)
                vals[ok] = acc[fn][ok] / cnt[fn][ok]
                out[fn][b0:b1] = vals

    res_df = df.with_columns([pl.Series(fn, out[fn]) for fn in feat_names])

    dc = np.asarray(scan_deltas_cons, dtype=np.float64)
    mr = np.asarray(scan_mad_raw, dtype=np.float64)
    mc = np.asarray(scan_mad_cal, dtype=np.float64)
    pp_r = float("nan")
    if len(scan_prec_prod_corr_pairs) >= 10:
        a_p = np.array([x[0] for x in scan_prec_prod_corr_pairs])
        b_p = np.array([x[1] for x in scan_prec_prod_corr_pairs])
        pp_r = float(spearmanr(a_p, b_p).statistic)

    diag = {
        "n_cal_scans": int(len(dc)),
        "frac_abs_delta_gt_1p5": round(float((np.abs(dc) > 1.5).mean()), 4) if len(dc) else 0.0,
        "frac_abs_delta_gt_3p0": round(float((np.abs(dc) > 3.0).mean()), 4) if len(dc) else 0.0,
        "med_abs_delta_cons": round(float(np.median(np.abs(dc))), 3) if len(dc) else 0.0,
        "med_mad_raw_ppm": round(float(np.median(mr)), 3) if len(mr) else 0.0,
        "med_mad_cal_ppm": round(float(np.median(mc)), 3) if len(mc) else 0.0,
        "mad_reduction_pct": round(float(100.0 * (1.0 - np.median(mc) / max(1e-6, np.median(mr)))), 1) if len(mr) else 0.0,
        "prec_vs_prod_delta_spearman": round(pp_r, 4) if math.isfinite(pp_r) else None,
        "n_prec_prod_pairs": len(scan_prec_prod_corr_pairs),
    }
    return res_df, diag


def _summarize_discrimination(
    scored_df: pl.DataFrame,
    qids_subset: set[int] | None = None,
    *,
    feat_cols: tuple[str, ...] = ("s_mad_cons", "s_mad_prec", "s_mad_self", "s_mad_raw", "s_mad_flip", "s_ll_cons", "s_ll_prec", "s_ll_raw", "s_ll_flip", "s_ll_prec_flip", "s_prec_prod_coh"),
) -> dict:
    sub = scored_df.filter(pl.col("qid").is_in(list(qids_subset))) if qids_subset is not None else scored_df
    if sub.is_empty():
        return {"n_queries": 0}
    out = {}
    for fc in feat_cols:
        aucs = []
        win_r1 = 0
        tot_r1 = 0
        miss_win_r1 = 0
        miss_tot_r1 = 0
        for _, g in sub.group_by("qid"):
            yt = g["is_true"].to_numpy().astype(bool)
            if not yt.any() or yt.all():
                continue
            sc = g[fc].to_numpy().astype(np.float64)
            ok = np.isfinite(sc)
            if int(ok.sum()) < 2 or not yt[ok].any() or yt[ok].all():
                continue
            if float(np.std(sc[ok])) < 1e-10:
                continue
            aucs.append(float(roc_auc_score(yt[ok].astype(int), sc[ok])))
            # Truth vs Rank-1 rival (if truth is not rank-1, that's a miss!)
            rks = g["rk_base"].to_numpy()
            t_idx = int(np.flatnonzero(yt)[0])
            r1_idx = int(np.argmin(rks))
            if t_idx != r1_idx:
                if math.isfinite(sc[t_idx]) and math.isfinite(sc[r1_idx]) and abs(sc[t_idx] - sc[r1_idx]) > 1e-10:
                    miss_tot_r1 += 1
                    if sc[t_idx] > sc[r1_idx]:
                        miss_win_r1 += 1
            else:
                # Truth is rank-1: compare vs rank-2
                non_t = np.flatnonzero(~yt)
                r2_idx = int(non_t[np.argmin(rks[non_t])])
                if math.isfinite(sc[t_idx]) and math.isfinite(sc[r2_idx]) and abs(sc[t_idx] - sc[r2_idx]) > 1e-10:
                    tot_r1 += 1
                    if sc[t_idx] > sc[r2_idx]:
                        win_r1 += 1
        out[fc] = {
            "n_q": len(aucs),
            "auc": round(float(np.mean(aucs)), 4) if aucs else float("nan"),
            "hit_vs_r2_win": f"{win_r1}/{tot_r1} ({win_r1/max(1,tot_r1):.3f})",
            "miss_vs_r1_win": f"{miss_win_r1}/{miss_tot_r1} ({miss_win_r1/max(1,miss_tot_r1):.3f})",
        }
    return out


def _eval_rerank_lift(
    full_top16: pl.DataFrame,
    scored_top8: pl.DataFrame,
    owners: pl.DataFrame,
    feat_col: str,
    base_col: str,
    w1_folds: np.ndarray | None = None,
    fixed_alpha: float | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Rerank Top-16 finalists by adding `alpha * z(feat_col)` onto `base_col` (0 outside Top-8 / NaN)."""
    j = full_top16.select("qid", "ik14", "is_true", base_col).join(
        scored_top8.select("qid", "ik14", pl.col(feat_col).alias("__f")),
        on=["qid", "ik14"],
        how="left",
        maintain_order="left",
    )
    # Within-query zero-mean z-score of __f (strictly 0 when std <= 1e-6 or missing)
    f_clean = pl.when(pl.col("__f").is_finite()).then(pl.col("__f")).otherwise(None)
    f_std = f_clean.std().over("qid").fill_null(0.0).fill_nan(0.0)
    z_f = (
        j.select(
            pl.when(f_std > 1e-6)
            .then(((f_clean - f_clean.mean().over("qid")) / f_std).clip(-3.0, 3.0))
            .otherwise(0.0)
            .fill_null(0.0)
            .fill_nan(0.0)
        )
        .to_series()
        .to_numpy()
    )
    base_s = j[base_col].to_numpy().astype(np.float64)
    ist = j["is_true"].to_numpy().astype(bool)

    def _rr(sc: np.ndarray) -> np.ndarray:
        d = j.select("qid", "ik14").with_columns(pl.Series("__s", sc), pl.Series("__t", ist))
        ded = d.sort(["qid", "__s", "ik14"], descending=[False, True, False], nulls_last=True).unique(["qid", "ik14"], keep="first", maintain_order=True).with_columns(rk=pl.int_range(1, pl.len() + 1).over("qid"))
        hit = ded.filter(pl.col("__t") & (pl.col("rk") <= 25)).group_by("qid").agg((1.0 / pl.col("rk").min().cast(pl.Float64)).alias("rr"))
        return owners.select("qid").join(hit, on="qid", how="left", maintain_order="left")["rr"].fill_null(0.0).to_numpy()

    base_rr = _rr(base_s)
    if fixed_alpha is not None:
        return base_rr, _rr(base_s + fixed_alpha * z_f), fixed_alpha

    assert w1_folds is not None
    alphas = (0.0, 0.01, 0.02, 0.04, 0.08, 0.12, 0.20)
    grid = {a: _rr(base_s + a * z_f) for a in alphas}
    oof_rr = np.zeros_like(base_rr)
    for f in range(5):
        tr = w1_folds != f
        va = w1_folds == f
        ba = max(alphas, key=lambda a: float(grid[a][tr].mean()))
        oof_rr[va] = grid[ba][va]
    full_a = max(alphas, key=lambda a: float(grid[a].mean()))
    return base_rr, oof_rr, full_a


def _eval_swapguard_ppm(
    sg_r_df: pl.DataFrame,
    sg_p_df: pl.DataFrame,
    scored_r: pl.DataFrame,
    scored_p: pl.DataFrame,
    feat_col: str,
) -> dict:
    """Verify SwapGuard on standalone feature AND fused with v11 PurePhysics (`alpha=0.05`)."""
    def _join_z(base_df: pl.DataFrame, sc_df: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        j = base_df.select("qid", "ik14", "p_phys").join(
            sc_df.select("qid", "ik14", pl.col(feat_col).alias("__f")), on=["qid", "ik14"], how="left", maintain_order="left"
        )
        raw = j["__f"].fill_null(float("nan")).to_numpy().astype(np.float64)
        f_clean = pl.when(pl.col("__f").is_finite()).then(pl.col("__f")).otherwise(None)
        f_std = f_clean.std().over("qid").fill_null(0.0).fill_nan(0.0)
        z = (
            j.select(
                pl.when(f_std > 1e-6)
                .then(((f_clean - f_clean.mean().over("qid")) / f_std).clip(-3.0, 3.0))
                .otherwise(0.0)
                .fill_null(0.0)
                .fill_nan(0.0)
            )
            .to_series()
            .to_numpy()
        )
        return raw, z

    raw_r, z_r = _join_z(sg_r_df, scored_r)
    raw_p, z_p = _join_z(sg_p_df, scored_p)

    def _sg_metrics(sr: np.ndarray, sp: np.ndarray) -> dict:
        def _mrr(df: pl.DataFrame, sc: np.ndarray) -> float:
            sub = df.select("qid", "ik14", "is_true").with_columns(pl.Series("__sc", sc).fill_nan(None))
            rk = sub.sort(["qid", "__sc", "ik14"], descending=[False, True, False], nulls_last=True).with_columns(rk=pl.int_range(1, pl.len() + 1).over("qid")).filter("is_true").group_by("qid").agg(pl.col("rk").min().alias("rk"))
            return float((1.0 / rk["rk"].to_numpy()).sum() / max(1, int(df["qid"].n_unique())))

        rm, pm = _mrr(sg_r_df, sr), _mrr(sg_p_df, sp)
        j = sg_r_df.select("qid", "ik14").with_columns(pl.Series("sr", sr)).join(sg_p_df.select("qid", "ik14").with_columns(pl.Series("sp", sp)), on=["qid", "ik14"], how="inner")
        rhos = []
        for _, g in j.group_by("qid"):
            a, b = g["sr"].to_numpy(), g["sp"].to_numpy()
            ok = np.isfinite(a) & np.isfinite(b)
            if int(ok.sum()) >= 3 and np.std(a[ok]) > 1e-12 and np.std(b[ok]) > 1e-12:
                r = spearmanr(a[ok], b[ok]).statistic
                if np.isfinite(r):
                    rhos.append(float(r))
        mrho = float(np.median(rhos)) if rhos else 0.0
        return {
            "right_mrr": round(rm, 5),
            "perm_mrr": round(pm, 5),
            "median_rho": round(mrho, 5),
            "gate_pass": bool(pm <= SWAPGUARD_PERM_CAP and mrho <= SWAPGUARD_RHO_CAP),
        }

    return {
        "standalone_top8": _sg_metrics(np.nan_to_num(raw_r, nan=-1e9), np.nan_to_num(raw_p, nan=-1e9)),
        "fused_0p05": _sg_metrics(sg_r_df["p_phys"].to_numpy() + 0.05 * z_r, sg_p_df["p_phys"].to_numpy() + 0.05 * z_p),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work-dir", type=Path, default=DATA / "tmp/physics_trackd_20261203")
    ap.add_argument("--top-k", type=int, default=8)
    args = ap.parse_args()
    t0 = time.monotonic()

    with Scope() as scope:
        print("[1/5] Loading saved Top-16 v11/v12 finalists & MolStore fragment tables...", flush=True)
        cache = mol_cache()
        store = MolStore(cache)
        ms_lookup = FragmentLookup(molstore=store)

        w1_own = load_w1_held_panel(DATA, include_archived_plugins=False).owners
        h1_own = load_h1_panel(DATA, include_archived_plugins=False).owners
        np_own = load_np500_panel(DATA, include_archived_plugins=False).owners

        w1_top = pl.read_parquet(args.work_dir / "w1_top16_finalists.parquet")
        h1_top = pl.read_parquet(args.work_dir / "h1_top16_finalists.parquet")
        np_top = pl.read_parquet(args.work_dir / "np500_top16_finalists.parquet")
        sg_r = pl.read_parquet(args.work_dir / "sg_right_phys.parquet")
        sg_p = pl.read_parquet(args.work_dir / "sg_perm_phys.parquet")

        # Map unique SMILES -> MolStore row_id once
        all_smis = sorted({s for df in (w1_top, h1_top, np_top) for s in df["smiles"].to_list() if s})
        found_df = cache.found(pl.Series("smiles", all_smis))
        smi_to_mid = dict(found_df.iter_rows())
        hit_rate = sum(1 for s in all_smis if s in smi_to_mid and int(store.status[int(smi_to_mid[s])]) == 0) / max(1, len(all_smis))
        print(f"  Unique Top-16 SMILES={len(all_smis):,}, MolStore fragment hit={hit_rate:.1%}", flush=True)

        def _add_frag_row(df: pl.DataFrame) -> pl.DataFrame:
            frows = [int(smi_to_mid[s]) if (s in smi_to_mid and int(store.status[int(smi_to_mid[s])]) == 0) else -1 for s in df["smiles"].to_list()]
            return df.with_columns(pl.Series("frag_row", frows, dtype=pl.Int64), pl.col("v11_score").alias("base_score"))

        w1_top = _add_frag_row(w1_top)
        h1_top = _add_frag_row(h1_top)
        np_top = _add_frag_row(np_top)

        # Query spectra tables & stores
        w1_qdf = pl.read_parquet(check_unsealed(DATA / "tmp/iso_unified_20261124/w1-packed/queries.parquet")).with_columns(pl.col("qid").cast(pl.Int64))
        w1_qdf = w1_qdf.filter(pl.col("qid").is_in(w1_own["qid"].to_list()))
        h1_qdf = pl.read_parquet(check_unsealed(DATA / "tmp/omni_np_20261124/eval/h1/queries.parquet")).with_columns(pl.col("qid").cast(pl.Int64))
        np_qdf = pl.read_parquet(check_unsealed(DATA / "tmp/verifier_20261122/np500/table/queries.parquet")).with_columns(pl.col("qid").cast(pl.Int64))
        sg_p_qdf = pl.read_parquet(check_unsealed(DATA / "tmp/verifier_20261122/np500/table_perm/queries.parquet")).with_columns(pl.col("qid").cast(pl.Int64))

        # Identify W1 timsTOF queries
        all_w1_s = np.unique(np.concatenate([np.asarray(s, np.int64) for s in w1_qdf["spectra"].to_list()]))
        w1_inst_df = pl.read_parquet(check_unsealed(DATA / "corpus/spectra.parquet"), columns=["instrument"]).with_row_index("sid").filter(pl.col("sid").is_in(all_w1_s.tolist()))
        sid_is_tims = {int(r["sid"]): ("tims" in str(r["instrument"] or "").lower()) for r in w1_inst_df.iter_rows(named=True)}
        w1_tims_q = {int(q) for q, sps in w1_qdf.select("qid", "spectra").iter_rows() if any(sid_is_tims.get(int(s), False) for s in sps)}
        w1_envnp_q = set(w1_own.filter(pl.col("pool") == "np")["qid"].to_list())
        w1_c2_tims_q = set(w1_own.filter(pl.col("cls") == "C2")["qid"].to_list()) & w1_tims_q
        w1_c3_tims_q = set(w1_own.filter(pl.col("cls") == "C3")["qid"].to_list()) & w1_tims_q

        st_w1 = SpectrumStore()
        st_h1 = SpectrumStore(check_unsealed(DATA / "tmp/lead/h1e2e/run/tree/data/test/spectra_store"))
        st_np = SpectrumStore(check_unsealed(DATA / "bench/np-series/input-v1/input/spectra_store"))
        sg_lookup = FragmentLookup(packed_dir=DATA / "tmp/verifier_20261122/np500/table/packed")

        report: dict = {"same_formula_top8": {}, "overall_top8": {}, "swapguard": {}, "rerank_lifts": {}}

        for mode_name, sf_only in (("same_formula_top8", True), ("overall_top8", False)):
            print(f"[2/5] Scoring {mode_name} across W1, H1, NP500...", flush=True)
            w1_sc, w1_diag = score_panel_ppm_coherence(w1_top, w1_qdf, st_w1, ms_lookup, top_k=args.top_k, same_formula_only=sf_only)
            h1_sc, h1_diag = score_panel_ppm_coherence(h1_top, h1_qdf, st_h1, ms_lookup, top_k=args.top_k, same_formula_only=sf_only)
            np_sc, np_diag = score_panel_ppm_coherence(np_top, np_qdf, st_np, ms_lookup, top_k=args.top_k, same_formula_only=sf_only)

            report[mode_name] = {
                "w1_diag": w1_diag,
                "h1_diag": h1_diag,
                "np500_diag": np_diag,
                "w1_all": _summarize_discrimination(w1_sc),
                "w1_envnp": _summarize_discrimination(w1_sc, w1_envnp_q),
                "w1_c2_timstof": _summarize_discrimination(w1_sc, w1_c2_tims_q),
                "w1_c3_timstof": _summarize_discrimination(w1_sc, w1_c3_tims_q),
                "h1": _summarize_discrimination(h1_sc),
                "np500": _summarize_discrimination(np_sc),
            }

            if mode_name == "overall_top8":
                # Also score SwapGuard & paired bootstrap rerank lifts on live v11/v12!
                print("[3/5] Running SwapGuard check on sub-ppm coherence sensors...", flush=True)
                sg_r_in = sg_r.with_columns(pl.col("row").cast(pl.Int64).alias("frag_row"), pl.col("p_phys").alias("base_score"))
                sg_p_in = sg_p.with_columns(pl.col("row").cast(pl.Int64).alias("frag_row"), pl.col("p_phys").alias("base_score"))
                sg_r_sc, _ = score_panel_ppm_coherence(sg_r_in, np_qdf, st_np, sg_lookup, top_k=args.top_k, same_formula_only=False)
                sg_p_sc, _ = score_panel_ppm_coherence(sg_p_in, sg_p_qdf, st_np, sg_lookup, top_k=args.top_k, same_formula_only=False)
                for fc in ("s_mad_cons", "s_mad_prec", "s_mad_self", "s_ll_cons", "s_ll_prec", "s_ll_raw", "s_ll_flip", "s_prec_prod_coh"):
                    report["swapguard"][fc] = _eval_swapguard_ppm(sg_r, sg_p, sg_r_sc, sg_p_sc, fc)

                print("[4/5] Computing 5-fold W1 OOF & zero-shot H1/NP500 paired bootstrap lifts on v11/v12...", flush=True)
                w1_fam = w1_own["family"].to_numpy()
                w1_folds = make_family_folds(w1_fam, n_folds=5, seed=20261129)
                h1_fam = h1_own["family"].to_numpy()
                np_fam = np_own["family"].to_numpy()
                m_envnp = (w1_own["pool"] == "np").to_numpy()
                m_c2t = np.array([int(q) in w1_c2_tims_q for q in w1_own["qid"].to_list()], dtype=bool)
                m_c3t = np.array([int(q) in w1_c3_tims_q for q in w1_own["qid"].to_list()], dtype=bool)

                for ver in ("v11", "v12"):
                    bcol = f"{ver}_score"
                    report["rerank_lifts"][ver] = {}
                    for fc in ("s_mad_cons", "s_mad_prec", "s_mad_self", "s_ll_cons", "s_ll_prec", "s_ll_raw", "s_ll_flip", "s_prec_prod_coh"):
                        w1_b, w1_oof, full_a = _eval_rerank_lift(w1_top, w1_sc, w1_own, fc, bcol, w1_folds=w1_folds)
                        eval_a = full_a if full_a > 0.0 else 0.04
                        _, w1_f04, _ = _eval_rerank_lift(w1_top, w1_sc, w1_own, fc, bcol, fixed_alpha=0.04)
                        h1_b, h1_n, _ = _eval_rerank_lift(h1_top, h1_sc, h1_own, fc, bcol, fixed_alpha=eval_a)
                        np_b, np_n, _ = _eval_rerank_lift(np_top, np_sc, np_own, fc, bcol, fixed_alpha=eval_a)
                        report["rerank_lifts"][ver][fc] = {
                            "w1_full_alpha": full_a,
                            "eval_alpha": eval_a,
                            "w1_oof_all": paired_family_bootstrap(w1_b, w1_oof, w1_fam, draws=5000, seed=0),
                            "w1_oof_envnp": paired_family_bootstrap(w1_b[m_envnp], w1_oof[m_envnp], w1_fam[m_envnp], draws=5000, seed=1),
                            "w1_f04_all": paired_family_bootstrap(w1_b, w1_f04, w1_fam, draws=5000, seed=2),
                            "w1_f04_envnp": paired_family_bootstrap(w1_b[m_envnp], w1_f04[m_envnp], w1_fam[m_envnp], draws=5000, seed=3),
                            "w1_f04_c2_tims": paired_family_bootstrap(w1_b[m_c2t], w1_f04[m_c2t], w1_fam[m_c2t], draws=5000, seed=4),
                            "w1_f04_c3_tims": paired_family_bootstrap(w1_b[m_c3t], w1_f04[m_c3t], w1_fam[m_c3t], draws=5000, seed=5),
                            "h1": paired_family_bootstrap(h1_b, h1_n, h1_fam, draws=5000, seed=6),
                            "np500": paired_family_bootstrap(np_b, np_n, np_fam, draws=5000, seed=7),
                        }

    report["usage"] = {
        "wall_s": round(time.monotonic() - t0, 1),
        "scope": scope.summary() if hasattr(scope, "summary") else str(scope),
    }
    out_path = args.work_dir / "part2_ppm_coherence_audit.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\n[5/5] Saved Part 2 report -> {out_path} ({report['usage']['wall_s']}s)", flush=True)

    # Crisp summary print
    for mode_name in ("same_formula_top8", "overall_top8"):
        print(f"\n=== {mode_name.upper()} SCAN CALIBRATION TELEMETRY ===")
        for k in ("w1_diag", "h1_diag", "np500_diag"):
            print(f"  {k}: {report[mode_name][k]}")
        print(f"=== {mode_name.upper()} TRUTH-VS-RIVAL AUC (CAL vs RAW vs FLIP PLACEBO) ===")
        for sl in ("w1_envnp", "w1_c2_timstof", "w1_c3_timstof", "h1", "np500"):
            d = report[mode_name][sl]
            if d.get("n_queries", 1) == 0:
                continue
            print(
                f"  {sl:14s}: mad_cons={d['s_mad_cons']['auc']:.4f} mad_prec={d['s_mad_prec']['auc']:.4f} "
                f"mad_self={d['s_mad_self']['auc']:.4f} mad_raw={d['s_mad_raw']['auc']:.4f} mad_flip={d['s_mad_flip']['auc']:.4f} | "
                f"ll_cons={d['s_ll_cons']['auc']:.4f} ll_prec={d['s_ll_prec']['auc']:.4f} ll_raw={d['s_ll_raw']['auc']:.4f} ll_flip={d['s_ll_flip']['auc']:.4f} | "
                f"prec_prod={d['s_prec_prod_coh']['auc']:.4f} (n={d['s_mad_cons']['n_q']})"
            )

    print("\n=== SWAPGUARD (PART 2 SUB-PPM) ===")
    for fc, r in report["swapguard"].items():
        s, f = r["standalone_top8"], r["fused_0p05"]
        print(f"  {fc:16s}: standalone R={s['right_mrr']:.5f} P={s['perm_mrr']:.5f} rho={s['median_rho']:.4f} {'PASS' if s['gate_pass'] else 'FAIL'} | fused R={f['right_mrr']:.5f} P={f['perm_mrr']:.5f} rho={f['median_rho']:.4f} {'PASS' if f['gate_pass'] else 'FAIL'}")

    for ver in ("v11", "v12"):
        print(f"\n=== {ver.upper()} RERANK LIFTS (PART 2 SUB-PPM, Top-8) ===")
        for fc, r in report["rerank_lifts"][ver].items():
            w1a, w1e = r["w1_oof_all"], r["w1_oof_envnp"]
            f4a, f4e = r["w1_f04_all"], r["w1_f04_envnp"]
            h1r, npr = r["h1"], r["np500"]
            print(
                f"  {fc:16s} a={r['w1_full_alpha']:.2f}({r['eval_alpha']:.2f}) | "
                f"W1_oof={w1a['delta']:+.5f} EnvNP={w1e['delta']:+.5f} | "
                f"W1_f04={f4a['delta']:+.5f} EnvNP_f04={f4e['delta']:+.5f} | "
                f"H1={h1r['delta']:+.5f} NP={npr['delta']:+.5f}"
            )


if __name__ == "__main__":
    main()
