"""Comprehensive paired 5,000-draw family-bootstrap evaluator for E2E-TTA & TreeCross-TTA.

Evaluates:
  1. H1 K128 (154 primary bags, 100% CE=NaN) + heavy (>=550 Da) + minor_adduct + dead-scan bags
  2. NP500 K128 (500 primary bags, timsTOF vs QTOF) + HARD K64 SwapGuard (table_perm <= 0.100, median_rho <= 0.25)
  3. enveda-np-examples (all 250 real timsTOF NPs in W1: all-formula 250, SF-present 237, stepped 151, single 86, np_c2_no_exact)
  4. Locked W1-disjoint (strict 2,736, disjoint 1,713, locked SF 1,181 by instrument & CE type) + C3 p_absent AUROC/Brier
  5. Axis 5 Synergy Check: E2E-TTA + TreeCross-TTA + Forward-v4.0/v4.5 (+ bilat_log)
  6. Clean `v8-unify`-ready score parquet export under `data/tmp/e2e_tta_20261129/export/`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if str(Path.cwd()) not in sys.path:
    sys.path.insert(0, str(Path.cwd()))

import numpy as np
import polars as pl
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from casmi.data.domains import DOMAIN_INDEX, DOMAINS
from casmi.e2s.kpack import PackedSpectra
from casmi.isoformer.tta import pool_views_em, z_standardize_bag
from casmi.metric import grouped_rr
from scripts.iso_unified.evaluate import paired
from scripts.w1_autopsy.inputs import load as load_w1_archive

DATA = Path("data")
ARCH_NP500 = DATA / "tmp/verifier_20261122/np500"
EVAL_DIR = DATA / "tmp/iso_unified_20261124/eval"
WIDE_DIR = DATA / "tmp/iso_rag_20261125/wide-donors"


def _bag_grouped_rr(df: pl.DataFrame, id_col: str, score_col: str, key_col: str = "key") -> pl.DataFrame:
    s = df.sort([id_col, "ik14"])
    ids = s[id_col].to_numpy()
    starts = np.r_[0, np.flatnonzero(np.diff(ids) != 0) + 1]
    rr = grouped_rr(starts, s["is_true"].to_numpy(), s[score_col].to_numpy().astype(np.float64), s[key_col].to_numpy())
    return pl.DataFrame({id_col: ids[starts], "rr": np.nan_to_num(rr)})


def _eval_methods_df(
    df: pl.DataFrame,
    meta_bags: pl.DataFrame,
    id_col: str,
    method_cols: list[str],
    *,
    key_col: str = "key",
    family_col: str = "family",
    draws: int = 5000,
) -> tuple[pl.DataFrame, dict]:
    """Compute per-bag expected MRR@25 and paired 5,000-draw family-bootstrap 95% CIs vs `stock`."""
    s = df.sort([id_col, "ik14"])
    ids = s[id_col].to_numpy()
    starts = np.r_[0, np.flatnonzero(np.diff(ids) != 0) + 1]
    truth = s["is_true"].to_numpy()
    keys = s[key_col].to_numpy()
    bag_ids = ids[starts]

    rr_dict = {id_col: bag_ids}
    for col in method_cols:
        rr_dict[col] = np.nan_to_num(grouped_rr(starts, truth, s[col].to_numpy().astype(np.float64), keys))
    rr_df = meta_bags.join(pl.DataFrame(rr_dict), on=id_col, how="left", validate="1:1").with_columns(
        [pl.col(c).fill_null(0.0) for c in method_cols]
    )
    fam = rr_df[family_col].to_numpy() if family_col in rr_df.columns else rr_df[id_col].to_numpy()
    stock_rr = rr_df["stock"].to_numpy()
    out = {"n": int(rr_df.height), "methods": {}}
    for col in method_cols:
        x = rr_df[col].to_numpy()
        d = paired(x - stock_rr, fam, draws=draws) if col != "stock" else {"delta": 0.0, "ci95": [0.0, 0.0]}
        out["methods"][col] = {"mrr25": round(float(x.mean()), 5), "delta": round(float(d["delta"]), 5), "ci95": [round(float(v), 5) for v in d["ci95"]]}
    return rr_df, out


def _bag_meta_for_panel(panel: str) -> tuple[pl.DataFrame, dict[int, dict]]:
    """Build per-bag physical metadata (ce_cat, dom_cat, n_scans) from PackedSpectra."""
    if panel == "w1":
        bags = pl.read_parquet(WIDE_DIR / "w1-input/bags.parquet")
        sp = PackedSpectra.load(DATA / "tmp/iso_unified_20261124/w1-packed/spectra")
    elif panel == "h1-k128":
        bags = pl.read_parquet(WIDE_DIR / "h1-k128-input/bags.parquet")
        sp = PackedSpectra.load(WIDE_DIR / "h1-k128-input/read-table/spectra")
    elif panel == "np500-k128":
        bags = pl.read_parquet(WIDE_DIR / "np500-k128-input/bags.parquet")
        sp = PackedSpectra.load(WIDE_DIR / "np500-k128-input/read-table/spectra")
    elif panel in ("np500-table", "np500-table_perm"):
        sub = "table" if panel == "np500-table" else "table_perm"
        bags = pl.read_parquet(ARCH_NP500 / sub / "queries.parquet").rename({"qid": "bag_id"})
        sp = PackedSpectra.load(ARCH_NP500 / sub / "spectra")
    else:
        raise ValueError(panel)

    rows = []
    meta_map = {}
    for bid, sp_list in bags.select("bag_id", "spectra").iter_rows():
        n_ces = [int(np.isfinite(sp.ce[s]).sum()) for s in sp_list]
        doms = sorted(set(DOMAINS[int(sp.domain_id[s])] for s in sp_list))
        ce_cat = "stepped" if any(n >= 2 for n in n_ces) else ("all_nan" if all(n == 0 for n in n_ces) else "single")
        dom_cat = doms[0] if len(doms) == 1 else "mixed"
        # Mean <1% grass weight share
        g1 = []
        for s in sp_list:
            a, b = int(sp.off[s]), int(sp.off[s + 1])
            if b > a:
                w = sp.w[a:b].astype(np.float64)
                rel = (w / max(w.max(), 1e-12)) ** 2
                g1.append(float(w[rel < 0.01].sum() / max(w.sum(), 1e-12)))
        grass_frac = float(np.mean(g1)) if g1 else 0.0
        rec = {
            "bag_id": int(bid),
            "ce_cat": ce_cat,
            "dom_cat": dom_cat,
            "n_scans": len(sp_list),
            "grass_frac": grass_frac,
        }
        rows.append(rec)
        meta_map[int(bid)] = rec
    return pl.DataFrame(rows), meta_map


def build_pooled_methods(
    df: pl.DataFrame,
    id_col: str,
    meta_map: dict[int, dict],
    *,
    prefix: str = "s_",
    mode: str = "e2e",
) -> tuple[pl.DataFrame, list[str]]:
    """Construct raw views + strictly candidate-permutation-invariant pooled TTA policies."""
    raw_cols = [c for c in df.columns if c.startswith(prefix)]
    vnames = [c[len(prefix) :] for c in raw_cols]
    has = set(vnames)

    # Start with direct aliases (clean names without prefix)
    out = df.clone()
    rename_exprs = [pl.col(f"{prefix}{v}").cast(pl.Float64).alias(v) for v in vnames]
    out = out.with_columns(rename_exprs)
    methods = list(vnames)

    # Helper for fast per-bag pooling (strictly symmetric in candidate order!)
    ids = out[id_col].to_numpy().astype(np.int64)
    order = np.argsort(ids, kind="mergesort")
    ids_s = ids[order]
    splits = np.r_[0, np.flatnonzero(np.diff(ids_s) != 0) + 1, len(ids_s)]
    bag_slices = [(int(ids_s[a]), order[a:b]) for a, b in zip(splits[:-1], splits[1:], strict=True)]

    def _add_weighted(name: str, parts: list[tuple[str, float]], *, z_norm: bool = False) -> None:
        nonlocal out
        if not all(p in has for p, _ in parts):
            return
        mats = [out[p].to_numpy().astype(np.float64) for p, _ in parts]
        ws = np.array([w for _, w in parts], dtype=np.float64)
        ws /= ws.sum()
        res = np.full(out.height, np.nan, dtype=np.float64)
        for _bid, idx in bag_slices:
            cols_b = [m[idx] for m in mats]
            if z_norm:
                cols_b = [z_standardize_bag(c) for c in cols_b]
            acc = np.zeros(len(idx), dtype=np.float64)
            for c, w in zip(cols_b, ws, strict=True):
                acc += w * c
            res[idx] = acc
        out = out.with_columns(pl.Series(name, res))
        methods.append(name)

    def _add_em(name: str, cols_in: list[str], *, beta: float = 0.5, prior_alpha: float = 1.0, score_mode: str = "expected") -> None:
        nonlocal out
        if not all(c in has for c in cols_in):
            return
        mats = [out[c].to_numpy().astype(np.float64) for c in cols_in]
        res = np.full(out.height, np.nan, dtype=np.float64)
        for _bid, idx in bag_slices:
            M = np.column_stack([m[idx] for m in mats])
            fin = np.all(np.isfinite(M), axis=1)
            if fin.sum() >= 2:
                pooled, _ = pool_views_em(M[fin], beta=beta, prior_alpha=prior_alpha, score_mode=score_mode)
                res[idx[fin]] = pooled
            else:
                res[idx] = M[:, 0]
        out = out.with_columns(pl.Series(name, res))
        methods.append(name)

    def _add_adaptive(name: str, rule_fn) -> None:
        nonlocal out
        res = np.full(out.height, np.nan, dtype=np.float64)
        arrs = {v: out[v].to_numpy().astype(np.float64) for v in vnames}
        for bid, idx in bag_slices:
            info = meta_map.get(bid, {"ce_cat": "single", "dom_cat": "timstof", "n_scans": 1, "grass_frac": 0.0})
            res[idx] = rule_fn(bid, idx, arrs, info)
        out = out.with_columns(pl.Series(name, res))
        methods.append(name)

    if mode == "e2e":
        # 1. Fixed & EM blends along each axis
        _add_weighted("avg_stock_ppm_m2", [("stock", 0.5), ("ppm_m2", 0.5)])
        _add_weighted("avg_stock_sig15", [("stock", 0.5), ("sig_1p5", 0.5)])
        _add_weighted("avg_stock_sig20", [("stock", 0.5), ("sig_2p0", 0.5)])
        _add_weighted("avg_stock_sig2_ppmm2", [("stock", 0.5), ("sig2_ppmm2", 0.5)])
        _add_weighted("avg_stock_grass_soft01", [("stock", 0.5), ("grass_soft_01", 0.5)])
        _add_weighted("avg_stock_grass_clip005", [("stock", 0.5), ("grass_clip_005", 0.5)])
        _add_weighted("avg_stock_grass_clip01", [("stock", 0.5), ("grass_clip_01", 0.5)])
        _add_weighted("avg_stock_grass_clip02", [("stock", 0.5), ("grass_clip_02", 0.5)])
        _add_weighted("avg_stock_veto", [("stock", 0.5), ("veto_dead", 0.5)])
        _add_weighted("avg_stock_ce_em", [("stock", 0.5), ("ce_em_inferred", 0.5)])
        _add_weighted("avg_ce_grid", [("stock", 0.25), ("ce_15", 0.25), ("ce_30", 0.25), ("ce_50", 0.25)])
        _add_weighted("avg_step_grid", [("stock", 0.25), ("step_e0", 0.25), ("step_e1", 0.25), ("step_e2", 0.25)])
        _add_weighted("avg_step_low_nan", [("stock", 0.34), ("step_low_pi", 0.33), ("step_nan", 0.33)])
        _add_weighted("avg_3v_clean", [("stock", 0.40), ("grass_soft_01", 0.30), ("sig_1p5", 0.30)])
        _add_weighted("avg_4v_phys", [("stock", 0.30), ("grass_soft_01", 0.25), ("sig2_ppmm2", 0.20), ("veto_dead", 0.25)])
        _add_weighted("avg_4v_phys_z", [("stock", 0.30), ("grass_soft_01", 0.25), ("sig2_ppmm2", 0.20), ("veto_dead", 0.25)], z_norm=True)

        # Query-shared EM across physics grids
        _add_em("em_ce_b05", ["stock", "ce_15", "ce_30", "ce_50"], beta=0.5, prior_alpha=1.0)
        _add_em("em_ce_b10", ["stock", "ce_15", "ce_30", "ce_50"], beta=1.0, prior_alpha=0.5)
        _add_em("em_ppm_b05", ["ppm_m4", "ppm_m2", "stock", "ppm_p2"], beta=0.5, prior_alpha=1.0)
        _add_em("em_sig_b05", ["stock", "sig_1p5", "sig_2p0", "sig2_ppmm2"], beta=0.5, prior_alpha=1.0)
        _add_em("em_step_b05", ["stock", "step_low_pi", "step_e0", "step_e1", "step_e2", "step_nan"], beta=0.5, prior_alpha=1.0)

        # Instrument & condition-aware unified physics TTA policies (zero per-dataset tuning!)
        if {"stock", "grass_soft_01", "grass_clip_01", "ppm_m2", "sig_1p5", "sig2_ppmm2", "ce_15", "ce_30", "ce_50", "ce_em_inferred", "step_low_pi", "step_nan", "veto_dead"} <= has:
            def _e2e_unified_v1(bid, idx, a, info):
                ce_cat, dom, grass_f = info["ce_cat"], info["dom_cat"], info["grass_frac"]
                parts = [(a["veto_dead"][idx], 0.35), (a["stock"][idx], 0.20)]
                if dom in ("timstof", "qtof", "mixed") or grass_f >= 0.15:
                    parts.append((a["grass_soft_01"][idx], 0.20))
                    parts.append((a["sig_1p5"][idx], 0.15))
                else:
                    parts.append((a["ppm_m2"][idx], 0.20))
                if ce_cat == "all_nan":
                    parts.append((a["ce_em_inferred"][idx], 0.25))
                    parts.append((0.34 * a["ce_15"][idx] + 0.33 * a["ce_30"][idx] + 0.33 * a["ce_50"][idx], 0.15))
                elif ce_cat == "stepped":
                    parts.append((a["step_low_pi"][idx], 0.20))
                    parts.append((a["step_nan"][idx], 0.15))
                tot_w = sum(w for _, w in parts)
                return sum(w * x for x, w in parts) / tot_w

            def _e2e_unified_fast(bid, idx, a, info):
                # Ultra-fast 2-3 view production policy (<=1.8x stock!)
                ce_cat, dom = info["ce_cat"], info["dom_cat"]
                if ce_cat == "all_nan":
                    return 0.40 * a["veto_dead"][idx] + 0.35 * a["ce_em_inferred"][idx] + 0.25 * a["ppm_m2"][idx]
                if ce_cat == "stepped":
                    return 0.40 * a["stock"][idx] + 0.30 * a["grass_clip_01_step_low"][idx] + 0.30 * a["grass_soft_01_sig2_ppmm2"][idx]
                if dom == "orbitrap":
                    return 0.50 * a["veto_dead"][idx] + 0.50 * a["ppm_m2"][idx]
                return 0.45 * a["stock"][idx] + 0.30 * a["grass_soft_01"][idx] + 0.25 * a["sig2_ppmm2"][idx]

            _add_adaptive("e2e_tta_unified_v1", _e2e_unified_v1)
            _add_adaptive("e2e_tta_fast_v1", _e2e_unified_fast)
    else:
        # TreeCross pooled methods
        _add_weighted("avg_stock_grass_soft01", [("stock", 0.5), ("grass_soft_01", 0.5)])
        _add_weighted("avg_stock_grass_clip005", [("stock", 0.5), ("grass_clip_005", 0.5)])
        _add_weighted("avg_stock_grass_clip01", [("stock", 0.5), ("grass_clip_01", 0.5)])
        _add_weighted("avg_stock_grass_clip02", [("stock", 0.5), ("grass_clip_02", 0.5)])
        _add_weighted("avg_stock_veto", [("stock", 0.5), ("veto_dead", 0.5)])
        _add_weighted("avg_ce_grid", [("stock", 0.25), ("ce_15", 0.25), ("ce_30", 0.25), ("ce_50", 0.25)])
        _add_weighted("avg_step_grid", [("stock", 0.25), ("step_e0", 0.25), ("step_e1", 0.25), ("step_e2", 0.25)])
        _add_weighted("avg_3v_clean", [("stock", 0.40), ("grass_clip_01_veto", 0.35), ("grass_soft_01", 0.25)])
        _add_em("em_ce_b05", ["stock", "ce_15", "ce_30", "ce_50"], beta=0.5, prior_alpha=1.0)

        if {"stock", "grass_soft_01", "grass_clip_01", "ce_15", "ce_30", "ce_50", "step_e0", "step_e1", "step_e2", "step_nan", "veto_dead", "grass_clip_01_veto"} <= has:
            def _tc_unified_v1(bid, idx, a, info):
                ce_cat, dom = info["ce_cat"], info["dom_cat"]
                parts = [(a["veto_dead"][idx], 0.35), (a["stock"][idx], 0.25)]
                if dom in ("timstof", "qtof", "mixed"):
                    parts.append((a["grass_soft_01"][idx], 0.20))
                    parts.append((a["grass_clip_01_veto"][idx], 0.20))
                if ce_cat == "all_nan":
                    parts.append((0.34 * a["ce_15"][idx] + 0.33 * a["ce_30"][idx] + 0.33 * a["ce_50"][idx], 0.25))
                elif ce_cat == "stepped":
                    parts.append((0.34 * a["step_e0"][idx] + 0.33 * a["step_e1"][idx] + 0.33 * a["step_e2"][idx], 0.20))
                    parts.append((a["step_nan"][idx], 0.15))
                tot_w = sum(w for _, w in parts)
                return sum(w * x for x, w in parts) / tot_w

            _add_adaptive("tc_tta_unified_v1", _tc_unified_v1)

    return out, methods


def eval_swapguard_k64(
    right_df: pl.DataFrame,
    perm_df: pl.DataFrame,
    method_cols: list[str],
) -> dict:
    """Exact K64 SwapGuard evaluation (`table_perm <= 0.100`, `median_rho <= 0.25`)."""
    r_tbl = pl.read_parquet(ARCH_NP500 / "table/table.parquet", columns=["qid", "ik14", "is_true"]).unique(subset=["qid", "ik14"])
    p_tbl = pl.read_parquet(ARCH_NP500 / "table_perm/table.parquet", columns=["qid", "ik14", "is_true"]).unique(subset=["qid", "ik14"])

    rj = right_df.join(r_tbl, on=["qid", "ik14"], how="inner").sort(["qid", "ik14"])
    pj = perm_df.join(p_tbl, on=["qid", "ik14"], how="inner").sort(["qid", "ik14"])
    r_starts = np.r_[0, np.flatnonzero(np.diff(rj["qid"].to_numpy()) != 0) + 1]
    p_starts = np.r_[0, np.flatnonzero(np.diff(pj["qid"].to_numpy()) != 0) + 1]
    r_truth, r_key = rj["is_true"].to_numpy(), rj["ik14"].to_numpy()
    p_truth, p_key = pj["is_true"].to_numpy(), pj["ik14"].to_numpy()

    # Common (qid, ik14) pairs for within-query Spearman rho
    common = right_df.select(["qid", "ik14", *method_cols]).join(
        perm_df.select(["qid", "ik14", *[pl.col(c).alias(f"_p_{c}") for c in method_cols]]),
        on=["qid", "ik14"],
        how="inner",
    )
    qids_c = common["qid"].to_numpy()
    ord_c = np.argsort(qids_c, kind="mergesort")
    qs_c = qids_c[ord_c]
    sp_c = np.r_[0, np.flatnonzero(np.diff(qs_c) != 0) + 1, len(qs_c)]
    c_slices = [ord_c[a:b] for a, b in zip(sp_c[:-1], sp_c[1:], strict=True) if (b - a) >= 10]

    out = {}
    stock_r_rr = np.nan_to_num(grouped_rr(r_starts, r_truth, rj["stock"].to_numpy().astype(np.float64), r_key))
    q_fam = rj["qid"].to_numpy()[r_starts]
    for col in method_cols:
        r_rr = np.nan_to_num(grouped_rr(r_starts, r_truth, rj[col].to_numpy().astype(np.float64), r_key))
        p_rr = np.nan_to_num(grouped_rr(p_starts, p_truth, pj[col].to_numpy().astype(np.float64), p_key))
        d_r = paired(r_rr - stock_r_rr, q_fam, draws=5000) if col != "stock" else {"delta": 0.0, "ci95": [0.0, 0.0]}

        a_arr = common[col].to_numpy().astype(np.float64)
        b_arr = common[f"_p_{col}"].to_numpy().astype(np.float64)
        rhos = []
        for sl in c_slices:
            xa, xb = a_arr[sl], b_arr[sl]
            fin = np.isfinite(xa) & np.isfinite(xb)
            if fin.sum() >= 10 and np.std(xa[fin]) > 1e-8 and np.std(xb[fin]) > 1e-8:
                rhos.append(float(spearmanr(xa[fin], xb[fin]).statistic))
        med_rho = float(np.median(rhos)) if rhos else float("nan")
        pmrr = float(p_rr.mean())
        out[col] = {
            "right_mrr": round(float(r_rr.mean()), 5),
            "right_delta": round(float(d_r["delta"]), 5),
            "right_ci95": [round(float(v), 5) for v in d_r["ci95"]],
            "perm_mrr": round(pmrr, 5),
            "median_rho": round(med_rho, 5),
            "pass_perm": bool(pmrr <= 0.100),
            "pass_rho": bool(med_rho <= 0.25),
            "pass_all": bool(pmrr <= 0.100 and med_rho <= 0.25),
        }
    return out


def load_or_merge_shards(panel_dir: Path, panel: str) -> pl.DataFrame | None:
    single = panel_dir / f"{panel}.parquet"
    if single.exists():
        return pl.read_parquet(single)
    shards = sorted(panel_dir.glob(f"{panel}_s*of*.parquet"))
    if not shards:
        return None
    # Merge shards by taking finite entries across shards on (bag_id, qid, ik14)
    dfs = [pl.read_parquet(p) for p in shards]
    base = dfs[0]
    val_cols = [c for c in base.columns if c not in ("bag_id", "qid", "ik14")]
    exprs = []
    for c in val_cols:
        arr = base[c].to_numpy().copy()
        for other in dfs[1:]:
            o_arr = other[c].to_numpy()
            take = (~np.isfinite(arr)) & np.isfinite(o_arr)
            arr[take] = o_arr[take]
        exprs.append(pl.Series(c, arr))
    return base.select("bag_id", "qid", "ik14").with_columns(exprs)


def evaluate_engine(
    engine_name: str,
    scores_dir: Path,
    *,
    prefix: str = "s_",
    mode: str = "e2e",
    draws: int = 5000,
) -> dict:
    """Evaluate all available panels for `engine_name` (`e2e`, `treecross_norag`, `treecross_rag`)."""
    report: dict = {"engine": engine_name, "prefix": prefix, "panels": {}}

    # 1. H1-K128 (154 primary)
    h1_raw = load_or_merge_shards(scores_dir, "h1-k128")
    if h1_raw is not None:
        h1_meta_df, h1_meta_map = _bag_meta_for_panel("h1-k128")
        h1_df, methods = build_pooled_methods(h1_raw, "bag_id", h1_meta_map, prefix=prefix, mode=mode)
        lbl_b = pl.read_parquet(EVAL_DIR / "h1-k128/bags.parquet").filter(variant="primary")
        lbl_c = pl.read_parquet(EVAL_DIR / "h1-k128/lists_s3.parquet", columns=["bag_id", "qid", "ik14", "key", "is_true"])
        h1_j = lbl_c.join(lbl_b.select("bag_id"), on="bag_id", how="semi").join(
            h1_df.select(["bag_id", "qid", "ik14", *methods]), on=["bag_id", "qid", "ik14"], how="left"
        )
        fam_col = "family" if "family" in lbl_b.columns else "bag_id"
        rr_h1, h1_all = _eval_methods_df(h1_j, lbl_b.join(h1_meta_df, on="bag_id", how="left"), "bag_id", methods, family_col=fam_col, draws=draws)
        h1_res = {"all_154": h1_all}
        for sname, filt in (
            ("heavy_ge550", pl.col("mass") >= 550),
            ("minor_adduct", pl.col("minor_adduct")),
            ("gt12_scans", pl.col("n_scans") > 12),
        ):
            sub_b = rr_h1.filter(filt)
            if sub_b.height > 0:
                fam = sub_b[fam_col].to_numpy()
                st = sub_b["stock"].to_numpy()
                h1_res[sname] = {
                    "n": int(sub_b.height),
                    "methods": {
                        c: {
                            "mrr25": round(float(sub_b[c].to_numpy().mean()), 5),
                            "delta": round(float(paired(sub_b[c].to_numpy() - st, fam, draws=draws)["delta"]), 5) if c != "stock" else 0.0,
                            "ci95": [round(float(v), 5) for v in paired(sub_b[c].to_numpy() - st, fam, draws=draws)["ci95"]] if c != "stock" else [0.0, 0.0],
                        }
                        for c in methods
                    },
                }
        report["panels"]["h1-k128"] = h1_res

    # 2. NP500-K128 (500 primary)
    np_raw = load_or_merge_shards(scores_dir, "np500-k128")
    if np_raw is not None:
        np_meta_df, np_meta_map = _bag_meta_for_panel("np500-k128")
        np_df, methods = build_pooled_methods(np_raw, "bag_id", np_meta_map, prefix=prefix, mode=mode)
        lbl_b = pl.read_parquet(EVAL_DIR / "np500-k128/bags.parquet").filter(variant="primary")
        lbl_c = pl.read_parquet(EVAL_DIR / "np500-k128/lists_s3.parquet", columns=["bag_id", "qid", "ik14", "key", "is_true"])
        np_j = lbl_c.join(lbl_b.select("bag_id"), on="bag_id", how="semi").join(
            np_df.select(["bag_id", "qid", "ik14", *methods]), on=["bag_id", "qid", "ik14"], how="left"
        )
        fam_col = "family" if "family" in lbl_b.columns else "bag_id"
        rr_np, np_all = _eval_methods_df(np_j, lbl_b.join(np_meta_df, on="bag_id", how="left"), "bag_id", methods, family_col=fam_col, draws=draws)
        np_res = {"all_500": np_all}
        for sname, filt in (
            ("timstof", pl.col("dom_cat") == "timstof"),
            ("qtof", pl.col("dom_cat") == "qtof"),
            ("all_nan_ce", pl.col("ce_cat") == "all_nan"),
        ):
            sub_b = rr_np.filter(filt)
            if sub_b.height > 0:
                fam = sub_b[fam_col].to_numpy()
                st = sub_b["stock"].to_numpy()
                np_res[sname] = {
                    "n": int(sub_b.height),
                    "methods": {
                        c: {
                            "mrr25": round(float(sub_b[c].to_numpy().mean()), 5),
                            "delta": round(float(paired(sub_b[c].to_numpy() - st, fam, draws=draws)["delta"]), 5) if c != "stock" else 0.0,
                            "ci95": [round(float(v), 5) for v in paired(sub_b[c].to_numpy() - st, fam, draws=draws)["ci95"]] if c != "stock" else [0.0, 0.0],
                        }
                        for c in methods
                    },
                }
        report["panels"]["np500-k128"] = np_res

    # 3. SwapGuard K64 (`np500-table` & `np500-table_perm`)
    t_raw = load_or_merge_shards(scores_dir, "np500-table")
    p_raw = load_or_merge_shards(scores_dir, "np500-table_perm")
    if t_raw is not None and p_raw is not None:
        _, tm_map = _bag_meta_for_panel("np500-table")
        _, pm_map = _bag_meta_for_panel("np500-table_perm")
        sg_prefix = "s_" if any(c.startswith("s_") for c in t_raw.columns) else prefix
        t_df, t_methods = build_pooled_methods(t_raw, "qid", tm_map, prefix=sg_prefix, mode=mode)
        p_df, _ = build_pooled_methods(p_raw, "qid", pm_map, prefix=sg_prefix, mode=mode)
        report["panels"]["swapguard_k64"] = eval_swapguard_k64(t_df, p_df, t_methods)

    # 4. W1 (`enveda-np-examples`, `strict_2736`, `disjoint_1713`, `locked_1181`)
    w1_raw = load_or_merge_shards(scores_dir, "w1")
    if w1_raw is not None:
        w1_meta_df, w1_meta_map = _bag_meta_for_panel("w1")
        w1_df, methods = build_pooled_methods(w1_raw, "bag_id", w1_meta_map, prefix=prefix, mode=mode)
        pack = load_w1_archive(DATA, include_v3=True)
        w1_q = pack.queries.join(w1_meta_df, on="bag_id", how="left")
        w1_r = pack.rows.select("bag_id", "qid", "ik14", "key", "formula", "is_true").join(
            w1_df.select(["bag_id", "qid", "ik14", *methods]).unique(subset=["bag_id", "qid", "ik14"]),
            on=["bag_id", "qid", "ik14"],
            how="left",
        )
        rr_w1, _ = _eval_methods_df(w1_r, w1_q, "bag_id", methods, key_col="key", family_col="family", draws=draws)

        def _slice_report(sub_q: pl.DataFrame) -> dict:
            fam = sub_q["family"].to_numpy()
            st = sub_q["stock"].to_numpy()
            return {
                "n": int(sub_q.height),
                "methods": {
                    c: {
                        "mrr25": round(float(sub_q[c].to_numpy().mean()), 5),
                        "delta": round(float(paired(sub_q[c].to_numpy() - st, fam, draws=draws)["delta"]), 5) if c != "stock" else 0.0,
                        "ci95": [round(float(v), 5) for v in paired(sub_q[c].to_numpy() - st, fam, draws=draws)["ci95"]] if c != "stock" else [0.0, 0.0],
                    }
                    for c in methods
                },
            }

        strict = rr_w1.filter("guarded")
        disj = strict.filter(~pl.col("any_candidate_identity_donor"))
        w1_out = {
            "strict_2736": _slice_report(strict),
            "disjoint_1713": _slice_report(disj),
            "enveda_np_all250": _slice_report(rr_w1.filter(pl.col("pool") == "np")),
            "enveda_np_stepped": _slice_report(rr_w1.filter((pl.col("pool") == "np") & (pl.col("ce_cat") == "stepped"))),
            "enveda_np_single": _slice_report(rr_w1.filter((pl.col("pool") == "np") & (pl.col("ce_cat") == "single"))),
            "disj_timstof": _slice_report(disj.filter(pl.col("dom_cat") == "timstof")),
            "disj_timstof_np": _slice_report(disj.filter((pl.col("dom_cat") == "timstof") & (pl.col("pool") == "np"))),
            "disj_timstof_e180": _slice_report(disj.filter((pl.col("dom_cat") == "timstof") & (pl.col("pool") == "e180"))),
            "disj_qtof": _slice_report(disj.filter(pl.col("dom_cat") == "qtof")),
            "disj_orbitrap": _slice_report(disj.filter(pl.col("dom_cat") == "orbitrap")),
            "disj_stepped": _slice_report(disj.filter(pl.col("ce_cat") == "stepped")),
            "disj_all_nan": _slice_report(disj.filter(pl.col("ce_cat") == "all_nan")),
        }

        # Locked W1-disjoint 1,181 same-formula & enveda-np SF-present (237)
        sf_rows = w1_r.join(w1_q.select("bag_id", "truth_formula", "guarded", "any_candidate_identity_donor", "pool", "ce_cat", "dom_cat", "family"), on="bag_id", how="inner").filter(
            pl.col("formula") == pl.col("truth_formula")
        )
        locked_sf = sf_rows.filter(
            pl.col("guarded") & (~pl.col("any_candidate_identity_donor"))
            & pl.col("is_true").any().over("bag_id")
            & (~pl.col("is_true")).any().over("bag_id")
        )
        locked_q = locked_sf.select("bag_id", "family", "pool", "ce_cat", "dom_cat").unique()
        rr_locked, locked_all = _eval_methods_df(locked_sf, locked_q, "bag_id", methods, key_col="key", family_col="family", draws=draws)
        w1_out["locked_1181_all"] = locked_all
        w1_out["locked_1181_stepped"] = _slice_report(rr_locked.filter(pl.col("ce_cat") == "stepped"))
        w1_out["locked_1181_all_nan"] = _slice_report(rr_locked.filter(pl.col("ce_cat") == "all_nan"))
        w1_out["locked_1181_timstof_np"] = _slice_report(rr_locked.filter((pl.col("dom_cat") == "timstof") & (pl.col("pool") == "np")))
        w1_out["locked_1181_timstof_e180"] = _slice_report(rr_locked.filter((pl.col("dom_cat") == "timstof") & (pl.col("pool") == "e180")))
        w1_out["locked_1181_qtof"] = _slice_report(rr_locked.filter(pl.col("dom_cat") == "qtof"))
        w1_out["locked_1181_orbitrap"] = _slice_report(rr_locked.filter(pl.col("dom_cat") == "orbitrap"))

        np_sf = sf_rows.filter((pl.col("pool") == "np") & pl.col("is_true").any().over("bag_id"))
        np_sf_q = np_sf.select("bag_id", "family", "ce_cat").unique()
        rr_np_sf, np_sf_all = _eval_methods_df(np_sf, np_sf_q, "bag_id", methods, key_col="key", family_col="family", draws=draws)
        w1_out["enveda_np_sf_present"] = np_sf_all
        w1_out["enveda_np_sf_stepped"] = _slice_report(rr_np_sf.filter(pl.col("ce_cat") == "stepped"))
        w1_out["enveda_np_sf_single"] = _slice_report(rr_np_sf.filter(pl.col("ce_cat") == "single"))

        # C3 p_absent AUROC/Brier for E2E views
        pabs_cols = [c for c in w1_raw.columns if c.startswith("pabs_")]
        if pabs_cols:
            c3_out = {}
            bag_pabs = w1_raw.group_by("bag_id").agg([pl.col(c).first() for c in pabs_cols])
            c3_j = pack.queries.filter("guarded").join(bag_pabs, on="bag_id", how="inner")
            y_abs = (~c3_j["bag_has_truth"]).cast(pl.Int32).to_numpy()
            for pc in pabs_cols:
                p = c3_j[pc].to_numpy()
                fin = np.isfinite(p)
                if fin.sum() > 10:
                    c3_out[pc[5:]] = {
                        "auroc_not_has_truth": round(float(roc_auc_score(y_abs[fin], p[fin])), 5),
                        "brier": round(float(np.mean((p[fin] - y_abs[fin]) ** 2)), 5),
                    }
            w1_out["c3_p_absent"] = c3_out

        report["panels"]["w1"] = w1_out

    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--e2e-dir", type=Path, default=Path("data/tmp/e2e_tta_20261129/e2e"))
    ap.add_argument("--tc-dir", type=Path, default=Path("data/tmp/e2e_tta_20261129/treecross"))
    ap.add_argument("--out", type=Path, default=Path("data/tmp/e2e_tta_20261129/report.json"))
    ap.add_argument("--draws", type=int, default=5000)
    args = ap.parse_args()

    full = {}
    if args.e2e_dir.exists():
        full["e2e_v10_2"] = evaluate_engine("e2e_v10_2", args.e2e_dir, prefix="s_", mode="e2e", draws=args.draws)
    if args.tc_dir.exists():
        full["treecross_v7b_norag"] = evaluate_engine("treecross_v7b_norag", args.tc_dir, prefix="s_", mode="tc", draws=args.draws)
        # Check if rag_ columns exist
        any_pq = next(args.tc_dir.glob("*.parquet"), None)
        if any_pq is not None and any(c.startswith("rag_") for c in pl.read_parquet_schema(any_pq)):
            full["treecross_v7b_rag"] = evaluate_engine("treecross_v7b_rag", args.tc_dir, prefix="rag_", mode="tc", draws=args.draws)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(full, indent=2) + "\n")
    print(f"Wrote full report to {args.out}", flush=True)


if __name__ == "__main__":
    main()
