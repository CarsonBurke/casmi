"""Analyze FormulaHead (±20 ppm) window/slot rescue and H1 wide-to-shelf pure-spectral audit.

Reads outputs produced by ``run_formula_head_eval.py`` in ``data/tmp/formula_recall_20261129/``
and reports exact metrics with 95% family-bootstrap CIs. Zero H2 access.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from casmi.v8_unify.formula_recall import (  # noqa: E402
    fuse_formula_menu,
    select_shelf_with_quotas,
    select_window_rescue_formulas,
)

OUT_DIR = ROOT / "data/tmp/formula_recall_20261129"
NP500_BLIND = ROOT / "data/tmp/kaggle_v8_20261128/v7fix-slotfill-append/np500-blind"
NP500_RANKED = ROOT / "data/tmp/kaggle_v8_20261128/v7fix-slotfill-append/np500-ranked-right/ranked.parquet"
NP500_RAW = ROOT / "data/tmp/kaggle_v8_20261128/v7fix-slotfill-append/np500-ranked-right/raw-scores.parquet"
NP500_TRUTH = ROOT / "data/bench/np-series/input-v1/answers.parquet"
H1_OWNERS = ROOT / "data/tmp/retrieval_tail_20261129/owners.parquet"
H1_TRUTH_TABLE = ROOT / "data/tmp/writer_lossless_20261123/cands/h1/table.parquet"
ENVEDA_Q = ROOT / "data/bench/fresh/v1/enveda-input/input/queries.parquet"
ENVEDA_A = ROOT / "data/bench/fresh/v1/enveda-input/answers.parquet"


def family_boot_ci(deltas: np.ndarray, families: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    uniq_f, inv = np.unique(families, return_inverse=True)
    n_f = len(uniq_f)
    # Sum and count per family
    f_sum = np.bincount(inv, weights=deltas, minlength=n_f)
    f_cnt = np.bincount(inv, minlength=n_f)
    idx = rng.integers(0, n_f, size=(n_boot, n_f))
    boot = f_sum[idx].sum(axis=1) / f_cnt[idx].sum(axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return float(np.mean(deltas)), float(lo), float(hi)


def eval_formula_panel(
    name: str,
    fh_df: pl.DataFrame,
    truth_df: pl.DataFrame,  # qid, truth_formula
    s1_formulas_by_q: dict[int, list[str]] | None = None,
) -> dict:
    fh_by_q: dict[int, list[tuple[str, float, float]]] = {}
    for qid, fm, lp, pr in fh_df.sort(["qid", "fh_rank"]).select("qid", "formula", "fh_logp", "fh_prob").iter_rows():
        fh_by_q.setdefault(int(qid), []).append((str(fm), float(lp), float(pr)))

    n = truth_df.height
    fh_t1 = fh_t2 = fh_t3 = fh_t5 = 0
    s1_t1 = s1_t3 = s1_t5 = 0
    s3_t1 = s3_t3 = s3_t5 = 0
    rrf_t1 = rrf_t3 = rrf_t5 = 0
    for qid, tf in truth_df.select("qid", "truth_formula").iter_rows():
        q = int(qid)
        fh_list = [f for f, _, _ in fh_by_q.get(q, [])]
        if fh_list and fh_list[0] == tf:
            fh_t1 += 1
        if tf in fh_list[:2]:
            fh_t2 += 1
        if tf in fh_list[:3]:
            fh_t3 += 1
        if tf in fh_list[:5]:
            fh_t5 += 1
        if s1_formulas_by_q is not None:
            s1_list = s1_formulas_by_q.get(q, [])
            if s1_list and s1_list[0] == tf:
                s1_t1 += 1
            if tf in s1_list[:3]:
                s1_t3 += 1
            if tf in s1_list[:5]:
                s1_t5 += 1
            m_s3 = fuse_formula_menu(s1_list, fh_list, mode="slot3", k=5)
            m_rrf = fuse_formula_menu(s1_list, fh_list, mode="rrf", k=5)
            if m_s3 and m_s3[0] == tf:
                s3_t1 += 1
            if tf in m_s3[:3]:
                s3_t3 += 1
            if tf in m_s3[:5]:
                s3_t5 += 1
            if m_rrf and m_rrf[0] == tf:
                rrf_t1 += 1
            if tf in m_rrf[:3]:
                rrf_t3 += 1
            if tf in m_rrf[:5]:
                rrf_t5 += 1

    res = {
        "n": n,
        "fh_t1": f"{fh_t1}/{n} ({fh_t1/n:.4f})",
        "fh_t2": f"{fh_t2}/{n} ({fh_t2/n:.4f})",
        "fh_t3": f"{fh_t3}/{n} ({fh_t3/n:.4f})",
        "fh_t5": f"{fh_t5}/{n} ({fh_t5/n:.4f})",
    }
    if s1_formulas_by_q is not None:
        res["s1_only"] = {"t1": f"{s1_t1}/{n} ({s1_t1/n:.4f})", "t3": f"{s1_t3}/{n} ({s1_t3/n:.4f})", "t5": f"{s1_t5}/{n} ({s1_t5/n:.4f})"}
        res["slot3"] = {"t1": f"{s3_t1}/{n} ({s3_t1/n:.4f})", "t3": f"{s3_t3}/{n} ({s3_t3/n:.4f})", "t5": f"{s3_t5}/{n} ({s3_t5/n:.4f})"}
        res["rrf"] = {"t1": f"{rrf_t1}/{n} ({rrf_t1/n:.4f})", "t3": f"{rrf_t3}/{n} ({rrf_t3/n:.4f})", "t5": f"{rrf_t5}/{n} ({rrf_t5/n:.4f})"}
    return res


def main() -> None:
    report: dict = {}

    # === 1. NP500-right & NP500-perm (SwapGuard) ===
    np_q = pl.read_parquet(NP500_BLIND / "right/queries.parquet")
    np_t_all = pl.read_parquet(NP500_TRUTH)
    np_truth = (
        np_q.select("qid", "molecule_id")
        .join(np_t_all.select("molecule_id", "key", "formula").unique("molecule_id"), on="molecule_id", how="left")
        .rename({"formula": "truth_formula"})
    )
    np_ranked = pl.read_parquet(NP500_RANKED, columns=["qid", "ik14", "formula", "score"])
    np_raw = pl.read_parquet(NP500_RAW, columns=["stage1", "short"])
    np_df = pl.concat([np_ranked, np_raw], how="horizontal")

    s1_f_np = (
        np_df.group_by("qid", "formula")
        .agg(s1_max=pl.col("stage1").max())
        .sort(["qid", "s1_max"], descending=[False, True])
    )
    s1_by_q_np: dict[int, list[str]] = {}
    for qid, fm in s1_f_np.select("qid", "formula").iter_rows():
        s1_by_q_np.setdefault(int(qid), []).append(str(fm))

    fh_np_r = pl.read_parquet(OUT_DIR / "fh_np500_right.parquet")
    fh_np_p = pl.read_parquet(OUT_DIR / "fh_np500_perm.parquet")
    report["np500_right"] = eval_formula_panel("np500_right", fh_np_r, np_truth, s1_by_q_np)
    report["np500_perm_swapguard"] = eval_formula_panel("np500_perm", fh_np_p, np_truth)

    # Specifically audit NP500's 18 >10ppm formula misses!
    existing_np = np_ranked.select("qid", "formula").unique()
    miss18 = (
        np_truth.select(pl.col("qid").cast(pl.Int64), "truth_formula")
        .join(existing_np.select(pl.col("qid").cast(pl.Int64), "formula"), left_on=["qid", "truth_formula"], right_on=["qid", "formula"], how="anti")
    )
    print(f"=== NP500 18 >10ppm Formula Misses Rescue Analysis (n={miss18.height}) ===")
    miss_qids = set(miss18["qid"].to_list())
    miss_eval = eval_formula_panel("np500_miss18", fh_np_r.filter(pl.col("qid").is_in(list(miss_qids))), miss18)
    report["np500_18_formula_misses"] = miss_eval
    print("  FormulaHead on 18 >10ppm misses:", miss_eval)

    # Window rescue overhead & hit rate across (top_k, min_prob)
    rescue_grid = []
    for tk in (1, 2, 3, 5):
        for mp in (0.0, 0.01, 0.05):
            resc = select_window_rescue_formulas(fh_np_r, existing_np, top_k=tk, min_prob=mp)
            hits = resc.join(miss18, left_on=["qid", "formula"], right_on=["qid", "truth_formula"], how="inner").height
            rescue_grid.append({
                "top_k": tk,
                "min_prob": mp,
                "n_extra_qid_formulas": resc.height,
                "n_queries_touched": resc["qid"].n_unique(),
                "rescued_of_18": hits,
                "total_formula_cov": f"{482 + hits}/500 ({(482 + hits)/500:.4f})",
            })
    report["np500_window_rescue_grid"] = rescue_grid
    for r in rescue_grid:
        print(" ", r)

    # === 2. H1 & enveda-input FormulaHead ===
    fh_h1 = pl.read_parquet(OUT_DIR / "fh_h1.parquet")
    h1_top6k = pl.read_parquet(OUT_DIR / "h1_top6k_inv_v3.parquet")
    h1_owners = pl.read_parquet(H1_OWNERS).filter(pl.col("panel") == "H1")
    h1_t_full = (
        h1_owners.select(pl.col("qid").cast(pl.Int64), "truth_key", "bin", "shelf_position", "family")
        .join(
            h1_top6k.select(pl.col("qid").cast(pl.Int64), "ik14", pl.col("formula").alias("truth_formula")),
            left_on=["qid", "truth_key"],
            right_on=["qid", "ik14"],
            how="left",
        )
    )
    h1_t_known = h1_t_full.filter(pl.col("truth_formula").is_not_null())
    s1_f_h1 = (
        h1_top6k.group_by("qid", "formula")
        .agg(s1_max=pl.col("score").max())
        .sort(["qid", "s1_max"], descending=[False, True])
    )
    s1_by_q_h1: dict[int, list[str]] = {}
    for qid, fm in s1_f_h1.select("qid", "formula").iter_rows():
        s1_by_q_h1.setdefault(int(qid), []).append(str(fm))
    report["h1_formula"] = eval_formula_panel("h1", fh_h1, h1_t_known.select("qid", "truth_formula"), s1_by_q_h1)
    print("\n=== H1 Formula Recall ===")
    print(" ", report["h1_formula"])

    fh_env = pl.read_parquet(OUT_DIR / "fh_enveda_input.parquet")
    eq = pl.read_parquet(ENVEDA_Q).with_row_index("qid")
    ea = pl.read_parquet(ENVEDA_A)
    env_t = eq.select(pl.col("qid").cast(pl.Int64), "molecule_id").join(ea.select("molecule_id", pl.col("formula").alias("truth_formula")), on="molecule_id", how="inner")
    report["enveda_input_formula"] = eval_formula_panel("enveda_input", fh_env, env_t.select("qid", "truth_formula"))
    print("\n=== enveda-input Formula Recall ===")
    print(" ", report["enveda_input_formula"])

    # === 3. H1 Wide-to-Shelf Pure-Spectral inv_v3_frag Audit ===
    print("\n=== H1 Wide-to-Shelf Pure-Spectral inv_v3_frag Audit ===")
    print("  h1_top6k columns:", h1_top6k.columns)
    spec_cols = [c for c in h1_top6k.columns if c.startswith("inv") or c in ("joint", "xe", "bi")]
    print("  spectral columns:", spec_cols)

    # Compute ranks of truths under baseline `score` vs each pure-spectral column
    rank_exprs = [pl.col("score").rank("ordinal", descending=True).over("qid").alias("rk_score")]
    for sc in spec_cols:
        rank_exprs.append(pl.col(sc).rank("ordinal", descending=True).over("qid").alias(f"rk_{sc}"))
    h1_rk = h1_top6k.with_columns(rank_exprs)

    hj = h1_owners.select("qid", "truth_key", "bin", "shelf_position", "family").join(
        h1_rk.select(["qid", "ik14", "formula", "in_coconut", "in_lotus", "rk_score", *[f"rk_{sc}" for sc in spec_cols]]),
        left_on=["qid", "truth_key"],
        right_on=["qid", "ik14"],
        how="left",
    )
    print("\n  H1 9 off_shelf misses — baseline rk_score vs pure-spectral ranks:")
    print(hj.filter(pl.col("bin") == "off_shelf").select(["qid", "formula", "rk_score", *[f"rk_{sc}" for sc in spec_cols]]).sort("rk_score"))

    # Overall H1 R@128 and R@500 for baseline vs pure-spectral vs quota blends!
    matched = hj.filter(pl.col("rk_score").is_not_null())
    n_m = matched.height
    fams = matched["family"].fill_null("unk").to_numpy()
    h1_shelf_summary = {}
    base_r128 = (matched["rk_score"].to_numpy() <= 128).astype(np.float64)
    base_r500 = (matched["rk_score"].to_numpy() <= 500).astype(np.float64)
    h1_shelf_summary["baseline_score"] = {
        "n_matched": n_m,
        "R@128": f"{int(base_r128.sum())}/{n_m} ({base_r128.mean():.4f})",
        "R@500": f"{int(base_r500.sum())}/{n_m} ({base_r500.mean():.4f})",
    }
    for sc in spec_cols:
        r128 = (matched[f"rk_{sc}"].to_numpy() <= 128).astype(np.float64)
        r500 = (matched[f"rk_{sc}"].to_numpy() <= 500).astype(np.float64)
        d128, lo128, hi128 = family_boot_ci(r128 - base_r128, fams)
        d500, lo500, hi500 = family_boot_ci(r500 - base_r500, fams)
        h1_shelf_summary[f"pure_{sc}"] = {
            "R@128": f"{int(r128.sum())}/{n_m} ({r128.mean():.4f}) d={d128:+.4f} [{lo128:+.4f},{hi128:+.4f}]",
            "R@500": f"{int(r500.sum())}/{n_m} ({r500.mean():.4f}) d={d500:+.4f} [{lo500:+.4f},{hi500:+.4f}]",
        }
    # Test quota selection on top-128 and top-500 using best spectral col
    best_sc = max(spec_cols, key=lambda c: int((matched[f"rk_{c}"] <= 500).sum()))
    for k_shelf, quotas in ((128, (16, 32, 64)), (500, (50, 100, 150, 200))):
        base_hit = base_r128 if k_shelf == 128 else base_r500
        for q in quotas:
            sel = select_shelf_with_quotas(h1_top6k, top_k=k_shelf, score_col="score", spectral_col=best_sc, spectral_quota=q)
            hit_df = matched.select("qid", "truth_key").join(
                sel.select("qid", "ik14").with_columns(hit=pl.lit(1.0)),
                left_on=["qid", "truth_key"], right_on=["qid", "ik14"], how="left",
            ).with_columns(pl.col("hit").fill_null(0.0))
            h_arr = hit_df["hit"].to_numpy()
            d, lo, hi = family_boot_ci(h_arr - base_hit, fams)
            resc = int(((h_arr == 1.0) & (base_hit == 0.0)).sum())
            lost = int(((h_arr == 0.0) & (base_hit == 1.0)).sum())
            h1_shelf_summary[f"quota_K{k_shelf}_{best_sc}_q{q}"] = {
                f"R@{k_shelf}": f"{int(h_arr.sum())}/{n_m} ({h_arr.mean():.4f})",
                "delta": f"{d:+.4f} [{lo:+.4f},{hi:+.4f}]",
                "rescued": resc,
                "lost": lost,
            }
    report["h1_shelf_audit"] = h1_shelf_summary
    for k, v in h1_shelf_summary.items():
        print(f"  {k}: {v}")

    (OUT_DIR / "analysis_summary.json").write_text(json.dumps(report, indent=2))
    print("\nSaved ->", OUT_DIR / "analysis_summary.json")


if __name__ == "__main__":
    main()
