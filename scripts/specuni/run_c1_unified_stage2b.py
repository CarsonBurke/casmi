"""Single-job pipeline for SpecUni-C1-Unified Stage-2b training + full 5-panel eval + paired comparison.

Runs in ONE ~11-min GPU job:
  1. Cache V4-clean `C1NeuralMatcher v3` candidate-anchored scores for S3 fit, W1, NP500-k128, H1-k128.
  2. Train Stage-2b (6 epochs) on frozen `runs/specuni/v7_arch/ema_stage2a.pt` with
     `use_exact_flash_feat=True`, `use_c1_readout=True`, `c1_dropout=0.35`, and SwapGuard perm bags.
  3. Run full 5-panel eval (`SwapGuard NP500-k64`, `NP500-k128`, `H1-k128`, `W1 strict_2736`, `W1 disj_1713`).
  4. Run RAG+C1 SwapGuard verification on NP500-k128 + paired 5,000-draw bootstrap vs `v7-arch` baseline
     and `v7-arch + post-hoc C1Matcher v3`.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numba
import numpy as np
import polars as pl
import torch

from casmi.compile_cache import grant
from casmi.isoformer.c1_matcher import compute_c1_fusion_boost
from casmi.isoformer.c1_sidecar import (
    C1CandidateStore,
    build_external_panel_c1_pairs,
    build_s3_fit_c1_pairs,
    load_c1_matcher,
    load_v4_library_guard,
    score_and_cache_c1_pairs,
)
from casmi.spectra import SpectrumStore
from casmi.specuni.config import SpecUniConfig
from casmi.specuni.data import ROOT
from casmi.specuni.eval import (
    _eval_rag_swapguard,
    mrr25_per_query,
    paired_family_bootstrap,
)
from casmi.specuni.eval import (
    main as eval_main,
)
from casmi.specuni.model import SpecUni
from casmi.specuni.train import (
    S3_STRICT_DIR,
)
from casmi.specuni.train import (
    main as train_main,
)

DATA = ROOT / "data"
RUNS = ROOT / "runs"


def _build_all_c1_caches(c1_ckpt: Path, cache_dir: Path, device: torch.device) -> dict:
    """Build/cache V4-clean C1NeuralMatcher v3 scores for S3 fit, W1, NP500-k128, and H1-k128."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    n_threads = max(1, grant())
    numba.set_num_threads(n_threads)
    print(f"[c1_cache] loading V4 guard & C1NeuralMatcher v3 ({c1_ckpt}) on {device} (threads={n_threads})", flush=True)

    guard = load_v4_library_guard(DATA)
    matcher = load_c1_matcher(c1_ckpt, device)
    stats: dict = {}

    # 1. S3 fit (20,652 V4-clean bags, top-24 cands)
    s3_out = cache_dir / "s3_fit_c1_scores.parquet"
    if not s3_out.is_file():
        t1 = time.monotonic()
        blk_path = DATA / "tmp/iso_rag_20261125/v4-flash-sidecars/blocked-fit-bags.parquet"
        s3_pairs = build_s3_fit_c1_pairs(guard, S3_STRICT_DIR, blk_path, max_cands=24, max_scans=12)
        s3_df = score_and_cache_c1_pairs(s3_pairs, guard.store, guard.store, matcher, device, s3_out)
        stats["s3_fit"] = {
            "pairs": int(s3_pairs.height),
            "cand_bags": int(s3_df.height),
            "bags": int(s3_df["bag_id"].n_unique()) if s3_df.height else 0,
            "elapsed_s": round(time.monotonic() - t1, 2),
        }
        print(f"[c1_cache] s3_fit: {stats['s3_fit']}", flush=True)
    else:
        s3_df = pl.read_parquet(s3_out)
        stats["s3_fit"] = {"cached": True, "cand_bags": int(s3_df.height)}

    # 2. W1 (reuse exact V4-clean c1_matcher_v3 w1_c1_scores.parquet if present,
    #    remapping `row` via `(bag_id, key)` onto `w1-input/lists_s3.parquet` so row IDs match `w1-input`!)
    w1_out = cache_dir / "w1_c1_scores.parquet"
    w1_existing = DATA / "tmp/c1_matcher_v3_20261201/w1_c1_scores.parquet"
    w1_in_lists = pl.read_parquet(
        DATA / "tmp/iso_rag_20261125/wide-donors/w1-input/lists_s3.parquet",
        columns=["bag_id", "row", "key"],
    ).cast({"bag_id": pl.Int64, "row": pl.Int64})
    if not w1_out.is_file():
        if w1_existing.is_file():
            w1_raw = pl.read_parquet(w1_existing).drop("row")
            w1_df = w1_in_lists.join(w1_raw, on=["bag_id", "key"], how="inner")
            w1_df.write_parquet(w1_out)
            stats["w1"] = {"reused_from": str(w1_existing), "cand_bags": int(w1_df.height)}
            print(f"[c1_cache] w1 remapped from {w1_existing}: {w1_df.height:,} cand-bags", flush=True)
        else:
            t1 = time.monotonic()
            w1_pairs = pl.read_parquet(DATA / "tmp/iso_rag_20261124/c1-w1-cross-adduct/pairs.parquet")
            cont_path = DATA / "tmp/iso_rag_20261124/c1-w1-cross-adduct/contained-copy-witnesses.parquet"
            if cont_path.is_file():
                cw = pl.read_parquet(cont_path, columns=["query_row", "reference_row"])
                if cw.height:
                    w1_pairs = w1_pairs.join(cw.rename({"reference_row": "lib_row"}), on=["query_row", "lib_row"], how="anti")
            w1_raw = score_and_cache_c1_pairs(w1_pairs, guard.store, guard.store, matcher, device, None).drop("row")
            w1_df = w1_in_lists.join(w1_raw, on=["bag_id", "key"], how="inner")
            w1_df.write_parquet(w1_out)
            stats["w1"] = {"pairs": int(w1_pairs.height), "cand_bags": int(w1_df.height), "elapsed_s": round(time.monotonic() - t1, 2)}
            print(f"[c1_cache] w1 scored & remapped: {stats['w1']}", flush=True)

    # 3. NP500-k128 (V4-clean: eval_blocked excluded from public ref library)
    np_out = cache_dir / "np500_c1_scores.parquet"
    if not np_out.is_file():
        t1 = time.monotonic()
        np_qstore = SpectrumStore(DATA / "bench/np-series/input-v1/input/spectra_store")
        np_in = DATA / "tmp/iso_rag_20261125/wide-donors/np500-k128-input"
        np_ev = DATA / "tmp/iso_unified_20261124/eval/np500-k128"
        p_ids = pl.read_parquet(np_ev / "bags.parquet").filter(pl.col("variant") == "primary")["bag_id"].implode()
        np_b = pl.read_parquet(np_in / "bags.parquet").filter(pl.col("bag_id").is_in(p_ids))
        np_c = pl.read_parquet(np_in / "lists_s3.parquet").filter(pl.col("bag_id").is_in(p_ids))
        np_pairs = build_external_panel_c1_pairs(guard, np_qstore, np_b, np_c, id_col="bag_id", key_col="key", max_scans=12)
        np_df = score_and_cache_c1_pairs(np_pairs, np_qstore, guard.store, matcher, device, np_out)
        stats["np500_k128"] = {
            "pairs": int(np_pairs.height),
            "cand_bags": int(np_df.height),
            "bags": int(np_df["bag_id"].n_unique()) if np_df.height else 0,
            "elapsed_s": round(time.monotonic() - t1, 2),
        }
        print(f"[c1_cache] np500_k128: {stats['np500_k128']}", flush=True)

    # 4. H1-k128 (V4-clean: eval_blocked excluded from public ref library)
    h1_out = cache_dir / "h1_c1_scores.parquet"
    if not h1_out.is_file():
        t1 = time.monotonic()
        h1_qstore = SpectrumStore(DATA / "tmp/lead/h1e2e/run/tree/data/test/spectra_store")
        h1_in = DATA / "tmp/iso_rag_20261125/wide-donors/h1-k128-input"
        h1_ev = DATA / "tmp/iso_unified_20261124/eval/h1-k128"
        h1_ids = pl.read_parquet(h1_ev / "bags.parquet").filter(pl.col("variant") == "primary")["bag_id"].implode()
        h1_b = pl.read_parquet(h1_in / "bags.parquet").filter(pl.col("bag_id").is_in(h1_ids))
        h1_c = pl.read_parquet(h1_in / "lists_s3.parquet").filter(pl.col("bag_id").is_in(h1_ids))
        h1_pairs = build_external_panel_c1_pairs(guard, h1_qstore, h1_b, h1_c, id_col="bag_id", key_col="key", max_scans=12)
        h1_df = score_and_cache_c1_pairs(h1_pairs, h1_qstore, guard.store, matcher, device, h1_out)
        stats["h1_k128"] = {
            "pairs": int(h1_pairs.height),
            "cand_bags": int(h1_df.height),
            "bags": int(h1_df["bag_id"].n_unique()) if h1_df.height else 0,
            "elapsed_s": round(time.monotonic() - t1, 2),
        }
        print(f"[c1_cache] h1_k128: {stats['h1_k128']}", flush=True)

    del guard, matcher
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    stats["total_s"] = round(time.monotonic() - t0, 2)
    return stats


def _paired_comparison(eval_dir: Path, c1_cache_dir: Path) -> dict:
    """Compute paired 5,000-draw family-cluster bootstrap vs v7-arch baseline AND v7-arch + post-hoc C1Matcher v3."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from scripts.w1_autopsy.inputs import load as load_w1
    from scripts.w1_autopsy.report import rank as rank_w1

    base_dir = DATA / "tmp/specuni_v7_arch_20261130/eval_full"
    out: dict = {}

    # 1. NP500-k128 paired comparison
    np_new = pl.read_parquet(eval_dir / "np500_k128.parquet")
    np_ref = pl.read_parquet(base_dir / "np500_k128.parquet")
    np_ev_b = pl.read_parquet(DATA / "tmp/iso_unified_20261124/eval/np500-k128/bags.parquet").filter(pl.col("variant") == "primary")
    fam_col = "truth_key" if "truth_key" in np_ev_b.columns else "bag_id"
    np_q_order = np_ev_b.select("bag_id", pl.col(fam_col).alias("_fam"))

    def _align_mrr(df: pl.DataFrame, col: str, q_order: pl.DataFrame, q_col: str = "bag_id") -> np.ndarray:
        pq = mrr25_per_query(df, q_col, "is_true", col)
        return q_order.join(pq, on=q_col, how="left")["mrr25"].fill_null(0.0).to_numpy()

    m_np_new = _align_mrr(np_new, "specuni_rag", np_q_order)
    m_np_ref = _align_mrr(np_ref, "specuni_rag", np_q_order)
    out["np500_k128_vs_v7_base"] = paired_family_bootstrap(m_np_new, m_np_ref, np_q_order["_fam"].to_numpy())

    # Compare vs post-hoc C1Matcher v3 on NP500-k128
    np_c1_df = pl.read_parquet(c1_cache_dir / "np500_c1_scores.parquet")
    np_in_l = pl.read_parquet(DATA / "tmp/iso_rag_20261125/wide-donors/np500-k128-input/lists_s3.parquet", columns=["bag_id", "row", "ik14"]).unique()
    np_c1_ik = np_c1_df.join(np_in_l, on=["bag_id", "row"], how="left")
    for name, p_thr, w, mmode, mscale in [
        ("v7_posthoc_add_p0.25_w15", 0.25, 15.0, "none", 0.20),
        ("v7_posthoc_add_p0.50_w20", 0.50, 20.0, "none", 0.20),
        ("v7_posthoc_add_p0.80_w35", 0.80, 35.0, "none", 0.20),
        ("v7_posthoc_soft_p0.60_s0.25_w40", 0.60, 40.0, "soft", 0.25),
    ]:
        boost = compute_c1_fusion_boost(np_c1_ik, prob_thresh=p_thr, weight=w, min_peaks=2, margin_mode=mmode, margin_scale=mscale)
        df_ph = np_ref.join(boost, on=["bag_id", "ik14"], how="left").with_columns(
            (pl.col("specuni_rag") + pl.col("_boost").fill_null(0.0)).alias("_ph")
        )
        m_ph = _align_mrr(df_ph, "_ph", np_q_order)
        out[f"np500_k128_vs_{name}"] = paired_family_bootstrap(m_np_new, m_ph, np_q_order["_fam"].to_numpy())

    # 2. H1-k128 paired comparison
    h1_new = pl.read_parquet(eval_dir / "h1_k128.parquet")
    h1_ref = pl.read_parquet(base_dir / "h1_k128.parquet")
    h1_ev_b = pl.read_parquet(DATA / "tmp/iso_unified_20261124/eval/h1-k128/bags.parquet").filter(pl.col("variant") == "primary")
    h1_fam = "truth_key" if "truth_key" in h1_ev_b.columns else "bag_id"
    h1_q_order = h1_ev_b.select("bag_id", pl.col(h1_fam).alias("_fam"))
    m_h1_new = _align_mrr(h1_new, "specuni_rag", h1_q_order)
    m_h1_ref = _align_mrr(h1_ref, "specuni_rag", h1_q_order)
    out["h1_k128_vs_v7_base"] = paired_family_bootstrap(m_h1_new, m_h1_ref, h1_q_order["_fam"].to_numpy())

    # 3. W1 paired comparison (strict_2736, disjoint_1713, C1_175, truth_IN_ca, e180)
    pack = load_w1(DATA, include_v3=True)
    w1_new = pl.read_parquet(eval_dir / "w1.parquet")
    w1_ref = pl.read_parquet(base_dir / "w1.parquet")
    w1_c1_df = pl.read_parquet(c1_cache_dir / "w1_c1_scores.parquet")
    w1_lists = pl.read_parquet(DATA / "tmp/iso_rag_20261125/wide-donors/w1-input/lists_s3.parquet", columns=["bag_id", "row", "ik14"]).cast({"bag_id": pl.Int64, "row": pl.Int64}).unique()
    w1_c1_ik = w1_c1_df.join(w1_lists, on=["bag_id", "row"], how="left")
    strict_q = pack.queries.filter("guarded")
    truth_in_ca_bags = set(
        w1_c1_df.join(strict_q.select("bag_id", key=pl.col("truth_key")), on=["bag_id", "key"], how="inner")
        .select("bag_id")
        .unique()["bag_id"]
        .to_list()
    )

    def _w1_per_query(df_sc: pl.DataFrame, col: str) -> pl.DataFrame:
        agg = df_sc.group_by(["bag_id", "ik14"]).agg(pl.col(col).max().alias("_sc"))
        df = pack.rows.join(agg, on=["bag_id", "ik14"], how="left").with_columns(pl.col("_sc").fill_null(-10.0))
        return rank_w1(pack.queries, df, ("_sc",)).filter("guarded").sort("bag_id")

    per_new = _w1_per_query(w1_new, "specuni_rag")
    per_ref = _w1_per_query(w1_ref, "specuni_rag")
    fams = per_new["truth_key"].to_numpy()

    def _w1_slices(p_new: pl.DataFrame, p_ref: pl.DataFrame) -> dict:
        res = {}
        masks = {
            "strict_2736": np.ones(p_new.height, dtype=bool),
            "disjoint_1713": (~p_new["any_candidate_identity_donor"]).to_numpy(),
            "C1_175": (p_new["cls"] == "C1").to_numpy(),
            "C2_1420": (p_new["cls"] == "C2").to_numpy(),
            "C3_1141": (p_new["cls"] == "C3").to_numpy(),
            "truth_IN_ca": p_new["bag_id"].is_in(list(truth_in_ca_bags)).to_numpy(),
            "e180": (p_new["pool"] == "e180").to_numpy(),
        }
        a_all = p_new["_sc"].to_numpy()
        b_all = p_ref["_sc"].to_numpy()
        for k, m in masks.items():
            if m.sum() > 0:
                res[k] = paired_family_bootstrap(a_all[m], b_all[m], fams[m])
        return res

    out["w1_vs_v7_base"] = _w1_slices(per_new, per_ref)

    for name, p_thr, w, mmode, mscale in [
        ("v7_posthoc_add_p0.25_w15", 0.25, 15.0, "none", 0.20),
        ("v7_posthoc_add_p0.50_w20", 0.50, 20.0, "none", 0.20),
        ("v7_posthoc_add_p0.80_w35", 0.80, 35.0, "none", 0.20),
        ("v7_posthoc_soft_p0.60_s0.25_w40", 0.60, 40.0, "soft", 0.25),
    ]:
        boost = compute_c1_fusion_boost(w1_c1_ik, prob_thresh=p_thr, weight=w, min_peaks=2, margin_mode=mmode, margin_scale=mscale)
        df_ph = w1_ref.group_by(["bag_id", "ik14"]).agg(pl.col("specuni_rag").max().alias("_b")).join(
            boost, on=["bag_id", "ik14"], how="left"
        ).with_columns((pl.col("_b") + pl.col("_boost").fill_null(0.0)).alias("_ph"))
        per_ph = _w1_per_query(df_ph, "_ph")
        out[f"w1_vs_{name}"] = _w1_slices(per_new, per_ph)

    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-ckpt", type=Path, default=RUNS / "specuni/v7_arch/ema_stage2a.pt")
    ap.add_argument("--c1-ckpt", type=Path, default=RUNS / "c1_matcher/v3/best.pt")
    ap.add_argument("--run-dir", type=Path, default=RUNS / "specuni/v7_arch_c1_unified")
    ap.add_argument("--work-dir", type=Path, default=DATA / "tmp/specuni_c1_unified_20261201")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=0.02)
    ap.add_argument("--rag-dropout", type=float, default=0.35)
    ap.add_argument("--c1-dropout", type=float, default=0.45)
    ap.add_argument("--c1-gate-scale", type=float, default=24.0)
    ap.add_argument("--c1-lr-scale", type=float, default=3.0)
    ap.add_argument("--c1-oos-weight", type=float, default=1.0)
    ap.add_argument("--cache-batch-bags", type=int, default=4)
    ap.add_argument("--sg-perm-bags", type=int, default=0)
    ap.add_argument("--sg-perm-weight", type=float, default=0.0)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--eval-batch-queries", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t_all = time.monotonic()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    c1_cache_dir = args.work_dir / "c1_cache"
    eval_dir = args.work_dir / "eval_full"
    args.run_dir.mkdir(parents=True, exist_ok=True)
    args.work_dir.mkdir(parents=True, exist_ok=True)

    # Phase 1: Build/cache V4-clean C1NeuralMatcher v3 features
    c1_stats = _build_all_c1_caches(args.c1_ckpt, c1_cache_dir, device)

    # Phase 2: Train unified Stage-2b on frozen v7_arch ema_stage2a.pt
    if not args.eval_only:
        train_main(
            [
                "stage2b",
                "--out-dir", str(args.run_dir),
                "--init-ckpt", str(args.init_ckpt),
                "--cache-batch-bags", str(args.cache_batch_bags),
                "--epochs", str(args.epochs),
                "--lr", str(args.lr),
                "--weight-decay", str(args.weight_decay),
                "--rag-dropout", str(args.rag_dropout),
                "--use-exact-flash-feat",
                "--use-c1-readout",
                "--c1-dropout", str(args.c1_dropout),
                "--c1-gate-scale", str(args.c1_gate_scale),
                "--c1-lr-scale", str(args.c1_lr_scale),
                "--c1-oos-weight", str(args.c1_oos_weight),
                "--c1-scores-path", str(c1_cache_dir / "s3_fit_c1_scores.parquet"),
                "--sg-perm-bags", str(args.sg_perm_bags),
                "--sg-perm-weight", str(args.sg_perm_weight),
                "--seed", str(args.seed),
            ]
        )
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    ckpt_path = args.run_dir / "ema_stage2b.pt"

    # Phase 3: Full 5-panel eval
    eval_main(
        [
            "--ckpt", str(ckpt_path),
            "--out-dir", str(eval_dir),
            "--mode", "full",
            "--rag-eval",
            "--c1-cache-dir", str(c1_cache_dir),
            "--batch-queries", str(args.eval_batch_queries),
        ]
    )
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Phase 4: RAG+C1 SwapGuard stress-test on NP500-k128 + paired 5,000-draw bootstrap comparison
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = SpecUniConfig(**ck["config"])
    model = SpecUni(cfg).to(device)
    model.load_state_dict(ck["model"], strict=True)
    model.eval()
    np_c1_store = C1CandidateStore.load(c1_cache_dir / "np500_c1_scores.parquet")
    sg_rag = _eval_rag_swapguard(model, eval_dir, device, batch_queries=args.eval_batch_queries, c1_store=np_c1_store)
    print("SWAPGUARD_RAG_NP500_K128:", json.dumps(sg_rag, indent=2), flush=True)
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    paired = _paired_comparison(eval_dir, c1_cache_dir)
    eval_rep = json.loads((eval_dir / "eval_report.json").read_text())
    summary = {
        "ckpt": str(ckpt_path),
        "c1_cache_stats": c1_stats,
        "eval_report": eval_rep,
        "swapguard_rag_np500_k128": sg_rag,
        "paired_comparison": paired,
        "total_elapsed_s": round(time.monotonic() - t_all, 1),
    }
    (args.work_dir / "comparison_report.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("COMPARISON SUMMARY:", json.dumps(paired, indent=2), flush=True)
    print(f"[done] total elapsed {summary['total_elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
