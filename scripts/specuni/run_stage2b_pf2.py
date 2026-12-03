"""Single-job pipeline for Stage-2b RAG retraining with V4-clean C1PeakFormer v2 scores.

Runs in ONE lean ~10-min GPU job per trunk:
  1. Build/reuse V4-clean `C1PeakFormer v2` score cache (`s3_fit`, `w1`, `np500_k128`, `h1_k128`).
  2. Train Stage-2b (6 epochs, ~141k params, eager) on a frozen Stage-2a trunk (`v21_zeroce_peakduel`
     or `data10x_v1`) reading `C1PeakFormer v2` scores.
  3. Run eager (`--no-compile`) Full 5-Panel Eval (`SwapGuard NP500-k64`, `NP500-k128`, `H1-k128`,
     `W1 strict_2736 / disj_1713 / EnvNP`) + RAG+C1 SwapGuard on NP500-k128.
  4. Run paired 5,000-draw family-cluster bootstrap head-to-head against the matching `c1rag` baseline.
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
from casmi.specuni.train import S3_STRICT_DIR
from casmi.specuni.train import main as train_main

DATA = ROOT / "data"
RUNS = ROOT / "runs"


def _build_pf2_c1_caches(c1_ckpt: Path, cache_dir: Path, device: torch.device) -> dict:
    """Build/cache V4-clean C1PeakFormer v2 scores for S3 fit, W1, NP500-k128, and H1-k128."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    needed = [
        cache_dir / "s3_fit_c1_scores.parquet",
        cache_dir / "w1_c1_scores.parquet",
        cache_dir / "np500_c1_scores.parquet",
        cache_dir / "h1_c1_scores.parquet",
    ]
    if all(p.is_file() for p in needed):
        stats = {p.stem: {"cached": True, "cand_bags": int(pl.read_parquet(p, columns=["bag_id"]).height)} for p in needed}
        print(f"[pf2_cache] all 4 caches already present in {cache_dir}: {stats}", flush=True)
        return stats

    t0 = time.monotonic()
    n_threads = max(1, grant())
    numba.set_num_threads(n_threads)
    print(f"[pf2_cache] loading V4 guard & C1PeakFormer v2 ({c1_ckpt}) on {device} (threads={n_threads})", flush=True)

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
        print(f"[pf2_cache] s3_fit: {stats['s3_fit']}", flush=True)
    else:
        s3_df = pl.read_parquet(s3_out, columns=["bag_id"])
        stats["s3_fit"] = {"cached": True, "cand_bags": int(s3_df.height)}

    # 2. W1 (reuse exact V4-clean C1PeakFormer w1_c1_scores.parquet ONLY if it matches c1_ckpt,
    #    remapping `row` via `(bag_id, key)` onto `w1-input/lists_s3.parquet`)
    w1_out = cache_dir / "w1_c1_scores.parquet"
    ckpt_str = str(c1_ckpt)
    if "peakformer_v3" in ckpt_str:
        w1_existing = DATA / "tmp/c1_peakformer_v3_20261202/w1_c1_scores.parquet"
    elif "peakformer_v2" in ckpt_str:
        w1_existing = DATA / "tmp/c1_peakformer_v2_20261201/w1_c1_scores.parquet"
    else:
        w1_existing = None
    if not w1_out.is_file():
        w1_in_lists = pl.read_parquet(
            DATA / "tmp/iso_rag_20261125/wide-donors/w1-input/lists_s3.parquet",
            columns=["bag_id", "row", "key"],
        ).cast({"bag_id": pl.Int64, "row": pl.Int64})
        if w1_existing is not None and w1_existing.is_file():
            w1_raw = pl.read_parquet(w1_existing).drop("row")
            w1_df = w1_in_lists.join(w1_raw, on=["bag_id", "key"], how="inner")
            w1_df.write_parquet(w1_out)
            stats["w1"] = {"reused_from": str(w1_existing), "cand_bags": int(w1_df.height)}
            print(f"[pf2_cache] w1 remapped from {w1_existing}: {w1_df.height:,} cand-bags", flush=True)
        else:
            t1 = time.monotonic()
            w1_pairs = pl.read_parquet(DATA / "tmp/iso_rag_20261124/c1-w1-cross-adduct/pairs.parquet")
            cont_path = DATA / "tmp/iso_rag_20261124/c1-w1-cross-adduct/contained-copy-witnesses.parquet"
            if cont_path.is_file():
                cw = pl.read_parquet(cont_path, columns=["query_row", "reference_row"])
                if cw.height:
                    w1_pairs = w1_pairs.join(
                        cw.rename({"reference_row": "lib_row"}), on=["query_row", "lib_row"], how="anti"
                    )
            w1_raw = score_and_cache_c1_pairs(w1_pairs, guard.store, guard.store, matcher, device, None).drop("row")
            w1_df = w1_in_lists.join(w1_raw, on=["bag_id", "key"], how="inner")
            w1_df.write_parquet(w1_out)
            stats["w1"] = {
                "pairs": int(w1_pairs.height),
                "cand_bags": int(w1_df.height),
                "elapsed_s": round(time.monotonic() - t1, 2),
            }
            print(f"[pf2_cache] w1 scored & remapped: {stats['w1']}", flush=True)
    else:
        stats["w1"] = {"cached": True, "cand_bags": int(pl.read_parquet(w1_out, columns=["bag_id"]).height)}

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
        print(f"[pf2_cache] np500_k128: {stats['np500_k128']}", flush=True)
    else:
        stats["np500_k128"] = {"cached": True, "cand_bags": int(pl.read_parquet(np_out, columns=["bag_id"]).height)}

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
        print(f"[pf2_cache] h1_k128: {stats['h1_k128']}", flush=True)
    else:
        stats["h1_k128"] = {"cached": True, "cand_bags": int(pl.read_parquet(h1_out, columns=["bag_id"]).height)}

    del guard, matcher
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    stats["total_s"] = round(time.monotonic() - t0, 2)
    return stats


def _paired_comparison(eval_dir: Path, ref_eval_dir: Path, c1_cache_dir: Path) -> dict:
    """5,000-draw paired family-cluster bootstrap head-to-head against matching c1rag baseline."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from scripts.w1_autopsy.inputs import load as load_w1
    from scripts.w1_autopsy.report import rank as rank_w1

    out: dict = {"ref_eval_dir": str(ref_eval_dir)}

    def _align_mrr(df: pl.DataFrame, col: str, q_order: pl.DataFrame) -> np.ndarray:
        pq = mrr25_per_query(df, "bag_id", "is_true", col)
        return q_order.join(pq, on="bag_id", how="left")["mrr25"].fill_null(0.0).to_numpy()

    # 1. NP500-k128
    np_new = pl.read_parquet(eval_dir / "np500_k128.parquet")
    np_ref = pl.read_parquet(ref_eval_dir / "np500_k128.parquet")
    np_ev_b = pl.read_parquet(DATA / "tmp/iso_unified_20261124/eval/np500-k128/bags.parquet").filter(
        pl.col("variant") == "primary"
    )
    fam_col = "truth_key" if "truth_key" in np_ev_b.columns else "bag_id"
    np_q_order = np_ev_b.select("bag_id", pl.col(fam_col).alias("_fam"))
    for col in ("specuni_rag", "specuni_score"):
        if col in np_new.columns and col in np_ref.columns:
            out[f"np500_k128_{col}"] = paired_family_bootstrap(
                _align_mrr(np_new, col, np_q_order),
                _align_mrr(np_ref, col, np_q_order),
                np_q_order["_fam"].to_numpy(),
            )

    # 2. H1-k128
    h1_new = pl.read_parquet(eval_dir / "h1_k128.parquet")
    h1_ref = pl.read_parquet(ref_eval_dir / "h1_k128.parquet")
    h1_ev_b = pl.read_parquet(DATA / "tmp/iso_unified_20261124/eval/h1-k128/bags.parquet").filter(
        pl.col("variant") == "primary"
    )
    h1_fam = "truth_key" if "truth_key" in h1_ev_b.columns else "bag_id"
    h1_q_order = h1_ev_b.select("bag_id", pl.col(h1_fam).alias("_fam"))
    for col in ("specuni_rag", "specuni_score"):
        if col in h1_new.columns and col in h1_ref.columns:
            out[f"h1_k128_{col}"] = paired_family_bootstrap(
                _align_mrr(h1_new, col, h1_q_order),
                _align_mrr(h1_ref, col, h1_q_order),
                h1_q_order["_fam"].to_numpy(),
            )

    # 3. W1 slices (strict_2736, disj_1713, EnvNP, C1_175, C2_1420, C3_1141, truth_IN_ca, e180)
    pack = load_w1(DATA, include_v3=True)
    w1_new = pl.read_parquet(eval_dir / "w1.parquet")
    w1_ref = pl.read_parquet(ref_eval_dir / "w1.parquet")
    w1_c1_df = pl.read_parquet(c1_cache_dir / "w1_c1_scores.parquet")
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
    masks = {
        "strict_2736": np.ones(per_new.height, dtype=bool),
        "disj_1713": (~per_new["any_candidate_identity_donor"]).to_numpy(),
        "envnp": (per_new["pool"] == "np").to_numpy(),
        "C1_175": (per_new["cls"] == "C1").to_numpy(),
        "C2_1420": (per_new["cls"] == "C2").to_numpy(),
        "C3_1141": (per_new["cls"] == "C3").to_numpy(),
        "truth_IN_ca": per_new["bag_id"].is_in(list(truth_in_ca_bags)).to_numpy(),
        "e180": (per_new["pool"] == "e180").to_numpy(),
    }
    a_all = per_new["_sc"].to_numpy()
    b_all = per_ref["_sc"].to_numpy()
    w1_res = {}
    for k, m in masks.items():
        if m.sum() > 0:
            w1_res[k] = paired_family_bootstrap(a_all[m], b_all[m], fams[m])
            w1_res[k]["t1_a"] = float((a_all[m] >= 0.999999).mean())
            w1_res[k]["t1_b"] = float((b_all[m] >= 0.999999).mean())
    out["w1_rag"] = w1_res
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-ckpt", type=Path, required=True)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--c1-cache-dir", type=Path, required=True)
    ap.add_argument("--ref-eval-dir", type=Path, default=None)
    ap.add_argument("--fit-sidecar", type=Path, default=None)
    ap.add_argument("--sidecar-root", type=Path, default=None)
    ap.add_argument("--c1-min-prob", type=float, default=0.0)
    ap.add_argument("--c1-ckpt", type=Path, default=RUNS / "c1_matcher/peakformer_v2/best.pt")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=0.03)
    ap.add_argument("--rag-dropout", type=float, default=0.35)
    ap.add_argument("--c1-dropout", type=float, default=0.45)
    ap.add_argument("--c1-gate-scale", type=float, default=24.0)
    ap.add_argument("--c1-lr-scale", type=float, default=3.0)
    ap.add_argument("--c1-oos-weight", type=float, default=1.0)
    ap.add_argument("--analog-zero-mean-weight", type=float, default=0.0)
    ap.add_argument("--use-regio-donor-refiner", action="store_true")
    ap.add_argument("--regio-refiner-dim", type=int, default=64)
    ap.add_argument("--regio-refiner-heads", type=int, default=4)
    ap.add_argument("--cache-batch-bags", type=int, default=4)
    ap.add_argument("--eval-batch-queries", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t_all = time.monotonic()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    eval_dir = args.work_dir / "eval_full"
    args.run_dir.mkdir(parents=True, exist_ok=True)
    args.work_dir.mkdir(parents=True, exist_ok=True)

    # 1. Build/reuse V4-clean C1PeakFormer v2 score caches
    c1_stats = _build_pf2_c1_caches(args.c1_ckpt, args.c1_cache_dir, device)

    # 2. Train Stage-2b (6 epochs, eager) on frozen Stage-2a trunk reading C1PeakFormer scores
    ckpt_path = args.run_dir / "ema_stage2b.pt"
    if not ckpt_path.is_file():
        t_2b = time.monotonic()
        train_argv = [
            "stage2b",
            "--out-dir", str(args.run_dir),
            "--init-ckpt", str(args.init_ckpt),
            "--cache-batch-bags", str(args.cache_batch_bags),
            "--rag-batch-bags", "32",
            "--cands", "24",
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
            "--c1-scores-path", str(args.c1_cache_dir / "s3_fit_c1_scores.parquet"),
            "--c1-min-prob", str(args.c1_min_prob),
            "--sg-perm-bags", "0",
            "--sg-perm-weight", "0.0",
            "--analog-zero-mean-weight", str(args.analog_zero_mean_weight),
            "--seed", str(args.seed),
        ]
        if args.fit_sidecar is not None:
            train_argv.extend(["--fit-sidecar", str(args.fit_sidecar)])
        if args.use_regio_donor_refiner:
            train_argv.extend([
                "--use-regio-donor-refiner",
                "--regio-refiner-dim", str(args.regio_refiner_dim),
                "--regio-refiner-heads", str(args.regio_refiner_heads),
            ])
        train_main(train_argv)
        stage2b_s = round(time.monotonic() - t_2b, 1)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    else:
        stage2b_s = 0.0
        print(f"[stage2b_pf2] reusing existing checkpoint: {ckpt_path}", flush=True)

    # 3. Eager Full 5-Panel Eval (no recompile storms!)
    t_ev = time.monotonic()
    eval_argv = [
        "--ckpt", str(ckpt_path),
        "--out-dir", str(eval_dir),
        "--mode", "full",
        "--rag-eval",
        "--no-compile",
        "--c1-cache-dir", str(args.c1_cache_dir),
        "--c1-min-prob", str(args.c1_min_prob),
        "--batch-queries", str(args.eval_batch_queries),
    ]
    if args.sidecar_root is not None:
        eval_argv.extend(["--sidecar-root", str(args.sidecar_root)])
    eval_main(eval_argv)
    eval_s = round(time.monotonic() - t_ev, 1)
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 4. RAG+C1 SwapGuard stress-test on NP500-k128
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = SpecUniConfig(**ck["config"])
    model = SpecUni(cfg).to(device)
    model.load_state_dict(ck["model"], strict=True)
    model.eval()
    np_c1_store = C1CandidateStore.load(args.c1_cache_dir / "np500_c1_scores.parquet", min_prob=args.c1_min_prob)
    sg_rag = _eval_rag_swapguard(
        model,
        eval_dir,
        device,
        batch_queries=args.eval_batch_queries,
        c1_store=np_c1_store,
        denoise_mode=str(getattr(cfg, "denoise_mode", "raw")),
        sidecar_root=args.sidecar_root,
    )
    print("SWAPGUARD_RAG_NP500_K128:", json.dumps(sg_rag, indent=2), flush=True)
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 5. Paired 5,000-draw family-cluster bootstrap vs matching baseline (when ref parquets exist)
    paired = (
        _paired_comparison(eval_dir, args.ref_eval_dir, args.c1_cache_dir)
        if (args.ref_eval_dir is not None and (args.ref_eval_dir / "np500_k128.parquet").is_file())
        else {}
    )
    eval_rep = json.loads((eval_dir / "eval_report.json").read_text())
    peak_vram_gib = round(torch.cuda.max_memory_allocated(device) / (1024**3), 3) if device.type == "cuda" else 0.0
    summary = {
        "ckpt": str(ckpt_path),
        "init_ckpt": str(args.init_ckpt),
        "c1_ckpt": str(args.c1_ckpt),
        "c1_cache_stats": c1_stats,
        "stage2b_s": stage2b_s,
        "eval_s": eval_s,
        "peak_vram_gib": peak_vram_gib,
        "eval_report": eval_rep,
        "swapguard_rag_np500_k128": sg_rag,
        "paired_comparison": paired,
        "total_elapsed_s": round(time.monotonic() - t_all, 1),
    }
    (args.work_dir / "comparison_report.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("COMPARISON SUMMARY:", json.dumps(paired, indent=2), flush=True)
    print(f"[done] total elapsed {summary['total_elapsed_s']}s, peak VRAM {peak_vram_gib} GiB", flush=True)


if __name__ == "__main__":
    main()
