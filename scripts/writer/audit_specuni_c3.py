"""Gate 1: `SpecUni v3` C3 reranking & Goodhart audit on `z_np` (204q) and `NP500` (500q).

Measures:
  1. Zero-training `SpecUni v3` (`runs/specuni/v3_rag6ep/ema_stage2b.pt`, NoRAG) reranked MRR@25,
     Top-1, Top-5, Top-25 on existing `FormulaConstrainedGrammar` & unmasked `analog_v5_24k` top-48
     rollouts vs `Forward-v5-Physics-v3` (`fwd5`) and `writer_cond`.
  2. Goodhart audit on `z_np` and `NP500` same-formula misses (1 truth + top-16 generated decoys):
     % of misses where a top-16 decoy outscores truth under `SpecUni v3` (vs 66.7% under
     `Forward-v4.0`), truth Top-1/Top-3/MRR@17, median margin, and decoy Tanimoto Spearman rho.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
DATA_ROOT = ROOT if (ROOT / "data/cache").exists() else ROOT.parents[1]

from casmi import usage  # noqa: E402
from casmi.aligned.holdout import NOVEL_Z  # noqa: E402
from casmi.aligned.holdout import queries as holdout_queries  # noqa: E402
from casmi.aligned.pack import WriterPack  # noqa: E402
from casmi.spectra import SpectrumStore  # noqa: E402
from casmi.writer.specuni_score import (  # noqa: E402
    DEFAULT_SPECUNI_V3,
    eval_goodhart_audit,
    eval_rerank_metrics,
    score_cands_with_specuni,
)

DEFAULT_PACK = DATA_ROOT / "data/tmp/writer_analog_20261124/wpack2_p128_guarded"
NP500_DIR = DATA_ROOT / "data/tmp/verifier_20261122/np500"
NP500_SPECTRA = DATA_ROOT / "data/bench/np-series/input-v1/input/spectra_store"
C3_NEXT_DIR = DATA_ROOT / "data/tmp/c3_writer_next_20261129"


def _load_panel_spectra(panel: str, pack: WriterPack):
    if panel == "z_np":
        hq = holdout_queries(pack, NOVEL_Z).filter(pl.col("pool") == "z_np").sort("qid")
        sp_map = pl.read_parquet(pack.path / "spectra.parquet", columns=["spec_id"])["spec_id"].to_numpy()
        q_to_sp = {int(q): [int(sp_map[int(x)]) for x in sp] for q, sp in hq.select("qid", "spectra").iter_rows()}
        sp_store = SpectrumStore()
        meta = pl.read_parquet(C3_NEXT_DIR / "phase1_v2/z_np_meta.parquet")
        return q_to_sp, sp_store, meta
    if panel == "np500":
        np_q = pl.read_parquet(NP500_DIR / "queries.parquet").sort("qid")
        q_to_sp = {int(q): [int(x) for x in sp] for q, sp in np_q.select("qid", "spectra").iter_rows()}
        sp_store = SpectrumStore(NP500_SPECTRA)
        meta = pl.read_parquet(C3_NEXT_DIR / "phase1_v2/np500_meta.parquet")
        return q_to_sp, sp_store, meta
    raise ValueError(f"unsupported panel {panel!r}")


def _build_goodhart_table(cands_df: pl.DataFrame, meta: pl.DataFrame, *, top_k_decoys: int = 16) -> pl.DataFrame:
    """Build (1 truth + top-K same-formula decoys) table on miss queries where truth is absent from top-K."""
    top_df = (
        cands_df.sort(["qid", "writer_cond", "ik14"], descending=[False, True, False], nulls_last=True)
        .group_by("qid", maintain_order=True)
        .head(top_k_decoys)
    )
    hit_qids = set(top_df.filter(pl.col("is_true"))["qid"].to_list())
    miss_decoys = top_df.filter(~pl.col("qid").is_in(sorted(hit_qids))).select(
        "qid", "ik14", "smiles", "formula", "writer_cond", "is_true"
    )
    miss_qids = set(miss_decoys["qid"].to_list())
    truth_rows = (
        meta.filter(pl.col("qid").is_in(sorted(miss_qids)))
        .select(
            pl.col("qid").cast(pl.Int64),
            pl.col("key").cast(pl.String).alias("ik14"),
            pl.col("smiles").cast(pl.String),
            pl.col("formula").cast(pl.String),
            pl.lit(float("nan"), dtype=pl.Float64).alias("writer_cond"),
            pl.lit(True, dtype=pl.Boolean).alias("is_true"),
        )
    )
    return pl.concat([truth_rows, miss_decoys], how="vertical_relaxed").sort(["qid", "is_true"], descending=[False, True])


def _z_blend(df: pl.DataFrame, col_a: str, col_b: str, w_a: float = 0.5) -> pl.Series:
    def _z(c: str) -> pl.Expr:
        v = pl.col(c).cast(pl.Float64).fill_nan(None)
        return (v - v.mean().over("qid")) / v.std(ddof=0).over("qid").fill_null(1.0).replace(0.0, 1.0)

    return df.select((w_a * _z(col_a) + (1.0 - w_a) * _z(col_b)).alias("z_blend"))["z_blend"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ckpt", type=Path, default=DATA_ROOT / DEFAULT_SPECUNI_V3)
    ap.add_argument("--pack", type=Path, default=DEFAULT_PACK)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--panels", default="z_np,np500")
    args = ap.parse_args()

    t0 = time.monotonic()
    args.out.mkdir(parents=True, exist_ok=True)
    tmp_root = args.out / "_tmp_pack"
    pack = WriterPack(args.pack)
    device = torch.device("cuda")
    panels = [p.strip() for p in args.panels.split(",") if p.strip()]

    arm_files = {
        "z_np": {
            "none": C3_NEXT_DIR / "fwd5_rerank_znp/z_np_none_fwd5.parquet",
            "constrained_v2": C3_NEXT_DIR / "fwd5_rerank_znp/z_np_constrained_v2_fwd5.parquet",
            "constrained_v2_t115": C3_NEXT_DIR / "fwd5_rerank_znp/z_np_constrained_v2_t115_fwd5.parquet",
            "constrained_v2_union": C3_NEXT_DIR / "fwd5_rerank_znp/z_np_constrained_v2_union_fwd5.parquet",
        },
        "np500": {
            "none": C3_NEXT_DIR / "fwd5_rerank/np500_none_fwd5.parquet",
            "constrained_v2_t115": C3_NEXT_DIR / "fwd5_rerank_np500/np500_constrained_v2_t115_fwd5.parquet",
            "constrained_v2_union": C3_NEXT_DIR / "fwd5_rerank_np500/np500_constrained_v2_union_fwd5.parquet",
        },
    }
    goodhart_arms = {
        "z_np": ["none", "constrained_v2"],
        "np500": ["constrained_v2_t115"],
    }

    report: dict = {"ckpt": str(args.ckpt), "panels": {}, "goodhart": {}}

    with usage.Scope() as scope:
        for panel in panels:
            q_to_sp, sp_store, meta = _load_panel_spectra(panel, pack)
            n_q = meta.height
            report["panels"][panel] = {}
            report["goodhart"][panel] = {}

            for arm_name, pq_path in arm_files[panel].items():
                df = pl.read_parquet(pq_path)
                wdir = tmp_root / f"{panel}_{arm_name}"
                try:
                    su_sc, su_fw, su_pa, tel = score_cands_with_specuni(
                        df, q_to_sp, sp_store, args.ckpt, device, workers=args.workers, work_dir=wdir
                    )
                finally:
                    shutil.rmtree(wdir, ignore_errors=True)

                scored = df.with_columns(
                    specuni_v3=pl.Series(su_sc, dtype=pl.Float32),
                    specuni_v3_fwd=pl.Series(su_fw, dtype=pl.Float32),
                    specuni_v3_pabs=pl.Series(su_pa, dtype=pl.Float32),
                )
                scored = scored.with_columns(su_fwd5_blend=_z_blend(scored, "specuni_v3", "fwd5", 0.6))
                scored.write_parquet(args.out / f"{panel}_{arm_name}_specuni_v3.parquet")

                res = {
                    "rows": scored.height,
                    "writer_cond": eval_rerank_metrics(scored, n_q, "writer_cond"),
                    "fwd5": eval_rerank_metrics(scored, n_q, "fwd5"),
                    "specuni_v3": eval_rerank_metrics(scored, n_q, "specuni_v3"),
                    "specuni_v3_fwd": eval_rerank_metrics(scored, n_q, "specuni_v3_fwd"),
                    "su_fwd5_blend": eval_rerank_metrics(scored, n_q, "su_fwd5_blend"),
                    "telemetry": tel,
                }
                report["panels"][panel][arm_name] = res
                print(
                    f"[RERANK {panel} {arm_name}] fwd5={res['fwd5']['mrr25']:.5f} (t1={res['fwd5']['top1']}, t5={res['fwd5']['top5']}) "
                    f"-> specuni_v3={res['specuni_v3']['mrr25']:.5f} (t1={res['specuni_v3']['top1']}, t5={res['specuni_v3']['top5']}) "
                    f"| blend={res['su_fwd5_blend']['mrr25']:.5f} | {tel['total_wall_s']}s {tel['peak_vram_gib']}G",
                    flush=True,
                )

                if arm_name in goodhart_arms.get(panel, []):
                    gh_df = _build_goodhart_table(df, meta, top_k_decoys=16)
                    wdir_gh = tmp_root / f"{panel}_{arm_name}_gh"
                    try:
                        gh_sc, gh_fw, gh_pa, gh_tel = score_cands_with_specuni(
                            gh_df, q_to_sp, sp_store, args.ckpt, device, workers=args.workers, work_dir=wdir_gh
                        )
                    finally:
                        shutil.rmtree(wdir_gh, ignore_errors=True)
                    gh_scored = gh_df.with_columns(
                        specuni_v3=pl.Series(gh_sc, dtype=pl.Float32),
                        specuni_v3_fwd=pl.Series(gh_fw, dtype=pl.Float32),
                        specuni_v3_pabs=pl.Series(gh_pa, dtype=pl.Float32),
                    )
                    gh_scored.write_parquet(args.out / f"{panel}_{arm_name}_goodhart16.parquet")
                    gh_su = eval_goodhart_audit(gh_scored, "specuni_v3", compute_tanimoto_rho=True)
                    gh_fw_res = eval_goodhart_audit(gh_scored, "specuni_v3_fwd", compute_tanimoto_rho=False)
                    report["goodhart"][panel][arm_name] = {
                        "specuni_v3": gh_su,
                        "specuni_v3_fwd": gh_fw_res,
                        "telemetry": gh_tel,
                    }
                    print(
                        f"[GOODHART {panel} {arm_name}] n_misses={gh_su.get('n_misses')} "
                        f"goodhart_rate={gh_su.get('goodhart_rate', np.nan):.1%} "
                        f"top1={gh_su.get('truth_top1', np.nan):.1%} top3={gh_su.get('truth_top3', np.nan):.1%} "
                        f"mrr17={gh_su.get('truth_mrr', np.nan):.5f} med_margin={gh_su.get('median_margin', np.nan):+.3f} "
                        f"tan_rho={gh_su.get('decoy_tan_rho_med', np.nan):+.3f} ({gh_su.get('decoy_tan_rho_pos_share', np.nan):.1%} pos)",
                        flush=True,
                    )

    shutil.rmtree(tmp_root, ignore_errors=True)
    report["seconds"] = round(time.monotonic() - t0, 2)
    report["scope"] = scope.report()
    (args.out / "gate1_summary.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1), flush=True)


if __name__ == "__main__":
    main()
