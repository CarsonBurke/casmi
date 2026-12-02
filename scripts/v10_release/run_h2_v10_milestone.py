"""ONE-SHOT zero-shot sealed H2 milestone evaluation for `v10-release` (Pure `v10-Native`).

Requires explicit ``--lead-go`` authorization. Executes ONE single live FP16 pass over
``data/tmp/h2_zeroshot_eval_20261127/`` (407 queries / 406 readable across H2-EnvedaExt,
H2-ExtZeroCE, H2-MultiplexHeavy) using the exact same `v7fix/slot_fill.parquet` candidate
pool and exact competition distinct-`metric_key` MRR@25 metric as `v8-release`, comparing
directly against `v7-fix` and `v8-release` (`e0_all3_fast_lean`, 0.526 LB).

Zero tuning, zero per-query error inspection, zero iteration.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from casmi import compile_cache, receipt, usage  # noqa: E402
from casmi.metric import metric_key  # noqa: E402
from casmi.v10_native.serve import (  # noqa: E402
    DEFAULT_C1_CKPT,
    DEFAULT_LIBRARY_GNPS,
    DEFAULT_SPECEMBED_CKPT,
    DEFAULT_SPECEMBED_INDEX,
    DEFAULT_SPECUNI_CKPTS,
    V10NativeConfig,
    V10NativeDecisionParams,
    serve_v10_native,
)

H2_EVAL_DIR = Path("/home/marvin/Documents/repositories/casmi/data/tmp/h2_zeroshot_eval_20261127")
V8_H2_DIR = Path("/home/marvin/Documents/repositories/casmi/data/tmp/v8_release_20261129/h2_milestone")
OUT_DEFAULT = Path("/home/marvin/Documents/repositories/casmi/data/tmp/v10_release_rc1_20261201/h2_milestone")


def _paired_family_bootstrap(
    df: pl.DataFrame, col_a: str, col_b: str, *, n_boot: int = 2000, seed: int = 20261201
) -> dict:
    a = df[col_a].to_numpy().astype(np.float64)
    b = df[col_b].to_numpy().astype(np.float64)
    d = a - b
    fams = df["family"].to_numpy()
    uniq_fams = np.unique(fams)
    n_f = len(uniq_fams)
    fam_idx = [np.flatnonzero(fams == f) for f in uniq_fams]
    fam_sums = np.array([d[ix].sum() for ix in fam_idx], dtype=np.float64)
    fam_cnts = np.array([len(ix) for ix in fam_idx], dtype=np.float64)
    rng = np.random.default_rng(seed)
    draw = rng.integers(0, n_f, size=(n_boot, n_f))
    boots = fam_sums[draw].sum(axis=1) / fam_cnts[draw].sum(axis=1)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return {
        "queries": int(len(a)),
        "families": int(n_f),
        "base": round(float(b.mean()), 5),
        "arm": round(float(a.mean()), 5),
        "delta": round(float(d.mean()), 5),
        "ci95": [round(float(lo), 5), round(float(hi), 5)],
        "sig": bool(lo > 0 or hi < 0),
        "rescues": int((d > 1e-12).sum()),
        "harms": int((d < -1e-12).sum()),
        "head_gained": int(((a >= 1.0 - 1e-12) & (b < 1.0 - 1e-12)).sum()),
        "head_lost": int(((b >= 1.0 - 1e-12) & (a < 1.0 - 1e-12)).sum()),
    }


def _metrics_from_rr(rr: np.ndarray) -> dict:
    return {
        "mrr25": round(float(rr.mean()), 5),
        "top1": round(float((rr >= 1.0 - 1e-12).mean()), 5),
        "top5": round(float((rr >= 0.2 - 1e-12).mean()), 5),
        "recall25": round(float((rr > 0.0).mean()), 5),
    }


def main() -> None:
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lead-go", action="store_true", help="Required explicit authorization for ONE sealed H2 read")
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT)
    ap.add_argument("--arm-name", type=str, required=True)
    ap.add_argument("--specuni-ckpt", action="append", default=None)
    ap.add_argument("--c1-ckpt", type=Path, default=None)
    ap.add_argument("--specembed-ckpt", type=Path, default=None)
    ap.add_argument("--specembed-index", type=Path, default=None)
    ap.add_argument("--library-gnps", type=Path, default=None)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    if not args.lead_go:
        raise SystemExit("Refusing to touch sealed H2 without explicit --lead-go flag.")

    workers = compile_cache.pool_size(args.workers)
    if args.specuni_ckpt:
        ckpt_paths = [
            Path(part.strip())
            for item in args.specuni_ckpt
            for part in str(item).split(",")
            if part.strip()
        ]
    else:
        ckpt_paths = [_REPO_ROOT / rel for rel in DEFAULT_SPECUNI_CKPTS]

    c1_ckpt = args.c1_ckpt if args.c1_ckpt is not None else (_REPO_ROOT / DEFAULT_C1_CKPT)
    se_ckpt = args.specembed_ckpt if args.specembed_ckpt is not None else (_REPO_ROOT / DEFAULT_SPECEMBED_CKPT)
    se_idx = args.specembed_index if args.specembed_index is not None else (_REPO_ROOT / DEFAULT_SPECEMBED_INDEX)
    gnps_dir = args.library_gnps if args.library_gnps is not None else (_REPO_ROOT / DEFAULT_LIBRARY_GNPS)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = V10NativeConfig(
        top_k=96,
        k_member=80,
        k_written=8,
        k_edit=8,
        chunk_k=32,
        batch_queries=1,
        decision=V10NativeDecisionParams(),
    )

    # Load exact same slot_fill.parquet used by v8-release on H2 (sanitize_v10_slots strips all legacy score cols)
    slots_raw = pl.read_parquet(V8_H2_DIR / "v7fix/slot_fill.parquet").with_columns(pl.col("qid").cast(pl.Int64))
    # Attach formula from ranked.parquet (metadata only, ZERO s2/stage2_score!)
    ranked_formula = (
        pl.read_parquet(V8_H2_DIR / "v7fix/ranked.parquet", columns=["qid", "ik14", "formula"])
        .with_columns(pl.col("qid").cast(pl.Int64))
        .unique(["qid", "ik14"], keep="first")
    )
    if "formula" not in slots_raw.columns:
        slots = slots_raw.join(ranked_formula, on=["qid", "ik14"], how="left", validate="m:1")
    else:
        slots = slots_raw

    pack_queries = pl.read_parquet(H2_EVAL_DIR / "iso_pack/queries.parquet", columns=["qid", "spectra"]).with_columns(
        pl.col("qid").cast(pl.Int64)
    )

    # Load strict V4 zero-exposure embargo + all H2 truth keys so library_gnps has ZERO H2 leakage!
    v4_blocked_p = _REPO_ROOT / "data/tmp/omni_np_v4_20261125/corpus/blocked-keys.parquet"
    v4_blocked = set(pl.read_parquet(v4_blocked_p, columns=["metric_key"])["metric_key"].drop_nulls().to_list())
    h2_truth_keys = set(
        pl.read_parquet(H2_EVAL_DIR / "queries.parquet", columns=["key"])["key"].drop_nulls().to_list()
    )
    h2_exclude_keys = v4_blocked | h2_truth_keys

    args.out.mkdir(parents=True, exist_ok=True)
    serve_out = args.out / "v10_serve"
    t0 = time.monotonic()
    with usage.Scope() as scope:
        summary = serve_v10_native(
            slots=slots,
            pack_queries=pack_queries,
            spectra_dir=H2_EVAL_DIR / "iso_pack/spectra",
            ckpt_paths=ckpt_paths,
            device=device,
            out_dir=serve_out,
            config=cfg,
            workers=workers,
            query_store_dir=H2_EVAL_DIR / "test_store/spectra_store",
            reference_root=gnps_dir,
            hybrid_hits=H2_EVAL_DIR / "s1_work/analogs.parquet",
            hybrid_queries=H2_EVAL_DIR / "analog_queries.parquet",
            specembed_ckpt=se_ckpt,
            specembed_index_dir=se_idx,
            flash_reference_root=_REPO_ROOT / "data/corpus",
            rag_exclude_keys=h2_exclude_keys,
            c1_ckpt=c1_ckpt,
            c1_corpus_dir=gnps_dir,
            c1_exclude_keys=h2_exclude_keys,
            c1_allow_cross_polarity=True,
            force_fp16=True,
        )

    # Apples-to-apples distinct metric_key MRR@25 on ALL 407 H2 queries (406 readable + 1 unreadable at RR=0)
    q_all = pl.read_parquet(H2_EVAL_DIR / "queries.parquet", columns=["qid", "key", "stratum", "family"]).with_columns(
        pl.col("qid").cast(pl.Int64)
    )
    arm_top25 = {
        "v7fix": V8_H2_DIR / "v7fix/v7fix_top25.parquet",
        "v8_e0": V8_H2_DIR / "eval/e0_all3_fast_lean_top25.parquet",
        "v10_winner": serve_out / "top25.parquet",
    }
    mk_cache: dict[str, str | None] = {}

    def rr_per_query(t25_p: Path) -> tuple[pl.DataFrame, int]:
        t25 = pl.read_parquet(t25_p).with_columns(pl.col("qid").cast(pl.Int64)).explode("smiles")
        t25 = t25.with_columns(rank=pl.int_range(1, pl.len() + 1).over("qid"))
        for s in t25["smiles"].unique().to_list():
            if s is not None and s not in mk_cache:
                mk_cache[s] = metric_key(s)
        t25 = t25.with_columns(mk=pl.col("smiles").replace_strict(mk_cache, default=None))
        dup = int(t25.group_by("qid").agg((pl.col("mk").n_unique() < pl.len()).alias("d"))["d"].sum())
        j = t25.join(q_all.select("qid", "key"), on="qid", how="left")
        rr = (
            j.with_columns(hit=(pl.col("mk") == pl.col("key")))
            .group_by("qid")
            .agg(
                pl.when(pl.col("hit").any())
                .then(1.0 / pl.col("rank").filter(pl.col("hit")).min())
                .otherwise(0.0)
                .alias("rr")
            )
        )
        return rr, dup

    qdf = q_all.clone()
    dup_counts: dict[str, int] = {}
    for name, p_t25 in arm_top25.items():
        rr, dup = rr_per_query(p_t25)
        dup_counts[name] = dup
        qdf = qdf.join(rr.rename({"rr": f"rr_{name}"}), on="qid", how="left").with_columns(
            pl.col(f"rr_{name}").fill_null(0.0)
        )

    readable_qids = set(pack_queries["qid"].to_list())
    qdf_read = qdf.filter(pl.col("qid").is_in(sorted(readable_qids)))

    union_rag_leak = int((summary.get("union_rag") or {}).get("v4_leak_check", -1))
    if union_rag_leak != 0:
        raise RuntimeError(f"H2 zero-exposure violation: union_rag v4_leak_check={union_rag_leak}")

    results = {
        "format": "casmi-v10-release-h2-oneshot-milestone-v1",
        "policy": "ONE-SHOT zero-shot sealed H2 milestone read; zero tuning / zero error inspection / zero iteration",
        "arm_name": args.arm_name,
        "h2_exclude_keys_count": len(h2_exclude_keys),
        "v4_leak_check": union_rag_leak,
        "ckpts": [str(p) for p in ckpt_paths],
        "c1_ckpt": str(c1_ckpt),
        "specembed_ckpt": str(se_ckpt),
        "library_root": str(gnps_dir),
        "dup_metric_keys": dup_counts,
        "metrics_all_407": {
            name: _metrics_from_rr(qdf[f"rr_{name}"].to_numpy()) for name in arm_top25
        },
        "metrics_readable_406": {
            name: _metrics_from_rr(qdf_read[f"rr_{name}"].to_numpy()) for name in arm_top25
        },
        "comparisons": {
            "v10_vs_v8_e0": {
                "all_407": _paired_family_bootstrap(qdf, "rr_v10_winner", "rr_v8_e0"),
                "readable_406": _paired_family_bootstrap(qdf_read, "rr_v10_winner", "rr_v8_e0"),
                "by_stratum": {
                    st: _paired_family_bootstrap(qdf.filter(pl.col("stratum") == st), "rr_v10_winner", "rr_v8_e0")
                    for st in ("H2-EnvedaExt", "H2-ExtZeroCE", "H2-MultiplexHeavy")
                },
            },
            "v10_vs_v7fix": {
                "all_407": _paired_family_bootstrap(qdf, "rr_v10_winner", "rr_v7fix"),
                "readable_406": _paired_family_bootstrap(qdf_read, "rr_v10_winner", "rr_v7fix"),
                "by_stratum": {
                    st: _paired_family_bootstrap(qdf.filter(pl.col("stratum") == st), "rr_v10_winner", "rr_v7fix")
                    for st in ("H2-EnvedaExt", "H2-ExtZeroCE", "H2-MultiplexHeavy")
                },
            },
        },
        "serve_summary": summary,
        "wall_s": round(time.monotonic() - t0, 2),
        "usage": scope.report(),
    }
    receipt.write(args.out / "h2_v10_milestone_report.json", results)
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
