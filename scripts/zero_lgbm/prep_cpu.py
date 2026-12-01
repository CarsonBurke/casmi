"""CPU preparation for Zero-LGBM v10 consolidation:
1. Warm casmi.molgraph.graph_cache() for any missing W1/NP500 listed SMILES (100% coverage for Stage1-Unified v5).
2. Build scale-free per-query z-averaged SpecUni v8_export ensembles:
   - v8_export_su3467_15_17 (v3 + v4 + v6 + v7_arch + v15_clean_ce + v17_warm_phys)
   - v8_export_su47_15_17   (v4 + v7_arch + v15_clean_ce + v17_warm_phys, lean 4-model)
   matching serve_specuni.py's exact _z_per_group semantics.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import polars as pl  # noqa: E402

from casmi import compile_cache  # noqa: E402
from casmi.molgraph import graph_cache  # noqa: E402
from casmi.v8_unify.replay import load_np500_panel, load_w1_held_panel  # noqa: E402

MAIN_DATA = Path("/home/marvin/Documents/repositories/casmi/data")

SPECUNI_DIRS = {
    "v3": MAIN_DATA / "tmp/specuni_v3_20261130/v8_export",
    "v4": MAIN_DATA / "tmp/specuni_v4_20261130/v8_export",
    "v6": MAIN_DATA / "tmp/specuni_v6_20261130/v8_export",
    "v7": MAIN_DATA / "tmp/specuni_v7_arch_20261130/v8_export",
    "v15": MAIN_DATA / "tmp/specuni_v15_clean_ce_20261201/v8_export",
    "v17": MAIN_DATA / "tmp/specuni_v17_warm_phys_20261201/v8_export",
}

PANELS = ("w1.parquet", "h1.parquet", "np500.parquet", "sg_right.parquet", "sg_perm.parquet")


def _z_per_group_expr(col: str) -> pl.Expr:
    x = pl.when(pl.col(col).is_finite()).then(pl.col(col).cast(pl.Float64)).otherwise(None)
    mu = x.mean().over("qid")
    sd = x.std(ddof=0).over("qid").fill_null(1.0).replace(0.0, 1.0)
    return (x - mu) / sd


def build_specuni_ensemble_export(member_keys: list[str], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for fn in PANELS:
        dfs = []
        for k in member_keys:
            p = SPECUNI_DIRS[k] / fn
            df = pl.read_parquet(p).with_columns(pl.col("qid").cast(pl.Int64))
            score_cols = [c for c in ("specuni_v2_rag", "specuni_v2_norag", "specuni_v2_fwd") if c in df.columns]
            exprs = [_z_per_group_expr(c).alias(f"{c}__{k}") for c in score_cols]
            if "specuni_v2_p_absent" in df.columns:
                exprs.append(pl.col("specuni_v2_p_absent").cast(pl.Float64).alias(f"specuni_v2_p_absent__{k}"))
            dfs.append(df.select("qid", "ik14", *exprs))

        merged = dfs[0]
        for nxt in dfs[1:]:
            merged = merged.join(nxt, on=["qid", "ik14"], how="full", coalesce=True)

        out_cols = [pl.col("qid"), pl.col("ik14")]
        for base in ("specuni_v2_rag", "specuni_v2_norag", "specuni_v2_fwd", "specuni_v2_p_absent"):
            cols_k = [f"{base}__{k}" for k in member_keys if f"{base}__{k}" in merged.columns]
            if cols_k:
                out_cols.append(pl.mean_horizontal([pl.col(c) for c in cols_k]).alias(base))
        out = merged.select(*out_cols).sort("qid", "ik14")
        out.write_parquet(out_dir / fn)
        print(f"  [{out_dir.name}] {fn}: {out.height:,} rows, cols={out.columns}", flush=True)


def warm_graphs(workers: int) -> None:
    t0 = time.monotonic()
    gcc = graph_cache()
    missing_all: set[str] = set()
    for name, loader in (("w1", load_w1_held_panel), ("np500", load_np500_panel)):
        panel = loader(MAIN_DATA, include_archived_plugins=False)
        uniq = panel.slots.filter(~pl.col("written"))["smiles"].unique()
        found = set(gcc.found(uniq)["smiles"].to_list())
        miss = [s for s in uniq.to_list() if s and s not in found]
        print(f"[warm_graphs] {name}: uniq={uniq.len():,}, missing={len(miss):,}", flush=True)
        missing_all.update(miss)
    if missing_all:
        miss_list = sorted(missing_all)
        print(f"[warm_graphs] computing {len(miss_list):,} unique graphs with workers={workers}...", flush=True)
        rows = gcc.rows(miss_list, workers=workers)
        n_ok = int((rows >= 0).sum())
        print(f"[warm_graphs] done in {time.monotonic() - t0:.1f}s: {n_ok:,}/{len(miss_list):,} valid", flush=True)
    else:
        print(f"[warm_graphs] all graphs already cached ({time.monotonic() - t0:.1f}s)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", type=Path, default=MAIN_DATA / "tmp/zero_lgbm_v10_20261201")
    ap.add_argument("--skip-warm", action="store_true")
    args = ap.parse_args()

    workers = min(compile_cache.grant(), 4)
    print(f"[prep_cpu] workers={workers}, out_root={args.out_root}", flush=True)
    if not args.skip_warm:
        warm_graphs(workers)
    build_specuni_ensemble_export(["v3", "v4", "v6", "v7", "v15", "v17"], args.out_root / "v8_export_su3467_15_17")
    build_specuni_ensemble_export(["v4", "v7", "v15", "v17"], args.out_root / "v8_export_su47_15_17")
    print("[prep_cpu] COMPLETE", flush=True)


if __name__ == "__main__":
    main()
