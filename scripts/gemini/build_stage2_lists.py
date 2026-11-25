"""Build Stage 2 served-composition hard-rival Lists (`lists_s2.parquet`) from `data/e2s/kmine2/pool.parquet`.

Fixes all red-team P0-3 and P1-1 items:
- Zero overlap verified against `series-guard-v2`, `held_out_keys(data/splits)`, and `np500` truths in metric_key space.
- Populates `near` for C3 truth deletion (`near = owner` for `src == 'edit'` and `src == 'list' & kind == 1`, plus
  `lists_r0`'s `near` marks for `src == 'near'` rows, `-1` elsewhere).
- Guards `tanimoto` against Polars `NaN` (`is_not_nan()`).
- Serves up to 56 rivals/group prioritising NP (`in_coconut | in_lotus` or `kind == 2`, up to 20), nearest/near isomers
  (up to 16), edits (up to 12), and >=8 uniform/list calibration backfill, with `logw = 0.0` (exact C1 donor-centring,
  eliminating uniform-decoy logit distortion).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import polars as pl

from casmi.data.held_panels import exclusion
from casmi.holdout import held_out_keys

ROOT = Path(__file__).resolve().parents[2]
KMINE2 = ROOT / "data/e2s/kmine2"
OUT_DIR = ROOT / "data/tmp/gemini_20261124/stage2"


def build_lists_s2(
    *,
    max_rivals: int = 56,
    cap_np: int = 20,
    cap_near: int = 16,
    cap_edit: int = 12,
    min_calib: int = 8,
) -> dict:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load pool.parquet (all 3.09M featurised rivals) and lists_r0 (for existing `near` marks)
    pool = pl.read_parquet(
        KMINE2 / "pool.parquet",
        columns=["group", "row", "kind", "key", "src", "owner", "tanimoto", "featurised"],
    )
    assert bool(pool["featurised"].all()), "pool.parquet contains unfeaturised rows"
    assert int((pool["kind"] == 0).sum()) == 0, "pool.parquet must not contain kind==0 truths"

    # Leak guard: drop any row matching series-guard-v2 or held_out_keys or np500 truths
    exc = exclusion(("series-guard-v2",))
    held = set(held_out_keys(ROOT / "data/splits"))
    np500_truths = set(
        pl.read_parquet(ROOT / "data/tmp/verifier_20261122/np500/table/table.parquet")
        .filter((pl.col("pool") == "db") & pl.col("is_true"))["ik14"]
        .to_list()
    )
    forbidden = set(exc.keys) | held | np500_truths
    n_before = pool.height
    pool = pool.filter(~pl.col("key").is_in(list(forbidden)))
    n_dropped_leak = n_before - pool.height

    # 2. Mark COCONUT/LOTUS NP members (lazy filtered scan -> ~466k unique keys)
    np_keys = (
        pl.scan_parquet(ROOT / "data/db/structures.parquet")
        .filter(pl.col("in_coconut").fill_null(False) | pl.col("in_lotus").fill_null(False))
        .select(pl.col("ik14").alias("key"))
        .unique()
        .collect()
        .with_columns(is_np=pl.lit(True))
    )
    pool = pool.join(np_keys, on="key", how="left").with_columns(
        is_np=pl.col("is_np").fill_null(False) | (pl.col("kind") == 2)
    )

    # 3. Populate `near` column for exact C3 truth deletion (P0-3 Hazard B)
    r0_near = (
        pl.read_parquet(KMINE2 / "lists_r0.parquet", columns=["group", "row", "near"])
        .filter(pl.col("near") >= 0)
        .unique(["group", "row"])
        .rename({"near": "r0_near"})
    )
    pool = pool.join(r0_near, on=["group", "row"], how="left").with_columns(
        near=pl.when((pl.col("src") == "edit") | ((pl.col("src") == "list") & (pl.col("kind") == 1)))
        .then(pl.col("owner").cast(pl.Int32))
        .when(pl.col("r0_near").is_not_null())
        .then(pl.col("r0_near").cast(pl.Int32))
        .otherwise(pl.lit(-1, dtype=pl.Int32))
    )

    # 4. Safe tanimoto (guard Polars NaN trap: NaN sorts high / compares True for >= 0.8!)
    pool = pool.with_columns(
        tan_safe=pl.when(pl.col("tanimoto").is_not_null() & pl.col("tanimoto").is_not_nan())
        .then(pl.col("tanimoto").cast(pl.Float32))
        .otherwise(pl.lit(-1.0, dtype=pl.Float32))
    )

    # Assign 4 disjoint buckets per row:
    #   0: NP rivals (`is_np`)
    #   1: Nearest/near close isomers (`src == 'list' & kind == 1` or `src == 'near'`)
    #   2: Generated structural edits (`src == 'edit'`)
    #   3: Distant/uniform calibration rivals (`src == 'uniform'` or `src == 'list' & kind in (3, 5)`)
    pool = pool.with_columns(
        bucket=pl.when(pl.col("is_np"))
        .then(pl.lit(0, dtype=pl.Int8))
        .when((pl.col("src") == "near") | ((pl.col("src") == "list") & (pl.col("kind") == 1)))
        .then(pl.lit(1, dtype=pl.Int8))
        .when(pl.col("src") == "edit")
        .then(pl.lit(2, dtype=pl.Int8))
        .otherwise(pl.lit(3, dtype=pl.Int8))
    )

    # Deterministic tie-breaking hash per (group, row)
    pool = pool.with_columns(
        tie=((pl.col("row").cast(pl.UInt64) * 6364136223846793005 + pl.col("group").cast(pl.UInt64) * 1442695040888963407) & 0xFFFFFFFF).cast(pl.Float64)
    )
    # Within each (group, bucket), rank best candidates first (highest tan_safe, then deterministic tie)
    pool = pool.sort(["group", "bucket", "tan_safe", "tie"], descending=[False, False, True, False])
    pool = pool.with_columns(
        b_rk=pl.int_range(0, pl.len()).over(["group", "bucket"])
    )

    # Primary quota allocation per group:
    # - bucket 0 (NP): b_rk < cap_np (20) -> priority 0
    # - bucket 3 (calibration uniform/list): b_rk < min_calib (8) -> priority 1 (guaranteed calibration floor!)
    # - bucket 1 (nearest/near): b_rk < cap_near (16) -> priority 2
    # - bucket 2 (edit): b_rk < cap_edit (12) -> priority 3
    # - overflow backfill up to max_rivals (56): prefer remaining NP (4), then near (5), then edit (6), then calib (7)
    pool = pool.with_columns(
        prio=pl.when((pl.col("bucket") == 0) & (pl.col("b_rk") < cap_np))
        .then(pl.lit(0, dtype=pl.Int8))
        .when((pl.col("bucket") == 3) & (pl.col("b_rk") < min_calib))
        .then(pl.lit(1, dtype=pl.Int8))
        .when((pl.col("bucket") == 1) & (pl.col("b_rk") < cap_near))
        .then(pl.lit(2, dtype=pl.Int8))
        .when((pl.col("bucket") == 2) & (pl.col("b_rk") < cap_edit))
        .then(pl.lit(3, dtype=pl.Int8))
        .when(pl.col("bucket") == 0)
        .then(pl.lit(4, dtype=pl.Int8))
        .when(pl.col("bucket") == 1)
        .then(pl.lit(5, dtype=pl.Int8))
        .when(pl.col("bucket") == 2)
        .then(pl.lit(6, dtype=pl.Int8))
        .otherwise(pl.lit(7, dtype=pl.Int8))
    )

    sel = (
        pool.sort(["group", "prio", "b_rk"])
        .with_columns(g_rk=pl.int_range(0, pl.len()).over("group"))
        .filter(pl.col("g_rk") < max_rivals)
    )

    # Emit exact `lists_r0.parquet` schema: ['group', 'row', 'kind', 'key', 'near', 'logw']
    out_df = sel.select(
        pl.col("group").cast(pl.Int32),
        pl.col("row").cast(pl.Int32),
        pl.col("kind").cast(pl.UInt8),
        pl.col("key").cast(pl.String),
        pl.col("near").cast(pl.Int32),
        pl.lit(0.0, dtype=pl.Float32).alias("logw"),
    ).sort(["group", "row"])

    out_path = OUT_DIR / "lists_s2.parquet"
    out_df.write_parquet(out_path)

    # Audit stats (overall, public groups, heavy >=500 Da, np500 DB rival overlap)
    np500_db = pl.read_parquet(ROOT / "data/tmp/verifier_20261122/np500/table/table.parquet").filter(
        (pl.col("pool") == "db") & (~pl.col("is_true"))
    )
    s2_keys = set(out_df["key"].unique().to_list())
    n_np500_seen_rivals = int(np500_db["ik14"].is_in(list(s2_keys)).sum())
    assert len(s2_keys & np500_truths) == 0, "LEAK: np500 truth found in lists_s2"
    assert len(s2_keys & held) == 0, "LEAK: held_out_key found in lists_s2"

    b_counts = sel.group_by("bucket").len().sort("bucket").to_dicts()
    b_map = {r["bucket"]: r["len"] for r in b_counts}
    tot = sel.height
    stats = {
        "rows": tot,
        "groups": int(out_df["group"].n_unique()),
        "median_per_group": float(out_df.group_by("group").len()["len"].median()),
        "dropped_leak_rows": n_dropped_leak,
        "near_marked_rows": int((out_df["near"] >= 0).sum()),
        "share_np": round(b_map.get(0, 0) / tot, 4),
        "share_near": round(b_map.get(1, 0) / tot, 4),
        "share_edit": round(b_map.get(2, 0) / tot, 4),
        "share_calib": round(b_map.get(3, 0) / tot, 4),
        "np_rows_total": int(b_map.get(0, 0)),
        "np500_db_non_truth_rival_overlap": n_np500_seen_rivals,
        "seconds": round(time.perf_counter() - t0, 2),
    }
    (OUT_DIR / "lists_s2_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2), flush=True)
    return stats


if __name__ == "__main__":
    build_lists_s2()
