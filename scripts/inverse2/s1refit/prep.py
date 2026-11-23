"""S1-P's stage-1 refit inputs (CPU): s1stage2/score.py's S1-P scores of the guided pool (eval_v2g, columns
*_own) as casmi.rank score tables in each pool's row order, so `rank.aligned` stacks them without a join:
- eval_v2g: the guided pool, every row (the [F] guided stage-1 refit);
- eval_v2: the unguided pool, a subset of the guided one by (qid, ik14) (the [A] stage-1 refit).
Asserts every pool row is scored exactly once.
usage: prep.py POOL_SCORES OUT_DIR"""
import sys
from pathlib import Path

import polars as pl

D = Path("/home/marvin/Documents/repositories/casmi/data")
COLS = ("inv_mean", "inv_max", "xe_mean", "xe_max", "joint_mean", "joint_max")
KEYS = ["qid", "ik14"]

if __name__ == "__main__":
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    s = pl.read_parquet(src, columns=KEYS + [f"{c}_own" for c in COLS]).rename({f"{c}_own": c for c in COLS})
    s = s.with_columns(pl.col("qid").cast(pl.UInt32), *(pl.col(c).cast(pl.Float32) for c in COLS))
    assert s.select(KEYS).is_duplicated().sum() == 0
    for name, pool in (("eval_v2g", D / "eval_v2g/pool.parquet"), ("eval_v2", D / "eval_v2/pool.parquet")):
        keys = pl.read_parquet(pool, columns=KEYS)
        t = keys.join(s, on=KEYS, how="left", maintain_order="left")
        assert t.height == keys.height and t["inv_mean"].null_count() == 0, (name, t["inv_mean"].null_count())
        t.write_parquet(out / f"{name}-inv_s1p.parquet")
        print(name, t.height, {c: round(float(t[c].mean()), 4) for c in COLS}, flush=True)
