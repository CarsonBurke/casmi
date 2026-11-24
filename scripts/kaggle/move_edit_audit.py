"""What S2o-nbL's answers lose and gain without the NP-seeded (unguided) move edits (the lead's low-priority audit,
d619e16c; generate/edits.py MOVABLE): bench v3 dev, the lab incumbent `inc`@600 out of fold, scores held fixed.

A row leaves with the edits when it is an unguided move-edit product that retrieval did not also return (not in the
base pool's retrieved candidates, data/eval_v2/candidates.parquet): every database member among the move products is
also retrieved, so only these rows are the edits' own. Each query's answer list is its distinct metric keys ordered by
their best surviving drawing; RR@25 at the key (best of spellings), paired against the full list, by pool x truth
NP-database membership. Holding scores fixed leaves out the context features' shift and the top-500 cut's refill; both
are second order for a removal of about 2% of the shortlist's rows. Also counts the rows' share of the whole pool (what
dropping the edits saves at serving).

usage: move_edit_audit.py OUT_DIR
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

DATA = Path("/home/marvin/Documents/repositories/casmi/data")
LAB = DATA / "tmp/ranker_20261121"
POOL = DATA / "eval_v2g/pool.parquet"
RETRIEVED = DATA / "eval_v2/candidates.parquet"
ROW = DATA / "tmp/anatomy_20261120/s2/pool_row.npy"
CUT = 25


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    args = ap.parse_args()

    import numpy as np
    import polars as pl

    rows = pl.read_parquet(LAB / "rows_full.parquet", columns=["qid", "ik14", "mkey", "is_true"])
    def own_edits(frame: pl.LazyFrame) -> pl.LazyFrame:
        """`frame`'s unguided move products that retrieval did not also return, as a boolean column `move`."""
        move = pl.col("generated") & (pl.col("edit_kind") == "move") & ~pl.col("guided")
        moved = frame.filter(move).select("qid", "ik14")
        retrieved = pl.scan_parquet(RETRIEVED).select("qid", "ik14").join(moved, on=["qid", "ik14"], how="semi")
        own = moved.join(retrieved, on=["qid", "ik14"], how="anti").with_columns(move=pl.lit(True))
        return frame.join(own, on=["qid", "ik14"], how="left", maintain_order="left").with_columns(
            pl.col("move").fill_null(False))

    whole = own_edits(pl.scan_parquet(POOL).select("qid", "ik14", "generated", "edit_kind", "guided")).select(
        pl.len(), pl.col("move").sum()).collect()
    pool = own_edits(pl.read_parquet(POOL, columns=["qid", "ik14", "generated", "edit_kind", "guided"])[np.load(ROW)]
                     .lazy()).collect()
    assert pool.select("qid", "ik14").equals(rows.select(pl.col("qid").cast(pool["qid"].dtype), "ik14"))
    fit = json.loads((LAB / "arms/inc/fit.json").read_text())
    score = np.asarray(np.load(LAB / "arms/inc/oof.npy", mmap_mode="r")[fit["ladder"].index(600)])
    t = rows.with_columns(score=pl.Series(score), move=pool["move"]).filter(pl.col("mkey") != "")
    q = pl.read_parquet(LAB / "queries.parquet", columns=["qid", "pool", "member"]).with_columns(
        pl.col("qid").cast(rows["qid"].dtype))

    def rr(keep: pl.Expr) -> pl.DataFrame:
        k = (t.filter(keep).group_by("qid", "mkey").agg(pl.col("score").max(), pl.col("is_true").any())
             .with_columns(rank=pl.col("score").rank("ordinal", descending=True).over("qid")))
        hit = k.filter(pl.col("is_true") & (pl.col("rank") <= CUT)).group_by("qid").agg((1 / pl.col("rank").min()).alias("rr"))
        return q.join(hit, on="qid", how="left").with_columns(pl.col("rr").fill_null(0.0))

    base = rr(pl.lit(True))
    rng = np.random.default_rng(0)
    out = {"pool_rows": int(whole[0, 0]), "pool_edit_rows": int(whole[0, 1]), "shortlist_rows": t.height,
           "shortlist_edit_rows": int(t["move"].sum()), "shortlist_edit_truth_rows": int((t["move"] & t["is_true"]).sum())}
    d = base.join(rr(~pl.col("move")).select("qid", pl.col("rr").alias("rr_drop")), on="qid").with_columns(
        delta=pl.col("rr_drop") - pl.col("rr"))
    cells = {}
    for (p, m), g in d.group_by("pool", "member"):
        x = g["delta"].to_numpy()
        boot = rng.choice(x, (2000, len(x))).mean(1)
        cells[f"{p}/{'member' if m else 'non-member'}"] = {
            "n": len(x), "delta": float(x.mean()), "ci90": [float(np.quantile(boot, .05)), float(np.quantile(boot, .95))],
            "worse": int((x < 0).sum()), "better": int((x > 0).sum())}
    out["drop_edits"] = dict(sorted(cells.items()))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
