"""c2 (writer_canon) and F (f0 step 4737) standalone on the D eval queries they already read over whole buckets.

    python scripts/toys/discriminate/baselines.py

Both were trained with every evaluation query held out (data/splits/queries.parquet), so these truths are clean for
them; their series neighbours were trained. Rows: the store rows of the truth's formula bucket (the toy's lists);
rows the scorer has no score for rank below a scored truth, and an unscored truth is a miss
(`casmi.metric.grouped_rr`; an earlier version tied unscored rivals with the truth). c2: the 45 D queries of
`data/aligned/cands_bucket` (BUCKET_DRAW); F: the 32 of them in basin's eval400 read (np-ex).
Writes baselines.parquet: per (scorer, band, core, mol_id) rr and truth_scored.
"""

from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path("/home/marvin/Documents/repositories/casmi")
OUT = ROOT / "data/tmp/toys_20261119/discriminate"
BANDS = {"all": None, "far": (0, .5), "mid": (.5, .7), "near": (.7, 2)}


def score_lists(z: pl.DataFrame) -> pl.DataFrame:
    """Per query (rows contiguous by mol_id): RR@25 by `casmi.metric.grouped_rr` (an unscored rival ranks below a
    finite truth; an unscored truth is a miss), and whether the truth was scored."""
    from casmi.metric import grouped_rr

    mol = z["mol_id"].to_numpy()
    starts = np.flatnonzero(np.r_[True, mol[1:] != mol[:-1]])
    sc = z["score"].cast(pl.Float64).fill_null(float("nan")).to_numpy()
    tru = z["is_true"].to_numpy()
    scored = np.logical_or.reduceat(tru & ~np.isnan(sc), starts)
    return pl.DataFrame({"mol_id": mol[starts], "rr": grouped_rr(starts, tru, sc), "truth_scored": scored})


def main() -> None:
    from casmi.e2s.evaluate import SPLIT_QUERIES
    from casmi.queries import read_queries

    sq = read_queries(SPLIT_QUERIES).select(pl.col("qid").cast(pl.UInt32).alias("eqid"), pl.col("mol_id").cast(pl.UInt32))
    q = pl.read_parquet(OUT / "queries.parquet").filter(pl.col("tier") == "D").select("qid", "mol_id")
    lists = pl.read_parquet(OUT / "lists.parquet").join(q, on="qid")
    riv = pl.read_parquet(OUT / "rivals.parquet", columns=["row", "core"])
    lists = lists.join(riv, on="row", how="left").with_columns(pl.col("core").fill_null(0))
    table = pl.read_parquet(ROOT / "data/aligned/cands_bucket/table.parquet").with_row_index("i")
    c2 = pl.read_parquet(ROOT / "runs/aligned/c2/bucket/scores/writer_canon.parquet")
    assert c2.height == table.height
    sources = {"c2": table.with_columns(score=c2["score"])}
    ft = pl.read_parquet(ROOT / "data/tmp/basin_20261119/cands_eval400/table.parquet")
    fs = pl.read_parquet(ROOT / "data/tmp/basin_20261119/fread_eval400/scores/f_ll.parquet")
    sources["F"] = ft.join(fs, on=["qid", "ik14"], how="left")
    rows = []
    for name, t in sources.items():
        t = t.filter(pl.col("row") >= 0).rename({"qid": "eqid"}).join(sq, on="eqid").select("mol_id", "row", "score")
        x = lists.join(t, on=["mol_id", "row"], how="left")
        have = t.select("mol_id").unique()
        x = x.join(have, on="mol_id", how="semi")  # queries the scorer read
        for band, lim in BANDS.items():
            y = x if lim is None else x.filter(pl.col("is_true") | ((pl.col("tan") >= lim[0]) & (pl.col("tan") < lim[1])))
            for core in (None, True):
                z = (y if core is None else y.filter(pl.col("is_true") | (pl.col("core") > 0))).sort("mol_id")
                rows.append(score_lists(z).with_columns(scorer=pl.lit(name), band=pl.lit(band), core=pl.lit(core is not None)))
    out = pl.concat(rows)
    out.write_parquet(OUT / "baselines.parquet")
    print(out.group_by("scorer", "band", "core").agg(n=pl.len(), rr=pl.col("rr").mean(), top1=(pl.col("rr") == 1).mean(),
                                                      truth_unscored=(~pl.col("truth_scored")).mean()).sort("scorer", "core", "band"))


if __name__ == "__main__":
    main()
