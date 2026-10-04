"""Which PubChem depositors single out the eval's true structures (`pc_sids`, the deposited-substance
count, is the ranker's strongest feature).

Eval queries are public library spectra, so their structures were deposited in PubChem by the spectral
libraries themselves (MoNA, MassBank, ...); a hidden-test truth, a structure without public spectra, was
not. A source whose deposits are far commoner among eval truths than among the candidates they compete
with (each query's stage-1 top 25 negatives) is a leak of the eval, not a prior. Per source: the share
of truths (by pool and class) and of competitors it deposited, and their ratio.

    uv run python -m casmi.studies.sid_sources --ranked data/eval_v2/ranked_v3_frag_hn.parquet
"""

from __future__ import annotations

import argparse
from pathlib import Path

import duckdb
import polars as pl

from casmi.queries import read_queries

ROOT = Path(__file__).resolve().parents[3]
PC = ROOT / "data/raw/pubchem"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ranked", type=Path, required=True)
    ap.add_argument("--pool", type=Path, default=ROOT / "data/eval_v2/pool.parquet")
    ap.add_argument("--queries", type=Path, default=ROOT / "data/splits/queries.parquet")
    ap.add_argument("--competitors", type=int, default=25)
    ap.add_argument("--out", type=Path, default=ROOT / "data/eval_v2/studies/sid_sources.parquet")
    args = ap.parse_args()

    queries = read_queries(args.queries).select(pl.col("qid").cast(pl.UInt32), "pool", "cls")
    ranked = (pl.scan_parquet(args.ranked)
              .with_columns(pl.col("rank_score").rank("ordinal", descending=True).over("qid").alias("r"))
              .filter(pl.col("is_true") | (pl.col("r") <= args.competitors))
              .select("qid", "ik14", "is_true").collect())
    rows = ranked.join(queries, on="qid").with_columns(
        pl.when("is_true").then(pl.col("pool") + "/" + pl.col("cls")).otherwise(pl.lit("competitor")).alias("group"))
    con = duckdb.connect()
    con.register("ik", rows.select("ik14").unique().to_arrow())
    print("cid -> ik14")
    con.execute(f"""
        CREATE TABLE cid_ik AS SELECT cid, left(ikey, 14) AS ik14
        FROM read_csv('{PC / "CID-InChI-Key.gz"}', delim='\\t', header=false, quote='', escape='',
                      columns={{'cid': 'BIGINT', 'inchi': 'VARCHAR', 'ikey': 'VARCHAR'}})
        WHERE left(ikey, 14) IN (SELECT ik14 FROM ik)
    """)
    print("sid -> source")
    by_source = con.execute(f"""
        SELECT DISTINCT c.ik14, s.source
        FROM read_csv('{PC / "SID-Map.gz"}', delim='\\t', header=false, quote='', escape='', null_padding=true, auto_detect=false,
                      columns={{'sid': 'BIGINT', 'source': 'VARCHAR', 'registry': 'VARCHAR', 'cid': 'BIGINT'}}) s
        JOIN cid_ik c USING (cid)
    """).pl()
    n = rows.group_by("group").agg(pl.col("ik14").n_unique().alias("n"))
    hits = (rows.select("group", "ik14").unique().join(by_source, on="ik14")
            .group_by("source", "group").len()
            .join(n, on="group").with_columns((pl.col("len") / pl.col("n")).alias("share"))
            .pivot(on="group", index="source", values="share").fill_null(0.0))
    truth = [c for c in hits.columns if "/" in c]
    hits = hits.with_columns(pl.mean_horizontal(truth).alias("truth_mean")).with_columns(
        ((pl.col("truth_mean") + 1e-3) / (pl.col("competitor") + 1e-3)).alias("ratio")).sort("truth_mean", descending=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    hits.write_parquet(args.out)
    with pl.Config(tbl_rows=60, tbl_cols=12, fmt_str_lengths=50, tbl_width_chars=220):
        print(n.sort("group"))
        print(hits.filter(pl.col("truth_mean") > 0.02).sort("ratio", descending=True).head(60))


if __name__ == "__main__":
    main()
