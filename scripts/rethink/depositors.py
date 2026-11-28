"""Does a PubChem depositor signal separate hidden-like truths from their real competitors beyond popularity?

Hypothesis (docs/ideas/physical-sample-prior.md, never measured as such): every hidden truth is a physical sample, so a truth is
in some sample collection (Enamine HLL for e180-like, NP-standard vendors for NP standards). A depositor
membership prior is then a selection model, not popularity.

Rows: truths and W1 top-25 competitors (eval_v2g ranked_v3frag_g_s2) for np (np-ex: hidden acquisition) and
e180. Per depositor: share of truths and of competitors deposited; then, within pc_literature bins, the
truth/competitor ratio for each depositor group (spectral-library depositors excluded as leaks).

Prediction: np-ex truths deposited by NP-standard vendors >= .8 vs competitors <= .3, ratio falling to ~1.5-2 within
literature bins (popularity confound). e180 truths: Enamine >= .9 vs competitors ~.5 (competitors are Enamine-
like too). Cost: two gzip scans (7.4 + 3.6 GB) in duckdb, ~0.2 CPU-h, 4 threads; peak RSS ~2 GB.
Run 1: 161 CPU-s, 24 GB anon peak, a defect: the ranked table was materialised whole for a window rank (41.5M rows)
and duckdb built its hash join on SID-Map (it estimates a gzip CSV at ~42 rows). Run 2: streamed top-25 and truth rows (`stream.py`), duckdb memory_limit 1.5 GB,
4 threads, insertion order off; the joins build on the 2k-key / 51k-CID side and stream the gzips. Predict peak
<= 2.5 GB (minimum: one row group plus 0.3M kept rows, ~0.5 GB, plus duckdb's buffers); same outputs.
"""

import duckdb
import polars as pl
from stream import rows_for, top_k

from casmi.usage import Scope, process

ROOT = "/home/marvin/Documents/repositories/casmi"
PC = f"{ROOT}/data/raw/pubchem"
OUT = f"{ROOT}/data/tmp/rethink_20261120"


def main() -> None:
    scope = Scope()
    q = pl.read_parquet(f"{ROOT}/data/splits/queries.parquet").with_row_index("qid").select(
        pl.col("qid").cast(pl.UInt32), "pool", "cls").filter(pl.col("pool").is_in(["np", "e180"]))
    path = f"{ROOT}/data/eval_v2g/ranked_v3frag_g_s2.parquet"
    top = (top_k(path, 25, "rank_score", ["ik14", "is_true"], qids=set(q["qid"].to_list()))
           .with_columns(pl.int_range(1, pl.len() + 1, dtype=pl.UInt32).over("qid").alias("r")))
    truths = rows_for(path, top.select("qid", "ik14"), ["is_true"], extra=pl.col("is_true")).filter(pl.col("is_true"))
    ranked = (pl.concat([top.select("qid", "ik14", "is_true", "r"),
                         truths.join(top, on=["qid", "ik14"], how="anti")
                         .select("qid", "ik14", "is_true", pl.lit(None, pl.UInt32).alias("r"))])
              .sort("qid", "r", nulls_last=True))
    print("ranked", ranked.shape, process(), flush=True)
    meta = rows_for(f"{ROOT}/data/eval_v2g/pool.parquet", ranked,
                    ["pc_literature", "in_pubchem", "in_coconut", "in_lotus", "generated"])
    rows = ranked.join(meta, on=["qid", "ik14"], how="left").join(q, on="qid")
    rows.write_parquet(f"{OUT}/dep_rows.parquet")
    con = duckdb.connect()
    con.execute("SET threads=4")
    con.execute("SET memory_limit='1.5GB'")
    con.execute("SET preserve_insertion_order=false")
    con.register("ik", rows.select("ik14").unique().to_arrow())
    con.execute(f"""
        CREATE TABLE cid_ik AS SELECT cid, left(ikey, 14) AS ik14
        FROM read_csv('{PC}/CID-InChI-Key.gz', delim='\\t', header=false, quote='', escape='',
                      columns={{'cid': 'BIGINT', 'inchi': 'VARCHAR', 'ikey': 'VARCHAR'}})
        WHERE left(ikey, 14) IN (SELECT ik14 FROM ik)
    """)
    print("cids", con.execute("select count(*) from cid_ik").fetchone(), process(), flush=True)
    # duckdb estimates a gzip CSV at ~42 rows and so builds the join's hash table on SID-Map (the whole file, which
    # was run 1's 24 GB); with the join-order and build-side optimisers off it builds on the 51k CIDs and streams.
    con.execute("SET disabled_optimizers='join_order,build_side_probe_side'")
    dep = con.execute(f"""
        SELECT DISTINCT c.ik14, s.source
        FROM read_csv('{PC}/SID-Map.gz', delim='\\t', header=false, quote='', escape='', null_padding=true,
                      auto_detect=false,
                      columns={{'sid': 'BIGINT', 'source': 'VARCHAR', 'registry': 'VARCHAR', 'cid': 'BIGINT'}}) s
        JOIN cid_ik c USING (cid)
    """).pl()
    dep.write_parquet(f"{OUT}/dep_ik14_source.parquet")
    print("pairs", dep.height, process(), "scope", scope.report())


if __name__ == "__main__":
    main()
