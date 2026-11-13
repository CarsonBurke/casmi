"""Within-query lift of new-DB membership for eval truths vs their candidate pools (data/eval_v2/pool.parquet).

    uv run python -I scripts/data_survey/membership_prior.py --pool data/eval_v2/pool.parquet \
        --queries data/splits/queries.parquet --external data/db/external
"""
import argparse
from pathlib import Path

import duckdb
import polars as pl
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

ap = argparse.ArgumentParser()
ap.add_argument("--pool", type=Path, required=True)
ap.add_argument("--queries", type=Path, required=True)
ap.add_argument("--external", type=Path, required=True)
a = ap.parse_args()

con = duckdb.connect()
con.execute("SET threads=8; SET memory_limit='8GB'")
for s in ("npatlas", "hmdb", "chebi", "lipidmaps"):
    con.execute(f"CREATE TABLE {s} AS SELECT DISTINCT ik14 FROM read_parquet('{a.external}/{s}.parquet') WHERE admissible")
q = pl.read_parquet(a.queries, columns=["pool", "cls", "smiles"]).with_row_index("qid")
q = q.with_columns(tik=pl.col("smiles").map_elements(lambda s: Chem.MolToInchiKey(Chem.MolFromSmiles(s))[:14],
                                                     return_dtype=pl.String))
con.register("q", q.select("qid", "pool", "cls").to_arrow())
# Candidate-level membership flags; truth rows identified by is_true.
con.execute(f"""
CREATE TABLE p AS SELECT qid, ik14, is_true, coalesce(in_coconut,false) OR coalesce(in_lotus,false) AS np_db,
  coalesce(pc_sids,0) AS pc_sids,
  ik14 IN (SELECT ik14 FROM hmdb) AS hmdb, ik14 IN (SELECT ik14 FROM chebi) AS chebi,
  ik14 IN (SELECT ik14 FROM lipidmaps) AS lipidmaps, ik14 IN (SELECT ik14 FROM npatlas) AS npatlas
FROM read_parquet('{a.pool}')""")
print(con.execute("SELECT count(*), count(DISTINCT qid), sum(is_true::INT) FROM p").fetchall())
print(con.execute("SELECT min(qid), max(qid) FROM p").fetchall(), q.height)
for flag in ("hmdb", "chebi", "lipidmaps", "npatlas", "np_db"):
    r = con.execute(f"""
      WITH per AS (
        SELECT qid, avg({flag}::INT) AS cand_rate, max(CASE WHEN is_true THEN {flag}::INT END) AS truth_in,
               count(*) AS n, sum({flag}::INT) AS n_flag
        FROM p GROUP BY qid HAVING sum(is_true::INT) > 0)
      SELECT q.pool, q.cls, count(*) AS nq, avg(truth_in) AS truth_rate, avg(cand_rate) AS cand_rate,
             median(n_flag) AS med_flagged_cands, median(n) AS med_cands
      FROM per JOIN q USING (qid) GROUP BY 1, 2 ORDER BY 1, 2""").pl()
    print(flag); print(r)
# Conditional on popularity: within the top-pc_sids decile of each query's pool.
r = con.execute("""
  WITH ranked AS (SELECT *, percent_rank() OVER (PARTITION BY qid ORDER BY pc_sids) AS pr FROM p),
  per AS (SELECT qid, avg(hmdb::INT) FILTER (WHERE pr >= 0.9) AS cand_rate_top,
                 max(CASE WHEN is_true THEN hmdb::INT END) AS truth_in,
                 max(CASE WHEN is_true THEN pr END) AS truth_pr
          FROM ranked GROUP BY qid HAVING sum(is_true::INT) > 0)
  SELECT q.pool, q.cls, avg(truth_in) AS truth_hmdb, avg(cand_rate_top) AS top_decile_cand_hmdb, avg(truth_pr) AS truth_sid_pct
  FROM per JOIN q USING (qid) GROUP BY 1,2 ORDER BY 1,2""").pl()
print("hmdb vs popularity top decile"); print(r)

# Structure-only rankers: truth reciprocal rank (ties broken pessimistically) and recall@25.
def rr(order: str) -> pl.DataFrame:
    return con.execute(f"""
      WITH r AS (SELECT qid, is_true, rank() OVER (PARTITION BY qid ORDER BY {order}) AS rk,
                        count(*) OVER (PARTITION BY qid ORDER BY {order} RANGE BETWEEN CURRENT ROW AND CURRENT ROW) AS ties
                 FROM p),
      t AS (SELECT qid, min(rk + ties - 1) AS rank FROM r WHERE is_true GROUP BY qid)
      SELECT q.pool, q.cls, count(*) AS nq, avg(CASE WHEN rank <= 25 THEN 1.0 / rank ELSE 0 END) AS mrr25,
             avg((rank <= 25)::INT) AS r25, median(rank) AS med_rank
      FROM t JOIN q USING (qid) WHERE q.cls IN ('C1', 'C2') GROUP BY 1, 2 ORDER BY 1, 2""").pl()

for name, order in [("pc_sids", "pc_sids DESC"),
                    ("np_db>pc_sids", "np_db::INT DESC, pc_sids DESC"),
                    ("hmdb>pc_sids", "hmdb::INT DESC, pc_sids DESC"),
                    ("np_db>hmdb|chebi>pc_sids", "np_db::INT DESC, (hmdb OR chebi)::INT DESC, pc_sids DESC"),
                    ("np_db>hmdb>chebi>pc_sids", "np_db::INT DESC, hmdb::INT DESC, chebi::INT DESC, pc_sids DESC")]:
    print(name); print(rr(order))
