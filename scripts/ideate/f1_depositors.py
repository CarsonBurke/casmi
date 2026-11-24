"""F1 build: PubChem depositor sources for the top-200 W1+2q rows of eval pub/np C1/C2 queries.

Record: docs/experiments/2026-11-23_ideate_selection-and-ionisation-falsifiers.md (F1). CPU only.
Streams CID-InChI-Key.gz and SID-Map.gz through duckdb with the hash join built on the kept keys
(the build-side optimiser is off, as in data/tmp/rethink_20261120/depositors.py, whose first run built on SID-Map).
"""

import duckdb
import polars as pl

from casmi.usage import Scope, process

ROOT = "/home/marvin/Documents/repositories/casmi"
PC = f"{ROOT}/data/raw/pubchem"
OUT = f"{ROOT}/data/tmp/ideate_20261123"
TOP = 200


def main() -> None:
    scope = Scope()
    q = (pl.read_parquet(f"{ROOT}/data/eval_lists/v1/queries.parquet", columns=["qid", "pool", "cls"])
         .filter(pl.col("pool").is_in(["pub", "np"]) & pl.col("cls").is_in(["C1", "C2"])))
    rows = (pl.scan_parquet(f"{ROOT}/data/eval_lists/v1/rows.parquet")
            .filter((pl.col("source") == "listed") & pl.col("is_key_rep").fill_null(False))
            .select("qid", "ik14", "metric_key", "weight2_score", "is_true", "pc_literature", "pc_patents",
                    "pc_synonyms", "in_pubchem", "in_coconut", "in_lotus", "in_library", "generated")
            .join(q.lazy(), on="qid")
            .sort(["qid", "weight2_score"], descending=[False, True])
            .with_columns(pl.int_range(1, pl.len() + 1).over("qid").alias("r"))
            .filter(pl.col("r") <= TOP)
            .collect())
    rows.write_parquet(f"{OUT}/f1_rows.parquet")
    print("rows", rows.shape, rows["qid"].n_unique(), process(), flush=True)
    con = duckdb.connect()
    con.execute("SET threads=4")
    con.execute("SET memory_limit='2GB'")
    con.execute("SET preserve_insertion_order=false")
    con.register("ik", rows.select("ik14").unique().to_arrow())
    con.execute(f"""
        CREATE TABLE cid_ik AS SELECT cid, left(ikey, 14) AS ik14
        FROM read_csv('{PC}/CID-InChI-Key.gz', delim='\\t', header=false, quote='', escape='',
                      columns={{'cid': 'BIGINT', 'inchi': 'VARCHAR', 'ikey': 'VARCHAR'}})
        WHERE left(ikey, 14) IN (SELECT ik14 FROM ik)
    """)
    print("cids", con.execute("select count(*) from cid_ik").fetchone(), process(), flush=True)
    con.execute("SET disabled_optimizers='join_order,build_side_probe_side'")
    dep = con.execute(f"""
        SELECT DISTINCT c.ik14, s.source
        FROM read_csv('{PC}/SID-Map.gz', delim='\\t', header=false, quote='', escape='', null_padding=true,
                      auto_detect=false,
                      columns={{'sid': 'BIGINT', 'source': 'VARCHAR', 'registry': 'VARCHAR', 'cid': 'BIGINT'}}) s
        JOIN cid_ik c USING (cid)
    """).pl()
    dep.write_parquet(f"{OUT}/f1_dep.parquet")
    print("pairs", dep.height, process(), "scope", scope.report(), flush=True)


if __name__ == "__main__":
    main()
