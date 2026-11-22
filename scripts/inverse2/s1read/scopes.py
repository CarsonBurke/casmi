"""S1's matched read scopes (CPU, once): the rows S1-A, S1-P and f844f216 are scored on, as the S1 pre-registration
reads them (joint_mean, catalogued keys, as issued).

- np113: S2-ft's np113 rows verbatim (bench's matched np C2 roster, its catalogued rows and truths), with npchem's
  clusters for the bootstrap and the truth's heavy atoms.
- e517: bench's matched e180 roster (whole-source-v2 matched-inverse), its catalogued rows and truths, 517 queries.
  Resampled by query; n_heavy is the truth's.
Columns as `s2ft/read_scopes.py` writes them, so `s2ft/arm_read.Scorer` and its read functions take this file.
usage: scopes.py OUT_PARQUET"""
import sys
from pathlib import Path

import polars as pl
from rdkit import Chem

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "s2ft"))
from read_scopes import COLS, MATCH, QUERIES, keyed  # noqa: E402

from casmi import usage  # noqa: E402

S2FT = Path("/home/marvin/Documents/repositories/casmi/data/tmp/inverse2_20261121/s2ft/read/scopes.parquet")

if __name__ == "__main__":
    out = Path(sys.argv[1])
    with usage.Scope(whole=True) as scope:
        np113 = pl.read_parquet(S2FT).filter(pl.col("scope") == "np113")
        assert np113["qid"].n_unique() == 113
        e = (pl.read_parquet(MATCH / "e180-roster.parquet").filter(pl.col("cat") | pl.col("is_true"))
             .sort("qid", maintain_order=True).rename({"mkey": "have"}))
        e = keyed(e, "have").with_columns(scope=pl.lit("e517")).select(COLS)
        assert e["qid"].n_unique() == 517
        cls = pl.read_parquet(QUERIES, columns=["qid", "cls"]).with_columns(pl.col("qid").cast(pl.UInt32))
        heavy = (e.filter("is_true").group_by("qid").agg(pl.col("smiles").first())
                 .with_columns(n_heavy=pl.col("smiles").map_elements(
                     lambda s: Chem.MolFromSmiles(s).GetNumHeavyAtoms(), pl.Int64)).drop("smiles"))
        e = (e.join(cls, on="qid", how="left", maintain_order="left", validate="m:1")
             .join(heavy, on="qid", how="left", maintain_order="left", validate="m:1")
             .with_columns(fold=pl.lit(None, pl.Int64), cluster=pl.lit(None, np113["cluster"].dtype)))
        frame = pl.concat([np113, e.select(np113.columns).cast(np113.schema)])
        n = (frame.group_by("scope", "qid").agg(rows=pl.len(), truth=pl.col("is_true").any(),
                                                unkeyed=pl.col("mkey").null_count())
             .group_by("scope").agg(pl.col("rows").sum(), queries=pl.len(), truthless=(~pl.col("truth")).sum(),
                                    unkeyed=pl.col("unkeyed").sum()))
        print(n.sort("scope"))
        frame.write_parquet(out)
    print(scope.report())
