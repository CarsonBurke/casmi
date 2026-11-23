"""S2-ft's per-arm read scopes (CPU, once): the candidate rows every arm is scored on, keyed and labelled, so the GPU
job only scores and the read is a group-by.

Scopes (row order is the scoring order; rows contiguous by query):
- np113: bench's matched np C2 roster (whole-source-v2 matched-inverse), its catalogued rows and truths: the
  registered primary (catalogue, as issued), 271,600 rows.
- np250: the np-example queries' S2o-nbL shortlist rows (C1 40, C2 113, C3 97), those whose truth it lists (248).
- e180: the e180 queries' shortlist rows, those whose truth it lists (forgetting; the matched e180 517 roster is
  2.9M rows, read only for a final arm).
- pubc2: pub C2's shortlist rows, those whose truth it lists (forgetting).
A shortlist query whose truth is not listed scores 0 under every arm, so it drops out of every paired delta.
Columns: scope, qid, ik14, smiles, formula, is_true, mkey (metric key; null where RDKit gives none: one slot each),
cls, and for np queries fold (npchem's folds), cluster (its Tanimoto/scaffold cluster) and n_heavy.
usage: read_scopes.py OUT_PARQUET"""
import sys
from pathlib import Path

import numpy as np
import polars as pl
from rdkit import Chem

from casmi import usage
from casmi.eval.candidates import metric_keys

D = Path("/home/marvin/Documents/repositories/casmi/data")
MATCH = D / "tmp/bench_20261120/refit/whole-source-v2/matched-inverse"
ROSTER = D / "tmp/inverse2_20261121/shortlist/roster.parquet"
QUERIES = D / "tmp/ranker_20261121/queries.parquet"
POOL, POOL_ROW = D / "eval_v2g/pool.parquet", D / "tmp/anatomy_20261120/s2/pool_row.npy"
FOLDS = D / "e2s/npft/v1/folds.parquet"
COLS = ["scope", "qid", "ik14", "smiles", "formula", "is_true", "mkey"]


def keyed(frame: pl.DataFrame, have: str | None) -> pl.DataFrame:
    """mkey from `have` where set, else the project key store's metric key of the drawing."""
    need = frame if have is None else frame.filter(pl.col(have).fill_null("") == "")
    keys = metric_keys(need["smiles"].to_list(), 8).rename({"key": "mk"})
    out = frame.join(keys, on="smiles", how="left", maintain_order="left", validate="m:1")
    mk = pl.col("mk") if have is None else pl.when(pl.col(have).fill_null("") != "").then(have).otherwise("mk")
    return out.with_columns(mkey=mk).drop("mk", *([have] if have else []))


if __name__ == "__main__":
    out = Path(sys.argv[1])
    with usage.Scope(whole=True) as scope:
        np113 = (pl.read_parquet(MATCH / "np-roster.parquet").filter(pl.col("cat") | pl.col("is_true"))
                 .sort("qid", maintain_order=True).rename({"mkey": "have"}))
        np113 = keyed(np113, "have").with_columns(scope=pl.lit("np113")).select(COLS)
        q = pl.read_parquet(QUERIES, columns=["qid", "pool", "cls"]).with_columns(pl.col("qid").cast(pl.UInt32))
        roster = pl.read_parquet(ROSTER)
        truth = pl.read_parquet(POOL, columns=["qid", "ik14", "is_true"])[np.load(POOL_ROW)]
        assert (truth["ik14"] == roster["ik14"]).all() and (truth["qid"].cast(pl.UInt32) == roster["qid"]).all()
        short = roster.with_columns(truth["is_true"]).join(q, on="qid", how="left", maintain_order="left")
        parts = [np113]
        for name, pred in (("np250", pl.col("pool") == "np"), ("e180", pl.col("pool") == "e180"),
                           ("pubc2", (pl.col("pool") == "pub") & (pl.col("cls") == "C2"))):
            # queries whose truth is not on the shortlist score 0 under every arm: dropped (the "known" read)
            f = short.filter(pred & pl.col("is_true").any().over("qid")).sort("qid", maintain_order=True)
            parts.append(keyed(f, None).with_columns(scope=pl.lit(name)).select(COLS))
        frame = pl.concat(parts)
        # per-query labels: class, and for the np-examples npchem's fold and cluster and the truth's heavy atoms
        qkey = pl.read_parquet(D / "splits/queries.parquet", columns=["key", "smiles"]).with_row_index("qid").with_columns(
            pl.col("qid").cast(pl.UInt32))
        folds = pl.read_parquet(FOLDS, columns=["key", "fold", "cluster"])
        labels = (q.select("qid", "cls").join(qkey, on="qid", how="left")
                  .join(folds, on="key", how="left").drop("key"))
        npq = labels.filter(pl.col("fold").is_not_null())
        assert npq.height == 250 and npq["fold"].value_counts()["count"].to_list() == [50] * 5
        labels = labels.with_columns(n_heavy=pl.when(pl.col("fold").is_not_null()).then(
            pl.col("smiles").map_elements(lambda s: Chem.MolFromSmiles(s).GetNumHeavyAtoms(), pl.Int64))).drop("smiles")
        frame = frame.join(labels, on="qid", how="left", maintain_order="left", validate="m:1")
        assert frame.filter(pl.col("scope").is_in(["np113", "np250"]))["fold"].null_count() == 0
        n = (frame.group_by("scope", "qid").agg(rows=pl.len(), truth=pl.col("is_true").any(), unkeyed=pl.col("mkey").null_count())
             .group_by("scope").agg(pl.col("rows").sum(), queries=pl.len(), truthless=(~pl.col("truth")).sum(),
                                    unkeyed=pl.col("unkeyed").sum()))
        print(n.sort("scope"))
        assert frame.filter(pl.col("scope") == "np113")["qid"].n_unique() == 113
        assert frame.filter(pl.col("scope") == "np250")["qid"].n_unique() == 248
        frame.write_parquet(out)
    print(scope.report())
