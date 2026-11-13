"""Recover truths for the visible (training-placeholder) test spectra and score a kernel CSV on them."""
import sys
import polars as pl
from casmi.chem import metric_key
from casmi.metric import reciprocal_rank

test = pl.read_parquet("data/raw/competition/test.parquet").select("molecule_id", "precursor_mz", "ms2_mzs")
train = pl.scan_parquet("data/raw/competition/train.parquet").select(
    "inchikey14", "normalized_smiles", "ingest_lib", "precursor_mz", "ms2_mzs")
key = lambda df: df.with_columns(pl.col("ms2_mzs").list.head(8).list.eval(pl.element().round(4)).alias("k"),
                                pl.col("precursor_mz").round(4).alias("p"))
tr = key(train).join(key(test.lazy()).select("p", "k", "molecule_id"), on=["p", "k"]).collect()
truth = tr.group_by("molecule_id").agg(pl.col("normalized_smiles").first(), pl.col("inchikey14").n_unique().alias("n_ik"),
                                       pl.col("ingest_lib").first())
print("matched", truth.height, "of", test["molecule_id"].n_unique(), "ambiguous", (truth["n_ik"] > 1).sum())
print(truth["ingest_lib"].value_counts())
truth.write_parquet(sys.argv[2])
sub = pl.read_csv(sys.argv[1]).join(truth, on="molecule_id")
rr = [reciprocal_rank(s.split(";"), metric_key(t)) for s, t in zip(sub["smiles"], sub["normalized_smiles"])]
sub = sub.with_columns(pl.Series("rr", rr))
print("visible MRR", sub["rr"].mean(), "top1", (sub["rr"] == 1).mean())
print(sub.group_by("ingest_lib").agg(pl.col("rr").mean(), pl.len()))
