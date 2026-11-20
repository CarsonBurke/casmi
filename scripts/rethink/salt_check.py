"""Share of training molecules whose answer SMILES (the metric's form) is multi-component or charged, per library.
Prediction: e180 < 1% multi-component; host normalisation probably strips salts. Cost: seconds."""
import polars as pl

t = (pl.scan_parquet("data/raw/competition/train.parquet").select("ingest_lib", "normalized_smiles", "inchikey14")
     .unique(["ingest_lib", "inchikey14"]).collect())
s = t.with_columns(multi=pl.col("normalized_smiles").str.contains(r"\.", literal=False),
                   charged=pl.col("normalized_smiles").str.contains(r"\+|\-\]", literal=False))
print(s.group_by("ingest_lib").agg(pl.len(), pl.col("multi").mean(), pl.col("charged").mean()).sort("len"))
print(s.filter(pl.col("multi") & pl.col("ingest_lib").is_in(["enveda-180", "enveda-np-examples"])).head(10)["normalized_smiles"].to_list())
