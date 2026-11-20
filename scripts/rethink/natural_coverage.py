"""Natural DB coverage of training molecules by library: share of train IK14 present in the 91M DB
(PubChem / COCONUT / LOTUS), with PubChem literature. Standard IK14 join (not metric key): a lower bound.
Prediction: e180 (Enamine HLL-200) >= 90% in PubChem; np-ex ~100% in some DB. Cost: one column scan, ~1 GB."""
import polars as pl

from casmi.usage import process

t = (pl.scan_parquet("data/raw/competition/train.parquet").select("ingest_lib", "inchikey14")
     .unique().collect())
db = (pl.scan_parquet("data/db/structures.parquet").select("ik14", "in_pubchem", "in_coconut", "in_lotus", "pc_literature")
      .join(t.lazy().select(pl.col("inchikey14").alias("ik14")).unique(), on="ik14", how="semi").collect())
j = t.join(db, left_on="inchikey14", right_on="ik14", how="left")
print(j.group_by("ingest_lib").agg(pl.len(), pl.col("in_pubchem").is_not_null().mean().alias("in_db"),
      pl.col("in_pubchem").fill_null(False).mean().alias("pubchem"),
      (pl.col("in_coconut") | pl.col("in_lotus")).fill_null(False).mean().alias("np_db"),
      pl.col("pc_literature").median().alias("lit_med"),
      (pl.col("pc_literature").fill_null(0) == 0).mean().alias("lit0")).sort("len"))
print(process())
