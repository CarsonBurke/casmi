"""Popularity-matched depositor enrichment: PubChem rows only, within literature bins; one truth row per query."""
import polars as pl

OUT = "data/tmp/rethink_20261120"
rows = pl.read_parquet(f"{OUT}/dep_rows.parquet").filter(pl.col("in_pubchem").fill_null(False))
dep = pl.read_parquet(f"{OUT}/dep_ik14_source.parquet")
dep = dep.filter(~pl.col("source").str.contains("MoNA|MassBank|GNPS|HMDB|NIST|Metabolomics|ChEBI|LIPID|NPAtlas|MetaboLights|BMRB|Golm|ReSpect|RIKEN|MSDIAL|MassIVE"))
rows = rows.with_columns(grp=pl.when("is_true").then(pl.lit("truth")).otherwise(pl.lit("comp")),
                         lit=pl.col("pc_literature").fill_null(0))
for pool, lo, hi in [("np", 0, 10), ("np", 0, 100), ("e180", 0, 0)]:
    r = rows.filter((pl.col("pool") == pool) & pl.col("lit").is_between(lo, hi)).select("qid", "ik14", "grp").unique(["qid", "ik14"])
    n = r.group_by("grp").agg(pl.col("ik14").n_unique().alias("n"))
    s = (r.join(dep, on="ik14").group_by("source", "grp").agg(pl.col("ik14").n_unique().alias("k"))
         .join(n, on="grp").with_columns(share=pl.col("k") / pl.col("n"))
         .pivot(on="grp", index="source", values="share").fill_null(0.0)
         .with_columns(ratio=(pl.col("truth") + 1e-3) / (pl.col("comp") + 1e-3)))
    print(pool, f"lit {lo}-{hi}", n.sort("grp"))
    with pl.Config(tbl_rows=15, fmt_str_lengths=45):
        print(s.filter(pl.col("truth") > .1).sort("ratio", descending=True).head(12))
    # queries where truth present in this bin: how often is truth the only/one of few rows deposited by top source
