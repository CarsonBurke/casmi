import polars as pl

OUT = "data/tmp/rethink_20261120"
rows = pl.read_parquet(f"{OUT}/dep_rows.parquet")
dep = pl.read_parquet(f"{OUT}/dep_ik14_source.parquet")
LEAK = ["MoNA", "MassBank", "GNPS", "HMDB", "NIST", "Metabolomics Workbench", "ChEBI", "LIPID MAPS", "NPAtlas", "MassBank of North America (MoNA)", "MassBank Europe"]
dep = dep.filter(~pl.col("source").str.contains("|".join(["MoNA", "MassBank", "GNPS", "HMDB", "NIST", "Metabolomics", "ChEBI", "LIPID", "NPAtlas", "MetaboLights", "BMRB", "Golm", "ReSpect", "RIKEN", "MSDIAL", "MassIVE"])))
rows = rows.with_columns(grp=pl.when("is_true").then(pl.lit("truth")).otherwise(pl.lit("comp")),
                         litbin=pl.col("pc_literature").fill_null(0).cut([0, 10, 100, 1000], labels=["0", "1-10", "11-100", "101-1000", ">1000"]))
for pool in ["np", "e180"]:
    r = rows.filter(pl.col("pool") == pool).select("qid", "ik14", "grp", "litbin").unique()
    n = r.group_by("grp").len()
    s = (r.join(dep, on="ik14").group_by("source", "grp").agg(pl.col("ik14").n_unique().alias("k"))
         .join(n, on="grp").with_columns(share=pl.col("k") / pl.col("len"))
         .pivot(on="grp", index="source", values="share").fill_null(0.0)
         .with_columns(ratio=(pl.col("truth") + 1e-3) / (pl.col("comp") + 1e-3)))
    print(pool, n)
    with pl.Config(tbl_rows=25, fmt_str_lengths=45):
        print(s.filter(pl.col("truth") > .1).sort("ratio", descending=True).head(20))
    # depositor count (non-leak) per row, by litbin
    cnt = r.join(dep.group_by("ik14").agg(pl.len().alias("nsrc")), on="ik14", how="left").fill_null(0)
    print(cnt.group_by("litbin", "grp").agg(pl.len(), pl.col("nsrc").median().alias("med_src"), (pl.col("nsrc") >= 10).mean().alias("ge10")).sort("litbin", "grp"))
