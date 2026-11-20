import polars as pl

D = "data/tmp/toys_20261119/observe/"
pl.Config.set_tbl_rows(80)
pl.Config.set_tbl_cols(20)
pl.Config.set_tbl_width_chars(250)
pl.Config.set_fmt_str_lengths(40)
SC = ["cosine", "entropy", "linear", "pairwise"]
m = pl.read_parquet(D + "margins.parquet").join(
    pl.read_parquet(D + "pair_struct.parquet"), on=["qkey", "tkey"]
)
K = pl.read_parquet(D + "key_struct.parquet").select(
    "key", "family", "np_pathway", "np_superclass", "n_sugar", "pc_literature"
)
m = m.join(K.rename({c: "q_" + c for c in K.columns if c != "key"}).rename({"key": "qkey"}), on="qkey")
m = m.with_columns(
    lg=pl.when(pl.col("lib") == "enveda-180")
    .then(pl.lit("e180 timsTOF"))
    .when(pl.col("lib") == "pluskal_ms2")
    .then(pl.lit("pluskal Orbitrap"))
    .when(pl.col("lib") == "riken")
    .then(pl.lit("riken"))
    .otherwise(pl.lit("multi-lab (massbank/mona/msdial/sv)")),
    band=pl.col("tan").cut([0.3, 0.5, 0.7, 0.85], labels=["<.3", ".3-.5", ".5-.7", ".7-.85", ">=.85"]),
)
for s in SC:
    m = m.with_columns(((pl.col(s) < 0).cast(pl.Float64) + 0.5 * (pl.col(s) == 0)).alias("L_" + s))
m.write_parquet(D + "measured.parquet")
B = "pairwise"
print("== pairwise confusion (rival beats truth), per (q, rival) row; by Tanimoto band x lib group")
print(
    m.group_by("band", "lg").agg(pl.len(), *[pl.col("L_" + s).mean().round(4) for s in SC]).sort("lg", "band")
)
print("== by relation x lib group (pairwise scorer, cosine)")
print(
    m.group_by("relation", "lg")
    .agg(
        pl.len(),
        pl.col("qkey").n_unique().alias("truths"),
        pl.col("tan").median().round(2).alias("tan_med"),
        pl.col("L_cosine").mean().round(4),
        pl.col("L_pairwise").mean().round(4),
    )
    .sort("lg", "L_pairwise")
)
print("== relation x band, all libs (pairwise)")
print(
    m.group_by("relation", "band")
    .agg(pl.len(), pl.col("L_pairwise").mean().round(4))
    .pivot(on="band", index="relation", values="L_pairwise")
    .sort("relation")
)
print(
    m.group_by("relation", "band")
    .agg(pl.len())
    .pivot(on="band", index="relation", values="len")
    .sort("relation")
)
