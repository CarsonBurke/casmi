import polars as pl
from ceiling import WITHIN, classify

D = "data/tmp/toys_20261119/observe/"
pl.Config.set_tbl_rows(80)
pl.Config.set_tbl_width_chars(250)
m = classify(pl.read_parquet(D + "measured.parquet"))
nb = m.filter(~pl.col("bad") & pl.col("lg").is_in(WITHIN) & (pl.col("tan") >= 0.5))
print("== near-rival confusion by number of truth templates averaged (template noise)")
print(
    nb.group_by("lg", pl.col("Tnt").clip(1, 4))
    .agg(pl.len(), pl.col("L_pairwise").mean().round(4), pl.col("L_cosine").mean().round(4))
    .sort("lg", "Tnt")
)
print("== ... by number of rival templates")
print(
    nb.group_by("lg", pl.col("Rnt").clip(1, 4))
    .agg(pl.len(), pl.col("L_pairwise").mean().round(4))
    .sort("lg", "Rnt")
)
# rival popularity at fixed relation x band
K = pl.read_parquet(D + "key_struct.parquet").select(
    pl.col("key").alias("tkey"), pl.col("pc_literature").alias("r_lit")
)
x = nb.join(K, on="tkey", how="left").with_columns(
    pop=pl.when(pl.col("r_lit").is_null() | (pl.col("r_lit") <= 0))
    .then(pl.lit("0"))
    .when(pl.col("r_lit") < 10)
    .then(pl.lit("1-9"))
    .otherwise(pl.lit(">=10"))
)
print(
    "== near-rival confusion by rival literature count (within relation x band, mean of cell-centred residual)"
)
cm = x.group_by("relation", "band").agg(pl.col("L_pairwise").mean().alias("cm"))
x = x.join(cm, on=["relation", "band"]).with_columns(res=pl.col("L_pairwise") - pl.col("cm"))
print(
    x.group_by("pop")
    .agg(pl.len(), pl.col("L_pairwise").mean().round(4), pl.col("res").mean().round(4))
    .sort("pop")
)
