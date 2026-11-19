import polars as pl

from casmi.metric import expected_rr

D = "data/tmp/toys_20261119/observe/"
pl.Config.set_tbl_rows(80)
pl.Config.set_tbl_cols(20)
pl.Config.set_tbl_width_chars(250)
pl.Config.set_fmt_str_lengths(40)
m = pl.read_parquet(D + "measured.parquet")
S = "pairwise"
# 1. multi-CE: sum margins over CE conditions of one (truth, rival, lib, adduct)
m = m.with_columns(parts=pl.col("cond").str.split("|"))
m = m.with_columns(adduct=pl.col("parts").list.get(2), ce=pl.col("parts").list.get(3))
pc = m.group_by("qkey", "tkey", "lib", "adduct", "ce", "lg", "relation", "band").agg(
    pl.col(S).mean(), pl.col("L_" + S).mean()
)
mc = pc.group_by("qkey", "tkey", "lib", "adduct", "lg", "relation", "band").agg(
    pl.len().alias("nce"), pl.col(S).sum().alias("sum"), pl.col("L_" + S).mean().alias("L_single")
)
mc = mc.filter(pl.col("nce") >= 2).with_columns(
    L_multi=(pl.col("sum") < 0).cast(pl.Float64) + 0.5 * (pl.col("sum") == 0)
)
print("== multi-CE (pairs measured at >=2 CEs): single-CE confusion vs summed margins")
print(
    mc.group_by("lg", "band")
    .agg(
        pl.len(),
        pl.col("nce").mean().round(1),
        pl.col("L_single").mean().round(4),
        pl.col("L_multi").mean().round(4),
    )
    .sort("lg", "band")
)
print(
    mc.group_by("lg", "relation")
    .agg(pl.len(), pl.col("L_single").mean().round(4), pl.col("L_multi").mean().round(4))
    .sort("lg", "relation")
)
# 2. per-query multiway by family, for within-run libs
g = m.group_by("q", "qkey", "lg", "q_family").agg(
    better=(pl.col(S) < 0).sum(), tied=(pl.col(S) == 0).sum(), n=pl.len(), near=(pl.col("tan") >= 0.5).sum()
)
g = g.with_columns(rr=pl.Series(expected_rr(g["better"].to_numpy(), g["tied"].to_numpy())))
per_truth = g.group_by("qkey", "lg", "q_family").agg(
    pl.col("rr").mean(), pl.col("n").mean(), pl.col("near").mean()
)
print("== multiway oracle RR per truth (mean over its query spectra), by family; rivals = measured same-cond")
print(
    per_truth.group_by("q_family", "lg")
    .agg(
        pl.len().alias("truths"),
        pl.col("n").mean().round(1).alias("rivals"),
        pl.col("near").mean().round(2).alias("near_rivals"),
        pl.col("rr").mean().round(3),
    )
    .filter(pl.col("truths") >= 20)
    .sort("lg", "rr")
)
K = pl.read_parquet(D + "key_struct.parquet").select("key", "np_superclass")
pt = per_truth.join(K.rename({"key": "qkey"}), on="qkey")
print("== by NPClassifier superclass (DB columns), pluskal+e180+riken")
print(
    pt.filter(pl.col("lg") != "multi-lab (massbank/mona/msdial/sv)")
    .group_by("np_superclass")
    .agg(
        pl.len().alias("truths"),
        pl.col("n").mean().round(1).alias("rivals"),
        pl.col("near").mean().round(2),
        pl.col("rr").mean().round(3),
    )
    .filter(pl.col("truths") >= 30)
    .sort("rr")
)
# 3. query quality
q = m.with_columns(nq=pl.sum_horizontal([pl.col(f"Tf{j}") for j in range(0)] or [pl.lit(0)]))
