"""How many measured same-formula structure pairs exist (both structures have training spectra), by NP membership?
These are the only labelled data in which the near-isomer signal is present on both sides (assignment task).
Prediction: >1e5 NP-NP same-formula pairs over ~40k NP structures; median NP formula group 2-3. Cost: seconds."""
import polars as pl

c = pl.read_parquet("data/corpus/structures.parquet", columns=["mol_id", "key", "formula", "libs", "train_ik14s"])
c = c.with_columns(pl.col("train_ik14s").list.first().alias("ik14"))
db = (pl.scan_parquet("data/db/structures.parquet").select("ik14", "in_coconut", "in_lotus", "pc_literature")
      .join(c.lazy().select("ik14"), on="ik14", how="semi").collect())
c = c.join(db, on="ik14", how="left").with_columns(np_=(pl.col("in_coconut") | pl.col("in_lotus")).fill_null(False),
        e180=pl.col("libs").list.contains("enveda-180"))
c = c.unique("key")
for name, sub in [("all", c), ("np", c.filter(pl.col("np_"))), ("np_non_e180", c.filter(pl.col("np_") & ~pl.col("e180"))),
                  ("np_lowlit<=10", c.filter(pl.col("np_") & (pl.col("pc_literature").fill_null(0) <= 10)))]:
    g = sub.group_by("formula").agg(pl.len().alias("n"))
    g2 = g.filter(pl.col("n") >= 2)
    print(f"{name}: structures {sub.height}, in multi-member formulas {g2['n'].sum()}, "
          f"formulas {g2.height}, pairs {int((g2['n'] * (g2['n'] - 1) / 2).sum())}, median group {g2['n'].median()}")
