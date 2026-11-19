"""Measured observability: annotate margins.parquet pairs with structure relation, Tanimoto, family, NPClassifier."""

import numpy as np
import polars as pl

from casmi.chem import morgan_cache, pack_morgan
from casmi.studies import observe as ob

D = "data/tmp/toys_20261119/observe/"
SC = ["cosine", "entropy", "linear", "pairwise"]


def structure_table(keys):
    S = pl.read_parquet("data/corpus/structures.parquet", columns=["key", "smiles", "train_ik14s"]).filter(
        pl.col("key").is_in(keys.implode())
    )
    ann = ob.annotate(S["smiles"].to_list(), workers=4)
    S = S.join(ann, on="smiles", how="left")
    cache = morgan_cache()
    rows = cache.rows(S["smiles"], 4)
    S = S.with_columns(fp=pl.Series(rows))
    db = (
        pl.scan_parquet("data/db/structures.parquet")
        .select("ik14", "np_pathway", "np_superclass", "np_class", "pc_literature")
        .join(S.select(pl.col("train_ik14s").explode().alias("ik14")).lazy(), on="ik14", how="semi")
        .collect()
    )
    lab = (
        S.select("key", "train_ik14s")
        .explode("train_ik14s")
        .rename({"train_ik14s": "ik14"})
        .join(db, on="ik14")
        .group_by("key")
        .agg(
            pl.col("np_pathway", "np_superclass", "np_class").drop_nulls().first(),
            pl.col("pc_literature").max(),
        )
    )
    return S.join(lab, on="key", how="left"), cache


def tanimoto(cache, a, b):
    idx, _, off = cache.arrays()
    out = np.empty(len(a))
    for lo in range(0, len(a), 200_000):
        A = pack_morgan(idx, off, a[lo : lo + 200_000])
        B = pack_morgan(idx, off, b[lo : lo + 200_000])
        inter = np.bitwise_count(A & B).sum(1)
        uni = np.bitwise_count(A | B).sum(1)
        out[lo : lo + 200_000] = inter / np.maximum(uni, 1)
    return out


def relations(pairs, S):
    F = list(ob.ANNOTATION_SCHEMA)
    rec = {r["key"]: r for r in S.select("key", *F).iter_rows(named=True)}
    return [
        ob.relation(rec[a], rec[b]) if rec[a]["family"] is not None and rec[b]["family"] is not None else None
        for a, b in zip(pairs["qkey"].to_list(), pairs["tkey"].to_list(), strict=True)
    ]


if __name__ == "__main__":
    m = pl.read_parquet(D + "margins.parquet")
    keys = pl.concat([m["qkey"], m["tkey"]]).unique()
    S, cache = structure_table(keys)
    pairs = m.select("qkey", "tkey").unique()
    fp = dict(zip(S["key"].to_list(), S["fp"].to_list(), strict=True))
    pairs = pairs.with_columns(
        tan=pl.Series(
            tanimoto(
                cache, np.array([fp[k] for k in pairs["qkey"]]), np.array([fp[k] for k in pairs["tkey"]])
            )
        ),
        relation=pl.Series(relations(pairs, S), dtype=pl.String),
    )
    pairs.write_parquet(D + "pair_struct.parquet")
    S.drop("train_ik14s").write_parquet(D + "key_struct.parquet")
    print(pairs["relation"].value_counts().sort("count", descending=True))
