from __future__ import annotations

import numpy as np
import polars as pl

from casmi.pipeline.crossfit import OUT, catalogue, folds

PATH = OUT / "literature_membership_by_molecule.parquet"
BINS = ((-1, "not in catalogue"), (0, "0"), (10, "1-10"), (100, "11-100"), (1000, "101-1000"), (np.inf, ">1000"))
LABELS = tuple(name for _, name in BINS)
MEMBERSHIP = ("in_pubchem", "in_coconut", "in_lotus")


def build() -> pl.DataFrame:
    corpus = pl.read_parquet(folds.CORPUS, columns=["mol_id", "key", "train_ik14s"])
    alias = (corpus.select("mol_id", ik14=pl.concat_list("key", "train_ik14s")).explode("ik14").drop_nulls("ik14").filter(pl.col("ik14") != "").unique())
    rows = (pl.scan_parquet(catalogue.DB).select("ik14", pl.col("pc_literature").fill_null(0.0), *[pl.col(c).fill_null(False) for c in MEMBERSHIP])
            .join(alias.select("ik14").unique().lazy(), on="ik14", how="semi").group_by("ik14").agg(pl.col("pc_literature").max(), *[pl.col(c).any() for c in MEMBERSHIP])
            .collect(engine="streaming"))
    found = alias.join(rows, on="ik14").group_by("mol_id").agg(*[pl.col(c).any() for c in MEMBERSHIP], literature=pl.col("pc_literature").max(), rows=pl.len())
    return corpus.select("mol_id").join(found, on="mol_id", how="left").with_columns(
        pl.col("literature").fill_null(-1.0), *[pl.col(c).fill_null(False) for c in MEMBERSHIP], pl.col("rows").fill_null(0)).sort("mol_id")


def load() -> pl.DataFrame:
    if not PATH.exists():
        tmp = PATH.with_suffix(".tmp.parquet")
        build().write_parquet(tmp)
        tmp.replace(PATH)
    return pl.read_parquet(PATH)


def label(literature: np.ndarray) -> np.ndarray:
    out = np.full(len(literature), LABELS[-1], dtype=object)
    for edge, name in reversed(BINS):
        out[literature <= edge] = name
    return out.astype(str)


def labelled(frame: pl.DataFrame) -> pl.DataFrame:
    got = frame.join(load().select(pl.col("mol_id").cast(frame.schema["mol_id"]), "literature"), on="mol_id", how="left")
    assert got["literature"].null_count() == 0
    return got.with_columns(lit_bin=pl.Series(label(got["literature"].to_numpy())))
