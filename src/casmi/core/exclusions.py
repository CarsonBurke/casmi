from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

ABSENT = pl.Struct({"key": pl.String, "smiles": pl.String, "formula": pl.String})
SCHEMA = {"molecule_id": pl.String, "withheld_spectra": pl.List(pl.Int64), "withheld_mols": pl.List(pl.Int64),
          "absent": pl.List(ABSENT), "fold": pl.Int8}


@dataclass(frozen=True)
class Exclusions:
    spectra: pl.DataFrame
    mols: pl.DataFrame
    absent: pl.DataFrame
    folds: pl.DataFrame

    @classmethod
    def from_table(cls, table: pl.DataFrame, queries: pl.DataFrame) -> Exclusions:
        if dict(table.schema) != SCHEMA:
            raise ValueError(f"exclusions must have schema {SCHEMA}, not {dict(table.schema)}")
        if table["molecule_id"].null_count() or table["molecule_id"].is_duplicated().any():
            raise ValueError("exclusions need one row per non-null molecule_id")
        unknown = table.join(queries.select("molecule_id"), on="molecule_id", how="anti")
        if unknown.height:
            raise ValueError(f"exclusions name molecules that are not queries: {unknown['molecule_id'].head(5).to_list()}")
        keyed = table.join(queries.select("qid", "molecule_id"), on="molecule_id", how="inner").drop("molecule_id")

        def long(column: str) -> pl.DataFrame:
            out = keyed.select("qid", column).explode(column, empty_as_null=False).drop_nulls(column)
            if out.select(pl.struct(pl.all()).is_duplicated().any()).item():
                raise ValueError(f"exclusions repeat an entry of {column}")
            return out.sort(pl.all())

        absent = long("absent").unnest("absent")
        if absent.select(pl.any_horizontal(pl.col("key", "smiles", "formula").is_null()).any()).item():
            raise ValueError("an absent structure needs its metric key, SMILES and formula")
        folds = keyed.select("qid", "fold").drop_nulls("fold").sort("qid")
        if (folds["fold"] < 0).any():
            raise ValueError("held-out folds are nonnegative")
        return cls(long("withheld_spectra").rename({"withheld_spectra": "spectrum"}),
                   long("withheld_mols").rename({"withheld_mols": "mol_id"}), absent, folds)

    @classmethod
    def read(cls, path: Path, queries: pl.DataFrame) -> Exclusions:
        return cls.from_table(pl.read_parquet(path), queries)

    def library(self, library: pl.DataFrame) -> pl.DataFrame:
        withheld = self.mols.select(pl.col("qid").cast(library.schema["qid"]),
                                    pl.col("mol_id").cast(library.schema["lib_mol_id"]).alias("lib_mol_id"))
        return library.join(withheld, on=["qid", "lib_mol_id"], how="anti")

    def analog_queries(self, queries: pl.DataFrame) -> pl.DataFrame:
        out = queries.select("qid", "spectra")
        for frame, column, name in ((self.mols, "mol_id", "exclude_mols"), (self.spectra, "spectrum", "exclude_spectra")):
            lists = frame.group_by("qid").agg(pl.col(column).sort().alias(name)).cast({"qid": out.schema["qid"]})
            out = out.join(lists, on="qid", how="left", maintain_order="left").with_columns(
                pl.col(name).fill_null(pl.lit([], pl.List(pl.Int64))))
        return out

    def seed_truth(self, qid: pl.DataType) -> pl.DataFrame | None:
        if self.absent.is_empty():
            return None
        return self.absent.select(pl.col("qid").cast(qid), "key", "smiles")

    def held_out(self, qid: pl.Series) -> np.ndarray | None:
        if self.folds.is_empty():
            return None
        fold = qid.to_frame("qid").join(self.folds.cast({"qid": qid.dtype}), on="qid", how="left",
                                        maintain_order="left")["fold"]
        return fold.fill_null(-1).to_numpy().astype(np.int64)

    def absent_rows(self, rows: pl.DataFrame, workers: int) -> pl.Series:
        if self.absent.is_empty() or rows.is_empty():
            return pl.Series("absent", [False] * rows.height, pl.Boolean)
        from casmi.core.eval.candidates import label_truth

        truth = self.absent.select(pl.col("qid").cast(rows.schema["qid"]), pl.col("key").alias("true_key"),
                                   pl.col("formula").alias("true_formula"), pl.col("smiles").alias("true_smiles"))
        return label_truth(rows.select("qid", "smiles", "formula"), truth, workers).alias("absent")

    def without_absent(self, rows: pl.DataFrame, flags: list[str], workers: int) -> pl.DataFrame:
        absent = self.absent_rows(rows, workers)
        return rows.with_columns(pl.col(flag) & ~absent for flag in flags)
