"""Per-query withholding: what a held-out query must not see when it runs through the serving path.

A rehearsal of `casmi.submit` on held-out eval queries must put each query in the hidden test's condition,
which the offline eval simulates by leave-one-out (`casmi.data.splits`):

  withheld_spectra  library spectra (rows of the reference library's store, `casmi.data.library`, whose first rows
                    are the corpus store's) the query must not match, as library spectra or analogs: a C1 query's
                    own measurement and its mirrors (`casmi.eval.library.c1_mirrors`)
  withheld_mols     library structures (mol ids, which cover every spectrum of a structure) the query must not see:
                    a C2/C3 truth has no library attachment, library spectra or analog hit
                    (`casmi.eval.candidates.library_structures`)
  absent            structures absent from every candidate database (C3), by metric key with SMILES and formula
  fold              the fold of the release's fold ensembles (Stage-1/2 boosters, PoE folds, readout heads)
                    that held the query out of training; null if none trained on it

Each applies where it is looked up: retrieval drops the absent structure's database and library records,
tautomeric ones included (`casmi.eval.candidates.build_candidates`); both generators drop the seeds that exist
only because it is known (`casmi.generate.pipeline.c3_seed_exclusions`); library matching and analog search
skip the withheld spectra and structures (`casmi.eval.library.library_features`, `casmi.analogs.search_analogs`);
curated membership is false for it (`absent_rows`). A generated row equal to an absent structure stays in the
pool as what it is at test time, a novel product without database membership. The release's learned combiners
were fit on the eval queries out of fold, so an eval query is scored by the members that never trained on it
(`held_out`), as its out-of-fold scores were; the neural models never saw the withheld queries.

The table (`read`) has one row per query, keyed by the public `molecule_id`: `withheld_spectra` and
`withheld_mols` (lists of ints), `absent` (a list of (key, smiles, formula) structs) and `fold` (nullable int).
Without one, every lookup and score is unchanged: that is the Kaggle path.
"""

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
    """Long tables keyed by the serving `qid`: `spectra` (qid, spectrum), `mols` (qid, mol_id), `absent`
    (qid, key, smiles, formula) and `folds` (qid, fold)."""

    spectra: pl.DataFrame
    mols: pl.DataFrame
    absent: pl.DataFrame
    folds: pl.DataFrame

    @classmethod
    def from_table(cls, table: pl.DataFrame, queries: pl.DataFrame) -> Exclusions:
        """Map a per-molecule table (`SCHEMA`) onto `queries` (qid, molecule_id). Every row must name exactly one
        query; queries without a row withhold nothing."""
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
        """Retrieved library rows (qid, ..., lib_mol_id) without each query's withheld structures."""
        withheld = self.mols.select(pl.col("qid").cast(library.schema["qid"]),
                                    pl.col("mol_id").cast(library.schema["lib_mol_id"]).alias("lib_mol_id"))
        return library.join(withheld, on=["qid", "lib_mol_id"], how="anti")

    def analog_queries(self, queries: pl.DataFrame) -> pl.DataFrame:
        """`queries` (qid, spectra) with the structures (`exclude_mols`) and library spectra (`exclude_spectra`)
        its analog search must skip (`casmi.analogs.search_analogs`)."""
        out = queries.select("qid", "spectra")
        for frame, column, name in ((self.mols, "mol_id", "exclude_mols"), (self.spectra, "spectrum", "exclude_spectra")):
            lists = frame.group_by("qid").agg(pl.col(column).sort().alias(name)).cast({"qid": out.schema["qid"]})
            out = out.join(lists, on="qid", how="left", maintain_order="left").with_columns(
                pl.col(name).fill_null(pl.lit([], pl.List(pl.Int64))))
        return out

    def seed_truth(self, qid: pl.DataType) -> pl.DataFrame | None:
        """(qid, key, smiles) of the absent structures, the generators' `c3_truth`; None when there are none."""
        if self.absent.is_empty():
            return None
        return self.absent.select(pl.col("qid").cast(qid), "key", "smiles")

    def held_out(self, qid: pl.Series) -> np.ndarray | None:
        """Per row of `qid`, its query's held-out fold, -1 where none was (`casmi.rank.predict`); None when no
        query has one, so that every ensemble scores as at test time."""
        if self.folds.is_empty():
            return None
        fold = qid.to_frame("qid").join(self.folds.cast({"qid": qid.dtype}), on="qid", how="left",
                                        maintain_order="left")["fold"]
        return fold.fill_null(-1).to_numpy().astype(np.int64)

    def absent_rows(self, rows: pl.DataFrame, workers: int) -> pl.Series:
        """Whether each (qid, smiles, formula) row is an absent structure of its query under the metric (every
        tautomeric record of it): `casmi.eval.candidates.label_truth`, the eval's own truth match."""
        if self.absent.is_empty() or rows.is_empty():
            return pl.Series("absent", [False] * rows.height, pl.Boolean)
        from casmi.eval.candidates import label_truth

        truth = self.absent.select(pl.col("qid").cast(rows.schema["qid"]), pl.col("key").alias("true_key"),
                                   pl.col("formula").alias("true_formula"), pl.col("smiles").alias("true_smiles"))
        return label_truth(rows.select("qid", "smiles", "formula"), truth, workers).alias("absent")

    def without_absent(self, rows: pl.DataFrame, flags: list[str], workers: int) -> pl.DataFrame:
        """`rows` (qid, smiles, formula, flags) with the membership `flags` false on absent structures."""
        absent = self.absent_rows(rows, workers)
        return rows.with_columns(pl.col(flag) & ~absent for flag in flags)
