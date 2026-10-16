"""Checked raw-competition to filtered-spectrum ownership.

Extracted from competition_lineage in the preserved measured.py source
0238626be0aab2db1d0dc3b37a1b5b0f3b26ba8aeb008a0b83e3a4ba2f00bf83.
Raw spec_id is distinct from positional SpectrumStore indices. Explicit ordering
keeps the returned predicate aligned with the caller's filtered metadata rows.
"""

from __future__ import annotations

import numpy as np
import polars as pl

PROHIBITED_ORIGINS = ("nist", "npatlas", "npass", "hmdb")


def competition_lineage(meta: pl.DataFrame, structures: pl.DataFrame, raw: pl.DataFrame) -> np.ndarray:
    source = raw.with_row_index("spec_id").rename({"ingest_lib": "source_lib", "inchikey14": "source_ik14"})
    joined = (meta.select("spec_id", "mol_id", "lib").with_row_index("lineage_position")
              .join(source, on="spec_id", how="left", maintain_order="left"))
    mappings = (structures.select("mol_id", "train_ik14s").explode("train_ik14s", empty_as_null=True)
                .rename({"train_ik14s": "source_ik14"}))
    checked = (joined.join(mappings.with_columns(valid=pl.lit(True)), on=["mol_id", "source_ik14"],
                           how="left", maintain_order="left").sort("lineage_position"))
    if (len(checked) != len(meta) or not checked["valid"].fill_null(False).all()
            or not (checked["lib"] == checked["source_lib"]).fill_null(False).all()):
        raise ValueError("spectrum rows do not match raw competition structure/library lineage")
    return ~np.asarray([any(name in label.lower() for name in PROHIBITED_ORIGINS) for label in meta["lib"]])
