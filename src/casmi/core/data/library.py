from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

from casmi.core.spectra import LIBRARY, SpectrumStore

PANEL_GNPS_FRESH = LIBRARY.parent / "splits/panel_gnps_fresh.parquet"

STRUCTURES = "structures.parquet"
STORE = "spectra_store"
ADDED = "spectra.parquet"
RECEIPT = "library.json"
STORE_FILES = ("mz.npy", "intensity.npy", "peak_off.npy", "ce.npy", "meta.parquet", "adducts.txt")


def reference_store(root: Path = LIBRARY) -> SpectrumStore:
    return SpectrumStore(root / STORE)


def reference_structures(columns: list[str] | None = None, root: Path = LIBRARY) -> pl.DataFrame:
    return pl.read_parquet(root / STRUCTURES, columns=columns)


def panel_withheld(panel: Path | pl.DataFrame, spectra: SpectrumStore | None, root: Path = LIBRARY, n_min: int = 1
                   ) -> tuple[np.ndarray, np.ndarray]:
    from casmi.core.data.mirrors import copies_in, copies_of

    if not isinstance(panel, pl.DataFrame):
        panel = pl.read_parquet(panel)
    store = reference_store(root)
    structures = reference_structures(["mol_id", "key"], root)
    mols = structures.filter(pl.col("key").is_in(panel["key"].implode()))["mol_id"].to_numpy().astype(np.int64)
    rows = np.flatnonzero(np.isin(store.mol_id, mols))
    if "accession" in panel.columns:
        added = (pl.read_parquet(root / ADDED, columns=["accession", "store_row"]) if (root / ADDED).exists()
                 else pl.DataFrame(schema={"accession": pl.String, "store_row": pl.Int64}))
        own = added.filter(pl.col("accession").is_in(panel["accession"].implode()))
        rows = np.union1d(rows, own["store_row"].to_numpy().astype(np.int64))
        missing = panel["accession"].n_unique() - own["accession"].n_unique()
    else:
        missing = None
    if spectra is not None:
        rows = np.union1d(rows, copies_in(store, spectra.mz, spectra.intensity, spectra.peak_off,
                                          spectra.precursor_mz, spectra.meta["mode"].to_numpy(), n_min))
    elif missing != 0:
        raise ValueError(f"{missing if missing is not None else 'the'} panel spectra are not in {root}: "
                         "pass `spectra` (the panel's own) so their copies can be found")
    frontier = rows
    while len(frontier):
        frontier = np.setdiff1d(copies_of(store, frontier, n_min), rows)
        rows = np.union1d(rows, frontier)
    return mols, rows
