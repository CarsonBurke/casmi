"""The serving reference library: the corpus, then admissible public spectra it lacks.

Library search (`casmi.eval.library`) and spectral analogs (`casmi.analogs`) match queries against reference spectra
of known structures; candidate retrieval (`casmi.eval.candidates.library_structures`) adds those structures. The
training corpus (`casmi.data.corpus`) holds the competition file's spectra; MassBank's public release
(`casmi.data.massbank`) holds more. The library is the corpus followed by the release's admissible spectra that are
new to it, under lib `massbank_ext` (whose model conditioning is MassBank's trained row: `casmi.spectra.LIB_ALIASES`).
A build with `--enveda180` then adds the Enveda-180 Zenodo release's spectra of molecules the competition file lacks
(`casmi.data.enveda180`), under lib `enveda-180_ext`, and one with `--hmdb` HMDB's experimental MS/MS
(`casmi.data.hmdb`), under the lib of the release each record copies (`hmdb-massbank_ext`, `hmdb-mona_ext`, ...).
Models keep training on the corpus. `casmi.data.library_build` writes it; this module reads it.

Contents (data/library/, `casmi.spectra.LIBRARY`):
  structures.parquet  the corpus's structures at their mol ids, then the new identities (metric keys, ordered by key
                      within each release) at the following mol ids; same columns. `train_ik14s` holds every InChIKey14 a structure's
                      library records carry, `libs` and `n_spectra` count the library's spectra
  spectra_store       the corpus store's rows at their indices, then the added spectra (`SpectrumStore`); corpus
                      adduct vocabulary
  spectra.parquet     the added spectra in corpus format, `spec_id` continuing past the corpus's; with `release_row`
                      (position in the release), `store_row`, `accession`, `contributor` and `license`
  library.json        inputs, counts of every filter and the store row / mol id / spec id where the additions begin

An evaluation panel drawn from the added spectra (e.g. GNPS standards new to the corpus, data/splits/
panel_gnps_fresh.parquet) is withheld from its own targets by `panel_withheld`; serving keeps it.

Corpus mol ids, spec ids and store rows are unchanged, so splits, exclusions, query spectra and analog rows that index
the corpus index the library alike, and every spectrum of a structure (one metric key) carries its one mol id: a
leave-one-out that withholds a structure by mol id withholds its added spectra too.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

from casmi.spectra import LIBRARY, SpectrumStore

PANEL_GNPS_FRESH = LIBRARY.parent / "splits/panel_gnps_fresh.parquet"  # the frozen GNPS fresh-structure panel (Astra)

STRUCTURES = "structures.parquet"
STORE = "spectra_store"
ADDED = "spectra.parquet"
RECEIPT = "library.json"
STORE_FILES = ("mz.npy", "intensity.npy", "peak_off.npy", "ce.npy", "meta.parquet", "adducts.txt")


def reference_store(root: Path = LIBRARY) -> SpectrumStore:
    """The library's spectra: store rows with their mol id, lib, mode, adduct, instrument domain, collision energies
    and peaks (`SpectrumStore`)."""
    return SpectrumStore(root / STORE)


def reference_structures(columns: list[str] | None = None, root: Path = LIBRARY) -> pl.DataFrame:
    """The library's structures, indexed by mol id (row i is mol id i)."""
    return pl.read_parquet(root / STRUCTURES, columns=columns)


def panel_withheld(panel: Path | pl.DataFrame, spectra: SpectrumStore | None, root: Path = LIBRARY, n_min: int = 1
                   ) -> tuple[np.ndarray, np.ndarray]:
    """What an evaluation panel's targets must not see in the library at `root`.

    `panel` is a panel file (parquet, e.g. `PANEL_GNPS_FRESH`) or frame with `key` (metric key) and optionally
    `accession`; `spectra` is a store of the panel's own spectra (its queries). Returns the mol ids of the panel's
    keys and the store rows to withhold: those mol ids' rows, the rows of its accessions, the rows that copy one of
    its spectra under any structure, and, closed under the relation, every row that copies one of those
    (`casmi.data.mirrors`; `n_min` 1 by default: a spectrum of fewer peaks than the copy rule's minimum reads the
    same as its copy). For `casmi.exclusions` (`withheld_mols`, `withheld_spectra`) or an `eval.library.eval_library`
    mask; serving keeps them. `spectra` may be None only where `root` holds every panel accession (they are then the
    starting rows); otherwise the copies of a spectrum the library lacks (the served library; one a build dropped as
    a relabel) could not be found, and the call refuses."""
    from casmi.data.mirrors import copies_in, copies_of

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
