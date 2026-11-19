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

Corpus mol ids, spec ids and store rows are unchanged, so splits, exclusions, query spectra and analog rows that index
the corpus index the library alike, and every spectrum of a structure (one metric key) carries its one mol id: a
leave-one-out that withholds a structure by mol id withholds its added spectra too.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl

from casmi.spectra import LIBRARY, SpectrumStore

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
