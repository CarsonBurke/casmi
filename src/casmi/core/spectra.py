"""Memory-mapped spectrum store built from the corpus (peaks + numeric metadata)."""

from __future__ import annotations

import functools
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq

from casmi.chem import adduct_carrier, formula_mass, parse_adduct
from casmi.data.domains import DOMAIN_INDEX

ROOT = Path(__file__).resolve().parents[3]
CORPUS = ROOT / "data/corpus"
# The serving reference library (`casmi.data.library`): the corpus's structures and spectra, at their corpus mol ids
# and store rows, followed by admissible public spectra the corpus lacks.
LIBRARY = ROOT / "data/library"

# "unknown" holds spectra of a library models never trained on (casmi.inverse.model.SpectrumEncoder).
LIBS = (
    "enveda-180", "enveda-np-examples", "pluskal_ms2", "riken", "gnps", "massbank",
    "mona", "spectraverse", "msdial", "drug_plus", "masaryk", "unknown",
)
# Libraries of the serving library beyond the training corpus share the embedding row of the library whose records
# they extend (same source and conventions); a row of their own would be untrained.
# HMDB's copies (`casmi.data.hmdb`) take the row of the release they were copied from; HMDB's own runs, of no trained
# library, take "unknown". GNPS's libraries (`casmi.data.gnps`) take the corpus's GNPS row.
LIB_ALIASES = {"massbank_ext": "massbank", "enveda-180_ext": "enveda-180", "hmdb-massbank_ext": "massbank",
               "hmdb-mona_ext": "mona", "hmdb-gnps_ext": "gnps", "hmdb_ext": "unknown", "gnps_ext": "gnps",
               "gnps-multiplex_ext": "gnps", "mona_ext": "mona", "massspecgym_ext": "unknown"}
LIB_INDEX = {lib: i for i, lib in enumerate(LIBS)} | {alias: LIBS.index(lib) for alias, lib in LIB_ALIASES.items()}
MAX_CE_VALUES = 6


class AdductVocab:
    """Adducts with their carrier decomposition; rare ones share an 'other' id per polarity."""

    def __init__(self, names: list[str]):
        self.names = list(names)
        self.index = {n: i for i, n in enumerate(self.names)}
        self.water = np.zeros(len(self.names), np.int8)
        self.carrier_mass = np.full(len(self.names), np.nan)  # neutral delta of slot-1 carrier
        self.charge = np.zeros(len(self.names), np.int8)
        for i, n in enumerate(self.names):
            ad = parse_adduct(n)
            self.charge[i] = ad.charge
            w, carrier = adduct_carrier(n)
            self.water[i] = w
            if carrier is not None:
                self.carrier_mass[i] = formula_mass(carrier)

    def __len__(self) -> int:
        return len(self.names)


def build_spectrum_store(
    src: Path = CORPUS / "spectra.parquet",
    out: Path = CORPUS / "spectra_store",
    vocab: list[str] | None = None,
    min_adduct_count: int = 50,
) -> None:
    """Write peaks/metadata arrays for every spectrum of a corpus-format parquet file.

    The adduct vocabulary is derived from `src` (adducts seen at least `min_adduct_count` times) unless
    given; stores scored by a trained model must reuse the training store's vocabulary.
    """
    out.mkdir(parents=True, exist_ok=True)
    pf = pq.ParquetFile(src)
    meta = pl.read_parquet(src, columns=[c for c in pf.schema_arrow.names if c not in ("mz", "intensity")])
    if vocab is None:
        counts = meta["adduct"].value_counts()
        common = sorted(counts.filter(pl.col("count") >= min_adduct_count)["adduct"].to_list())
        vocab = [a for a in common if parse_adduct(a) is not None and parse_adduct(a).n_mol == 1]
    (out / "adducts.txt").write_text("\n".join(vocab))
    mz_parts, int_parts, lens = [], [], []
    for rg in range(pf.num_row_groups):
        t = pf.read_row_group(rg, columns=["mz", "intensity"])
        mz = t.column("mz").combine_chunks()
        it = t.column("intensity").combine_chunks()
        off = mz.offsets.to_numpy()
        mz_parts.append(mz.values.to_numpy().astype(np.float64))
        int_parts.append(it.values.to_numpy().astype(np.float32))
        lens.append(np.diff(off))
    lens = np.concatenate(lens)
    np.save(out / "mz.npy", np.concatenate(mz_parts))
    np.save(out / "intensity.npy", np.concatenate(int_parts))
    np.save(out / "peak_off.npy", np.concatenate([[0], np.cumsum(lens)]).astype(np.int64))
    index = {a: i for i, a in enumerate(vocab)}
    ce = meta["ce"].to_list()
    ce_arr = np.full((len(ce), MAX_CE_VALUES), np.nan, np.float32)
    for i, v in enumerate(ce):
        if v:
            vals = [x for x in v if x is not None][:MAX_CE_VALUES]
            ce_arr[i, : len(vals)] = vals
    table = meta.select(
        "spec_id", "mol_id", "lib", "domain", "high_res", "adduct", "mode", "precursor_mz", "ppm", "n_peaks",
    ).with_columns(
        adduct_id=pl.col("adduct").replace_strict(index, default=-1).cast(pl.Int16),
        lib_id=pl.col("lib").replace_strict(LIB_INDEX).cast(pl.Int8),
        domain_id=pl.col("domain").replace_strict(DOMAIN_INDEX).cast(pl.Int8),
    )
    table.write_parquet(out / "meta.parquet")
    np.save(out / "ce.npy", ce_arr)


class SpectrumStore:
    def __init__(self, path: Path = CORPUS / "spectra_store"):
        self.path = Path(path)
        # Plain views of the maps: `np.memmap` slicing costs microseconds a call (`casmi.molstore.MolStore`).
        self.mz = np.asarray(np.load(self.path / "mz.npy", mmap_mode="r"))
        self.intensity = np.asarray(np.load(self.path / "intensity.npy", mmap_mode="r"))
        # peak_off and ce mapped too, so pool workers and concurrent jobs share their pages; meta's numeric columns
        # only: its string columns (lib, domain, adduct, mode) load on first use of `meta`.
        self.peak_off = np.asarray(np.load(self.path / "peak_off.npy", mmap_mode="r"))
        self.ce = np.asarray(np.load(self.path / "ce.npy", mmap_mode="r"))
        self.adducts = AdductVocab((self.path / "adducts.txt").read_text().split("\n"))
        numeric = pl.read_parquet(self.path / "meta.parquet", columns=list(self.NUMERIC))
        for name in self.NUMERIC:
            setattr(self, name, numeric[name].to_numpy())

    NUMERIC = ("mol_id", "precursor_mz", "adduct_id", "lib_id", "domain_id", "high_res")

    @functools.cached_property
    def meta(self) -> pl.DataFrame:
        """Every column of the store's spectra (meta.parquet), read on first use."""
        return pl.read_parquet(self.path / "meta.parquet")

    def __len__(self) -> int:
        return len(self.mol_id)

    def peaks(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        s = slice(self.peak_off[i], self.peak_off[i + 1])
        return self.mz[s], self.intensity[s]


if __name__ == "__main__":
    build_spectrum_store()
