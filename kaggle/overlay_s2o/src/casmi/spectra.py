"""Memory-mapped spectrum store built from the corpus (peaks + numeric metadata)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq

from casmi.chem import adduct_carrier, formula_mass, parse_adduct
from casmi.data.domains import DOMAIN_INDEX, DOMAINS

ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT / "data/corpus"

# "unknown" holds spectra of a library models never trained on (casmi.inverse.model.SpectrumEncoder).
LIBS = (
    "enveda-180", "enveda-np-examples", "pluskal_ms2", "riken", "gnps", "massbank",
    "mona", "spectraverse", "msdial", "drug_plus", "masaryk", "unknown",
)
LIB_INDEX = {lib: i for i, lib in enumerate(LIBS)}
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
        # A null or unlisted value takes its table's unknown entry (`replace_strict`'s default covers nulls too): a
        # null left here would be NaN in `to_numpy` and a wild index after an int cast (the ood cut's null
        # instrument, 2026-11-23: a device-side assert in the spectrum encoder, stage 1 lost whole).
        adduct_id=pl.col("adduct").replace_strict(index, default=-1).cast(pl.Int16),
        lib_id=pl.col("lib").replace_strict(LIB_INDEX, default=LIB_INDEX["unknown"]).cast(pl.Int8),
        domain_id=pl.col("domain").replace_strict(DOMAIN_INDEX, default=DOMAIN_INDEX["unknown"]).cast(pl.Int8),
    )
    table.write_parquet(out / "meta.parquet")
    np.save(out / "ce.npy", ce_arr)


class SpectrumStore:
    def __init__(self, path: Path = CORPUS / "spectra_store"):
        self.path = Path(path)
        self.mz = np.load(self.path / "mz.npy", mmap_mode="r")
        self.intensity = np.load(self.path / "intensity.npy", mmap_mode="r")
        self.peak_off = np.load(self.path / "peak_off.npy")
        self.ce = np.load(self.path / "ce.npy")
        self.meta = pl.read_parquet(self.path / "meta.parquet")
        self.adducts = AdductVocab((self.path / "adducts.txt").read_text().split("\n"))
        self.mol_id = self.meta["mol_id"].to_numpy()
        self.precursor_mz = self.meta["precursor_mz"].to_numpy()
        self.adduct_id = self._table_ids("adduct_id", len(self.adducts), -1, np.int16, low=-1)
        self.lib_id = self._table_ids("lib_id", len(LIBS), LIB_INDEX["unknown"], np.int8)
        self.domain_id = self._table_ids("domain_id", len(DOMAINS), DOMAIN_INDEX["unknown"], np.int8)
        self.high_res = self.meta["high_res"].to_numpy()
        n = len(self.mol_id)
        if not (len(self.peak_off) == n + 1 and self.peak_off[0] == 0 and self.peak_off[-1] == len(self.mz) == len(self.intensity)
                and (np.diff(self.peak_off) >= 0).all() and len(self.ce) == n):
            raise ValueError(f"spectrum store {self.path}: peak offsets or collision energies do not match its {n} spectra")

    def _table_ids(self, column: str, size: int, default: int, dtype, low: int = 0) -> np.ndarray:
        """`column` as ids into a table of `size` rows, checked on the host before any device gathers with them: a null
        or one outside [low, size) takes `default` (the table's unknown entry), each such spectrum logged. A store
        built by `build_spectrum_store` has none; one built before its unknown defaults (a null instrument's domain
        was a null id, INT_MIN once cast: the ood cut's device-side assert, 2026-11-23) would."""
        given = self.meta[column].cast(pl.Int64, strict=False)
        ids = given.fill_null(default).to_numpy(writable=True)
        bad = given.is_null().to_numpy() | (ids < low) | (ids >= size)
        if bad.any():
            rows = np.flatnonzero(bad)
            print(f"spectrum store {self.path}: {len(rows)} spectra with {column} outside [{low}, {size}) or null take "
                  f"{default}: " + ", ".join(f"{int(self.meta['spec_id'][int(r)])}={self.meta[column][int(r)]}" for r in rows),
                  flush=True)
            ids[bad] = default
        return ids.astype(dtype)

    def __len__(self) -> int:
        return len(self.mol_id)

    def peaks(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        s = slice(self.peak_off[i], self.peak_off[i + 1])
        return self.mz[s], self.intensity[s]


if __name__ == "__main__":
    build_spectrum_store()
