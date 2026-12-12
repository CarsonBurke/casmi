"""Competition test spectra in corpus format, plus a spectrum store and query table.

Test spectra are Enveda timsTOF measurements; for model conditioning they are labelled with the
`enveda-np-examples` library (same instrument and processing pipeline; it has no training spectra, so
the inverse model conditions them as an unseen library). Each test molecule becomes
one query whose spectra are its rows in the store that the models can read: of a known adduct (the corpus
vocabulary) and with a peak. A molecule with none is no query (`casmi.submit` gives it its fallback answer).

    uv run python -m casmi.data.test_set [--src data/raw/competition/test.parquet]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

from casmi.chem import parse_adduct
from casmi.data.corpus import ABOVE_PRECURSOR, MAX_PEAKS, _clean_peaks
from casmi.data.domains import instrument_domain
from casmi.spectra import CORPUS, build_spectrum_store

ROOT = Path(__file__).resolve().parents[4]
PROXY_LIB = "enveda-np-examples"


def convert(src: Path, out: Path, corpus: Path | None = None) -> None:
    """Convert a release-format blind input with the designated corpus adduct vocabulary (default `CORPUS`)."""
    corpus = CORPUS if corpus is None else corpus
    out.mkdir(parents=True, exist_ok=True)
    t = pq.read_table(src)
    df = pl.from_arrow(t.drop_columns(["ms2_mzs", "ms2_normalized_intensities"]))
    mzl = t.column("ms2_mzs").combine_chunks()
    inl = t.column("ms2_normalized_intensities").combine_chunks()
    off = mzl.offsets.to_numpy().astype(np.int64)
    mzv = mzl.values.to_numpy(zero_copy_only=False).astype(np.float64)
    inv = inl.values.to_numpy(zero_copy_only=False).astype(np.float64)
    off = off - off[0]
    o, m, i = _clean_peaks(off, mzv, inv, df["precursor_mz"].to_numpy(), MAX_PEAKS, ABOVE_PRECURSOR)

    molecules = sorted(df["molecule_id"].unique().to_list())
    mol_index = {k: j for j, k in enumerate(molecules)}
    charge = [parse_adduct(a).charge for a in df["adduct"].to_list()]
    spectra = df.with_row_index("spec_id").select(
        "spec_id",
        pl.col("molecule_id").replace_strict(mol_index, return_dtype=pl.UInt32).alias("mol_id"),
        pl.lit(PROXY_LIB).alias("lib"),
        pl.col("instrument_type").map_elements(instrument_domain, return_dtype=pl.String).alias("domain"),
        pl.col("instrument_type").alias("instrument"),
        pl.lit(True).alias("high_res"),
        "adduct",
        pl.Series("charge", charge, pl.Int8),
        pl.col("ionization_mode").alias("mode"),
        "precursor_mz",
        pl.lit(None, pl.Float32).alias("ppm"),
        "base_peak_intensity",
        pl.col("collision_energy_ev").alias("ce"),
        pl.col("collision_energy_orig_units").alias("ce_units"),
        pl.Series("n_peaks", np.diff(o).astype(np.int32)),
        "molecule_id",
        "spectrum_id",
    ).to_arrow()
    o32 = o.astype(np.int32)
    spectra = spectra.append_column("mz", pa.ListArray.from_arrays(pa.array(o32), pa.array(m)))
    spectra = spectra.append_column("intensity", pa.ListArray.from_arrays(pa.array(o32), pa.array(i)))
    pq.write_table(spectra, out / "spectra.parquet")

    vocab = (corpus / "spectra_store/adducts.txt").read_text().split("\n")
    build_spectrum_store(out / "spectra.parquet", out / "spectra_store", vocab=vocab)
    meta = pl.read_parquet(out / "spectra_store/meta.parquet")
    readable = (meta["adduct_id"] >= 0).to_numpy() & (np.diff(o) > 0)
    queries = (
        meta.with_row_index("idx")
        .filter(pl.Series(readable))
        .group_by("mol_id")
        .agg(pl.col("idx").alias("spectra"))
        .sort("mol_id")
        .with_columns(pl.col("mol_id").replace_strict(dict(enumerate(molecules)), return_dtype=pl.String).alias("molecule_id"))
    )
    queries.write_parquet(out / "queries.parquet")
    print(f"test: {len(molecules)} molecules, {spectra.num_rows} spectra, "
          f"unknown adducts {(meta['adduct_id'] < 0).sum()}, empty spectra {(np.diff(o) == 0).sum()}; "
          f"{queries.height} queries of the {int(readable.sum())} readable spectra")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=Path, default=ROOT / "data/raw/competition/test.parquet")
    ap.add_argument("--out", type=Path, default=ROOT / "data/test")
    args = ap.parse_args()
    convert(args.src, args.out)


if __name__ == "__main__":
    main()
