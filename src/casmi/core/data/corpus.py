"""Build the cleaned spectrum corpus and the structure table from the competition training file.

Outputs (under data/corpus/):
  structures.parquet  one row per structure identity (the metric key), with a representative SMILES
  spectra.parquet     one row per usable spectrum, peaks cleaned, adduct parsed, signed ppm error

    uv run python -m casmi.data.corpus
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
from numba import njit
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
from tqdm import tqdm

from casmi.cache import CACHE, cached_values
from casmi.chem import ELEMENTS, mol_formula_and_mass, parse_adduct, parse_formula
from casmi.data.domains import HIGH_RES, instrument_domain

ROOT = Path(__file__).resolve().parents[4]
RAW = ROOT / "data/raw/competition/train.parquet"
OUT = ROOT / "data/corpus"

MAX_PEAKS = 512
# Fragments heavier than the precursor plus its isotopes are contaminants (the test file was cut at +2 Da).
ABOVE_PRECURSOR = 2.0


@njit(cache=True)
def _clean_peaks(offsets, mz, inten, prec, max_peaks, above):
    n = len(offsets) - 1
    out_off = np.zeros(n + 1, np.int64)
    keep = np.zeros(len(mz), np.bool_)
    for i in range(n):
        a, b = offsets[i], offsets[i + 1]
        cnt = 0
        for j in range(a, b):
            if inten[j] > 0 and np.isfinite(mz[j]) and np.isfinite(inten[j]) and mz[j] > 0 and mz[j] <= prec[i] + above:
                keep[j] = True
                cnt += 1
        if cnt > max_peaks:
            idx = np.empty(cnt, np.int64)
            k = 0
            for j in range(a, b):
                if keep[j]:
                    idx[k] = j
                    k += 1
            order = np.argsort(-inten[idx])
            for t in range(max_peaks, cnt):
                keep[idx[order[t]]] = False
            cnt = max_peaks
        out_off[i + 1] = out_off[i] + cnt
    m_out = np.empty(out_off[-1], np.float64)
    i_out = np.empty(out_off[-1], np.float32)
    for i in range(n):
        a, b = offsets[i], offsets[i + 1]
        sel = np.empty(out_off[i + 1] - out_off[i], np.int64)
        k = 0
        for j in range(a, b):
            if keep[j]:
                sel[k] = j
                k += 1
        order = np.argsort(mz[sel])
        top = 0.0
        for t in range(k):
            if inten[sel[t]] > top:
                top = inten[sel[t]]
        for t in range(k):
            m_out[out_off[i] + t] = mz[sel[order[t]]]
            i_out[out_off[i] + t] = inten[sel[order[t]]] / top
    return out_off, m_out, i_out


def precise_mz(offsets: np.ndarray, mz: np.ndarray) -> np.ndarray:
    """Per spectrum: whether its peaks carry sub-0.01 Da information (at least half of them, and one)."""
    frac = (mz * 100.0) % 1.0
    has_decimals = np.minimum(frac, 1 - frac) > 1e-6
    counted = np.concatenate([[0], np.cumsum(has_decimals, dtype=np.int64)])
    n_peaks = np.diff(offsets)
    return counted[offsets[1:]] - counted[offsets[:-1]] >= np.maximum(1, 0.5 * n_peaks)


def clean_peaks(offsets: np.ndarray, mz: np.ndarray, intensity: np.ndarray, precursor_mz: np.ndarray
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cleaned peak lists (offsets, m/z, intensity) of spectra given as flat arrays with int64 `offsets`:
    finite positive peaks up to the precursor + ABOVE_PRECURSOR, the strongest MAX_PEAKS, sorted by m/z and
    normalised to the base peak."""
    return _clean_peaks(offsets, mz.astype(np.float64), intensity.astype(np.float64),
                        np.asarray(precursor_mz, np.float64), MAX_PEAKS, ABOVE_PRECURSOR)


def acquisition(meta: pl.DataFrame, masses: pl.DataFrame) -> pl.DataFrame:
    """`meta` (adduct, instrument_type, precursor_mz, mol_id) with the parsed adduct (n_mol, charge, delta_mass),
    instrument `domain` and the precursor's signed error `ppm` against its structure's mass (`masses`: mol_id,
    mol_mass)."""
    adducts = {a: parse_adduct(a) for a in meta["adduct"].unique().to_list() if a is not None}
    ad_df = pl.DataFrame(
        [
            (a, p.n_mol if p else None, p.charge if p else None, p.delta_mass if p else None)
            for a, p in adducts.items()
        ],
        schema={"adduct": pl.String, "n_mol": pl.Int64, "charge": pl.Int64, "delta_mass": pl.Float64},
        orient="row",
    )
    domains = {s: instrument_domain(s) for s in meta["instrument_type"].unique().to_list()}
    return (
        meta.join(ad_df, on="adduct", how="left", maintain_order="left")
        .join(masses, on="mol_id", how="left", maintain_order="left")
        .with_columns(
            pl.col("instrument_type").replace_strict(domains, default="unknown").alias("domain"),
        )
        .with_columns(
            theo=(pl.col("n_mol") * pl.col("mol_mass") + pl.col("delta_mass") - pl.col("charge") * 0.000548579909065)
            / pl.col("charge").abs()
        )
        .with_columns(ppm=(pl.col("precursor_mz") - pl.col("theo")) / pl.col("theo") * 1e6)
    )


def usable(meta: pl.DataFrame) -> pl.DataFrame:
    """The spectra a library keeps: a known structure, a singly charged single-molecule ion, at least one peak
    and a tandem-MS instrument; `high_res` when the analyser and the m/z (`precise_mz`) are precise."""
    return (
        meta.filter(
            pl.col("mol_id").is_not_null()
            & (pl.col("n_mol") == 1)
            & (pl.col("charge").abs() == 1)
            & (pl.col("n_peaks") >= 1)
            & (pl.col("domain") != "other")
        )
        .with_columns(
            high_res=pl.col("domain").is_in(list(HIGH_RES)) & pl.col("precise_mz"),
        )
    )


def spectra_table(keep: pl.DataFrame, offsets: np.ndarray, mz: np.ndarray, intensity: np.ndarray) -> pa.Table:
    """Corpus-format rows (`spectra.parquet`) of the `keep` spectra (raw-file columns, mol_id, the `acquisition`
    and `usable` columns), whose `row`s index the cleaned peak arrays."""
    rows = keep["row"].to_numpy()
    starts, ends = offsets[rows], offsets[rows + 1]
    lens = ends - starts
    idx = np.concatenate([np.arange(s, e) for s, e in zip(starts, ends, strict=True)]) if len(rows) else np.zeros(0, np.int64)
    new_off = np.concatenate([[0], np.cumsum(lens)]).astype(np.int32)
    mz_arr = pa.ListArray.from_arrays(pa.array(new_off), pa.array(mz[idx]))
    in_arr = pa.ListArray.from_arrays(pa.array(new_off), pa.array(intensity[idx]))
    spectra = keep.select(
        pl.col("row").alias("spec_id"),
        pl.col("mol_id").cast(pl.UInt32),
        pl.col("ingest_lib").alias("lib"),
        "domain",
        pl.col("instrument_type").alias("instrument"),
        "high_res",
        "adduct",
        pl.col("charge").cast(pl.Int8),
        pl.col("ionization_mode").alias("mode"),
        "precursor_mz",
        pl.col("ppm").cast(pl.Float32),
        "base_peak_intensity",
        pl.col("collision_energy_ev").alias("ce"),
        pl.col("collision_energy_orig_units").alias("ce_units"),
        pl.col("n_peaks").cast(pl.Int32),
    ).to_arrow()
    return spectra.append_column("mz", mz_arr).append_column("intensity", in_arr)


# Per-SMILES structure info (formula, mass, charge, heavy atoms, RDKit canonical SMILES), cross-run; versioned with
# `_structure_info` and the elements it admits.
INFO_CACHE = CACHE / "corpus_structure_info_v1"
_INFO = {"formula": pl.String, "mass": pl.Float64, "charge": pl.Int64, "n_heavy": pl.Int64, "canonical": pl.String}


def _structure_info(smiles: str) -> tuple:
    """`_INFO` of a SMILES; all null when RDKit cannot parse it or it has an element outside `ELEMENTS`."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return (None,) * len(_INFO)
    try:
        counts = parse_formula(CalcMolFormula(mol))
    except ValueError:
        return (None,) * len(_INFO)
    if any(e not in ELEMENTS for e in counts):
        return (None,) * len(_INFO)
    formula, mass = mol_formula_and_mass(mol)
    return formula, mass, Chem.GetFormalCharge(mol), mol.GetNumHeavyAtoms(), Chem.MolToSmiles(mol)


def _structure_infos(smiles: list[str]) -> list[tuple]:
    return [_structure_info(s) for s in smiles]


def build_structures(smiles_by_ik: pl.DataFrame, workers: int) -> pl.DataFrame:
    """One row per distinct training SMILES -> metric key (`casmi.eval.candidates.metric_keys`) and structure info
    (`INFO_CACHE`), both read from the cross-run caches and computed only for SMILES no run has seen."""
    from casmi.eval.candidates import metric_keys

    smiles = smiles_by_ik["normalized_smiles"].unique().to_list()
    info = cached_values(INFO_CACHE, smiles, _structure_infos, _INFO, workers, chunk=256)
    return (info.filter(pl.col("formula").is_not_null())
            .join(metric_keys(smiles, workers).filter(pl.col("key").is_not_null()), on="smiles")
            .select(pl.col("smiles").alias("normalized_smiles"), "key", "formula", "mass", "charge", "n_heavy",
                    pl.col("canonical").alias("smiles"))
            .join(smiles_by_ik, on="normalized_smiles"))


def identities(per_smiles: pl.DataFrame) -> pl.DataFrame:
    """One row per metric key of `build_structures` rows (with `n`, spectra per spelling): the most frequently
    measured spelling as its representative SMILES, its InChIKey14s (`train_ik14s`) and spectra (`n_spectra_raw`).
    Ties go to the smallest spelling: the order is total, so the representative (and its mass, which the spellings of
    one key need not share) does not follow the input's row order."""
    return (
        per_smiles.sort(["n", "normalized_smiles", "inchikey14"], descending=[True, False, False])
        .group_by("key", maintain_order=True)
        .agg(
            pl.col("smiles").first(),
            pl.col("formula").first(),
            pl.col("mass").first(),
            pl.col("charge").first(),
            pl.col("n_heavy").first(),
            pl.col("inchikey14").unique(maintain_order=True).alias("train_ik14s"),
            pl.col("n").sum().alias("n_spectra_raw"),
        )
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=20)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    meta_cols = [
        "ingest_lib", "normalized_smiles", "inchikey14", "molecular_formula", "ionization_mode",
        "instrument_type", "adduct", "precursor_mz", "base_peak_intensity", "collision_energy_ev",
        "collision_energy_orig_units",
    ]
    meta = pl.read_parquet(RAW, columns=meta_cols).with_row_index("row")

    # --- structures -------------------------------------------------------------------------
    smiles_counts = meta.group_by("normalized_smiles", "inchikey14").agg(pl.len().alias("n"))
    per_smiles = build_structures(smiles_counts, args.workers)
    structures = identities(per_smiles).sort("key").with_row_index("mol_id")
    smiles_to_mol = per_smiles.select("normalized_smiles", "key").join(
        structures.select("key", "mol_id"), on="key"
    )

    # --- spectra metadata -------------------------------------------------------------------
    meta = acquisition(meta.join(smiles_to_mol, on="normalized_smiles", how="left", maintain_order="left"),
                       structures.select("mol_id", pl.col("mass").alias("mol_mass")))

    # --- peaks ------------------------------------------------------------------------------
    pf = pq.ParquetFile(RAW)
    mz_parts, int_parts, off_parts = [], [], []
    base = 0
    for rg in tqdm(range(pf.num_row_groups), desc="peaks"):
        t = pf.read_row_group(rg, columns=["ms2_mzs", "ms2_normalized_intensities", "precursor_mz"])
        mzl = t.column("ms2_mzs").combine_chunks()
        inl = t.column("ms2_normalized_intensities").combine_chunks()
        off = mzl.offsets.to_numpy().astype(np.int64)
        assert np.array_equal(off, inl.offsets.to_numpy())
        mzv = mzl.values.to_numpy(zero_copy_only=False)
        inv = inl.values.to_numpy(zero_copy_only=False)
        off = off - off[0]
        o, m, i = clean_peaks(off, mzv, inv, t.column("precursor_mz").to_numpy())
        mz_parts.append(m)
        int_parts.append(i)
        off_parts.append(o[1:] + base)
        base += o[-1]
    offsets = np.concatenate([[0], *off_parts])
    all_mz = np.concatenate(mz_parts)
    all_int = np.concatenate(int_parts)

    meta = meta.with_columns(
        pl.Series("n_peaks", np.diff(offsets)),
        pl.Series("precise_mz", precise_mz(offsets, all_mz)),
    )
    keep = usable(meta)
    spectra = spectra_table(keep, offsets, all_mz, all_int)
    pq.write_table(spectra, OUT / "spectra.parquet", row_group_size=100_000, compression="zstd")

    n_by_mol = keep.group_by("mol_id").agg(pl.len().alias("n_spectra"), pl.col("ingest_lib").unique().alias("libs"))
    structures = structures.join(n_by_mol, on="mol_id", how="left").with_columns(pl.col("n_spectra").fill_null(0))
    structures.write_parquet(OUT / "structures.parquet")
    print(f"structures {structures.height}  spectra {spectra.num_rows} (of {meta.height})")


if __name__ == "__main__":
    main()
