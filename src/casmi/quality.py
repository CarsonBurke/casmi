"""Spectrum quality: how much of a spectrum its precursor's formula can explain.

`explained_share` is the share of square-root intensity, over the fragment peaks below precursor - 1.6, that some
subformula of the formula explains under the record's adduct (`casmi.inverse.annotate`). Contamination and
co-isolated ions leave intensity no subformula reaches, so a low share flags a spectrum that will mislead whichever
model reads it. On S1 (ABLATIONS, omni-full, a63aecf) it predicts unrelated-structure losses in NP-like and synthetic
queries alike (AUC .66 / .82 for omni-kin2); below .6, 43-45% of NP-like queries lose, and NP-like and synthetic
queries have such spectra equally often. It is meant as a chemistry-neutral training weight.

Every corpus spectrum's share: `python -m casmi.quality` writes `data/corpus/explained_share.parquet` (spec_id, row,
explained) with a receipt beside it. NaN where the measure is undefined: the adduct is not a singly charged single
molecule, the formula holds an element outside `casmi.chem.ELEMENTS`, or no peak lies below precursor - 1.6.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path

import numpy as np
import polars as pl

from casmi.chem import ELEMENT_INDEX, ELEMENTS, adduct_carrier, formula_mass, parse_adduct, parse_formula
from casmi.inverse.annotate import A_MATCHED, N_ANN, annotate, ion_deltas
from casmi.receipt import receipt, write
from casmi.spectra import CORPUS, SpectrumStore

OUT = CORPUS / "explained_share.parquet"
BELOW_PRECURSOR = 1.6  # Da: fragment peaks only, the precursor's isotopes excluded


@cache
def _deltas(adduct: str) -> np.ndarray | None:
    """The adduct's ion deltas (`ion_deltas`), None where the measure is undefined for it."""
    a = parse_adduct(adduct) if adduct else None
    if a is None or a.n_mol != 1 or abs(a.charge) != 1:
        return None
    try:
        _, carrier = adduct_carrier(adduct)
    except ValueError:
        carrier = None
    return ion_deltas(a.charge, formula_mass(carrier) if carrier is not None else np.nan)  # {} carries a charge, no atoms


def formula_vector(formula: str) -> np.ndarray | None:
    """Element counts in `ELEMENTS` order, None if the formula holds another element."""
    counts = parse_formula(formula)
    if any(e not in ELEMENT_INDEX for e in counts):
        return None
    return np.array([counts.get(e, 0) for e in ELEMENTS], np.int64)


def explained_share(formula: np.ndarray | None, adduct: str, precursor_mz: float, mz: np.ndarray,
                    intensity: np.ndarray) -> float:
    """Share of sqrt intensity below precursor - 1.6 that a subformula of `formula` (`formula_vector`) explains."""
    deltas = _deltas(adduct)
    if formula is None or deltas is None or not np.isfinite(precursor_mz):
        return np.nan
    below = mz < precursor_mz - BELOW_PRECURSOR
    w = np.sqrt(np.asarray(intensity, np.float64)[below])
    if not below.any() or w.sum() <= 0:
        return np.nan
    out = np.zeros((int(below.sum()), N_ANN), np.int64)
    annotate(formula, np.asarray(mz, np.float64)[below], deltas, out)
    return float((w * (out[:, A_MATCHED] > 0)).sum() / w.sum())


def _chunk(path: Path, rows: np.ndarray, formulas: list[np.ndarray | None]) -> np.ndarray:
    store = SpectrumStore(path)
    adducts = store.meta["adduct"].to_list()
    out = np.full(len(rows), np.nan)
    for i, (r, f) in enumerate(zip(rows, formulas, strict=True)):
        mz, it = store.peaks(int(r))
        out[i] = explained_share(f, adducts[int(r)], float(store.precursor_mz[r]), mz, it)
    return out


def store_explained_share(store: SpectrumStore, formula_of_mol: dict[int, str], rows: np.ndarray | None = None,
                          workers: int = 4, chunk: int = 20_000) -> np.ndarray:
    """`explained_share` of store `rows` (default: all), each against its molecule's formula."""
    rows = np.arange(len(store)) if rows is None else np.asarray(rows)
    vec = {m: formula_vector(f) for m, f in formula_of_mol.items() if f}
    formulas = [vec.get(int(m)) for m in store.mol_id[rows]]
    spans = [slice(a, a + chunk) for a in range(0, len(rows), chunk)]
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("forkserver")) as ex:  # fork deadlocks under polars
        parts = ex.map(_chunk, [store.path] * len(spans), [rows[s] for s in spans], [formulas[s] for s in spans])
        return np.concatenate(list(parts)) if spans else np.zeros(0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    t0 = time.time()
    store = SpectrumStore()
    structures = CORPUS / "structures.parquet"
    formula_of_mol = dict(pl.read_parquet(structures, columns=["mol_id", "formula"]).iter_rows())
    share = store_explained_share(store, formula_of_mol, workers=args.workers)
    table = pl.DataFrame({"spec_id": store.meta["spec_id"], "row": np.arange(len(store), dtype=np.int64),
                          "explained": share})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.write_parquet(args.out)
    write(args.out.with_suffix(".json"), receipt({"spectra": store.path / "meta.parquet", "structures": structures},
                                                 {"below_precursor": BELOW_PRECURSOR, "weight": "sqrt intensity"}))
    print(f"explained share: {len(table)} spectra, {int(np.isfinite(share).sum())} defined, "
          f"median {np.nanmedian(share):.3f}; {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
