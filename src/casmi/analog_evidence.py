"""Sparse, acquisition-matched library evidence for the listwise judge."""

from __future__ import annotations

import numpy as np
import polars as pl

from casmi.analogs import TOL_DA
from casmi.chem import parse_adduct

PEAK_FIELDS = ("mz", "neutral_loss", "intensity", "direct_intensity", "direct_error",
               "shifted_intensity", "shifted_error")
DONOR_FIELDS = ("similarity", "delta_mz", "shift_usable")


def mirror_exclusions(queries: pl.DataFrame, group: np.ndarray) -> pl.DataFrame:
    """Expand query acquisitions to registered copies without scanning the library per query."""
    order = np.argsort(group, kind="stable")
    sorted_group = group[order]
    additions = []
    for spectra in queries["spectra"]:
        roots = np.unique(group[np.asarray(spectra, dtype=np.int64)])
        lo = np.searchsorted(sorted_group, roots, side="left")
        hi = np.searchsorted(sorted_group, roots, side="right")
        additions.append(np.concatenate([order[a:b] for a, b in zip(lo, hi, strict=True)]).tolist()
                         if len(lo) else [])
    copies = pl.Series("copies", additions, dtype=pl.List(pl.Int64))
    if "exclude_spectra" in queries.columns:
        return queries.with_columns(exclude_spectra=pl.col("exclude_spectra").fill_null([]).list.set_union(copies))
    return queries.with_columns(copies.alias("exclude_spectra"))


def shift_usable(query_adduct: str, donor_adduct: str, delta: float) -> bool:
    """A precursor delta can describe a fragment shift for matching singly charged monomers."""
    adduct = parse_adduct(query_adduct)
    return (query_adduct == donor_adduct and adduct is not None and adduct.n_mol == 1
            and abs(adduct.charge) == 1 and abs(delta) > 2 * TOL_DA)


def _match(target: np.ndarray, donor: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Intensity and signed m/z residual at each target, from the cleaned hybrid-search peaks."""
    if not len(donor):
        return np.zeros_like(target), np.zeros_like(target)
    mz = donor[:, 0]
    left = np.searchsorted(mz, target - TOL_DA).clip(max=len(mz) - 1)
    error = mz[left] - target
    good = np.abs(error) <= TOL_DA
    return np.where(good, donor[left, 1], 0), np.where(good, error, 0)


def peak_evidence(query: np.ndarray, donor: np.ndarray, precursor: float, delta: float, shifted: bool,
                  limit: int) -> np.ndarray:
    """Top-intensity query peaks with independent direct and shift matches, including unmatched peaks.

    Delta is query precursor minus donor precursor. Cleaned donor peaks are separated by ≥ .05 Da,
    so at most one donor peak can occur in a ± .02 Da window. The signed errors are relative to
    the tested m/z, in Da. A zero donor intensity means no match. The neutral loss is in m/z units.
    """
    keep = np.sort(np.argsort(-query[:, 1], kind="stable")[:limit])
    mz, intensity = query[keep].T
    direct, direct_error = _match(mz, donor)
    shift, shift_error = _match(mz - delta, donor) if shifted else (np.zeros_like(mz), np.zeros_like(mz))
    return np.column_stack((mz, precursor - mz, intensity, direct, direct_error, shift, shift_error))
