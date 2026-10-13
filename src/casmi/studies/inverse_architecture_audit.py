"""CPU diagnostics for frozen inverse-model architecture experiments.

These are input/representation measurements, not model-quality ablations. The
exact alternative enumeration preserves the baseline minimum-penalty support.
"""
from __future__ import annotations

import numpy as np
from numba import njit

from casmi.chem import parse_formula
from casmi.inverse.annotate import TOL_ABS, TOL_PPM
from casmi.inverse.fragments import M_H, MAX_DH, _popcount

PEAK_FIELDS = (
    "raw_matches", "best_explanations", "unique_atom_masks", "union_atoms",
    "mean_fragment_atoms", "largest_fragment_atoms", "union_is_explanation",
)


def heavy_composition(formula: str) -> tuple[tuple[str, int], ...] | None:
    """Safe broad identity prefilter: ignore H and formal charge.

    InChIKey14 can identify protonation states together even though their full
    elemental formula differs. Exact metric keys remain the final criterion.
    """
    try:
        return tuple(sorted((element, count) for element, count in parse_formula(formula).items()
                            if element != "H" and count))
    except (TypeError, ValueError):
        return None


@njit(cache=True)
def exact_peak_evidence(masses, cuts, masks, mz, deltas, tol_ppm=TOL_PPM, tol_abs=TOL_ABS):
    """Uncapped statistics after deduplicating mask/cut/shift/ion explanations.

    Raw-match count retains the baseline definition. A mask repeated under a
    different ion state remains a distinct explanation, but not a distinct atom
    set. Only minimum cuts+abs(shift) explanations enter the union and means.
    """
    out = np.zeros((len(mz), len(PEAK_FIELDS)), np.float64)
    for q in range(len(mz)):
        tol = max(tol_abs, tol_ppm * 1e-6 * mz[q])
        best_pen = 255
        explanations = set([(np.uint64(0), np.uint64(0), 0, 0, 0)])
        explanations.clear()
        for ion in range(len(deltas)):
            if np.isnan(deltas[ion]):
                continue
            for dh in range(-MAX_DH, MAX_DH + 1):
                target = mz[q] - deltas[ion] - dh * M_H
                start = np.searchsorted(masses, target - tol)
                stop = np.searchsorted(masses, target + tol, side="right")
                for f in range(start, stop):
                    out[q, 0] += 1
                    penalty = int(cuts[f]) + abs(dh)
                    if penalty < best_pen:
                        best_pen = penalty
                        explanations.clear()
                    if penalty == best_pen:
                        explanations.add((masks[f, 0], masks[f, 1], int(cuts[f]), dh, ion))
        if not explanations:
            continue
        atom_sets = set([(np.uint64(0), np.uint64(0))])
        atom_sets.clear()
        u0, u1 = np.uint64(0), np.uint64(0)
        atoms_sum, atoms_max = 0.0, 0.0
        for lo, hi, _, _, _ in explanations:
            u0 |= lo
            u1 |= hi
            size = float(_popcount(lo) + _popcount(hi))
            atoms_sum += size
            atoms_max = max(atoms_max, size)
            atom_sets.add((lo, hi))
        out[q, 1] = len(explanations)
        out[q, 2] = len(atom_sets)
        out[q, 3] = _popcount(u0) + _popcount(u1)
        out[q, 4] = atoms_sum / len(explanations)
        out[q, 5] = atoms_max
        out[q, 6] = 1.0 if (u0, u1) in atom_sets else 0.0
    return out


def capacity_report(pair_counts: np.ndarray, capacities=(128, 256, 512)) -> dict:
    """Global coverage and pair overflow, including unmatched pairs."""
    pair_counts = np.asarray(pair_counts, dtype=np.int64)
    total = int(pair_counts.sum())
    return {
        "pairs": len(pair_counts), "alternatives": total,
        "quantiles": dict(zip(("p50", "p90", "p95", "p99", "max"),
                              np.quantile(pair_counts, [.5, .9, .95, .99, 1]).tolist(), strict=True))
        if len(pair_counts) else {},
        "capacities": {str(cap): {
            "overflow_pairs": int((pair_counts > cap).sum()),
            "overflow_fraction": float((pair_counts > cap).mean()) if len(pair_counts) else 0.0,
            "retained_explanation_fraction": float(np.minimum(pair_counts, cap).sum() / total) if total else 1.0,
        } for cap in capacities},
    }


def paired_precision(counts: dict[str, int], delta=0.01, baseline_sd=None) -> dict:
    """Prospective paired precision: bounded differences, no fabricated pairs.

    For an equal-cell mean and |RR treatment-RR control| <=1, variance <=1.
    The bound is deliberately loose; empirical precision requires actual paired
    predictions. Baseline uncertainty cannot substitute for paired uncertainty.
    """
    positive = {cell: n for cell, n in counts.items() if n > 0}
    if len(positive) != len(counts) or not counts:
        raise ValueError("Precision cells must have positive query counts")
    bound = float(np.sqrt(sum(1 / n for n in counts.values())) / len(counts))
    return {"query_counts": counts, "paired_difference_sd_upper_bound": bound,
            "normal_90pct_half_width_upper_bound": 1.6448536269514722 * bound,
            "target_delta": delta, "required_empirical_paired_sd_for_90pct_lower_bound": delta / 1.6448536269514722,
            "baseline_sampling_sd_reference": baseline_sd,
            "interpretation": "No paired effect estimate exists before scoring both arms; baseline SD is not paired SD."}


def energy_signature(values) -> tuple[tuple[float, ...], tuple[float, float] | None]:
    """Sorted recorded values and the model's mean/range in store float32 precision."""
    v = np.asarray(values, dtype=np.float32)
    v = v[np.isfinite(v)]
    if not len(v):
        return (), None
    return tuple(float(x) for x in np.sort(v)), (float(v.mean()), float(v.max() - v.min()))
