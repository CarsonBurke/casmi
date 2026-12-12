"""Fit an ordered mass partition exclusively from FIT scans, without their targets."""

from pathlib import Path
from time import perf_counter

import numpy as np
from numba import njit

from casmi import usage
from scripts.discovery import fit_projection, panel_spectra
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import refit_spectra_features as original
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_mass_grid_20261212")
WIDTH = int(original.BASE[1])
OFFSET = 200.0
RESOLUTION = 4e-6


def binding():
    return dict(
        source=grammar.digest(__file__),
        physical=panel_spectra.RECEIPT_SHA,
        fitting=fit_projection.RECEIPT_SHA,
        projection=grammar.digest(original.__file__),
        width=WIDTH,
        offset=OFFSET,
        resolution=RESOLUTION,
        allow_promotion=False,
    )


@njit(cache=True)
def histogram(hist, approved, owner_offsets, off, mz, power, pmz, charge):
    n = 0
    for i in range(len(approved)):
        if not approved[i]:
            continue
        lo, hi = owner_offsets[i], owner_offsets[i + 1]
        for s in range(lo, hi):
            a, b = off[s], off[s + 1]
            total = 0.0
            for j in range(a, b):
                total += power[j]
            if total <= 0:
                raise ValueError("empty scan")
            scale = 1.0 / ((hi - lo) * total)
            for j in range(a, b):
                x = mz[j]
                k = int(np.log1p(x / OFFSET) / RESOLUTION)
                if not 0 <= k < len(hist):
                    raise ValueError("mass outside histogram")
                w = power[j] * scale
                if abs(charge[s]) == 1 and x > pmz[s] - 0.55:
                    w *= 0.04
                hist[k] += w
            n += b - a
    return n


def ward(hist, width):
    """Merge disjoint reciprocal nearest neighbors, stable at equal cost.

    Keep the first elementary cell of each cluster and the initial support
    separately. A boundary lies between the last occupied cell on its left
    and the first occupied cell on its right, never across an observed peak.
    """
    occupied = np.flatnonzero(hist)
    require(0 < width <= len(occupied) and np.isfinite(hist).all() and hist.min() >= 0, "invalid density")
    first = np.arange(len(occupied))
    weights = hist[occupied].astype(np.float64)
    means = occupied.astype(np.float64) + 0.5
    # Parallel rounds recover the hierarchy, not its chronological cut.
    # A cheap pair created in a later round can precede a distant expensive
    # pair from round one. Rank the removed boundaries by global cost.
    level = np.full(len(first), np.inf)
    while len(first) > 1:
        a, b = weights[:-1], weights[1:]
        costs = np.diff(means) ** 2 * (a * b / (a + b))
        left = np.flatnonzero((costs < np.r_[np.inf, costs[:-1]]) & (costs <= np.r_[costs[1:], np.inf]))
        right = left + 1
        level[first[right]] = costs[left]
        keep = np.ones(len(first), bool)
        keep[right] = False
        weights[left] += weights[right]
        means[left] += (means[right] - means[left]) * (weights[right] / weights[left])
        weights, means, first = weights[keep], means[keep], first[keep]
    first = np.sort(np.argsort(level, kind="stable")[-width:])
    weights = np.add.reduceat(hist[occupied], first)
    edge = (occupied[first[1:] - 1] + occupied[first[1:]] + 1) * 0.5
    return OFFSET * np.expm1(edge * RESOLUTION), weights


def collect():
    rows = fit_projection.fit_rows()
    owners = np.unique(rows[:, 1])
    # 2**21 cells extend beyond any measured m/z. Access is range-checked.
    hist = np.zeros(1 << 21, np.float64)
    seen = []
    n = 0
    for batch in panel_spectra.TrainingSpectra():
        selected = np.isin(batch.owners, owners, assume_unique=True)
        keep = np.repeat(selected, np.diff(batch.owner_offsets))
        seen.append(np.column_stack((batch.scan[keep], batch.mol_id[keep])))
        charge = original._adducts(batch._vocab)[batch.adduct_id, 0]
        n += histogram(
            hist,
            selected,
            batch.owner_offsets,
            batch.peak_off,
            batch.mz,
            batch.intensity,
            batch.precursor_mz,
            charge,
        )
    physical = np.concatenate(seen)
    require(np.array_equal(rows, physical[np.argsort(physical[:, 0])]), "changed FIT scan or sibling")
    return hist, dict(pairs=grammar.sha(rows), scans=len(rows), owners=len(owners), peaks=n)


def build():
    start = perf_counter()
    hist, meta = collect()
    middle = perf_counter()
    grid, weights = ward(hist, WIDTH)
    require((np.diff(grid) > 0).all() and np.isfinite(grid).all(), "invalid partition")
    span = np.diff(np.r_[0.0, grid, np.inf])
    order = np.argsort(span)
    weight = weights / weights.sum()
    median = span[order[np.searchsorted(weight[order].cumsum(), 0.5)]]
    return grid, dict(
        binding=binding(),
        **meta,
        occupied=int(np.count_nonzero(hist)),
        power=float(weights.sum()),
        median=float(median),
        below_10mda=float(weight[span < 0.010].sum()),
        edges=grammar.sha(grid),
        collect_s=middle - start,
        merge_s=perf_counter() - middle,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        grid, report = build()
    report.update(usage=usage.process(), scope=scope.report())
    ROOT.mkdir(exist_ok=False)
    with (ROOT / "edges.f64").open("xb") as f:
        f.write(grid)
    print(report)
    grammar.stamp(ROOT / "receipt.json", report)
