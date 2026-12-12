"""Subtract same-parent weak-anchor spectra, independently restrict donor chemistry."""

from time import perf_counter

import numpy as np
from numba import njit

from casmi import chem, usage
from scripts.discovery import intermediate_assay as assay
from scripts.discovery import observed_search
from scripts.discovery.refit_model_data import digest, require, sha

s = assay.support
ROOT = s.ROOT
PIN = "33a56b1d10ee2b3035c804bd84bab0f90ce641b9b84b7f43329602b6fe038c33"
ARMS = ("all", "no_homolog", "different_hetero", "far", "paired", "paired_hetero", "exact", "exact_hetero")


@njit(cache=True)
def alternate(d, mass, begin, end, raw):
    ad, pmz, off, mz, power, ce, energy = raw
    idx = -1
    exact = -1
    best = 1e30
    closest = 1e30
    for j in range(begin, end):
        if j == d or ad[j] != ad[d] or abs(pmz[j] - pmz[d]) > 0.025:
            continue
        lo, hi = off[j], off[j + 1]
        if mz[lo] > mass - 5:
            continue
        k = lo + np.searchsorted(mz[lo:hi], mass - 0.01)
        active = False
        while k < hi and mz[k] <= mass + 0.01:
            if power[k] >= 0.01:
                active = True
                break
            k += 1
        if active:
            continue
        ratio = abs(np.log((hi - lo) / (off[d + 1] - off[d])))
        if (energy[j] < 0) != (energy[d] < 0):
            continue
        cost = abs(energy[j] - energy[d]) + 1e-6 * ratio
        if cost < best:
            idx = j
            best = cost
        if energy[d] < 0 or energy[d] != energy[j]:
            continue
        same = True
        for p in range(ce.shape[1]):
            if ce[j, p] != ce[d, p] and not (np.isnan(ce[j, p]) and np.isnan(ce[d, p])):
                same = False
        if same and ratio < closest:
            exact = j
            closest = ratio
    return idx, exact


@njit(cache=True)
def paired(
    pairs, codes, donors, offset, fold, owner, scan, mass, rows, groups, series, hetero, raw, assigned
):
    _, pmz, off, mz, power, _, _ = raw
    alt = np.full((len(donors), 2), -2, np.int32)
    selected = np.empty((8, 2, assay.CAP, 2), np.int32)
    out = np.zeros((len(pairs), 8, 9), np.float64)
    for i in range(len(pairs)):
        anchor = pairs[i, 0]
        self = owner[anchor]
        q = scan[anchor]
        cut = mass[anchor]
        for side in (0, 1):
            key = codes[i, side]
            for k in range(offset[key], offset[key + 1]):
                d = donors[k]
                u = owner[d]
                if fold[u] == fold[self]:
                    continue
                donor = scan[d]
                gap = abs(pmz[donor] - pmz[q])
                if gap <= 5 or abs(mass[d] - cut) > 0.025:
                    continue
                if alt[k, 0] == -2:
                    r = rows[u]
                    alt[k, 0], alt[k, 1] = alternate(donor, mass[d], groups[r], groups[r + 1], raw)
                v, w = alt[k, 0], alt[k, 1]
                diff = hetero[u] != hetero[self]
                ok = (
                    True,
                    series[u] != series[self],
                    diff,
                    diff and gap > 75,
                    v >= 0,
                    v >= 0 and diff,
                    w >= 0,
                    w >= 0 and diff,
                )
                for mode in range(8):
                    if not ok[mode]:
                        continue
                    n = int(out[i, mode, 6 + side])
                    if n < assay.CAP:
                        selected[mode, side, n, 0] = donor
                        selected[mode, side, n, 1] = v if mode < 6 else w
                    out[i, mode, 6 + side] += 1
        cache = {}
        for mode in range(8):
            count = int(min(assay.CAP, out[i, mode, 6], out[i, mode, 7]))
            if count == 0:
                continue
            for t in range(count):
                upper = min(pmz[q], pmz[selected[mode, 0, t, 0]], pmz[selected[mode, 1, t, 0]]) - 5
                for side in (0, 1):
                    for negative in range(1 + int(mode >= 4)):
                        donor = selected[mode, side, t, negative]
                        tag = (donor, upper)
                        if tag not in cache:
                            cache[tag] = assay.match(q, donor, cut, upper, off, mz, power, assigned)
                        dot, norm = cache[tag]
                        for band in range(3):
                            out[i, mode, 3 * negative + band] += dot[band] * ((1 - 2 * side) / count)
                        if side == 0 and negative == 0 and norm[2] > 0:
                            out[i, mode, 8] += 1
    return out


def stats(out, family):
    report = {}
    for j, name in enumerate(ARMS):
        a = out[:, j]
        valid = (a[:, 6:8].min(1) > 0) & (a[:, 8] > 0)
        baseline = out[valid, 0, :3]
        strong = a[valid, :3]
        weak = a[valid, 3:6]
        f = family[valid]
        z = dict(baseline=baseline, strong=strong)
        if j >= 4:
            z.update(weak=weak, difference=strong - weak)
        cases = {}
        for label, margins in z.items():
            u = {
                k: assay.scoring.accuracy(margins[:, ix], f)
                for ix, k in enumerate(("lower", "residual", "upper"))
            }
            u["paired"] = assay.scoring.summary(0.5 * (np.sign(margins[:, 1]) - np.sign(margins[:, 2])), f)
            cases[label] = u
        report[name] = cases
        print(
            name,
            int(valid.sum()),
            {k: [round(a.get("mean", 0.0), 5) for a in v.values()] for k, v in cases.items()},
            flush=True,
        )
    return report


def main(scope):
    doc = s.grade.read_receipt(ROOT / "assay.json", PIN)
    base = s.build.archive.load(ROOT / "assay.npz", doc["payload"])
    x = s.read("fit")
    pairs, codes, donors, offset = assay.questions(x)
    require(
        sha(donors) == doc["donors"]
        and np.array_equal(pairs, base.pairs)
        and np.array_equal(codes, base.codes),
        "different assay",
    )
    grid = observed_search.catalogue()
    formula = grid.formula[x.formula].astype(np.int64)
    require(chem.ELEMENTS[:2] == ("C", "H") and formula.shape[1] == len(chem.ELEMENTS), "wrong formula order")
    other = formula[:, 2:]
    hetero = np.unique(other, axis=0, return_inverse=True)[1]
    series = np.unique(
        np.column_stack((other, formula[:, 1] - 2 * formula[:, 0])), axis=0, return_inverse=True
    )[1]
    data = s.build.memory.physical.load("fit")
    require(
        np.array_equal(data.owners[x.rows], x.owners) and np.array_equal(data.mz[x.peak], x.mass),
        "wrong measurement",
    )
    assigned = np.zeros(len(data.mz), bool)
    assigned[x.peak] = True
    known = data.ce > 0
    energy = np.where(known.any(1), np.where(known, data.ce, 0.0).sum(1) / np.maximum(1, known.sum(1)), -1.0)
    raw = data.adduct, data.pmz, data.peak_off, data.mz, data.intensity, data.ce, energy
    start = perf_counter()
    values = paired(
        pairs,
        codes,
        donors,
        offset,
        x.fold,
        x.owner,
        x.scan,
        x.mass,
        x.rows,
        data.owner_offsets,
        series,
        hetero,
        raw,
        assigned,
    )
    sec = perf_counter() - start
    require(
        np.array_equal(values[:, 0, :3], base.values[:, :3])
        and np.array_equal(values[:, 0, 6:], base.values[:, [6, 7, 10]]),
        "replay drift",
    )
    report = stats(values, x.family[base.owner])
    payload = s.build.archive.save(ROOT / "control.npz", values=values)
    s.build.archive.publish(
        ROOT / "control.json",
        scope,
        program=digest(__file__),
        parent=PIN,
        payload=payload,
        report=report,
        order=list(ARMS),
        seconds=sec,
        formula=observed_search.PINS,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        main(scope)
