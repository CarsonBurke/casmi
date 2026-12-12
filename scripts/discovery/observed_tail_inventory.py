"""Physical support of omitted reciprocal responses on frozen candidate axes.

This reads only incidence, spectra and ungraded prices. No truth addresses,
labels, reserve acquisitions, leaderboard values or alternative fits.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from numba import njit

from casmi import usage
from scripts.discovery import observed_ion_tail as tag
from scripts.discovery import observed_ion_tail_issue as observations
from scripts.discovery import observed_tail_power_issue as source
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

PIN = "b5f057ad1da979cf9aef4f1835f792560f8eef4d83493b9f1120f033ce161e9c"
ROOT = Path("data/tmp/discovery_observed_tail_inventory_20261212")
FIELDS = (
    "retained",
    "extra",
    "repeated",
    "repeated_hidden",
    "covered_pairs",
    "same_route",
    "hidden_shared",
    "hidden_anchored",
    "scans",
    "opportunities",
    "different_energy",
    "same_null",
)


@njit(cache=True)
def pairs(scans, peaks, mz, pmz, carrier, ce, flags, totals):
    n = len(totals)
    length = totals[:, 1] + totals[:, 3]
    ptr = np.zeros(n + 1, np.int32)
    ptr[1:] = length.cumsum()
    events = np.empty((ptr[-1], 7), np.int32)
    seen = 0
    for q in range(n):
        count = np.zeros(10, np.int64)
        for s in range(scans[q], scans[q + 1]):
            nearest = True
            for t in range(s - 1, scans[q] - 1, -1):
                if carrier[s, 0] != carrier[t, 0]:
                    continue
                adjacent = nearest
                nearest = False
                if abs(pmz[s] - pmz[t]) > 1.0e-5 * pmz[s]:
                    continue
                known_left = known_right = changed = False
                for k in range(6):
                    x, y = ce[s, k], ce[t, k]
                    known_left |= x > 0
                    known_right |= y > 0
                    changed |= not (x == y or np.isnan(x) and np.isnan(y))
                different = known_left and known_right and changed
                count[0] += 1
                count[7] += adjacent
                for shifted in range(2):
                    delta = shifted * 0.0112334
                    j = peaks[t]
                    for i in range(peaks[s], peaks[s + 1]):
                        if not flags[i] & tag.FRAGMENT:
                            break
                        left = mz[i] + delta
                        bound = 5.0e-6 * left
                        while j < peaks[t + 1] and mz[j] < left - bound:
                            j += 1
                        if j == peaks[t + 1] or not flags[j] & tag.FRAGMENT:
                            break
                        right = mz[j]
                        if right > left + bound or (j + 1 < peaks[t + 1] and mz[j + 1] <= left + bound):
                            continue
                        bound = 5.0e-6 * right
                        if (
                            abs(left - right) > bound
                            or (i > peaks[s] and mz[i - 1] + delta >= right - bound)
                            or (i + 1 < peaks[s + 1] and mz[i + 1] + delta <= right + bound)
                        ):
                            continue
                        missed = int(not (flags[i] & tag.RETAINED)) + int(not (flags[j] & tag.RETAINED))
                        if seen >= ptr[q + 1]:
                            raise ValueError("pair overflow")
                        events[seen, 0] = i
                        events[seen, 1] = j
                        events[seen, 2] = missed
                        events[seen, 3] = int(different)
                        events[seen, 4] = shifted
                        events[seen, 5] = int(carrier[s, 1] > 0)
                        events[seen, 6] = q
                        seen += 1
                        count[1 + shifted * 2] += 1
                        count[2 + shifted * 2] += missed == 0
                        if not shifted:
                            count[5] += different
                            count[6] += different and missed == 0
                            count[8] += adjacent
                            count[9] += missed == 2
        if seen != ptr[q + 1] or np.any(count != totals[q]):
            raise ValueError("changed reciprocal measurement totals")
    return ptr, events


@njit(cache=True, nogil=True)
def _insert(incidences, row, slot, origin, head, link, route, at, retained, base):
    first, second, occurrence, code = incidences
    for mode in range(2):
        off, hits, isotopes = first if mode == 0 else second
        for j in range(off[slot], off[slot + 1]):
            key = hits[j, 0]
            peak = occurrence[row, key] - origin
            h = hits[j, 1:4]
            declared = bool(h[0] & 16) if mode else bool(h[2] & 8)
            species = code[row, key] + 1 if declared else 0
            address = np.int64(
                h[0]
                + 256 * h[1]
                + 65536 * h[2]
                + 16777216 * isotopes[j]
                + 67108864 * mode
                + 134217728 * species
            )
            if peak < 0 or peak >= len(head) or at >= len(route):
                raise ValueError("changed physical event address")
            link[at] = head[peak]
            head[peak] = at
            route[at] = address
            if base:
                retained.add(address)
            at += 1
    return at


@njit(cache=True, nogil=True)
def support(scans, peaks, ptr, events, owner, position, base, added, starts, capacity, flags):
    best = np.zeros(len(events), np.uint8)
    rows = np.zeros((len(scans) - 1, position.shape[1], 12), np.int32)
    head = np.empty(np.diff(peaks[scans]).max(), np.int32)
    link = np.empty(capacity, np.int32)
    route = np.empty(capacity, np.int64)
    width = position.shape[1]
    counted = np.empty(np.diff(scans).max(), np.uint8)
    for v, q in enumerate(owner):
        lo = peaks[scans[q]]
        n = peaks[scans[q + 1]] - lo
        for k in range(width):
            p = position[v, k]
            if p < 0:
                continue
            if p // width != q:
                raise ValueError("wrong physical owner")
            head[:n] = -1
            retained = {np.int64(-1)}
            at = _insert(base, v, v * width + k, lo, head[:n], link, route, 0, retained, True)
            for e in range(starts[v], starts[v + 1]):
                at = _insert(added, e, e * width + k, lo, head[:n], link, route, at, retained, False)
            row = rows[q, p % width]
            counted[:] = 0
            for s in range(scans[q], scans[q + 1]):
                for mark in range(peaks[s], peaks[s + 1]):
                    if head[mark - lo] < 0:
                        continue
                    if flags[mark] & tag.RETAINED:
                        row[0] += 1
                        continue
                    row[1] += 1
                    if flags[mark] & tag.REPEAT:
                        row[2] += 1
                        row[3] += not (flags[mark] & tag.RETAINED_PARTNER)
                        s0 = s - scans[q]
                        row[8] += not counted[s0]
                        counted[s0] = 1
            for j in range(ptr[q], ptr[q + 1]):
                left = head[events[j, 0] - lo]
                right = head[events[j, 1] - lo]
                if left < 0 or right < 0:
                    continue
                state = 1
                while left >= 0 and state < 3:
                    r = right
                    while r >= 0:
                        if route[left] == route[r]:
                            state = 3 if route[left] in retained else 2
                            break
                        r = link[r]
                    left = link[left]
                best[j] = max(best[j], state)
                missing = events[j, 2]
                if events[j, 4]:
                    row[11] += state >= 2
                elif missing:
                    row[4] += 1
                    row[5] += state >= 2
                    row[6] += state >= 2 and missing == 2
                    row[7] += state == 3 and missing == 2
                    row[9] += 1 + int(missing == 2)
                    row[10] += state >= 2 and events[j, 3] == 1
    return rows, best


def _incidence(v, two, occurrence, isotope):
    return (
        (v.hit_off, v.hits, isotope),
        (two.off, two.hits, two.isotope),
        occurrence,
        v.values[:, :, 6].astype(np.int32),
    )


def counts(x, batch, v, two, inc):
    carriers = tag.observations._adducts(batch._vocab)[batch.adduct_id]
    ptr, matched = pairs(
        x.scans,
        x.peaks,
        batch.mz.astype(np.float64, copy=False),
        batch.precursor_mz.astype(np.float64, copy=False),
        carriers,
        batch.ce,
        x.flags,
        x.pairs,
    )
    starts = np.searchsorted(inc.origin, np.arange(len(v.owner) + 1))
    demand = (np.diff(v.hit_off) + np.diff(two.off)).reshape(v.index.shape)
    np.add.at(
        demand,
        inc.origin,
        (np.diff(inc.bridge.hit_off) + np.diff(inc.two.off)).reshape(inc.bridge.index.shape),
    )
    base = _incidence(v, two, inc.base_occurrences, v.isotope)
    added = _incidence(inc.bridge, inc.two, inc.occurrences, inc.isotope)
    summary, best = support(
        x.scans, x.peaks, ptr, matched, v.owner, v.position, base, added, starts, int(demand.max()), x.flags
    )
    require(not summary[v.source.index == 0].any(), "padding has support")
    census = np.zeros((2, 2, 2, 3, 4), np.int64)
    np.add.at(census, (matched[:, 4], matched[:, 5], matched[:, 3], matched[:, 2], best), 1)
    return summary, census


def centered(values, groups):
    n = np.bincount(groups)
    sums = np.bincount(groups, weights=values)
    result = values - (sums / n)[groups]
    scale = np.sqrt(np.bincount(groups, weights=result**2))
    return result, scale


def moments(observations, coefficients, groups):
    _, ix = np.unique(groups, return_inverse=True)
    ids = ix.ravel()
    inputs = {name: centered(y, ids) for name, y in observations.items()}
    vectors = {name: centered(y, ids) for name, y in coefficients.items()}
    results = {}
    for arm, (y, scale) in vectors.items():
        row = {}
        for key, (x, z) in inputs.items():
            active = (scale > 1e-9) & (z > 1e-9)
            dot = np.bincount(ids, weights=y * x)
            row[key] = dict(
                n=int(active.sum()),
                r=float((dot[active] / (scale[active] * z[active])).mean()) if active.any() else None,
            )
        results[arm] = dict(correlation=row, norm=float(np.linalg.norm(y)), active=int((scale > 1e-9).sum()))
    return results


def inspect(role):
    slopes, report = source.load(PIN, role)
    v = source.resolve.load(role)["products"]
    two = source.dual.load(role, "products", bridge=v)
    inc = source.pages.load(role, v, two)
    x, batch, owners = observations.observed(role)
    raw = v.source
    require(
        np.array_equal(owners, raw.owners)
        and data.sha(owners) == report["owners"]
        and data.sha(raw.sid[raw.index]) == report["rows"]
        and np.array_equal(inc.bridge.index, v.index[inc.origin]),
        "crossed owner or structure axis",
    )
    summary, census = counts(x, batch, v, two, inc)
    live = raw.index > 0
    inputs = dict(zip(FIELDS, summary[live].T, strict=True))
    sizes = np.diff(v.cut_off)[raw.index[live]].astype(float)
    k2 = two.exposure[raw.index[live]].sum(1)
    inputs.update(cuts=sizes, pairs=k2, total=2 * sizes + k2)
    corrections = {key: d[live].astype(float) for key, d in zip(source.trial.ARMS, slopes, strict=True)}
    inputs["original"] = corrections["zero"]
    delta = {key: d - corrections["zero"] for key, d in corrections.items() if key != "zero"}
    delta["interaction"] = delta["all"] - delta["repeat"] - delta["other"]
    delta["feedback"] = delta["repeat_power"] - delta["no_feedback"]
    query = np.nonzero(live)[0]
    group = query * 2**32 + raw.groups[live].astype(np.int64)
    return dict(
        role=role,
        source=report["owners"],
        live=len(query),
        census=census.tolist(),
        totals={key: int(col.sum()) for key, col in inputs.items() if key != "original"},
        owner=moments(inputs, delta, query),
        formula=moments(inputs, delta, group),
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        reports = {}
        for role in ("history", "prospective"):
            result = inspect(role)
            reports[role] = result
            print(role, result["census"], result["totals"], usage.process(), flush=True)
    doc = dict(
        pin=PIN,
        reports=reports,
        usage=usage.process(),
        scope=scope.report(),
        source=data.digest(__file__),
        allow_promotion=False,
    )
    path = ROOT / "report.json"
    with path.open("x") as f:
        json.dump(doc, f, indent=2, allow_nan=False)
    print(data.digest(path), doc["usage"], doc["scope"], flush=True)
