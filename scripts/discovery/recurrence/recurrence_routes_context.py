"""Physical trajectories and composition-matched opportunities, with no outcomes."""

from __future__ import annotations

import numpy as np
from numba import njit

from scripts.discovery import recurrence_routes as rr
from scripts.discovery.refit_model_data import require

CONTEXT = (
    "mean_mz_kda",
    "mean_loss_kda",
    "mean_pmz_kda",
    "polarity",
    "log1p_observed_count",
    "observed_fraction",
    "log1p_tic_sum_x1e6",
    "log1p_tic_max_x1e6",
    "rms_mz_ppm",
    "mean_parent_drift_ppm",
    "mean_product_drift_ppm",
    "known_ce_fraction",
    "mean_ce_over_50",
    "range_ce_over_50",
    "corr_ce_log_tic",
    "tic_weighted_ce_shift_over_50",
)
SCAN = (
    "pmz",
    "polarity",
    "adduct",
    "ce_mask",
    "ce0",
    "ce1",
    "ce2",
    "ce3",
    "ce4",
    "ce5",
    "log1p_peak_count",
    "parent_drift_mda",
    "parent_sigma_mda",
    "intercept_mda",
    "slope_ppm",
    "anchor_count",
)
MARK = ("mz", "fraction")
WIDTH = rr.WIDTH + 2


def measurements(batch, carriers, diag):
    require(
        len(diag) == len(batch.precursor_mz)
        and np.array_equal(diag[:, 8], batch.precursor_mz)
        and np.array_equal(diag[:, 12], carriers[:, 1])
        and not np.isinf(batch.ce).any(),
        "crossed physical drift axis",
    )
    values = np.empty((len(diag), len(SCAN)), np.float32)
    values[:, 0] = batch.precursor_mz
    values[:, 1] = carriers[:, 1]
    values[:, 2] = carriers[:, 0]
    ce = np.isfinite(batch.ce)
    values[:, 3] = ce @ (1 << np.arange(6))
    values[:, 4:10] = np.where(ce, batch.ce, 0)
    values[:, 10] = np.log1p(np.diff(batch.peak_off))
    values[:, 11:13] = 1000 * diag[:, :2]
    values[:, 13] = 1000 * diag[:, 10]
    values[:, 14] = 1e6 * diag[:, 11]
    values[:, 15] = diag[:, 2]
    require(np.isfinite(values).all(), "nonfinite projected context")
    n = ce.sum(axis=1)
    energy = np.full(len(diag), np.nan)
    np.divide(values[:, 4:10].sum(axis=1, dtype=np.float64), n, out=energy, where=n > 0)
    return values, energy


@njit(cache=True, nogil=True)
def _curves(data, source, measured, pmz, ce):
    n = len(data.starts) - 1
    out = np.zeros((n, len(CONTEXT)), np.float32)
    for q in range(len(data.axis) - 1):
        first, stop = source.scans[q], source.scans[q + 1]
        for g in range(data.axis[q], data.axis[q + 1]):
            a, b = data.starts[g], data.starts[g + 1]
            count = b - a
            first_mark = data.marks[a]
            scan = source.scan_id[first_mark]
            anchor = data.row.observed[first_mark, 0]
            dm = dd = pmean = sum_power = max_power = 0.0
            parent = product = 0.0
            known = 0
            low, high = np.inf, -np.inf
            cx = cy = cxx = cyy = cxy = cweight = ctotal = 0.0
            min_pmz, max_pmz = np.inf, -np.inf
            for i in range(a, b):
                m = data.marks[i]
                s = source.scan_id[m]
                if not first <= s < stop or source.adduct[s] != source.adduct[scan]:
                    raise ValueError("incompatible observed component")
                x, y, power = data.row.observed[m, :3]
                dm += x - anchor
                dd += (x - anchor) ** 2
                min_pmz, max_pmz = min(min_pmz, y), max(max_pmz, y)
                pmean += y
                sum_power += power
                max_power = max(max_power, power)
                parent += 1000.0 * measured[s, 11] / y
                product += 1000.0 * measured[s, 13] / x + measured[s, 14]
                if np.isfinite(ce[s]):
                    z = ce[s]
                    f = np.log(power)
                    low, high = min(low, z), max(high, z)
                    known += 1
                    cx, cy = cx + z, cy + f
                    cxx, cyy, cxy = cxx + z * z, cyy + f * f, cxy + z * f
                    cweight += power * z
                    ctotal += power
            # Union of precursor opportunities over all members of a
            # component. Compatible precursor intervals overlap on each
            # measured edge, so this union is contiguous for one adduct.
            opportunities = 0
            for s in range(first, stop):
                if source.adduct[s] == source.adduct[scan] and (
                    min_pmz * (1.0 - 1e-5) <= pmz[s] <= max_pmz / (1.0 - 1e-5)
                ):
                    opportunities += 1
            if opportunities < count:
                raise ValueError("lost acquisition opportunity")
            mean = anchor + dm / count
            row = out[g]
            row[0] = mean / 1000.0
            row[1] = (pmean / count - mean) / 1000.0
            row[2] = pmean / count / 1000.0
            row[3] = measured[scan, 1]
            row[4] = np.log1p(count)
            row[5] = count / opportunities
            row[6] = np.log1p(sum_power * 1e6)
            row[7] = np.log1p(max_power * 1e6)
            row[8] = 1e6 * np.sqrt(max(0.0, dd / count - (dm / count) ** 2)) / mean
            row[9], row[10] = parent / count, product / count
            row[11] = known / count
            if known:
                row[12] = cx / known / 50.0
                row[13] = (high - low) / 50.0
                denom = max(0.0, cxx - cx * cx / known) * max(0.0, cyy - cy * cy / known)
                if denom > 1e-16 and high > low:
                    row[14] = min(1.0, max(-1.0, (cxy - cx * cy / known) / np.sqrt(denom)))
                row[15] = (cweight / ctotal - cx / known) / 50.0
    return out


def contexts(batch, carriers, diag, data, source):
    scan, energy = measurements(batch, carriers, diag)
    context = _curves(data, source, scan, batch.precursor_mz, energy)
    require(np.isfinite(context).all() and np.all(np.abs(context) <= 65504), "context storage overflow")
    return dict(
        axis=data.axis,
        context=context.astype(np.float16),
        starts=data.starts,
        occurrence=data.marks,
        member_scan=source.scan_id[data.marks],
        mark=data.row.observed[data.marks, ::2][:, :2].astype(np.float32),
        scans=source.scans,
        scan=scan,
    )


@njit(cache=True, nogil=True)
def annotate(source, data, groups, position, off, events):
    """Add distinct same-formula and all-menu coverage at each support window."""
    out = np.empty((len(events), WIDTH), np.uint8)
    support = np.zeros((data.axis[-1], 3), np.uint8)
    width = groups.shape[1]
    physical = np.full(width, -1, np.int32)
    # Reuse a small dense counter by component and window. Clear only
    # occupied cells for each formula to avoid work on alternative branches.
    counts = np.zeros((np.diff(data.axis).max(), 3), np.uint8)
    last = np.full(counts.shape, -1, np.int32)
    row = 0
    for q in range(len(groups)):
        physical.fill(-1)
        while row < len(source.owners) and source.owners[row] == q:
            for j, p in enumerate(position[row]):
                if p < 0:
                    continue
                col = p % width
                if physical[col] >= 0 or groups[q, col] < 0:
                    raise ValueError("duplicated or invalid physical slot")
                physical[col] = row * width + j
            row += 1
        order = np.argsort(groups[q])
        a = 0
        while a < width:
            group = groups[q, order[a]]
            b = a + 1
            while b < width and groups[q, order[b]] == group:
                b += 1
            if group < 0:
                a = b
                continue
            for j in range(a, b):
                slot = physical[order[j]]
                if slot < 0:
                    raise ValueError("missing physical slot")
                for r in range(off[slot], off[slot + 1]):
                    record = events[r]
                    local = np.int32(record[0]) + 256 * record[1]
                    phase = record[5] & 3
                    g = data.axis[q] + local
                    if phase > 2 or g >= data.axis[q + 1]:
                        raise ValueError("invalid local component")
                    if last[local, phase] != slot:
                        last[local, phase] = slot
                        counts[local, phase] += 1
                        support[g, phase] += 1
                    ix = record[6] + 256 * ((record[5] >> 4) & 3)
                    n = record[7] + 256 * (record[5] >> 6)
                    capacity = data.starts[g + 1] - data.starts[g]
                    if ix >= capacity or n < 2 or n > capacity:
                        raise ValueError("invalid projected acquisition count")
                    scan = source.scan_id[data.marks[data.starts[g] + ix]]
                    continuation = source.index[slot // width, slot % width]
                    out[r, 11] = source.choices[source.start[continuation] + scan - source.scans[q]]
                    for k in range(rr.WIDTH):
                        out[r, k] = record[k]
            for j in range(a, b):
                slot = physical[order[j]]
                for r in range(off[slot], off[slot + 1]):
                    local = events[r, 0] + 256 * events[r, 1]
                    phase = events[r, 5] & 3
                    out[r, 10] = counts[local, phase]
            for j in range(a, b):
                slot = physical[order[j]]
                for r in range(off[slot], off[slot + 1]):
                    counts[events[r, 0] + 256 * events[r, 1], events[r, 5] & 3] = 0
            a = b
    return out, support
