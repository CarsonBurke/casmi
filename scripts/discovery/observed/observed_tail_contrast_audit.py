"""Separate measured recurrence from chance mass assignments on the same menu."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from numba import njit

from casmi import usage
from scripts.discovery import observed_bridge_channel as channel
from scripts.discovery import observed_ion_pages_issue as pages
from scripts.discovery import observed_physical_resolve as resolve
from scripts.discovery import observed_search_calibration_complete as calibration
from scripts.discovery import observed_tail_contrast as windows
from scripts.discovery import observed_tail_inventory as prior
from scripts.discovery import observed_two_channel as dual
from scripts.discovery import refit_model_data as metadata
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_observed_tail_contrast_20261212")
CALIBRATION = "f3dfdd0c2b3d02e1d871eff4594282577204f78eb2d0aba5804c53fe209f073f"
KINDS = ("all_same_formula", "tied_broad", "tied_joint", "tied_cal_joint")


@njit(cache=True, inline="always")
def _root(parent, x):
    while x != parent[x]:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


@njit(cache=True)
def _components(peaks, flags, pairs):
    """Require each omitted-only component have at most one mark per scan."""
    n = len(flags)
    parent = np.arange(n, dtype=np.int32)
    for left, right, _, _, shifted, _, _ in pairs:
        if not shifted:
            a, b = _root(parent, left), _root(parent, right)
            parent[max(a, b)] = min(a, b)
    degree = np.zeros(n, np.int32)
    last = np.full(n, -1, np.int32)
    omitted = np.ones(n, np.bool_)
    ambiguous = np.zeros(n, np.bool_)
    for s in range(len(peaks) - 1):
        for i in range(peaks[s], peaks[s + 1]):
            r = _root(parent, i)
            parent[i] = r
            if flags[i] & prior.tag.RETAINED:
                omitted[r] = False
            if last[r] == s:
                ambiguous[r] = True
            degree[r] += 1
            last[r] = s
    membership = np.full(n, -1, np.int32)
    total = anchored = duplicate = 0
    for r in range(n):
        if degree[r] <= 1:
            continue
        if not omitted[r]:
            anchored += 1
        elif ambiguous[r]:
            duplicate += 1
        else:
            membership[r] = total
            total += 1
    return membership[parent], total, anchored, duplicate


def _offsets(counts):
    v = np.zeros(len(counts) + 1, np.int32)
    v[1:] = np.cumsum(counts, dtype=np.int32)
    return v


def plan(x, batch, carriers):
    """Return all eligible reciprocal links and a compact component pointer."""
    mz = batch.mz.astype(np.float64, copy=False)
    _, events = prior.pairs(
        x.scans,
        x.peaks,
        mz,
        batch.precursor_mz.astype(np.float64, copy=False),
        carriers,
        batch.ce,
        x.flags,
        x.pairs,
    )
    ids, n, anchored, duplicate = _components(x.peaks, x.flags, events)
    links = events[(events[:, 4] == 0) & (ids[events[:, 0]] >= 0)]
    label = ids[links[:, 0]]
    require(
        np.array_equal(label, ids[links[:, 1]]) and (links[:, 2] == 2).all(),
        "crossed omission or component",
    )
    owner = np.full(n, -1, np.int32)
    owner[label] = links[:, 6]
    require(
        (owner >= 0).all() and (np.diff(owner) >= 0).all() and np.array_equal(owner[label], links[:, 6]),
        "crossed owner",
    )
    levels = np.bincount(ids[ids >= 0], minlength=n)
    different = np.zeros(n, bool)
    different[label[links[:, 3] != 0]] = True
    axis = _offsets(np.bincount(owner, minlength=len(x.scans) - 1))
    ptr = _offsets(np.bincount(links[:, 6], minlength=len(x.scans) - 1))
    summary = dict(
        omitted=n,
        retained=anchored,
        duplicate=duplicate,
        marks=int(levels.sum()),
        pairs=len(links),
        changed_energy=int(different.sum()),
        cardinality=np.bincount(levels).tolist(),
    )
    return ids, axis, ptr, links[:, :2].copy(), summary


def _measurements(batch, carriers, diag):
    require(
        np.array_equal(diag[:, 8], batch.precursor_mz)
        and np.array_equal(diag[:, 12], carriers[:, 1])
        and np.isfinite(diag[:, [0, 10, 11]]).all(),
        "changed drift coordinate",
    )
    scan = np.repeat(np.arange(len(diag), dtype=np.int32), np.diff(batch.peak_off))
    values = np.empty((len(scan), 5), np.float64)
    values[:, 0] = batch.mz
    values[:, 1] = diag[scan, 8]
    atom = values[:, 0] + carriers[scan, 1] * channel.bridge.match.ELECTRON
    values[:, 2] = diag[scan, 10] + diag[scan, 11] * atom
    values[:, 3] = diag[scan, 0]
    values[:, 4] = carriers[scan, 0]
    return values


@njit(cache=True, inline="always")
def _identity(hit, count, mode, adduct, sign, element):
    """Charge and isotope species distinguish routes across different scans."""
    declared = bool(hit[1] & 16) if mode else bool(hit[3] & 8)
    carrier = 2 + adduct if declared else int(sign < 0)
    label = (int(element) + 1) if count else 0
    if not (0 <= carrier < 256 and 0 <= count < 4 and 0 <= label <= 16):
        raise ValueError("invalid event chemistry")
    return np.int64(
        hit[1]
        + 256 * hit[2]
        + 65536 * hit[3]
        + 16777216 * count
        + 67108864 * mode
        + 134217728 * carrier
        + 34359738368 * label
    )


@njit(cache=True, nogil=True)
def _collect(columns, row, slot, lo, data, membership, head, link, routes, masks, n, retained, core, base):
    first, second, which, carrier, polarity, element = columns
    for mode in range(2):
        off, hits, iso = first if mode == 0 else second
        for j in range(off[slot], off[slot + 1]):
            hit = hits[j]
            key = hit[0]
            mark = which[row, key]
            if mark < lo or mark - lo >= len(head):
                raise ValueError("changed occurrence address")
            if not base and membership[mark] < 0:
                continue
            route = _identity(hit, iso[j], mode, carrier[row, key], polarity[row, key], element[row, key])
            bits = windows.passband(hit, data[mark, 0], data[mark, 1], data[mark, 2], data[mark, 3])
            if base:
                retained.add(route)
                core[key] |= bits
            else:
                if n >= len(routes):
                    raise ValueError("invalid temporary capacity")
                p = mark - lo
                link[n] = head[p]
                head[p] = n
                routes[n] = route
                masks[n] = bits
                n += 1
    return n


@njit(cache=True, nogil=True)
def contrast(bounds, owner, position, membership, axis, ptr, edges, data, starts, base, added, capacity):
    """Exact candidate support. One shared identity on one linked pair is sufficient."""
    k = position.shape[1]
    core = np.zeros((len(axis) - 1, k, base[2].shape[1]), np.uint16)
    active = np.zeros((axis[-1], k), np.uint16)
    anchored = np.zeros_like(active)
    head = np.empty(np.diff(bounds).max(), np.int32)
    link = np.empty(capacity, np.int32)
    routes = np.empty(capacity, np.int64)
    masks = np.empty(capacity, np.uint16)
    for v, q in enumerate(owner):
        lo, hi = bounds[q], bounds[q + 1]
        for j in range(k):
            row = position[v, j]
            if row < 0:
                continue
            if row // k != q:
                raise ValueError("crossed placement")
            slot = row % k
            retained = {np.int64(-1)}
            window = head[: hi - lo]
            window[:] = -1
            ref = core[q, slot]
            n = _collect(
                base, v, v * k + j, lo, data, membership, window, link, routes, masks, 0, retained, ref, True
            )
            if n != 0:
                raise ValueError("contaminated retained prefix")
            if ptr[q] == ptr[q + 1]:
                continue
            for e in range(starts[v], starts[v + 1]):
                n = _collect(
                    added,
                    e,
                    e * k + j,
                    lo,
                    data,
                    membership,
                    window,
                    link,
                    routes,
                    masks,
                    n,
                    retained,
                    ref,
                    False,
                )
            for z in range(ptr[q], ptr[q + 1]):
                i, other = edges[z]
                left, right = window[i - lo], window[other - lo]
                if left < 0 or right < 0:
                    continue
                g = membership[i]
                if not axis[q] <= g < axis[q + 1] or g != membership[other]:
                    raise ValueError("wrong component")
                while left >= 0:
                    r = right
                    while r >= 0:
                        if routes[left] == routes[r]:
                            signal = masks[left] & masks[r]
                            active[g, slot] |= signal
                            if routes[left] in retained:
                                anchored[g, slot] |= signal
                        r = link[r]
                    left = link[left]
    return core, active, anchored


@njit(cache=True, nogil=True)
def _tied(groups, axis, core, active):
    """Count same-composition pair splits exactly, without candidate hashing."""
    differences = np.zeros((len(groups), 4, len(windows.FIELDS) + 1), np.int64)
    for q in range(len(groups)):
        prefix = np.ascontiguousarray(core[q])
        signal = np.ascontiguousarray(active[axis[q] : axis[q + 1]].T)
        for j, label in enumerate(groups[q]):
            if label < 0:
                continue
            for k in range(j):
                if label != groups[q, k]:
                    continue
                old = 0
                for p in range(prefix.shape[1]):
                    old |= prefix[j, p] ^ prefix[k, p]
                new = 0
                for g in range(signal.shape[1]):
                    new |= signal[j, g] ^ signal[k, g]
                for a, bit in enumerate((0, 1, 4, 64)):
                    if not (old & bit):
                        differences[q, a, 0] += 1
                        for r in range(len(windows.FIELDS)):
                            differences[q, a, 1 + r] += (new >> r) & 1
    return differences


def _summary(groups, axis, core, active):
    """Every comparison is paired against the same retained observations."""
    table = _tied(groups, axis, core, active)
    ties = {}
    for k, label in enumerate(KINDS):
        total = table[:, k, 0]
        mixed = total > 0
        support = table[:, k, 1:]
        fraction = support[mixed] / total[mixed, None]
        owners = (support > 0).sum(axis=0)
        effect = fraction[:, 2] - 0.5 * (fraction[:, 3] + fraction[:, 4])
        ties[label] = dict(
            total=int(total.sum()),
            owners=int(mixed.sum()),
            separated=support.sum(0).tolist(),
            separated_owners=owners.tolist(),
            mean_fraction=fraction.mean(0).tolist() if mixed.any() else None,
            primary_minus_null=float(effect.mean()) if len(effect) else None,
            primary_minus_null_se=float(effect.std(ddof=1) / np.sqrt(len(effect)))
            if len(effect) > 1
            else None,
        )
    owner = np.repeat(np.arange(len(groups)), np.diff(axis))
    eligible = np.count_nonzero(groups >= 0, axis=1)[owner]
    rows = {}
    for bit, name in enumerate(windows.FIELDS):
        support = np.count_nonzero(active & (1 << bit), axis=1)
        require(np.all(support <= eligible), "nonempty padded support")
        rows[name] = dict(
            positions=int(support.sum()),
            any=int(np.count_nonzero(support)),
            single=int(np.count_nonzero((support == 1) & (eligible > 1))),
            few=int(np.count_nonzero((support >= 2) & (support <= 5) & (support < eligible))),
            varies=int(np.count_nonzero((support > 0) & (support < eligible))),
            universal=int(np.count_nonzero((support == eligible) & (support > 0))),
            owners=int(np.unique(owner[support > 0]).size),
            single_owners=int(np.unique(owner[(support == 1) & (eligible > 1)]).size),
        )
    return dict(ties=ties, supports=rows)


def _incidence(v, two, occurrences, isotope, selected, measurements):
    first, second, marks, code = prior._incidence(v, two, occurrences, isotope)
    offset, table, _ = channel.channels()
    declared = measurements[np.maximum(marks, 0), 4].astype(np.int32)
    number = offset[declared] + np.maximum(0, (selected & 15).astype(np.int32) - 1)
    return first, second, marks, code, v.values[:, :, 7].astype(np.int8), table[number, 4].astype(np.int8)


def inspect(role):
    require(role in ("history", "prospective"), "development roles only")
    v = resolve.load(role)["products"]
    two = dual.load(role, "products", bridge=v)
    inc = pages.load(role, v, two)
    x, batch, owners = prior.observations.observed(role)
    _, diag, info = calibration.load(CALIBRATION, role)
    require(
        np.array_equal(owners, v.source.owners)
        and np.array_equal(inc.bridge.index, v.index[inc.origin])
        and not (np.diff(inc.origin) < 0).any()
        and np.array_equal(v.source.index > 0, v.source.groups >= 0),
        "crossed projected menu",
    )
    require(metadata.sha(np.diff(x.scans)) == info["axes"]["scans"], "unbound calibration scans")
    carriers = prior.tag.observations._adducts(batch._vocab)[batch.adduct_id]
    ids, axis, ptr, links, summary = plan(x, batch, carriers)
    values = _measurements(batch, carriers, diag)
    tolerance = np.maximum(0.020, 50e-6 * values[:, 1])
    reach = windows.SHIFT + 5e-6 * values[:, 0] + 0.00001
    require(
        np.all(reach[ids >= 0] < tolerance[ids >= 0]),
        "a control requires matched events beyond the authenticated incidence",
    )
    # Decline calibrated shifts beyond the authenticated incidence window.
    unbound = reach + np.abs(values[:, 2]) >= tolerance
    omitted = np.unique(ids[unbound & (ids >= 0)])
    summary.update(ineligible_calibrated=len(omitted))
    base = _incidence(v, two, inc.base_occurrences, v.isotope, v.channel, values)
    added = _incidence(inc.bridge, inc.two, inc.occurrences, inc.isotope, inc.channel, values)
    starts = np.searchsorted(inc.origin, np.arange(len(v.owner) + 1))
    delta = (np.diff(inc.bridge.hit_off) + np.diff(inc.two.off)).reshape(inc.bridge.index.shape)
    demand = np.zeros_like(v.index)
    np.add.at(demand, inc.origin, delta)
    core, active, anchored = contrast(
        x.peaks[x.scans],
        v.owner,
        v.position,
        ids,
        axis,
        ptr,
        links,
        values,
        starts,
        base,
        added,
        int(demand.max()),
    )
    groups = v.source.groups
    require(
        not core[groups < 0].any() and not np.any(anchored & ~active),
        "invalid retained or recurrent supports",
    )
    if len(omitted):
        for array in (active, anchored):
            array[omitted] &= np.uint16((1 << 5) - 1 | (3 << 9))
    return dict(
        role=role,
        menu=v.source.menu,
        axis=metadata.sha(owners),
        incidence=inc.sha256,
        groups=summary,
        fields=list(windows.FIELDS),
        full=_summary(groups, axis, core, active),
        unwitnessed=_summary(groups, axis, core, active & ~anchored),
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        summaries = {}
        for role in ("history", "prospective"):
            report = inspect(role)
            summaries[role] = report
            print(role, report["groups"], report["full"]["supports"]["joint"], usage.process(), flush=True)
    payload = dict(
        summaries=summaries,
        calibration=CALIBRATION,
        audit=metadata.digest(__file__),
        bands=metadata.digest(windows.__file__),
        pairing=metadata.digest(prior.__file__),
        usage=usage.process(),
        scope=scope.report(),
        allow_promotion=False,
    )
    path = ROOT / "report.json"
    with path.open("x") as out:
        json.dump(payload, out, allow_nan=False, indent=2)
    print(metadata.digest(path), payload["usage"], payload["scope"], flush=True)
