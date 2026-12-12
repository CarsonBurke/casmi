"""Reference assay of deposited isomer sets against public controls and paired swaps."""

from __future__ import annotations

import json
from collections import defaultdict
from time import process_time

import numpy as np

from casmi import chem, usage
from scripts.discovery import ion_bridge_match as bridge
from scripts.discovery import multiplex_alternatives as source
from scripts.discovery import multiplex_release as release
from scripts.discovery.prospective_frame import require, sha

OUTPUT = release.source.ROOT.parent / "assay.json"
READS = ("best", "mean", "any", "every")


def products(ions):
    mass, precursor = ions[:, :, 0], ions[:, :, 2]
    weight = np.where((mass > 0) & (mass < precursor - 1.6), ions[:, :, 3], 0.0).astype(np.float64)
    area = weight.sum(1)
    weight /= np.where(area > 0, area, 1)[:, None]
    return weight, area > 0


def flags(index, values, inventory):
    """Return once per measured ion, including ±3 local tolerance background controls."""
    bridge.validate(index, values, inventory)
    off, matches = bridge.block(index, values, inventory)
    slots = np.repeat(np.arange(index.size), np.diff(off))
    rows = slots // index.shape[1]
    col = matches[:, 0]
    threshold = np.maximum(0.002, 8e-6 * values[rows, col, 0].astype(np.float64))
    residual = matches[:, 4:6].copy().view("<i2").ravel() * bridge.UNIT
    result = np.zeros((index.size, values.shape[1], 3), bool)
    for k, delta in enumerate((0, -3, 3)):
        live = np.abs(residual - delta * threshold) <= threshold
        result[slots[live], col[live], k] = True
    return result.reshape((*index.shape, values.shape[1], 3))


def pooled(hits, offsets, weights):
    """One value per assay under best member, mean, union and intersection."""
    require(
        hits.shape[0] == offsets[-1] and len(offsets) == len(weights) + 1 and np.all(np.diff(offsets) > 0),
        "wrong label spans",
    )
    group = np.repeat(np.arange(len(weights)), np.diff(offsets))
    scores = np.einsum("ij...,ij->i...", hits, weights[group])
    anchors = offsets[:-1]
    best = np.maximum.reduceat(scores, anchors, axis=0)
    mean = np.add.reduceat(scores, anchors, axis=0) / np.diff(offsets)[:, None]
    either = np.logical_or.reduceat(hits, anchors, axis=0)
    both = np.logical_and.reduceat(hits, anchors, axis=0)
    any_share = np.einsum("ijk,ij->ik", either, weights)
    all_share = np.einsum("ijk,ij->ik", both, weights)
    return np.stack((best, mean, any_share, all_share), axis=1)


def matched(choices, inventory, x):
    """Index both drawings for an acquisition together. Finish one real sample before the rest."""
    event = x.event
    owner = choices[x.labels]
    result = np.zeros((len(owner), 2, bridge.PEAKS, 3), bool)
    sample = max(1, len(owner) // 32)
    start = process_time()
    result[:sample] = flags(np.maximum(owner[:sample], 0), x.ions[event[:sample]], inventory)
    first = process_time()
    print("Incidence sample", sample, first - start, flush=True)
    for i in range(sample, len(owner), 512):
        part = slice(i, i + 512)
        result[part] = flags(np.maximum(owner[part], 0), x.ions[event[part]], inventory)
    timing = dict(rows=sample, sample_cpu=first - start, rest_cpu=process_time() - first)
    return result, timing


def reciprocal(x, usable):
    """Pair disjoint recording components within formula, cardinality and carrier."""
    buckets = defaultdict(lambda: defaultdict(list))
    for i in np.flatnonzero(usable):
        key = x.formula[x.first[i]].tobytes(), x.width[i], int(x.ions[i, 0, 6])
        buckets[key][x.components[i]].append(i)
    pairs = []
    for table in buckets.values():
        while len(table) > 1:
            left, right = sorted(table, key=lambda k: (-len(table[k]), k))[:2]
            pairs.append((table[left].pop(), table[right].pop()))
            for key in (left, right):
                if not table[key]:
                    del table[key]
    return np.array(pairs, dtype=np.int64).reshape(-1, 2)


def swapped(x, assay, weights, pairs):
    where, other = pairs.ravel(), pairs[:, ::-1].ravel()
    require(
        len(np.unique(where)) == len(where)
        and np.all(x.components[where] != x.components[other])
        and np.array_equal(x.units[where], x.units[other])
        and np.array_equal(x.width[where], x.width[other])
        and np.array_equal(x.ions[where, 0, 6], x.ions[other, 0, 6])
        and np.array_equal(x.formula[x.first[where]], x.formula[x.first[other]]),
        "unmatched source swap",
    )
    widths = x.width[where]
    offsets = np.r_[np.int64(0), widths.cumsum(dtype=np.int64)]
    labels = np.arange(offsets[-1]) + np.repeat(x.label_offsets[other] - offsets[:-1], widths)
    idx = assay.choices[x.labels[labels], :1]
    hits = flags(idx, x.ions[np.repeat(where, widths)], assay.inventory)
    return pooled(hits[:, 0], offsets, weights[where]).reshape(len(pairs), 2, len(READS), 3).mean(1)


def uncertainty(delta, units):
    mean = delta.mean()
    _, ix = np.unique(units, return_inverse=True)
    centered = np.bincount(ix, weights=delta - mean)
    n = len(centered)
    if n < 2:
        return None
    return float(np.sqrt(n / (n - 1) * np.sum(centered**2)) / len(delta))


def report(active, y, z, units):
    d = active & np.ones(len(units), bool)
    result = dict(observations=int(d.sum()), independent=len(np.unique(units[d])))
    if not d.any():
        return result
    for i, label in enumerate(READS):
        deposited, control = y[d, i, :], z[d, i, :]
        difference = deposited - control
        raw = difference[:, 0]
        corrected = raw - difference[:, 1:].mean(1)
        wins = (raw > 1e-9) + 0.5 * (np.abs(raw) <= 1e-9)
        result[label] = dict(
            observed=deposited.mean(0).tolist(),
            control=control.mean(0).tolist(),
            delta=float(raw.mean()),
            se=uncertainty(raw, units[d]),
            corrected=float(corrected.mean()),
            corrected_se=uncertainty(corrected, units[d]),
            win_with_half_ties=float(wins.mean()),
            win_se=uncertainty(wins, units[d]),
            strict_wins=int((raw > 1e-9).sum()),
            ties=int((np.abs(raw) <= 1e-9).sum()),
        )
    return result


def analyze(x, assay):
    weights, observed = products(x.ions)
    valid = np.logical_and.reduceat(assay.choices[x.labels] >= 0, x.label_offsets[:-1], axis=0)
    ok = valid[:, 0] & observed
    compared = ok & valid[:, 1]
    hits, cost = matched(assay.choices, assay.inventory, x)
    deposited, control = (pooled(hits[:, i], x.label_offsets, weights) for i in (0, 1))
    multi = x.width > 1
    no_n = x.formula[x.first, chem.ELEMENT_INDEX["N"]] == 0
    unrelated = {}
    for name, mask in dict(
        all=compared,
        singleton=~multi,
        many=multi,
        many_no_peak=multi & (assay.isobaric == 0),
        many_one_peak=multi & (assay.isobaric == 1),
        many_multiple_peaks=multi & (assay.isobaric > 1),
        no_peak=assay.isobaric == 0,
        one_peak=assay.isobaric == 1,
        several_peaks=assay.isobaric > 1,
        free=no_n,
    ).items():
        unrelated[name] = report(compared & mask, deposited, control, x.units)
    pairs = reciprocal(x, ok)
    within = {}
    if len(pairs):
        alternate = swapped(x, assay, weights, pairs)
        real = deposited[pairs].mean(1)
        for name, mask in dict(all=ok, singleton=~multi, many=multi).items():
            within[name] = report(mask[pairs[:, 0]], real, alternate, x.units[pairs[:, 0]])
    return dict(
        acquired=len(x.ions),
        product_support=int(observed.sum()),
        native=int(ok.sum()),
        compared=int(compared.sum()),
        matched_controls=unrelated,
        reciprocal=within,
        profile=cost,
        geometry=assay.stats,
    )


def run(scope):
    require(not OUTPUT.exists(), "assay already measured")
    x = release.load()
    assay = source.construct(x)
    result = analyze(x, assay)
    report_doc = dict(
        role="isolated_multiplex_diagnostic",
        allow_inference=False,
        allow_promotion=False,
        allow_protected_comparison=False,
        release=release.MEASURED,
        audit=release.AUDIT,
        code=sha(__file__),
        modules={m.__name__: sha(m.__file__) for m in (release, source, source.bridge, bridge, source.issue)},
        certificate=source.FLAGS,
        inventory=source.catalogue.PINS,
        names=source.code.KEYS,
        result=result,
        process=usage.process(),
        cost=scope.report(),
    )
    with OUTPUT.open("x") as f:
        f.write(json.dumps(report_doc, indent=2, allow_nan=False) + "\n")
    print(sha(OUTPUT), result["geometry"], result["matched_controls"]["many"], usage.process())


if __name__ == "__main__":
    with usage.Scope() as scope:
        run(scope)
    print(scope.report())
