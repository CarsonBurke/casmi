"""Conditional support on the reciprocal intersection of two frozen measured menus."""

from __future__ import annotations

import json

import numpy as np
from numba import njit

from casmi import cache, chem, usage
from scripts.discovery import branch_mass_contrast as study
from scripts.discovery import branch_mass_support as assay
from scripts.discovery import (
    deployment_coordinates,
    deployment_inverse_labels,
    deployment_menu,
    deployment_menu_labels,
    deployment_reach,
    deployment_targets,
    ion_two_cut_reuse,
    measurement_assignment,
    measurement_capacity,
    rel_issue,
    rel_site_inputs,
)
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require


@njit(cache=True)
def reciprocal(sid, target, a, b):
    """Map the genuine offers by address. A one-sided appearance is insufficient."""
    found = np.zeros(len(a), np.bool_)
    slots = np.full((len(a), 2, 2), -1, np.int64)
    for j in range(len(a)):
        x, y = a[j], b[j]
        u, v = target[x], target[y]
        if not (0 <= u < sid.shape[1] and 0 <= v < sid.shape[1]):
            continue
        first, other = sid[x, u], sid[y, v]
        if first < 0 or other < 0 or first == other or x == y:
            raise ValueError("invalid offered answer")
        p = q = -1
        for k in range(sid.shape[1]):
            if sid[x, k] == other:
                p = k
            if sid[y, k] == first:
                q = k
        if p >= 0 and q >= 0:
            found[j] = True
            slots[j, 0, 0], slots[j, 0, 1] = x * sid.shape[1] + u, x * sid.shape[1] + p
            slots[j, 1, 0], slots[j, 1, 1] = y * sid.shape[1] + v, y * sid.shape[1] + q
    return found, slots[found]


@njit(cache=True)
def _price(cells, by_graph, graph, starts, width, peaks, whole, cut_off, cuts, hit_off, hits):
    scores = np.empty((len(cells), 5, 3), np.float64)
    signal = np.empty(len(cells), np.float64)
    signatures = np.zeros((len(graph), 128), np.int32)
    size = np.zeros(len(graph), np.int32)
    for i, s in enumerate(graph):
        if not 0 < s < len(whole):
            raise ValueError("invalid graph")
        flags, codes = assay.signatures(whole[s], cuts[cut_off[s] : cut_off[s + 1]])
        size[i] = len(codes)
        signatures[i, : len(codes)] = codes
        for m in range(starts[i], starts[i + 1]):
            p = by_graph[m]
            slot = cells[p]
            support, total = assay._collect(
                peaks[slot // width], flags, hits[hit_off[slot] : hit_off[slot + 1]]
            )
            scores[p] = support
            signal[p] = total
    return scores, signal, signatures, size


@njit(cache=True)
def _overlap(truth, other, signatures, size):
    counts = np.zeros((len(truth), 3), np.int32)
    for i in range(len(truth)):
        a, b = truth[i], other[i]
        counts[i, 0], counts[i, 1] = size[a], size[b]
        for j in range(size[a]):
            for k in range(size[b]):
                counts[i, 2] += int(signatures[a, j] == signatures[b, k])
    return counts


def sections(index, slots, peaks, columns):
    cells, inverse = np.unique(slots, return_inverse=True)
    inverse = inverse.reshape(slots.shape)
    addresses = index.ravel()[cells]
    graph, local, n = np.unique(addresses, return_inverse=True, return_counts=True)
    require(
        np.array_equal(local[inverse[:, 0, 0]], local[inverse[:, 1, 1]])
        and np.array_equal(local[inverse[:, 0, 1]], local[inverse[:, 1, 0]]),
        "not reciprocal",
    )
    order = np.argsort(local, kind="stable")
    starts = np.r_[np.int64(0), n.cumsum()]
    result, signal, signatures, size = _price(cells, order, graph, starts, index.shape[1], peaks, **columns)
    require(np.allclose(signal[inverse[:, :, 0]], signal[inverse[:, :, 1]]), "inconsistent measured products")
    counts = _overlap(local[inverse[:, 0, 0]], local[inverse[:, 0, 1]], signatures, size)
    valid = (signal[inverse[:, :, 0]] > 0).all(1)
    delta = result[inverse[:, :, 0]] - result[inverse[:, :, 1]]
    return counts, valid, delta, dict(comparisons=len(slots), scored=len(cells), drawings=len(graph))


def matched(menu, peaks, slots):
    root = deployment_coordinates.ROOT
    doc = json.loads(rel_issue._read(root / "receipt.json", assay.K1, 65536))
    require(
        doc["binding"] == deployment_coordinates.binding(menu.sha256) and root.resolve() == root.absolute(),
        "different signed projection",
    )
    sid, index = rel_site_inputs._partition(menu.sid)
    spec = deployment_coordinates.layout(len(sid), index.size, doc["stats"])
    require(
        set(doc["files"]) == set(spec) and data.sha(index) == doc["index"] and data.sha(sid) == doc["sid"],
        "mismatched graph order",
    )
    columns = {
        k: ion_two_cut_reuse._column(root / k, doc["files"][k], *spec[k])
        for k in ("whole", "cut_off", "cuts", "hit_off", "hits")
    }
    for value in columns.values():
        cache.random_access(value)
    try:
        return sections(index, slots, peaks, columns)
    finally:
        cache.release_random()


def score(delta):
    mean = delta.mean(1)
    return dict(
        gap=float(mean.mean()),
        positive=int(np.sum(mean > 1e-9)),
        negative=int(np.sum(mean < -1e-9)),
        ties=int(np.sum(np.abs(mean) <= 1e-9)),
        both=int(np.sum((delta > 1e-9).all(1))),
        assignment=float(0.5 + 0.5 * (np.sum(mean > 1e-9) - np.sum(mean < -1e-9)) / len(mean)),
    )


def table(eligible, valid, change, raw):
    use = eligible & valid
    result = dict(eligible=int(eligible.sum()), compared=int(use.sum()))
    if not use.any():
        return result
    pick = change[use]
    result["structure"] = score(raw[use])
    for k, label in enumerate(assay.MECHANISMS):
        signal = pick[:, :, k, :]
        result[label] = score(signal[:, :, 0])
        if label in {"broad", "directed"}:
            result[label]["off_center"] = float(signal[:, :, 1:].mean())
    return result


def census():
    truth = deployment_targets.load()
    menu, peaks = deployment_menu.load(truth.menu)
    labels = deployment_menu_labels.load(deployment_reach.LABELS, truth.menu, proposals=menu)
    deployment_inverse_labels.check_assignment(truth, labels)
    require(np.array_equal(menu.owners, peaks.owners), "misaligned observations")
    a, b = measurement_assignment.pairs(truth.formula, truth.component)
    where, slots = reciprocal(menu.sid, labels.target, a, b)
    a, b = a[where], b[where]
    ctx = measurement_assignment.contexts(
        a, b, truth.owner_offsets, truth.lib_id, truth.domain_id, *measurement_capacity.settings(truth)
    )
    packed = deployment_inverse_labels.load(study.FP, truth.owners)
    close = measurement_capacity.chemistry(a, b, packed[:, :256].view(np.uint64))
    margin = menu.scores.ravel()[slots].astype(np.float64)
    control = margin[:, :, 0] - margin[:, :, 1]
    counts, valid, delta, timing = matched(menu, peaks.values, slots)
    presence = assay.opportunity(counts)
    n, o = (truth.formula[a, chem.ELEMENTS.index(symbol)] for symbol in ("N", "O"))
    population = {"n_bearing": n > 0, "no_n": n == 0, "no_n_o4": (n == 0) & (o >= 4)}
    result = {}
    for name, group in population.items():
        active = group & presence["exchange"]
        result[name] = {
            level: table(selected, valid, delta, control)
            for level, selected in dict(
                full=group,
                same=group & presence["same"],
                same_close=group & presence["same"] & close,
                close=group & close,
                exchange=active,
                close_exchange=active & close,
                close_carrier=active & close & ctx.carrier,
                close_energy=active & close & ctx.energy,
            ).items()
        }
    return dict(
        binding=dict(
            **deployment_coordinates.source.POLICY,
            assignments=truth.sha256,
            coordinates=assay.K1,
            menu=truth.menu,
            labels=labels.sha256,
            fingerprints=study.FP,
            assay=data.digest(assay.__file__),
            code=data.digest(__file__),
        ),
        work=timing,
        result=result,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        report = census()
    report.update(process=usage.process(), scope=scope.report())
    path = study.ROOT / "exchange.json"
    with path.open("x") as out:
        out.write(json.dumps(report, allow_nan=False, indent=2) + "\n")
    print(data.digest(path), report["work"], report["process"], report["scope"])
