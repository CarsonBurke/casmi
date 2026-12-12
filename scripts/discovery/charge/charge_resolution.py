"""Exact first-order separability of charge preferences on supported product sets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from casmi import usage
from casmi.inverse import product_power
from scripts.discovery import charge_localization as census
from scripts.discovery import conditional_innovation_fit as trial
from scripts.discovery import event_fit
from scripts.discovery import refit_model_data as data
from scripts.discovery import trajectory_site_memory as memory
from scripts.discovery.refit_model_data import require

archive = census.archive
FIT = "cb9f84e3708cc219166b1ba6387a7250511814202dea540fab22794f2322687a"
PINS = {
    "receiver": "2254788df9f41951062d1358ab6c2094aacac99ecfe4ca2ce1fdda4881e6c762",
    "prospective": "57017dbcf33778abe80bdd4384467d1b9da54493eddd9aef5717841dd9b9f405",
    "history": "20983bce2e865fbdb806ae07fc6a31f511b095f0f19af5d84dca1b8c4f741e5c",
}


def frozen():
    doc = event_fit.verify(trial, FIT)
    path = Path(doc["parent"]["artifact"])
    old = event_fit.panel_ancestry._identity(path)
    states = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    require(tuple(states) == trial.ARMS and data.digest(path) == doc["weights"], "wrong chemical states")
    model = trial.make("scalar").eval()
    model.load_state_dict(states["scalar"], strict=True)
    require(old == event_fit.panel_ancestry._identity(path), "modified predictor")
    return model.graph


def jacobian(positions, n, tree, bonds, query, peak, left, right, width):
    """d mean product occupancy / d logit at zero, via the transpose integration."""
    first = np.cumsum(n) - n
    starts = np.cumsum(2 * bonds) - 2 * bonds
    ids, rank = census.segments(np.zeros_like(n), n)
    raw = tree[positions[ids] + np.maximum(rank - 1, 0)].astype(np.int64)
    root = rank == 0
    edge = starts[ids] + ((raw & 1023) ^ root)
    depth = np.where(root, 0, raw >> 17 & 127)
    post = first[ids] + np.where(root, 0, raw >> 24)
    end = np.arange(len(ids)) - depth
    require(
        (edge < (starts + 2 * bonds)[ids]).all()
        and (rank >= depth).all()
        and np.array_equal(np.sort(post), np.arange(len(ids)))
        and np.array_equal(ids[post], ids),
        "unexpected preorder",
    )
    use = np.zeros((2 * int(bonds.sum()), width), np.int32)
    count = np.zeros((len(n), width), np.int32)
    np.add.at(count, (query, peak), 1)
    np.add.at(use, (left, peak), 1)
    both = right >= 0
    np.add.at(use, (right[both], peak[both]), 1)
    d = use[edge] - use[edge ^ 1]
    d[root] = 0
    require(len(query) < 2**30, "too many appearances")
    contribution = d.cumsum(0, dtype=np.int32) - d[post].cumsum(0, dtype=np.int32)[end]
    del d, use
    total = np.add.reduceat(contribution, first)
    # Center before normalization so the one-dimensional zero test is exact.
    gradient = contribution * n[ids, None].astype(float) - total[ids]
    gradient /= (n[:, None].astype(float) ** 2 * count.clip(min=1))[ids]
    return ids, edge, gradient


def states(model, words, ptr, width, edge):
    code = words[:, 0]
    table = memory.incoming(words, ptr, width)
    history = memory.graph_states(model, memory.decode(code), table, rounded=True)
    stars = np.column_stack((edge, table[:, edge].T ^ 1))
    live = stars >= 0
    degree = live.sum(1)
    # Each vertex appears exactly once, including both directions across a bond.
    require(np.array_equal(np.sort(stars[live]), np.arange(len(words))), "crossed chemical sites")
    labels = code
    for step, features in enumerate(history):
        if step:
            children = np.where(table >= 0, labels[table], np.uint32(0xFFFFFFFF))
            labels = memory.intern(np.vstack((code, np.sort(children, axis=0))).T).astype(np.uint32)
        types = np.where(live, labels[stars], np.uint32(0xFFFFFFFF))
        classes = memory.intern(np.sort(types, axis=1))
        state = features.numpy()
        average = np.where(live[:, :, None], state[stars], 0).sum(1, dtype=np.float64) / degree[:, None]
        yield classes, average


def discrete(ids, classes, gradient, owners):
    key = np.column_stack((ids >> 1, classes))
    _, first, row = np.unique(key, axis=0, return_index=True, return_inverse=True)
    delta = np.zeros((len(first), gradient.shape[1]), np.float64)
    np.add.at(delta, row, gradient * (1 - 2 * (ids & 1))[:, None])
    # The L1 norm is the maximal change over componentwise class-logit changes <=1.
    q = ids[first] >> 1
    require(q[0] == 0 and q[-1] + 1 == owners and (np.diff(q) >= 0).all(), "missing class")
    return np.add.reduceat(np.abs(delta), np.r_[0, 1 + np.flatnonzero(np.diff(q))], axis=0).max(1)


def projected(n, state, gradient):
    start = np.r_[0, np.cumsum(n)]
    return np.stack(
        [
            gradient[a:b].T @ state[a:b] - gradient[b:c].T @ state[b:c]
            for a, b, c in zip(start[:-2:2], start[1:-1:2], start[2::2], strict=True)
        ]
    )


def pair_rms(delta, support, values):
    q, col = np.nonzero(support)
    width = support.shape[1]
    scan = values[q, col, 5].astype(np.int32)
    unique, inv, count = np.unique(scan + width * q, return_inverse=True, return_counts=True)
    length = np.zeros((len(count), delta.shape[2]))
    np.add.at(length, inv, delta[q, col])
    square = np.bincount(inv, weights=np.square(delta[q, col]).sum(1))
    spread = (square / count - np.square(length / count[:, None]).sum(1)).clip(min=0)
    out = np.zeros(len(values))
    np.maximum.at(out, unique // width, np.sqrt(spread * 2))
    return out


def weights(values):
    terms = []
    for start in range(0, len(values), 256):
        x = torch.from_numpy(values[start : start + 256])
        power = product_power.Allocation(x, x[:, 0, 9], controls=True)
        terms.append((power.observed - power.rotated).numpy())
    return np.vstack(terms)


def agreement(influence):
    norm = np.linalg.norm(influence, axis=1)
    active = norm > 1e-10
    size = int(active.sum())
    if size <= 1:
        return dict(n=size)
    unit = influence[active] / norm[active, None]
    cosine = (np.square(unit.sum(0)).sum() - size) / (size * (size - 1))
    return dict(n=size, cosine=float(cosine), median=float(np.median(norm)))


def summary(keys, gaps, pairs, response):
    return dict(
        n=len(keys),
        distinct=int((keys > 1e-10).sum()),
        visible=int((gaps > 1e-10).sum()),
        ideal=float(np.median(keys)),
        projected=float(np.median(gaps)),
        small=int((gaps < 0.01).sum()),
        projected05=int((gaps > 0.05).sum()),
        variation=float(np.median(pairs)),
        high=float(np.quantile(gaps, 0.9)),
        common=agreement(response),
    )


def inspect(role, slots, values, typed, one, two):
    draws = one.index.ravel()[slots.ravel()]
    doc, axis, column = archive.native(role)
    require(data.sha(one.sid) == doc["sid"] and (draws > 0).all(), "different drawing")
    positions, bonds = axis.read()[0][draws, :2].T
    n = one.whole[draws, 5].astype(np.int32)
    tree = archive.release(census.PIN, role).read()[0]
    start = np.cumsum(bonds * 2) - bonds * 2
    product = census.comparison.census.Acquisition(values).product
    fields = (
        census.events(one, two, slots.ravel(), product, start, draws, secondary=t) for t in (False, True)
    )
    query, codes, left, right = [np.concatenate(k) for k in zip(*fields, strict=True)]
    ids, edge, gradient = jacobian(
        positions, n, tree, bonds, query, codes[:, 0], left, right, values.shape[1]
    )
    support = typed.any(1)
    _, selected = census.segments(positions * 2, bonds * 2)
    words = column.read()[0][selected]
    endpoints = words[:, 0].astype(np.uint64) | (words[np.arange(len(words)) ^ 1, 0].astype(np.uint64) << 32)
    a, b = endpoints[left], np.where(right < 0, np.uint64(0), endpoints[right])
    local = np.column_stack((np.minimum(a, b), np.maximum(a, b))).copy().view(np.int32)
    masks = dict(
        typed=np.ones(len(slots), bool),
        inventory=census.assignments(query, codes, len(slots)),
        transfer_count=census.assignments(query, np.delete(codes, 6, axis=1), len(slots)),
        local=census.assignments(query, np.column_stack((codes, local)), len(slots)),
    )
    correction = weights(values)
    detail, early = [], None
    for classes, features in states(frozen(), words, np.r_[start, len(words)], doc["degree"], edge):
        bound = discrete(ids, classes, gradient, len(slots))
        delta = projected(n, features, gradient)
        norm = np.linalg.norm(delta, axis=2).max(1)
        rms = pair_rms(delta, support, values)
        response = (delta * correction[:, :, None]).sum(1)
        require((norm[bound < 1e-10] < 1e-8).all(), "chemical features violated exact grouping")
        if len(detail) == 1:
            early = bound < 1e-10
        if early is not None:
            masks["late"] = early & masks["transfer_count"] & (bound > 1e-10)
        report = {}
        for name, subset in masks.items():
            if subset.any():
                report[name] = summary(bound[subset], norm[subset], rms[subset], response[subset])
        detail.append(report)
    return detail


@torch.no_grad()
def run(role):
    require(role in PINS, "unauthorized role")
    previous = archive.ROOT / f"{role}.json"
    require(data.digest(previous) == PINS[role], "unrecognized prior census")
    result = json.loads(previous.read_bytes())["results"]
    paired = census.comparison.ROOT / f"{role}.json"
    require(data.digest(paired) == census.EQUAL[role], "unrecognized pairs")
    proof = json.loads(paired.read_bytes())["result"]
    query = census.comparison.released(role)[0]
    slots, values, typed, *_ = census.select(query, proof.get("clean", proof["all"]))
    detail = inspect(role, slots, values, typed, query.physical, query.secondary)
    for k in ("typed", "inventory", "transfer_count", "local"):
        require(result[k]["n"] == detail[-1][k]["n"], "different assignment set")
    return dict(
        role=role,
        fit=FIT,
        geometry=census.PIN,
        parent=PINS[role],
        source=data.digest(__file__),
        reader=data.digest(census.__file__),
        projection=data.digest(memory.__file__),
        stages=detail,
        allow_promotion=False,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("role", choices=tuple(PINS))
    name = cli.parse_args().role
    with usage.Scope() as scope:
        output = run(name)
    target = archive.ROOT / f"resolution_{name}.json"
    with target.open("x") as stream:
        json.dump(output, stream, allow_nan=False)
    print(target, data.digest(target), target.stat().st_size, usage.process(), scope.report())
