"""Test structural response geometry beyond the two inverse donors' formula inventories."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from numba import njit

from casmi import cache, usage
from casmi.compile_cache import grant
from casmi.fingerprint_bits import _bits, _popcount
from scripts.discovery import (
    branch_mass_contrast,
    deployment_geometry,
    deployment_inverse_labels,
    deployment_inverse_restore,
    deployment_targets,
    ion_bridge_graph,
    measurement_assignment,
    measurement_capacity,
    observed_bank,
    observed_bank_io,
    observed_bank_release,
    observed_runtime,
    rel_bank,
    rel_issue,
)
from scripts.discovery import deployment_menu_input as source
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_homologue_geometry_20261212")
CAP = 128
WIDTH = 256


def support(seed, donor, grid):
    """Each released ID denotes a distinct composition present in neither training source."""
    require(seed.shape[1] == donor.shape[1] == 16, "invalid formula axes")
    offered = np.unique(source.lookup(donor, grid))
    delta = np.arange(-3, 4, dtype=np.int16)
    delta = delta[delta != 0]
    trial = np.repeat(seed, len(delta), axis=0)
    shift = np.tile(delta, len(seed))
    trial[:, 0] += shift
    trial[:, 1] += 2 * shift
    keep = (
        (trial[:, 0] > 0)
        & (trial[:, 1] >= 0)
        & ((trial[:, 2] > 0) | ((trial[:, 0] >= 16) & (trial[:, 3] >= 2)))
    )
    gids = source.lookup(trial[keep], grid)
    target = (gids >= 0) & ~np.isin(gids, offered)
    distance = np.abs(shift[keep][target])
    gids = gids[target]
    fit = (grid.reps[gids] >= 2) & (grid.reps[gids] <= 4096)
    possible, reverse = np.unique(gids[fit], return_inverse=True)
    near = np.full(len(possible), 4)
    np.minimum.at(near, reverse.ravel(), distance[fit])
    result = []
    for free in (True, False):
        active = np.flatnonzero((grid.formula[possible, 2] == 0) == free)
        order = active[np.lexsort((possible[active], near[active]))]
        result.append(possible[order[np.linspace(0, len(order) - 1, min(CAP, len(order)), dtype=int)]])
    selected = np.sort(np.concatenate(result))
    require(
        len(selected) > 0 and not np.isin(selected, offered).any() and np.all(selected[1:] > selected[:-1]),
        "empty or reused donor composition",
    )
    return selected, near[np.searchsorted(possible, selected)]


def roster():
    truth = deployment_targets.load()
    packed = deployment_inverse_labels.load(branch_mass_contrast.FP, truth.owners)
    a, b = measurement_assignment.pairs(truth.formula, truth.component)
    close = measurement_capacity.chemistry(a, b, packed[:, :256].view(np.uint64))
    require(int(close.sum()) == 5105, "different 40098 endpoints")
    seed = np.unique(truth.formula[a[close]], axis=0)
    fit = rel_bank.open_bank()[0]
    donor = np.unique(np.vstack((fit.formula, truth.formula)), axis=0)
    require(len(donor) == 31120, "incomplete direct support")
    grid = source.observed_search.catalogue()
    select, delta = support(seed, donor, grid)
    return grid, select, delta


def positions(grid, groups):
    size = grid.reps[groups]
    take = np.minimum(size, WIDTH)
    group = np.repeat(groups, take)
    start = grid.reps.cumsum(dtype=np.int64) - grid.reps
    col = np.arange(len(group)) - np.repeat(np.cumsum(take) - take, take)
    local = col * (grid.reps[group] - 1) // np.maximum(np.repeat(take, take) - 1, 1)
    sid = grid.off[group] + local
    logical = start[group] + local
    keep = ~np.isin(sid, source.branch.exclusions([]))
    require(
        np.all(sid[1:] > sid[:-1])
        and np.all(logical[1:] > logical[:-1])
        and np.all(local < grid.reps[group]),
        "invalid physical inventory",
    )
    return sid[keep], logical[keep].astype(np.int32), group[keep]


def read(logical):
    index = observed_bank.index(observed_bank.ROOT, observed_bank_release.SHA)
    table = observed_bank.Packed(index, logical, False)
    bits = np.empty(table.shape, np.uint8)
    count = 0
    total = 0
    for tile in observed_bank_io.blocks(table, 0, len(table), workers=grant()):
        block, a, b, _ = tile
        require(a == count, "stream hole")
        observed_bank_io.transfer(table, tile, bits[a:b], a, b)
        count = b
        total += int(index.off[block + 1] - index.off[block])
    require(count == len(table) and bits[:, :256].any(1).all(), "truncated projection")
    return bits, total


@njit(cache=True)
def close_pairs(fp):
    capacity = len(fp) * (len(fp) - 1) // 2
    out = np.empty((capacity, 2), np.int32)
    counts = np.empty(len(fp), np.int64)
    n = 0
    for i in range(len(fp)):
        counts[i] = _bits(fp[i])
        for j in range(i):
            common = np.uint64(0)
            for k in range(fp.shape[1]):
                common += _popcount(fp[i, k] & fp[j, k])
            if common and 33 * np.int64(common) >= 13 * (counts[i] + counts[j]):
                out[n, 0] = j
                out[n, 1] = i
                n += 1
    return out[:n]


def close(bits, group):
    fp = np.ascontiguousarray(bits[:, :256].view(np.uint64))
    cuts = np.r_[0, np.flatnonzero(np.diff(group)) + 1, len(group)]
    pairs = np.concatenate([close_pairs(fp[a:b]) + a for a, b in zip(cuts[:-1], cuts[1:], strict=True)])
    require(
        len(pairs) > 0
        and np.all(group[pairs[:, 0]] == group[pairs[:, 1]])
        and measurement_capacity.chemistry(pairs[:, 0], pairs[:, 1], fp).all(),
        "empty or off-threshold contrast",
    )
    return pairs.T


def shapes(sid, formula):
    columns = ion_bridge_graph.columns()
    records = np.empty((len(sid), 3), np.int16)
    try:
        for start in range(0, len(sid), 2048):
            part = slice(start, start + 2048)
            records[part] = branch_mass_contrast._inventory(sid[part], **columns)
            cache.release_random()
    finally:
        cache.release_random()
    return branch_mass_contrast.masks(records, formula)


def capped(labels, group, limit=32):
    """Physical pair order is stable within each class. Preserve at most limit per composition."""
    keys = group.astype(np.int64) * 3 + labels
    order = np.argsort(keys, kind="stable")
    cuts = np.r_[0, np.flatnonzero(np.diff(keys[order])) + 1, len(keys)]
    take = np.minimum(limit, np.diff(cuts))
    origin = np.repeat(cuts[:-1], take)
    count = np.repeat(take, take)
    rank = np.arange(len(count)) - np.repeat(np.cumsum(take) - take, take)
    chosen = origin + rank * np.repeat(np.diff(cuts) - 1, take) // np.maximum(count - 1, 1)
    return order[chosen]


def sample():
    grid, groups, delta = roster()
    sid, logical, group = positions(grid, groups)
    bits, volume = read(logical)
    a, b = close(bits, group)
    both = np.unique(np.r_[a, b])
    flags = shapes(sid[both], grid.formula[group[both]])
    i, j = np.searchsorted(both, a), np.searchsorted(both, b)
    valid = ~flags["missing"][i] & ~flags["missing"][j]
    ester = flags["acyclic_long_ester"][i] & flags["acyclic_long_ester"][j]
    aroma = flags["aromatic"][i] & flags["aromatic"][j]
    require(not np.any(ester & aroma), "conflicting chemistry")
    classes = ester.astype(int) + 2 * aroma
    raw = grid.formula[group[a], 2] == 0
    selected = np.flatnonzero(valid)[capped(classes[valid], group[a[valid]])]
    left, right = a[selected], b[selected]
    rows = np.unique(np.r_[left, right])
    ap = branch_mass_contrast.hamming(bits, left, right)[:, 2]
    masks = {}
    supply = {}
    for title, take in {"n_free": raw, "n_bearing": ~raw}.items():
        for name, inside in {"all": valid, "ester": ester, "aromatic": aroma}.items():
            key = title + "_" + name
            active = take & inside & valid
            masks[key] = active[selected]
            masks[key + "_matched"] = active[selected] & (ap >= 30) & (ap <= 70)
            supply[key] = dict(
                complete=int(active.sum()),
                sampled=int(masks[key].sum()),
                formulas=len(np.unique(group[a[active]])),
                ap=float(np.median(ap[masks[key]])) if masks[key].any() else None,
            )
    stat = dict(
        groups=len(groups),
        nearest=np.bincount(delta, minlength=4).tolist(),
        rows=len(sid),
        bytes=volume,
        candidates=len(rows),
        pairs=len(a),
        sampled=len(selected),
        missing=int((~valid).sum()),
        supply=supply,
        addresses=data.sha(sid),
        contrasts=data.sha(np.stack((sid[left], sid[right]))),
    )
    print(stat, flush=True)
    return bits[rows], np.searchsorted(rows, left), np.searchsorted(rows, right), group[left], masks, stat


@torch.inference_mode()
def study():
    proof = deployment_inverse_restore.verify(deployment_inverse_restore.PIN)
    reader = deployment_geometry.deployment_menu_score
    control = reader.issue.read_receipt(observed_runtime.ROOT / "receipt.json", reader.RUNTIME)
    require(
        control["fit"] == rel_issue.STRUCTURE
        and control["issuer"] == data.digest(observed_runtime.__file__)
        and control["allow_promotion"] is False,
        "changed control",
    )
    bits, a, b, group, masks, stats = sample()
    observed = deployment_geometry.unrelated()
    results = {}
    for arm in deployment_geometry.TREATMENTS:
        if arm == "structure":
            path = observed_runtime.ROOT / "structure.pt"
            pin = control["weights"]
        else:
            path = deployment_inverse_restore.ROOT / f"{arm}.pt"
            pin = proof["models"][arm]["weights"]
        model = observed_runtime.restore(path, pin, device="cpu")
        values = deployment_geometry.evaluate(model, bits, a, b, observed)
        results[arm] = {
            key: deployment_geometry.aggregate(values, mask, group)
            for key, mask in masks.items()
            if mask.any()
        }
        del model
    return dict(
        binding=dict(
            **source.POLICY,
            fit=deployment_inverse_restore.PIN,
            control=reader.RUNTIME,
            bits=observed_bank_release.SHA,
            target=deployment_targets.SHA,
            direct=branch_mass_contrast.FP,
            formulas=rel_bank.RECEIPT_SHA,
            graph=ion_bridge_graph.rel_sites.DATABASE,
            code=data.digest(__file__),
            sources={
                m.__name__: data.digest(m.__file__)
                for m in (deployment_geometry, branch_mass_contrast, source, observed_bank, ion_bridge_graph)
            },
        ),
        support=stats,
        widths=results,
    )


if __name__ == "__main__":
    torch.set_num_threads(grant())
    with usage.Scope() as scope:
        report = study()
    report.update(process=usage.process(), scope=scope.report())
    ROOT.mkdir(exist_ok=True)
    with (ROOT / "summary.json").open("x") as out:
        out.write(json.dumps(report, allow_nan=False, indent=2) + "\n")
    print(data.digest(ROOT / "summary.json"), report["process"], report["scope"])
