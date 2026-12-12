"""Representation and acquisition contrast among actual assignments on the production supplement."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
from numba import njit

from casmi import cache, chem, usage
from casmi.inverse import fingerprint
from casmi.structure.graph import graph_cache
from scripts.discovery import (
    deployment_answers,
    deployment_inverse_labels,
    deployment_menu_projection,
    ion_bridge_graph,
    rel_issue,
)
from scripts.discovery import measurement_assignment as exchange
from scripts.discovery import measurement_capacity as capacity
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_branch_mass_contrast_20261212")
FP = "015b6bfad620997460f2600c5a778eadcaa69859c64576c79b7fcdaec19b9812"
CARBON, OXYGEN = (chem.ELEMENTS.index(e) for e in ("C", "O"))
CHANNELS = (256, 512, 256, 128)


@njit(cache=True)
def morphology(atom, bond, feat):
    """Acyclicity, aromaticity and number of carbonyl C(=O)-O-C groups."""
    aromatic = cyclic = False
    for a in atom:
        aromatic |= a[4] != 0
        cyclic |= a[5] > 0
    carbonyl = np.zeros(len(atom), np.bool_)
    oxygen_links = np.zeros(len(atom), np.uint8)
    for k, edge in enumerate(bond):
        u, v = edge[0], edge[1]
        if atom[u, 0] == OXYGEN:
            v, u = u, v
        if atom[u, 0] == CARBON and atom[v, 0] == OXYGEN:
            if feat[k, 0] == 2:
                carbonyl[u] = True
            elif feat[k, 0] == 1:
                oxygen_links[v] += 1
    groups = 0
    for k, edge in enumerate(bond):
        if feat[k, 0] == 1:
            u, v = edge[0], edge[1]
            groups += int(carbonyl[u] and oxygen_links[v] >= 2)
            groups += int(carbonyl[v] and oxygen_links[u] >= 2)
    return int(cyclic), int(aromatic), groups


@njit(cache=True)
def _inventory(rows, status, atom_off, atom, bond_off, bond, bond_feat):
    out = np.full((len(rows), 3), -1, np.int16)
    for i, s in enumerate(rows):
        if status[s] == 0:
            p, q = atom_off[s], atom_off[s + 1]
            a, b = bond_off[s], bond_off[s + 1]
            out[i, :] = morphology(atom[p:q], bond[a:b], bond_feat[a:b])
    return out


def inventory(truth):
    receipt = json.loads(rel_issue._read(deployment_answers.ROOT / "receipt.json", truth.sha256, 32768))
    graph = graph_cache()
    require(receipt["graph"] == graph.root.name, "wrong direct graphs")
    cols = graph.columns()
    for value in cols.values():
        cache.random_access(value)
    require(truth.graph.max() < len(cols["status"]), "missing graph records")
    sort = np.argsort(truth.graph)
    output = np.empty((len(sort), 3), np.int16)
    try:
        for begin in range(0, len(sort), 4096):
            ix = sort[begin : begin + 4096]
            output[ix] = _inventory(truth.graph[ix], **cols)
            cache.release_random()
    finally:
        cache.release_random()
    return output


def masks(design, formula):
    known = design[:, 0] >= 0
    acyclic = design[:, 0] == 0
    long = acyclic & (formula[:, CARBON] >= 16)
    return dict(
        all=np.ones(len(known), bool),
        missing=~known,
        acyclic_long=long,
        acyclic_long_ester=long & (design[:, 2] > 0),
        acyclic_long_diester=long & (design[:, 2] >= 2),
        acyclic_short=acyclic & ~long,
        aromatic=design[:, 1] == 1,
        cyclic_other=(design[:, 0] == 1) & (design[:, 1] == 0),
    )


def coverage(cells, shapes, ce_valid):
    answer = {}
    for title, population in capacity.populations(cells).items():
        table = {}
        for name, active in shapes.items():
            inside = population & active
            presented = inside & (cells.identity >= 0)
            wrong = presented & (cells.identity != cells.winners)
            table[name] = dict(
                owners=int(inside.sum()),
                complete_energy=int(np.count_nonzero(inside & ce_valid)),
                inactive=int(np.count_nonzero(inside & ~cells.active)),
                indexed=int(presented.sum()),
                wrong=int(wrong.sum()),
            )
        answer[title] = table
    return answer


def frequency_distance(bits, formula, a, b):
    """Count evidence for marked coordinates among all observations except this composition."""
    _, group = np.unique(formula, axis=0, return_inverse=True)
    group = group.ravel()
    require(np.array_equal(group[a], group[b]), "cross-formula comparison")
    relevant = np.unique(group[a])
    loc = np.full(len(group), -1, np.int64)
    loc[relevant] = np.arange(len(relevant))
    n = bits.shape[1] * 8
    total = np.zeros(n, np.int32)
    excluded = np.zeros((len(relevant), n), np.int32)
    order = np.argsort(group, kind="stable")
    for lo in range(0, len(group), 2048):
        ix = order[lo : lo + 2048]
        active = np.unpackbits(bits[ix], axis=1)
        total += active.sum(axis=0, dtype=np.int32)
        units, first = np.unique(group[ix], return_index=True)
        hits = loc[units]
        block = np.add.reduceat(active, first, axis=0, dtype=np.int32)
        excluded[hits[hits >= 0]] += block[hits >= 0]
    result = np.zeros((len(a), 3), np.int32)
    for lo in range(0, len(a), 512):
        part = slice(lo, lo + 512)
        row, col = np.nonzero(np.unpackbits(bits[a[part]] ^ bits[b[part]], axis=1))
        available = total[col] - excluded[loc[group[a[part][row]]], col]
        for k, threshold in enumerate((1, 10, 100)):
            result[part, k] = np.bincount(row[available < threshold], minlength=len(a[part]))
    return result


def hamming(bits, a, b):
    """XOR popcounts computed once per compared pair, segmented by supplied channel."""
    result = np.empty((len(a), len(CHANNELS)), np.int32)
    for lo in range(0, len(a), 4096):
        seg = slice(lo, lo + 4096)
        common = (bits[a[seg]] ^ bits[b[seg]]).view(np.uint64)
        result[seg] = np.add.reduceat(
            np.bitwise_count(common), np.cumsum((0, *CHANNELS[:-1])) // 8, axis=1, dtype=np.int32
        )
    return result


def raw_counts(names, expected):
    """Gather only observed literals. A missing value is a binding failure."""
    store = fingerprint.fp_cache()
    rows = ion_bridge_graph.addresses(store, names)
    idx, val, off = store.arrays()
    require(
        np.all(rows >= 0) and np.all(rows + 1 < len(off)) and val is not None, "missing signed count source"
    )
    for item in (idx, val, off):
        cache.random_access(item)
    out = np.zeros((len(names), fingerprint.FP_DIM), np.uint8)
    order = np.argsort(rows)
    try:
        for lo in range(0, len(rows), 1024):
            ix = order[lo : lo + 1024]
            start, stop = off[rows[ix]], off[rows[ix] + 1]
            span = stop - start
            owner = np.repeat(np.arange(len(ix)), span)
            pos = np.arange(len(owner)) + (start + span - span.cumsum())[owner]
            out[ix[owner], idx[pos]] = val[pos]
            require(
                np.array_equal(np.packbits(out[ix] > 0, axis=1), expected[ix]),
                "count-presence mismatch",
            )
            cache.release_random()
    finally:
        cache.release_random()
    return out


def changes(counts, a, b):
    """Independent multiplicity and bit-presence differences on each wide channel."""
    added = np.empty((len(a), 3), np.int32)
    cols = np.array([0, fingerprint.FP_MORGAN, fingerprint.FP_MORGAN + fingerprint.FP_PAIR])
    for lo in range(0, len(a), 512):
        part = slice(lo, lo + 512)
        x, y = counts[a[part]], counts[b[part]]
        changed = (x != y) & (x > 0) & (y > 0)
        added[part] = np.add.reduceat(changed, cols, axis=1, dtype=np.int32)
    return added


@njit(cache=True)
def cosine(a, b, indptr, indices, values):
    """Signed token order starts with product and loss bins sorted within each acquisition."""
    norm = np.zeros(len(indptr) - 1, dtype=np.float64)
    ends = np.empty(len(norm), dtype=np.int64)
    for i in range(len(norm)):
        end = indptr[i]
        prev = -1
        while end < indptr[i + 1] and indices[end] < 49152:
            if indices[end] <= prev:
                raise ValueError("nonmonotone measurement")
            prev = indices[end]
            norm[i] += float(values[end]) ** 2
            end += 1
        ends[i] = end
        norm[i] = np.sqrt(norm[i])
    out = np.full(len(a), np.nan)
    for i in range(len(a)):
        x, y = a[i], b[i]
        if norm[x] == 0 or norm[y] == 0:
            continue
        p, q = indptr[x], indptr[y]
        value = 0.0
        while p < ends[x] and q < ends[y]:
            if indices[p] < indices[q]:
                p += 1
            elif indices[p] > indices[q]:
                q += 1
            else:
                value += np.float64(values[p]) * values[q]
                p += 1
                q += 1
        out[i] = value / (norm[x] * norm[y])
    return out


def sparse(binding):
    root = deployment_menu_projection.ROOT
    proof = json.loads(rel_issue._read(root / "receipt.json", binding["observations"], 65536))
    require(
        proof["binding"] == deployment_menu_projection.binding(binding["measurements"]),
        "changed observation issuer",
    )
    for key in ["indptr", "indices", "values"]:
        dtype = np.dtype(deployment_menu_projection.COLUMNS[key])
        length = proof["owners"] + 1 if key == "indptr" else proof["nnz"]
        blob = rel_issue._read(root / key, proof["files"][key], length * dtype.itemsize)
        yield np.frombuffer(blob, dtype)


def rates(a, b, cells):
    ok = (cells.identity[a] >= 0) & (cells.identity[b] >= 0)
    left, right = a[ok], b[ok]
    m = cells.score(left, left) - cells.score(left, right)
    n = cells.score(right, right) - cells.score(right, left)
    assignment = np.full(len(a), np.nan)
    directional = np.full(len(a), np.nan)
    assignment[ok] = (1 + np.sign(m + n)) / 2
    directional[ok] = (2 + np.sign(m) + np.sign(n)) / 4
    return ok, assignment, directional


def summarize(mask, a, b, matrix, similarity, prices):
    tests = matrix[mask]
    eligible, assignment, directional = prices
    valid = eligible & mask
    common = mask & np.isfinite(similarity)
    return dict(
        pairs=len(tests),
        owners=int(np.unique(np.r_[a[mask], b[mask]]).size),
        median=np.median(tests, axis=0).tolist(),
        median_all=float(np.median(tests.sum(1))),
        equal=(tests == 0).sum(0).tolist(),
        equal_prefix=(tests.cumsum(1) == 0).sum(0).tolist(),
        equal_all=int(np.sum(tests.sum(1) == 0)),
        within_32=int(np.sum(tests.sum(1) <= 32)),
        cosine=float(np.median(similarity[common])) if common.any() else None,
        no_cosine=int(np.sum(mask & ~common)),
        above_95=int(np.sum(common & (similarity >= 0.95))),
        indexed=int(valid.sum()),
        assignment=float(assignment[valid].mean()) if valid.any() else None,
        direction=float(directional[valid].mean()) if valid.any() else None,
    )


def survey(a, b, cells, design, diff, spectra, prices, close, support, count_diff):
    output = {}
    for title, owners in capacity.populations(cells).items():
        table = {}
        for name, shape in design.items():
            match = owners[a] & shape[a] & shape[b]
            if not match.any():
                continue
            summary = summarize(match, a, b, diff, spectra, prices)
            mask = match & close
            if mask.any():
                details = summarize(mask, a, b, diff, spectra, prices)
                select = match[close]
                rare, extra = support[select], count_diff[select]
                full = diff[mask].sum(1)
                more = extra.sum(1)
                details.update(
                    median_new_count_positions=np.median(extra, axis=0).tolist(),
                    median_new=float(np.median(more)),
                    ties_resolved=int(np.count_nonzero((full == 0) & (more > 0))),
                    more_counts_than_bits=int((more > full).sum()),
                    total_changes=int(full.sum()),
                    exposed_few=rare.sum(0).tolist(),
                    median_few=np.median(rare, axis=0).tolist(),
                )
                summary["close"] = details
            table[name] = summary
        output[title] = table
    return output


def census():
    truth, cells, binding = capacity.physical()
    packed = deployment_inverse_labels.load(FP, truth.owners)
    groups = masks(inventory(truth), truth.formula)
    a, b = exchange.pairs(truth.formula, truth.component)
    context = exchange.contexts(
        a, b, truth.owner_offsets, truth.lib_id, truth.domain_id, *capacity.settings(truth)
    )
    supply = coverage(cells, groups, context.bundle >= 0)
    close = capacity.chemistry(a, b, packed[:, :256].view(np.uint64))
    selected = np.unique(np.r_[a[close], b[close]])
    names = pl.Series("smiles", truth.smiles[selected].astype(str))
    counts = raw_counts(names, packed[selected, 256:])
    left = np.searchsorted(selected, a[close])
    right = np.searchsorted(selected, b[close])
    extra = changes(counts, left, right)
    del counts
    support = frequency_distance(packed, truth.formula, a[close], b[close])
    distance = hamming(packed, a, b)
    similarity = cosine(a, b, *sparse(binding))
    require(np.nanmin(similarity) >= 0 and np.nanmax(similarity) <= 1 + 1e-6, "invalid cosine similarity")
    prices = rates(a, b, cells)
    pairs = survey(a, b, cells, groups, distance, similarity, prices, close, support, extra)
    require(
        pairs["n_bearing"]["all"]["close"]["indexed"] == 3259
        and pairs["no_n"]["all"]["close"]["indexed"] == 1009,
        "changed exchange pool",
    )
    return dict(
        binding=dict(
            **binding,
            branch=data.digest(__file__),
            fingerprints=FP,
            graph=graph_cache().root.name,
            counts=fingerprint.fp_cache().root.name,
        ),
        supply=supply,
        pairs=pairs,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        report = census()
    report.update(process=usage.process(), scope=scope.report())
    ROOT.mkdir(exist_ok=True)
    with (ROOT / "contrast.json").open("x") as out:
        out.write(json.dumps(report, allow_nan=False, indent=2) + "\n")
    print(data.digest(ROOT / "contrast.json"), report["process"], report["scope"])
