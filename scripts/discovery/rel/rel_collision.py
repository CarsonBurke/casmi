"""Count exact answer aliases in the signed reader, separately from model quality."""

from __future__ import annotations

import json
import sys
from collections import Counter
from time import perf_counter

import numpy as np
import torch

from casmi import metric, usage
from casmi.compile_cache import grant
from casmi.inverse import relational
from scripts.discovery import refit_model_data as data
from scripts.discovery import rel_issue, rel_issue_grade, rel_site_inputs
from scripts.discovery.refit_model_data import require

BLOCK = 8192


def screen(graphs):
    """Necessary first-color invariant. Include multiplicity and omit every padded atom."""
    require(sys.byteorder == "little" and graphs.dtype == torch.uint8, "unsupported site layout")
    # The four bytes are exactly the bit shifts in relational.rooted.
    offset, width = relational.RADII[0]
    color = relational._mix(graphs.view(torch.int32)[..., 0])
    emitted = (color.remainder(width) + offset).masked_fill(graphs[..., 0] == 0, 0)
    return emitted.square().sum(-1, dtype=torch.int32)


def compare(left, right):
    """Exact multiset equality. The 64-bit view concatenates four words without hashing."""
    require(left.shape == right.shape and left.dtype == right.dtype == np.int16, "wrong codes")
    x, y = (np.ascontiguousarray(a).view("<u8")[..., 0] for a in (left, right))
    equal = np.zeros((len(x), 5), dtype=bool)
    keep = np.arange(len(x))
    for k in range(4):
        mask = np.uint64((1 << (16 * (k + 1))) - 1)
        keep = keep[(np.sort(x[keep] & mask) == np.sort(y[keep] & mask)).all(1)]
        equal[keep, k] = True
    # Independent histograms through radius 3 may agree even when the sites do not.
    keep = np.flatnonzero(equal[:, 0])
    equal[keep, 4] = (np.sort(left[keep], axis=1) == np.sort(right[keep], axis=1)).all((1, 2))
    require((equal[:, 4] | ~equal[:, 3]).all(), "site equality changed marginal counts")
    return equal


def census(unique, index, target):
    """Evaluate each distinct surviving candidate once. Never use a hash to claim equality."""
    n, width = index.shape
    hit = target < width
    truth = np.where(hit, index[np.arange(n), np.where(hit, target, 0)], 0)
    require(np.array_equal(truth > 0, hit), "target on padding")
    t0 = perf_counter()
    reduced = np.empty(len(unique), np.int32)
    for start in range(0, len(unique), 4 * BLOCK):
        section = slice(start, start + 4 * BLOCK)
        reduced[section] = screen(torch.tensor(unique[section])).numpy()
        if start == 0:
            first = perf_counter() - t0
    possible = (index != 0) & (index != truth[:, None]) & hit[:, None]
    rivals = int(possible.sum())
    possible &= reduced[index] == reduced[truth, None]
    i, j = np.nonzero(possible)
    ids = np.stack((truth[i], index[i, j]))
    distinct, back = np.unique(ids, return_inverse=True)
    a, b = back.reshape(ids.shape)
    t1 = perf_counter()
    codes = np.empty((len(distinct), unique.shape[1], 4), dtype=np.int16)
    for start in range(0, len(distinct), BLOCK):
        section = slice(start, start + BLOCK)
        rows = distinct[section]
        block = relational.rooted(torch.from_numpy(unique[rows])).numpy()
        oracle = np.square(block[..., 0], dtype=np.int32).sum(1, dtype=np.int32)
        require(np.array_equal(oracle, reduced[rows]), "first-color screening drift")
        codes[section] = block
    t2 = perf_counter()
    matches = np.empty((len(i), 5), dtype=bool)
    for start in range(0, len(i), BLOCK):
        section = slice(start, start + BLOCK)
        matches[section] = compare(codes[a[section]], codes[b[section]])
    stats = dict(
        rivals=rivals,
        screened_pairs=len(i),
        rooted_graphs=len(distinct),
        first_block_s=first,
        screen_s=t1 - t0,
        rooted_s=t2 - t1,
        compare_s=perf_counter() - t2,
    )
    return i, j, matches, stats


def separate(left, right):
    """Earliest split by exact bond-aware color refinement with a shared dictionary.

    Unreduced atom descriptors and previous colors replace the learned table addresses.
    This preserves the incidence of every smaller radius, including the central atom.
    A stable partition cannot split at a later iteration.
    """
    graphs = [[row.tolist() for row in g if row[0]] for g in (left, right)]
    colors = [[tuple(row[:4]) for row in graph] for graph in graphs]
    radius = 0
    while True:
        if sorted(colors[0]) != sorted(colors[1]):
            return radius
        before = len(set(colors[0]))
        keys = {}
        updated = []
        for graph, previous in zip(graphs, colors, strict=True):
            new = []
            for row, center in zip(graph, previous, strict=True):
                adj = tuple(sorted((e >> 6, previous[(e & 63) - 1]) for e in row[4:] if e))
                new.append(keys.setdefault((center, adj), len(keys)))
            updated.append(new)
        if len(keys) == before:
            return None
        colors = updated
        radius += 1


def ceiling(hit, owners):
    ties = np.bincount(owners, minlength=len(hit))
    rr = metric.expected_rr(np.zeros_like(ties), ties) * hit
    return dict(
        pairs=int(ties.sum()),
        owners=int(np.count_nonzero(ties)),
        max_rivals=int(ties.max()),
        first=float((hit / (ties + 1)).mean()),
        rr=float(rr.mean()),
        cost=float((hit - rr).mean()),
    )


def diagnose(menu, sites, target, i, j):
    from scripts.discovery.refit_catalogue_build import _read

    off, heap = map(_read, ("smiles_off", "smiles_heap"))
    depth = Counter()
    cases = []
    causes = Counter()
    for row, other in zip(i, j, strict=True):
        slots = np.array([target[row], other])
        ids = menu.sid[row, slots]
        graphs = sites.unique[sites.index[row, slots]]
        r = separate(*graphs)
        incomplete = bool((graphs[..., 2] & 192).any())
        cause = "unresolved" if r is None else "hash" if r <= 3 else "range"
        depth[str(r)] += 1
        causes[cause, incomplete] += 1
        cases.append(
            dict(
                owner=int(menu.owners[row]),
                rank=(slots + 1).tolist(),
                sid=ids.tolist(),
                price=menu.scores[row, slots].tolist(),
                smiles=[heap[off[s] : off[s + 1]].tobytes().decode() for s in ids],
                split=r,
                packed_loss=incomplete,
            )
        )
    return dict(
        first_exact_split=dict(depth),
        causes=[dict(kind=k, packed_loss=m, pairs=n) for (k, m), n in causes.items()],
        cases=cases,
    )


def run():
    sites = rel_site_inputs.load("receiver")
    menu = rel_issue.load_receiver()
    labels = rel_issue_grade.attach(menu)
    target, n = labels.target, len(menu.owners)
    hit = target < menu.sid.shape[1]
    require(
        sites.menu == menu.sha256
        and np.array_equal(menu.valid, sites.index > 0)
        and n == 18038
        and hit.sum() == 16850
        and menu.valid.sum() == 2249921,
        "wrong role or coverage",
    )
    i, j, eq, stats = census(sites.unique, sites.index, target)
    levels = {
        name: ceiling(hit, i[mask])
        for name, mask in zip(("site0", "site1", "site2", "site3", "marginals"), eq.T, strict=True)
    }
    i, j = i[eq[:, 3]], j[eq[:, 3]]
    # The reader receives the query-wide best price and a per-position FP32 difference.
    best = np.where(menu.valid, menu.scores, -np.inf).max(1)[i]
    x, y = menu.scores[i, target[i]], menu.scores[i, j]
    levels["site3_gap"] = ceiling(hit, i[(x - best) == (y - best)])
    above, tie = metric.place(y, x)
    fallback = metric.expected_rr(np.bincount(i[above], minlength=n), np.bincount(i[tie], minlength=n)) * hit
    return dict(
        sites=sites.sha256,
        menu=menu.sha256,
        labels=labels.sha256,
        reader=data.digest(relational.__file__),
        code=data.digest(__file__),
        owners=n,
        retained=int(hit.sum()),
        reach=float(hit.mean()),
        levels=levels,
        fallback_rr=float(fallback.mean()),
        aliases=diagnose(menu, sites, target, i, j),
        stats=stats,
        allow_promotion=False,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        torch.set_num_threads(grant())
        report = run()
    print(json.dumps(dict(report, usage=usage.process(), scope=scope.report()), allow_nan=False))
