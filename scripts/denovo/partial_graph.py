"""Label the blind retained masks from cached graphs without enumerating completions."""

import argparse
import functools
import json
from collections import deque
from pathlib import Path

import numpy as np
import polars as pl
from numba import njit

from casmi.usage import Scope, process

ARMS = ("a", "f")
FRACTIONS = (20, 40)
PARENTS = 4
SEARCH_BUDGET = 8192


def traversal(edges, root):
    order = [root]
    seen = {root}
    for current in order:
        for neighbor in np.flatnonzero(edges[current]):
            neighbor = int(neighbor)
            if neighbor not in seen:
                order.append(neighbor)
                seen.add(neighbor)
    return order


def distances(edges, root):
    d = np.full(len(edges), len(edges) + 1, dtype=np.int16)
    d[root] = 0
    wave = deque([root])
    while wave:
        node = wave.popleft()
        for next_node in np.flatnonzero(edges[node]):
            if d[next_node] > d[node] + 1:
                d[next_node] = d[node] + 1
                wave.append(int(next_node))
    return d


def blind_masks(edges, percent):
    n = len(edges)
    count = (n * percent + 50) // 100
    if not 0 < count < n:
        return []
    # One high-degree root and a far root. No target structure or spectrum enters either choice.
    first = int(np.argmax(np.count_nonzero(edges, axis=1)))
    d = distances(edges, first)
    d[d > n] = -1
    roots = (first, int(np.argmax(d)))
    kept = {}
    for root in roots:
        remove = traversal(edges, root)[:count]
        if len(remove) == count:
            indices = tuple(np.flatnonzero(~np.isin(np.arange(n), remove)))
            kept.setdefault(indices, root)
    return [(root, np.asarray(indices)) for indices, root in kept.items()]


@njit(cache=True)
def embed(pa, pe, ports, ta, te, strict=True, budget=SEARCH_BUDGET):
    """Return exact support (1), rejection (0), or unresolved at a fixed trial budget (-1)."""
    n, m = len(pa), len(ta)
    if n > m:
        return 0, 0
    if n == 0:
        return 1, 0
    legal = np.zeros((n, m), np.bool_)
    counts = np.zeros(n, np.int32)
    degree = np.zeros(n, np.int32)
    td = np.zeros(m, np.int32)
    for i in range(m):
        for j in range(m):
            td[i] += te[i, j] != 0
    for i in range(n):
        for j in range(n):
            degree[i] += pe[i, j] != 0
        for j in range(m):
            if pa[i, 0] != ta[j, 0] or degree[i] > td[j]:
                continue
            if strict:
                if pa[i, 2] != ta[j, 2]:  # formal charge
                    continue
                if not ports[i] and (degree[i] != td[j] or pa[i, 1] != ta[j, 1]):
                    continue
            legal[i, j] = True
            counts[i] += 1
        if counts[i] == 0:
            return 0, 0

    order = np.empty(n, dtype=np.int32)
    chosen = np.zeros(n, np.bool_)
    neighbors = np.zeros(n, np.int32)
    for i in range(n):
        next_node = -1
        for j in range(n):
            if chosen[j]:
                continue
            if (next_node == -1 or neighbors[j] > neighbors[next_node]
                    or (neighbors[j] == neighbors[next_node] and counts[j] < counts[next_node])
                    or (neighbors[j] == neighbors[next_node] and counts[j] == counts[next_node]
                        and degree[j] > degree[next_node])):
                next_node = j
        order[i] = next_node
        chosen[next_node] = True
        for j in range(n):
            neighbors[j] += pe[next_node, j] != 0

    mapping = np.full(n, -1, dtype=np.int32)
    tried = np.zeros(n, dtype=np.int32)
    used = np.zeros(m, np.bool_)
    trials, depth = 0, 0
    while depth >= 0:
        i = order[depth]
        entered = False
        while tried[depth] < m:
            target = tried[depth]
            tried[depth] += 1
            if used[target] or not legal[i, target]:
                continue
            if trials >= budget:
                return -1, trials
            trials += 1
            compatible = True
            for k in range(depth):
                a = pe[i, order[k]]
                b = te[target, mapping[k]]
                if (strict and a != b) or (not strict and (a != 0) != (b != 0)):
                    compatible = False
                    break
            if compatible:
                mapping[depth] = target
                used[target] = True
                depth += 1
                if depth == n:
                    return 1, trials
                tried[depth] = 0
                entered = True
                break
        if not entered:
            depth -= 1
            if depth >= 0:
                used[mapping[depth]] = False
    return 0, trials


def graph_of(columns, sid, hydrogen):
    a, b = columns["atom_off"][sid:sid + 2]
    c, d = columns["bond_off"][sid:sid + 2]
    atoms = columns["atom"][a:b, :][:, [0, 2, 3]]
    edges = np.zeros((len(atoms), len(atoms)), dtype=np.uint8)
    endpoints = columns["bond"][c:d]
    kind = columns["bond_feat"][c:d, 0]
    edges[endpoints[:, 0], endpoints[:, 1]] = kind
    edges[endpoints[:, 1], endpoints[:, 0]] = kind
    heavy = np.flatnonzero(atoms[:, 0] != hydrogen)
    explicit_h = np.flatnonzero(atoms[:, 0] == hydrogen)
    atoms[heavy, 1] += np.count_nonzero(edges[np.ix_(heavy, explicit_h)], axis=1).astype(atoms.dtype)
    return atoms[heavy], edges[np.ix_(heavy, heavy)]


def selected_parents(q, arm):
    return list(dict.fromkeys(q[f"{arm}_starts"]))[:PARENTS]


def sids(data, runs, plan, store):
    qids = plan["qid"].cast(pl.UInt32)
    keys = pl.DataFrame(
        [(q["qid"], key) for q in plan.iter_rows(named=True)
         for arm in ARMS for key in selected_parents(q, arm)],
        schema={"qid": pl.UInt32, "ik14": pl.String}, orient="row",
    ).unique()
    archives = (
        runs / "one/forward/f0/holdout_bucket/rows.parquet",
        data / "tmp/basin_20261119/l2/fread/rows.parquet",
    )
    matched = []
    for path in archives:
        eligible = pl.scan_parquet(path).filter(
            pl.col("qid").is_in(qids.implode()) & (pl.col("graph") >= 0)
        ).select("qid", "ik14", "is_true", "graph")
        matched.extend([eligible.filter("is_true"), eligible.join(keys.lazy(), on=["qid", "ik14"], how="semi")])
    rows = pl.concat(matched).collect(engine="streaming")
    conflict = rows.group_by("qid", "ik14").agg(sids=pl.col("graph").n_unique()).filter(pl.col("sids") > 1)
    truths = rows.filter("is_true")
    if truths.group_by("qid").agg(pl.col("ik14").n_unique()).filter(pl.col("ik14") > 1).height:
        raise ValueError("Archived true rows disagree on the competition key")
    target = dict(truths.unique("qid", keep="first").select("qid", "graph").iter_rows())
    rows = rows.unique(subset=["qid", "ik14"], keep="first")
    missing = [q for q in qids if q not in target]
    if missing:
        corpus = pl.scan_parquet(data / "corpus/structures.parquet").filter(
            pl.col("mol_id").is_in(missing)
        ).select("mol_id", "smiles").collect()
        found = store.found(corpus["smiles"])
        target.update(corpus.join(found, on="smiles").select("mol_id", "row").iter_rows())
    parents = {(q, key): sid for q, key, sid in rows.select("qid", "ik14", "graph").iter_rows()}
    conflicts = set(conflict.select("qid", "ik14").iter_rows())
    return parents, target, conflicts


def freeze(plan, parents, graph):
    rows = []
    for q in plan.iter_rows(named=True):
        for arm in ARMS:
            chosen = selected_parents(q, arm)
            for rank, key in enumerate(chosen, 1):
                sid = parents.get((q["qid"], key))
                if sid is None:
                    continue
                atoms, edges = graph(sid)
                if not len(atoms):
                    continue
                for percent in FRACTIONS:
                    for root, keep in blind_masks(edges, percent):
                        rows.append((q["qid"], q["pool"], arm, rank, key, sid, percent, root, len(atoms), keep.tolist()))
    return pl.DataFrame(
        rows, schema=["qid", "pool", "arm", "parent_rank", "key", "sid", "removed_pct", "root", "heavy", "retained"],
        orient="row",
    )


def label(masks, targets, graph):
    results = []
    for qid, sid, keep in masks.select("qid", "sid", "retained").iter_rows():
        if qid not in targets:
            results.append((-1, -1, 0, 0, "unavailable_truth"))
            continue
        pa, pe = graph(sid)
        ta, te = graph(targets[qid])
        if not len(ta):
            results.append((-1, -1, 0, 0, "unavailable_truth"))
            continue
        if len(pa) != len(ta):
            results.append((-1, -1, 0, 0, "heavy_count_mismatch"))
            continue
        rest = np.flatnonzero(~np.isin(np.arange(len(pa)), keep))
        ports = pe[np.ix_(keep, rest)].any(1)
        a, e = pa[keep], pe[np.ix_(keep, keep)]
        strict, strict_trials = embed(a, e, ports, ta, te)
        relaxed, relaxed_trials = (1, 0) if strict == 1 else embed(a, e, ports, ta, te, strict=False)
        results.append((strict, relaxed, strict_trials, relaxed_trials, "searched"))
    return masks.hstack(pl.DataFrame(
        results, schema=["strict", "relaxed", "strict_trials", "relaxed_trials", "status"], orient="row"
    ))


def summarize(plan, results):
    grid = plan.select("qid", "pool").join(
        pl.DataFrame({"arm": ARMS}).join(pl.DataFrame({"removed_pct": FRACTIONS}), how="cross"),
        how="cross",
    )
    per_query = grid.join(results.group_by("qid", "arm", "removed_pct").agg(
        masks=pl.len(),
        strict_hit=(pl.col("strict") == 1).any(),
        relaxed_hit=(pl.col("relaxed") == 1).any(),
        strict_unknown=(pl.col("strict") == -1).any(),
        relaxed_unknown=(pl.col("relaxed") == -1).any(),
    ), on=["qid", "arm", "removed_pct"], how="left", validate="1:1").with_columns(
        pl.col("masks").fill_null(0),
        pl.selectors.boolean().fill_null(False),
    )
    groups = per_query.group_by("pool", "arm", "removed_pct").agg(
        pl.len().alias("queries"), (pl.col("masks") == 0).sum().alias("empty"), pl.col("masks").sum(),
        pl.col("strict_hit", "relaxed_hit").sum(),
        (pl.col("strict_unknown") & ~pl.col("strict_hit")).sum().alias("strict_unresolved"),
        (pl.col("relaxed_unknown") & ~pl.col("relaxed_hit")).sum().alias("relaxed_unresolved"),
    ).sort("arm", "removed_pct", "pool")
    return per_query, groups.to_dicts()


def main():

    from casmi.chem import ELEMENT_INDEX
    from casmi.structure.graph import graph_cache

    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("data", "runs", "plan", "out"):
        parser.add_argument(f"--{flag}", required=True, type=Path)
    args = parser.parse_args()
    with Scope(.05, whole=True) as scope:
        t = pl.read_parquet(args.plan)
        store = graph_cache()
        parents, targets, conflicts = sids(args.data, args.runs, t, store)
        columns = store.columns()

        @functools.cache
        def graph(sid):
            return graph_of(columns, sid, ELEMENT_INDEX["H"])

        frozen = freeze(t, parents, graph)
        frozen.write_parquet(args.out / "masks.parquet")
        res = label(frozen, targets, graph)
        per_query, groups = summarize(t, res)
        per_query.write_parquet(args.out / "queries.parquet")
        res.write_parquet(args.out / "compatibility.parquet")
        roster = {arm: sum(min(PARENTS, len(set(row))) for row in t[f"{arm}_starts"]) for arm in ARMS}
        chosen = dict(frozen.select("arm", "qid", "parent_rank").unique().group_by("arm").len().iter_rows())
        info = {"n": len(t), "cached_truths": len(targets), "masks": len(frozen), "groups": groups,
                "planned_parents": roster, "masked_parents": chosen,
                "alternative_archived_drawings": len(conflicts),
                "masks_with_alternative_parent_drawings": sum(
                    key in conflicts for key in frozen.select("qid", "key").iter_rows()
                ),
                "status": dict(res.group_by("status").len().iter_rows()),
                "trials": res.select(pl.col("strict_trials", "relaxed_trials").sum()).row(0, named=True),
                "graphs_read": graph.cache_info().currsize}
    info.update(scope=scope.report(), process=process(), gpu_s=0)
    (args.out / "result.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
