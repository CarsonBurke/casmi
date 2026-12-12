"""External development judge for the blind one-end policies. No model fit, external release or RR."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import polars as pl

from casmi.chem import ELEMENT_INDEX, ELEMENT_MASSES, morgan_cache
from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.usage import process
from scripts.discovery.choice_observations import ENC, inverse
from scripts.discovery.frontier_attach import expand_graph
from scripts.discovery.frontier_repair import census, graph_arrays
from scripts.discovery.site_choice import expand, pool, score

ENCODER = Path("data/tmp/v32_full_slates_20261211/spec2fp_query_cache_1012q.npz")
BUDGETS = (1, 8, 24, 128)


def coverage(slate, target, parent_count):
    """Expected recovery under uniform boundary ties. The last slot budget includes the starts."""
    rows = np.flatnonzero(slate.ids == target)
    out = {"n": 1, "reach": int(len(rows) > 0)}
    for method, values in slate.scores.items():
        require(np.isfinite(values).all(), "nonfinite site score")
        if len(rows):
            point = values[rows[0]]
            ahead = int((values > point).sum())
            ties = int((values == point).sum())
        out[method] = np.array(
            [
                min(1.0, max(0.0, (cap - ahead) / ties)) if len(rows) else 0.0
                for cap in (*BUDGETS, 24 - parent_count)
            ]
        )
    return out


def promotion(slate, target, old_correct, keep_score, margin):
    """Score the stop action and the best new proposal on the same direct scale."""
    scores = slate.scores["direct"]
    moved = bool(len(scores) and scores.max() > keep_score + margin)
    success = float(old_correct)
    if moved:
        success = float((slate.ids[scores == scores.max()] == target).mean())
    return {
        "keep_correct": int(old_correct),
        "moves": int(moved),
        "net_first": success,
        "gained": success if not old_correct else 0.0,
        "lost": 1.0 - success if old_correct else 0.0,
    }


def reference_bits(smiles):
    """Audit cached fingerprints where available, with no cache hit information in the selection policy."""
    store = morgan_cache()
    ids = store.found(pl.Series(sorted(smiles), dtype=pl.String))
    ix, _, off = store.arrays()
    return {s: ix[off[i] : off[i + 1]].copy() for s, i in ids.select("smiles", "row").iter_rows()}


def displaced_owners(starts, graphs, enc):
    """Nearest different query by the first V5 prediction's mass, without using any reference answers."""
    mapping = {int(m): i for i, m in enumerate(enc["mol_ids"])}
    require(len(mapping) == len(enc["mol_ids"]) == 954, "bad spectrum bindings")
    owners = [mapping[int(uid.split(":")[1])] for uid in starts]
    require(len(set(owners)) == len(starts), "duplicated masked query")
    mass = []
    for v in starts.values():
        atoms = graphs[v["v5"][0].smiles][0]
        mass.append(
            ELEMENT_MASSES[atoms[:, 0]].sum() + atoms[:, 2].sum() * ELEMENT_MASSES[ELEMENT_INDEX["H"]]
        )
    diff = np.abs(np.subtract.outer(mass, mass))
    np.fill_diagonal(diff, np.inf)
    return {uid: [owners[i], owners[diff[i].argmin()]] for i, uid in enumerate(starts)}


def run():
    panel, slates, _ = census()
    starts = {u: {arm: rows[u][:4] for arm, (_, rows) in slates.items()} for u in panel["uid"]}
    require(all(len(row) == 4 for v in starts.values() for row in v.values()), "missing native offers")
    usage = Counter(s.smiles for v in starts.values() for rows in v.values() for s in rows)
    graphs = graph_arrays(list(usage) + panel["smiles"].to_list())
    fingerprint = reference_bits(usage)
    with np.load(checked(ENCODER, ENC), allow_pickle=False) as raw:
        enc = dict(raw)
    owners = displaced_owners(starts, graphs, enc)
    print(
        "queries",
        len(starts),
        "unique parents",
        len(usage),
        "cached",
        len(fingerprint),
        process(),
        flush=True,
    )
    cache, results, gates = {}, defaultdict(list), defaultdict(Counter)
    moves = products = checked_fp = 0
    max_error = 0.0
    for uid, key, target in panel.select("uid", "truth_key", "smiles").iter_rows():
        start = [s for rows in starts[uid].values() for s in rows]
        first = [s for s in start if s.rank == 1]
        for s in start:
            if s.smiles not in cache:
                cache[s.smiles] = expand(s.smiles, graphs[s.smiles])
                moves += cache[s.smiles].count
        menu = pool(start, cache, graphs)
        products += len(menu.actions)
        heads = menu.direct(enc, owners[uid])
        for name, i in menu.parents.items():
            if name in fingerprint:
                require(
                    np.array_equal(fingerprint[name], menu.fingerprints[i].indices), "parent bit mismatch"
                )
                checked_fp += 1
        ref = inverse(
            np.packbits(menu.fingerprints[: len(menu.parents)].toarray().astype(bool), axis=1),
            owners[uid][0],
            enc,
        )
        max_error = max(max_error, float(np.abs(heads[2][: len(ref), 0] - ref[:, 0]).max()))
        require(max_error <= 1e-3, "direct inverse parity failed")
        policies = {
            k: score(rows, menu, cache, heads[1][:, 0], diagnostics=(heads[0], heads[2]))
            for k, rows in ((1, first), (4, start))
        }
        # Only grading below. Every product in both policies already has every counterfactual score.
        label = expand_graph(graphs[target], expand=False).original
        wanted = menu.ids.get(label, -1)
        reached = any(key in keys[uid] for keys, _ in slates.values())
        v5 = starts[uid]["v5"][0]
        keep = heads[2][menu.parents[v5.smiles], 0]
        for k, rows in ((1, first), (4, start)):
            if not any(s.key == key for s in rows):
                n = len({menu.parents[s.smiles] for s in rows})
                if reached or k == 4:
                    cell = f"rank{k}" if reached else "absent4"
                    results[cell].append(coverage(policies[k], wanted, n))
            for margin in (0, 2):
                gates[(k, margin)].update(promotion(policies[k], wanted, v5.key == key, keep, margin))
        for s in start:
            usage[s.smiles] -= 1
            if not usage[s.smiles]:
                del cache[s.smiles]
    require(checked_fp > 0, "no cached graph cross-check")
    print("moves", moves, "distinct novel per query summed", products, "parity", checked_fp, max_error)
    for cell, rows in sorted(results.items()):
        reached = sum(r["reach"] for r in rows)
        if cell == "rank1":
            require((len(rows), reached) == (73, 45), "first-choice support changed")
        elif cell == "absent4":
            require((len(rows), reached) == (13, 5), "missing support changed")
        print(cell, "queries", len(rows), "reachable", reached, "columns 1 8 24 128 24-total")
        for name in rows[0]:
            if name not in ("reach", "n"):
                print(name, np.sum([row[name] for row in rows], axis=0).round(4).tolist())
    for event, summary in gates.items():
        print("K, margin", event, json.dumps(summary))
    print(process())


if __name__ == "__main__":
    run()
