"""Blind endpoint writer on W1. Grade exact drawn products only after freezing the action scores."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from typing import NamedTuple

import numpy as np
from numba import njit

from casmi.eval.replay import require
from casmi.structure.certify import certificate, csr_of
from casmi.usage import process
from scripts.discovery.frontier_repair import (
    _atom_label,
    _component,
    census,
    graph_arrays,
)


@njit(cache=True)
def _whole(labels, ends, orders):
    off, nbr, bond = csr_of(len(labels), ends, orders)
    cert = certificate(labels, off, nbr, bond)
    if not len(cert):
        raise ValueError("canonicalization refused")
    return cert.astype(np.int32)


@njit(cache=True)
def _generate(atoms, ends, feats, expand):
    """Conserve valence and elemental inventory while changing either or both attachment sites."""
    n = len(atoms)
    labels = np.empty(n, np.int64)
    for i in range(n):
        labels[i] = _atom_label(atoms[i], int(atoms[i, 2]))
    orders = feats[:, 0].astype(np.int64)
    edges = ends.astype(np.int64)
    original = _whole(labels, edges, orders)
    off, nbr, idx = csr_of(n, edges, np.arange(len(edges)))
    seen = np.zeros(n, np.bool_)
    queue = np.empty(n, np.int64)
    if _component(0, off, nbr, idx, -1, -1, seen, queue) != n:
        raise ValueError("disconnected start")
    out = []
    h = 1 << 16
    for k in range(len(edges)):
        if not expand or orders[k] != 1 or feats[k, 2]:
            continue
        u, v = ends[k]
        seen.fill(False)
        left = _component(u, off, nbr, idx, k, k, seen, queue)
        if seen[v] or _component(v, off, nbr, idx, k, k, seen, queue[left:]) != n - left:
            raise ValueError("invalid single bridge")
        labels[u] += h
        labels[v] += h
        for a in queue[:left]:
            if a != u and not atoms[a, 2]:
                continue
            labels[a] -= h
            for b in queue[left:]:
                if (b != v and not atoms[b, 2]) or (a == u and b == v):
                    continue
                edges[k, 0], edges[k, 1] = a, b
                labels[b] -= h
                product = _whole(labels, edges, orders)
                labels[b] += h
                fixed = left if a == u else n - left if b == v else 0
                match_a = atoms[a, 0] == atoms[u, 0] and atoms[a, 4] == atoms[u, 4]
                match_b = atoms[b, 0] == atoms[v, 0] and atoms[b, 4] == atoms[v, 4]
                out.append((product, fixed, int(match_a) + int(match_b)))
            labels[a] += h
        edges[k, 0], edges[k, 1] = u, v
        labels[u] -= h
        labels[v] -= h
    return original, out


class Expansion(NamedTuple):
    original: bytes
    actions: dict[bytes, tuple[int, int, int]]
    short: set[bytes]
    attempts: int


def expand_graph(graph, expand=True):
    original, raw = _generate(*graph, expand)
    actions, short = {}, set()
    for cert, fixed, matches in raw:
        product = cert.tobytes()
        preference = (int(fixed > 0), matches, -fixed)
        actions[product] = max(actions.get(product, preference), preference)
        if 0 < fixed <= 6:
            short.add(product)
    return Expansion(original.tobytes(), actions, short, len(raw))


def proposals(starts, expansions):
    """One reciprocal-rank vote per parent key. Every score is exact in twelfths."""
    seen = {expansions[s.smiles].original for s in starts}
    votes, best, short = defaultdict(dict), {}, set()
    for s in starts:
        require(1 <= s.rank <= 4, "not a frozen top-four start")
        expansion = expansions[s.smiles]
        for product, preference in expansion.actions.items():
            if product in seen:
                continue
            votes[product][s.key] = max(votes[product].get(s.key, 0), 12 // s.rank)
            best[product] = max(best.get(product, preference), preference)
        short.update(expansion.short)
    return {g: (sum(scores.values()), *best[g]) for g, scores in votes.items()}, short - seen


def grade(scores, short, target):
    hit = target in scores
    answers = {
        "reachable": int(hit),
        "one_end": int(hit and scores[target][1]),
        "small": int(target in short),
    }
    for name, fields in (("uniform", 0), ("support", 1), ("support_local", 4)):
        if hit:
            value = scores[target][:fields]
            higher = sum(s[:fields] > value for s in scores.values())
            ties = sum(s[:fields] == value for s in scores.values())
        for budget in (24, 128):
            answers[f"{name}_{budget}"] = min(1.0, max(0.0, (budget - higher) / ties)) if hit else 0.0
    return answers


def main():
    mask, slates, _ = census()
    by_query = {uid: {arm: rows[uid][:4] for arm, (_, rows) in slates.items()} for uid in mask["uid"]}
    usage = Counter(s.smiles for offers in by_query.values() for starts in offers.values() for s in starts)
    arrays = graph_arrays(list(usage) + mask["smiles"].to_list())
    print("inputs", len(by_query), "parents", len(usage), process(), flush=True)
    cache, originals = {}, {}
    arms, budgets = defaultdict(Counter), defaultdict(list)
    attempts = 0
    for uid, truth, smiles in mask.select("uid", "truth_key", "smiles").iter_rows():
        offers = by_query[uid]
        for starts in offers.values():
            for s in starts:
                if s.smiles not in cache:
                    cache[s.smiles] = expand_graph(arrays[s.smiles])
                    originals[s.smiles] = cache[s.smiles].original
                    attempts += cache[s.smiles].attempts
        pooled = [s for starts in offers.values() for s in starts]
        first = [s for s in pooled if s.rank == 1]
        policies = {
            arm: proposals(rows, cache) for arm, rows in {**offers, "both": pooled, "first": first}.items()
        }
        # Only the grader sees molecular identity, after the four complete action lists have been fixed.
        if smiles not in originals:
            originals[smiles] = expand_graph(arrays[smiles], expand=False).original
        reached = {arm: truth in keys[uid] for arm, (keys, _) in slates.items()}
        selected = {
            "v32": not reached["v32"],
            "v5": not reached["v5"],
            "both": not any(reached.values()),
            "first": any(reached.values()) and all(s.key != truth for s in first),
        }
        for arm, (scores, short) in policies.items():
            if selected[arm]:
                arms[arm].update(grade(scores, short, originals[smiles]))
                budgets[arm].append(len(scores))
        for s in pooled:
            usage[s.smiles] -= 1
            if not usage[s.smiles]:
                del cache[s.smiles]
    require(
        [len(budgets[arm]) for arm in ("v32", "v5", "both", "first")] == [45, 34, 13, 73], "archive drift"
    )
    for arm, values in sorted(arms.items()):
        print(
            arm,
            len(budgets[arm]),
            "product_count_p50_p90",
            np.percentile(budgets[arm], [50, 90]).tolist(),
            json.dumps(values),
        )
    print("attempts", attempts, process())


if __name__ == "__main__":
    main()
