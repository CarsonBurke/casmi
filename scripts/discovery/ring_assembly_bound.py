"""Post-issue upper bound and compact owner-exclusion diagnostic. Never imported by the proposer."""

from __future__ import annotations

from collections import defaultdict
from itertools import product as cartesian
from pathlib import Path

import numpy as np
import polars as pl
from numba import njit

from casmi import receipt, usage
from casmi.chem import MetricKeys
from casmi.compile_cache import grant
from casmi.structure.certify import certificate, csr_of
from scripts.discovery.far_proposer import (
    HYDROGEN,
    INDEX_SHA,
    centroids,
    decode,
    owner_index,
    product,
    windows,
)
from scripts.discovery.far_proposer_grammar import (
    BASE,
    FIT,
    OWNER_SHA,
    SCAN_SHA,
    SITE,
    cuts,
    drawings,
    load_index,
    require,
    sha,
)
from scripts.discovery.ring_assembly import ring_product, sites

DEST = Path("data/tmp/discovery_ring_assembly_20261211")
SECOND = SITE << 1


@njit(cache=True)
def _separations(n, ends, ring):
    """Enumerate minimal two-edge separators, in both primary/secondary orders."""
    off, nbr, edge = csr_of(n, ends, np.arange(len(ends), dtype=np.int64))
    indices = np.flatnonzero(ring)
    for k, e in enumerate(indices):
        for f in indices[k + 1 :]:
            a, b = ends[e]
            visited = np.zeros(n, np.bool_)
            stack = np.empty(n, np.int64)
            used = 1
            stack[0] = a
            visited[a] = True
            while used:
                used -= 1
                v = stack[used]
                for t in range(off[v], off[v + 1]):
                    w = nbr[t]
                    if edge[t] != e and edge[t] != f and not visited[w]:
                        stack[used] = w
                        used += 1
                        visited[w] = True
            if visited[b]:
                continue
            x, y = ends[f]
            if visited[y]:
                x, y = y, x
            if not visited[x] or visited[y]:
                raise ValueError("nonminimal separator")
            left = np.flatnonzero(visited)
            right = np.flatnonzero(~visited)
            yield left, a, x, right, b, y
            yield left, x, a, right, y, b


@njit(cache=True)
def _marked(elements, ends, keep, root, secondary):
    """Certificates for a one-site dictionary join and a two-site compatibility check."""
    position = np.full(len(elements), -1, np.int64)
    labels = elements[keep] & 15
    for i, vertex in enumerate(keep):
        position[vertex] = i
    labels[position[root]] |= SITE
    edges = np.empty_like(ends)
    k = 0
    for e in range(len(ends)):
        a, b = position[ends[e, 0]], position[ends[e, 1]]
        if a >= 0 and b >= 0:
            edges[k, 0], edges[k, 1] = a, b
            k += 1
    off, nbr, bonds = csr_of(len(keep), edges[:k], np.ones(k, np.int64))
    single = certificate(labels, off, nbr, bonds)
    labels[position[secondary]] |= SECOND
    dual = certificate(labels, off, nbr, bonds)
    return single.astype(np.uint32), dual.astype(np.uint32)


def _codes(elements, ends, vertices, root, secondary):
    first, second = _marked(elements, ends, vertices, root, secondary)
    require(len(first) and len(second), "unsupported certificate")
    return first.tobytes(), second.tobytes()


def legal(mass, a, b, centres):
    if not len(centres):
        return False
    left, right = mass[a], mass[b]
    tol = windows(centres)
    return bool(np.any((centres - tol - left <= right) & (right <= centres + tol - left))) and bool(
        2 * left <= (centres + tol)[-1]
    )


class RingBound:
    def __init__(self, table):
        self.keys = defaultdict(list)
        for i, key in enumerate(table["skeleton"]):
            self.keys[key].append(i)
        self.mass = table["mass"].to_numpy()
        self.ring_mass = self.mass - HYDROGEN
        self.parts = table["drawing"].to_list()
        self.sole = np.array([ids[0] if len(ids) == 1 else -1 for ids in table["owners"].to_list()])
        self.checked = {}

    def partners(self, keys, omit):
        single, dual = keys
        for i in self.keys.get(single, ()):
            if self.sole[i] == omit:
                continue
            if i not in self.checked:
                raw = self.parts[i]
                root, labels, ends, _ = decode(raw)
                keep = np.arange(len(labels))
                mapping = defaultdict(list)
                for site in sites(raw):
                    _, code = _codes(labels, ends, keep, root, site)
                    mapping[code].append(site)
                self.checked[i] = mapping
            for site in self.checked[i].get(dual, ()):
                yield i, site

    def ring(self, graph, omit=None):
        atoms, ends, feats = graph
        out = set()
        for left, a, x, right, b, y in _separations(len(atoms), ends, feats[:, 2]):
            one = list(self.partners(_codes(atoms[:, 0], ends, left, a, x), omit))
            if not one:
                continue
            two = self.partners(_codes(atoms[:, 0], ends, right, b, y), omit)
            for i, j in cartesian(one, two):
                out.add((min(i, j), max(i, j)))
        return sorted(out)

    def bridge(self, graph, omit=None):
        out = set()
        for pair in cuts(graph, judge=True):
            left, right = (self.keys.get(part[1].tobytes(), ()) for part, _ in pair)
            for i, j in cartesian(left, right):
                if self.sole[i] != omit and self.sole[j] != omit:
                    out.add((min(i, j), max(i, j)))
        return sorted(out)

    def audit(self, owners, answers, grouped):
        issued = []
        observations = []
        inputs = zip(owners, grouped, drawings(answers["smiles"]), strict=True)
        for q, (omit, scans, graph) in enumerate(inputs):
            if graph is None:
                observations.append([0] * 6)
                continue
            centres = centroids(scans)
            bridge = self.bridge(graph, omit)
            ring = self.ring(graph, omit)
            old = [(a, b) for a, b in bridge if legal(self.mass, a, b, centres)]
            new = [(a, b) for a, b in ring if legal(self.ring_mass, a[0], b[0], centres)]
            observations.append([1, bool(graph[0][:, 5].any()), len(bridge), len(ring), len(old), len(new)])
            for a, b in old:
                issued.append((q, 0, product(self.parts[a], self.parts[b])))
            for (a, x), (b, y) in new:
                issued.append((q, 1, ring_product(self.parts[a], x, self.parts[b], y)))
        counts = {}
        print("compatible witnesses", len(issued), flush=True)
        keys = MetricKeys().keys([s for _, _, s in issued], workers=grant(), counts=counts) if issued else []
        matches = np.zeros((len(answers), 2), bool)
        truth = answers["truth_key"].to_numpy().astype("S14")
        for (q, route, _), key in zip(issued, keys, strict=True):
            if key and key == truth[q]:
                matches[q, route] = True
        return np.asarray(observations, dtype=np.int64).T, matches.T, counts


def summary(stats, matches, selected):
    known, cyclic, bridge, ring, old_mass, new_mass = stats[:, selected]
    old, new = matches[:, selected]
    return {
        "n": len(old),
        "known": int(known.sum()),
        "cyclic": int(cyclic.sum()),
        "bridge_skeleton": int((bridge > 0).sum()),
        "ring_skeleton": int((ring > 0).sum()),
        "bridge_mass": int((old_mass > 0).sum()),
        "ring_mass": int((new_mass > 0).sum()),
        "bridge_exact": int(old.sum()),
        "ring_exact": int(new.sum()),
        "union_exact": int((old | new).sum()),
        "added_exact": int((new & ~old).sum()),
        "added_outside_bridge_skeleton": int((new & (bridge == 0)).sum()),
        "ring_witnesses": int(new_mass.sum()),
    }


def compact():
    scope = usage.Scope()
    require(sha(FIT / "owners.parquet") == OWNER_SHA and sha(FIT / "scans.parquet") == SCAN_SHA, "fit drift")
    fit = pl.read_parquet(FIT / "owners.parquet")
    scans = pl.read_parquet(FIT / "scans.parquet")
    require(owner_index(scans)[0].equals(fit["molecule_id"]), "owner order")
    require(fit["truth_key"].n_unique() == len(fit) == 4492, "owner aliases")
    indices = np.arange(3, len(fit), 8)
    grouped = scans.partition_by("molecule_id", maintain_order=True)
    bound = RingBound(load_index(BASE, INDEX_SHA))
    stats, matches, counts = bound.audit(indices, fit[indices], [grouped[i] for i in indices])
    report = {
        "compact": summary(stats, matches, slice(None)),
        "usage": scope.report(),
        "process": usage.process(),
        "counts": counts,
        "owner_sha": OWNER_SHA,
        "index_sha": INDEX_SHA,
        "script": sha(Path(__file__)),
    }
    DEST.mkdir(exist_ok=True)
    require(not (DEST / "compact.json").exists(), "fresh output required")
    receipt.write(DEST / "compact.json", report)
    print(report)


if __name__ == "__main__":
    compact()
