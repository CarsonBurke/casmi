"""Expand each generated constituent into masses of distal sides of internal single bonds."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
from numba import njit

from casmi import receipt, usage
from casmi.chem import ELEMENT_MASSES
from casmi.structure.certify import csr_of
from scripts.discovery.cross_source_grammar import INDEX, ROOT, TABLES
from scripts.discovery.far_proposer import decode
from scripts.discovery.far_proposer_grammar import require, sha

LOCK = "6ae63351149d1b1c11eff972221efb805296967d86c7ebf03b3d97c9ec895dd1"
SITES = ROOT / "sites.npz"


def verify(folder):
    proof = folder / "index.json"
    require(sha(proof) == LOCK, "changed primitive set")
    manifest = json.loads(proof.read_bytes())
    require(
        manifest["builder"] == sha(Path(__file__).with_name("cross_source_grammar.py")), "changed grammar"
    )
    for name in TABLES:
        require(sha(folder / name) == manifest["tables"][name], "changed primitive table")


@njit(cache=True)
def internal(root, label, ends, kinds):
    """Keep only the side beyond an actual bridge. Its mass is independent of the unknown partner."""
    n = len(label)
    off, nbr, bond = csr_of(n, ends, kinds)
    queue = np.empty(n, np.int64)
    seen = np.empty(n, np.bool_)
    out = np.empty((len(kinds), 2))
    k = 0
    for e in range(len(kinds)):
        if kinds[e] != 1:
            continue
        x, y = ends[e]
        seen[:] = False
        seen[root] = True
        queue[0] = root
        size, i = 1, 0
        while i < size:
            u = queue[i]
            i += 1
            for j in range(off[u], off[u + 1]):
                v = nbr[j]
                if seen[v] or (u == x and v == y) or (u == y and v == x):
                    continue
                queue[size] = v
                seen[v] = True
                size += 1
        if size == n:
            continue
        mass = 0.0
        charged = 0
        for u in range(n):
            if not seen[u]:
                mass += ELEMENT_MASSES[label[u] & 15] + ELEMENT_MASSES[1] * ((label[u] >> 4) & 15)
                charged += ((label[u] >> 8) & 63) - 16
        if charged or mass < 25.0:
            continue
        polar = bool((label[x] & 15) or (label[y] & 15))
        for p in (x, y):
            for j in range(off[p], off[p + 1]):
                polar |= bool((label[nbr[j]] & 15) or bond[j] > 1)
        out[k, 0] = mass
        out[k, 1] = 1.0 if polar else 0.4
        k += 1
    return out[:k]


def values(graphs):
    sizes, mass, strength = [], [], []
    for graph in graphs:
        options = {}
        for x, w in internal(*decode(graph)):
            for expected in (x - ELEMENT_MASSES[1], x + ELEMENT_MASSES[1]):
                m = round(float(expected), 7)
                options[m] = max(options.get(m, 0.0), float(w))
        sizes.append(len(options))
        mass.extend(options.keys())
        strength.extend(options.values())
    return np.r_[0, np.cumsum(sizes)].astype(np.int64), np.asarray(mass), np.asarray(strength)


def main():
    scope = usage.Scope()
    verify(INDEX)
    proof = ROOT / "sites.json"
    require(not proof.exists() and not SITES.exists(), "new output required")
    data = {}
    for name, prefix in zip(TABLES[:2], ("acid", "base"), strict=True):
        graph = pl.read_parquet(INDEX / name, columns=["drawing"])["drawing"]
        off, positions, weight = values(graph)
        data.update({prefix + "_offset": off, prefix + "_masses": positions, prefix + "_weight": weight})
    np.savez(SITES, **data)
    report = {
        "primitives": LOCK,
        "source": sha(Path(__file__)),
        "sites": sha(SITES),
        "counts": {k: len(v) for k, v in data.items()},
        "process": usage.process(),
        "usage": scope.report(),
    }
    receipt.write(proof, report)
    print(sha(proof), report)


if __name__ == "__main__":
    main()
