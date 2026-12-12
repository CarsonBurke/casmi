"""Independent held-graph orientation, field, first-neighbor and composition checks."""

from collections import Counter

import numpy as np

from casmi import usage
from scripts.discovery import masked_partners_fit as fit
from scripts.discovery.refit_model_data import require


def audit():
    doc = fit.read_receipt(fit.ROOT / "receipt.json", fit.MASK)
    rows = fit.path_archive.Column(
        "fit", fit.ROOT / "pairs.u8", doc["payload"], "u1", (doc["rows"], 8)
    ).read()[0]
    ao, bo, atoms, bonds = (c.read()[0] for c in fit.build.columns().values())
    chosen = np.flatnonzero((rows[:, 1] != 255) & (rows[:, 7] == 0))
    formula = Counter()
    for draw in chosen:
        atom = atoms[ao[draw] : ao[draw + 1]].tolist()
        edges = bonds[bo[draw] : bo[draw + 1]].tolist()
        i, j, a, b, d, c, code, _ = rows[draw].tolist()
        comp = list(range(len(atom)))
        neighbors = [[] for _ in atom]

        def root(k, comp=comp):
            while comp[k] != k:
                k = comp[k]
            return k

        require(atom[b] == atom[c] and edges[i] >> 16 == edges[j] >> 16 <= 8, "different anchors or bonds")
        for k, w in enumerate(edges):
            u, v, label = w & 255, w >> 8 & 255, w >> 16
            if k in (i, j):
                require({u, v} == ({a, b} if k == i else {c, d}), "different ports")
                continue
            comp[root(u)] = root(v)
            neighbors[u].append((label, atom[v]))
            neighbors[v].append((label, atom[u]))
        require(
            len({root(k) for k in range(len(atom))}) == 3
            and root(b) == root(c)
            and len({root(a), root(b), root(d)}) == 3,
            "not switchable",
        )
        require((sorted(neighbors[b]) == sorted(neighbors[c])) == (code // 8 > 1), "wrong first shell")
        counts = [0] * 17
        for w in atom:
            counts[w & 15] += 1
            counts[1] += w >> 7 & 15
            counts[16] += (w >> 11 & 31) - 16
        formula[tuple(counts)] += 1
    print(
        "verified",
        len(chosen),
        "formulas",
        len(formula),
        "max",
        max(formula.values()),
        "inverse concentration",
        len(chosen) ** 2 / sum(v * v for v in formula.values()),
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        audit()
    print(usage.process(), scope.report())
