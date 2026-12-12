"""Score one generated terminal joined to one permitted measured side, with or without site exchange."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import polars as pl
from numba import njit

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from scripts.discovery.cross_source_search import (
    H,
    Policy,
    checked_tables,
    endpoint,
    internal_evidence,
    ion_axis,
    mass_matches,
)
from scripts.discovery.far_proposer import (
    centroids,
    decode,
    donor_cosines,
    identity,
    owner_index,
    product,
    spelling,
)
from scripts.discovery.far_proposer_grammar import require

OBSERVED = 1


@njit(cache=True)
def affinity(
    codes,
    centres,
    x,
    y,
    primitive,
    mass,
    atom,
    observed,
    direct,
    n_acid,
    internal,
    penalty,
    donor,
    prior,
    oxygen,
):
    """A genuinely new endpoint is required per route. The judge checks alternate bridges separately."""
    k = 0
    score = np.empty(len(codes))
    route = np.empty(len(codes), np.int64)
    for z in codes:
        i, j = divmod(z, len(primitive))
        if (observed[j] and direct[i]) or (atom[i] not in (2, 3) if j < n_acid else atom[i] not in (0, 4, 5)):
            continue
        total = mass[i] + primitive[j]
        error = 1e20
        for centre in centres:
            error = min(error, abs(total - centre) / max(0.005, centre * 15e-6))
        acid_side = j < n_acid
        a, b = (primitive[j], mass[i]) if acid_side else (mass[i], primitive[j])
        evidence = endpoint(x, y, a - H, True) + endpoint(x, y, b + H, False)
        acceptor_oxygen = (atom[i] == 3) if acid_side else oxygen[j]
        analog = np.sqrt(mass[i] / total) * donor[i]
        score[k] = (
            evidence
            + internal[j]
            + 5 * analog
            + prior[i]
            - penalty[j]
            - 0.55 * acceptor_oxygen
            - 3 * error**2
        )
        route[k] = z
        k += 1
    return score[:k], route[:k]


class Mixed:
    def __init__(self, tables, sites, measured):
        self.policy = Policy(tables, sites)
        self.primitives = self.policy.left + self.policy.right
        self.primitive = np.r_[self.policy.acid, self.policy.base]
        self.penalty = np.r_[tables[0]["cost"].to_numpy(), tables[1]["cost"].to_numpy()]
        self.oxygen = np.r_[tables[0]["element"].to_numpy(), tables[1]["element"].to_numpy()] == 3
        self.drawing = measured["drawing"].to_list()
        self.mass = measured["mass"].to_numpy()
        self.order = np.arange(len(measured))
        self.atom = measured["atom"].to_numpy()
        self.direct = (measured["partners"].to_numpy() & OBSERVED) != 0
        seen = set(measured["drawing"].filter(pl.Series(self.direct)))
        self.observed = np.array([k in seen for k in self.primitives])
        count = measured["owners"].list.len().to_numpy()
        self.owners = measured["owners"].explode(empty_as_null=False).to_numpy()
        self.off = np.cumsum(count, dtype=np.int64) - count
        self.prior = 0.35 * np.minimum(5.0, np.log(count.astype(float))) - 0.9 * (~self.direct)
        require(len(measured) * len(self.primitive) < 2**31, "mixed route overflow")

    def propose(self, scans, sim):
        centres = centroids(scans)
        ids = mass_matches(self.mass, self.order, self.primitive, centres)
        donor = np.maximum.reduceat(sim[self.owners], self.off)
        x, y = ion_axis(scans)
        internal = np.concatenate(
            [internal_evidence(grid, x, y, w, loc, off) for grid, w, loc, off in self.policy.sites]
        )
        scores, routes = affinity(
            ids,
            centres,
            x,
            y,
            self.primitive,
            self.mass,
            self.atom,
            self.observed,
            self.direct,
            len(self.policy.acid),
            internal,
            self.penalty,
            donor,
            self.prior,
            self.oxygen,
        )
        require(np.isfinite(scores).all(), "invalid mixed scores")
        full, direct = {}, {}
        for idx in np.lexsort((routes, -scores)):
            i, j = divmod(int(routes[idx]), len(self.primitive))
            if len(full) == 25 and not self.direct[i]:
                continue
            a, b = self.drawing[i], self.primitives[j]
            graph = identity(a, b)
            if len(full) < 25:
                full.setdefault(graph, product(a, b))
            if self.direct[i]:
                direct.setdefault(graph, product(a, b))
            if len(direct) == 25:
                break
        return list(full.values()), list(direct.values()), len(routes)


def one(root, tables, sites):
    files = {"test.arrow", "parts.arrow", "measured.npz"}
    require(
        {p.name for p in root.iterdir()} == files and all(not (root / f).is_symlink() for f in files),
        "foreign input",
    )
    raw = pl.read_ipc(root / "test.arrow")
    owners, _ = owner_index(raw)
    bank = donor_cosines(raw, root / "measured.npz")
    table = pl.read_ipc(root / "parts.arrow")
    require(table.columns == ["drawing", "mass", "atom", "partners", "owners"], "wrong measured table")
    spec = Mixed(tables, sites, table)
    require(spec.owners.min() >= 0 and spec.owners.max() < bank.shape[1], "invalid donor")
    offers = [
        spec.propose(scans, s)
        for scans, s in zip(raw.partition_by("molecule_id", maintain_order=True), bank, strict=True)
    ]
    answer = pl.DataFrame(
        {
            "molecule_id": owners,
            "smiles": [a[0] for a in offers],
            "direct": [a[1] for a in offers],
            "routes": [a[2] for a in offers],
        },
        schema={
            "molecule_id": pl.String,
            "smiles": pl.List(pl.String),
            "direct": pl.List(pl.String),
            "routes": pl.Int64,
        },
    )
    answer.write_ipc(root / "offers.arrow")


if __name__ == "__main__":
    units, index = checked_tables(Path("chemistry"))
    for line in sys.stdin:
        require(line.strip() == "issue", "bad request")
        one(Path("batch"), units, index)
        spelling.cache_clear()
        decode.cache_clear()
        print("done", flush=True)
