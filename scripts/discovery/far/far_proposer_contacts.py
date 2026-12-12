"""Recover owner-level attachment observations needed to delete a donor fully.

The original fragments table stores per-fragment partner element unions.
A projected table cannot retain those union bits from excluded owners.
"""

from __future__ import annotations

from itertools import chain
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.chem import ELEMENT_MASSES
from scripts.discovery.far_proposer import INDEX_SHA
from scripts.discovery.far_proposer_grammar import (
    BASE,
    FIT,
    OWNER_SHA,
    cuts,
    drawings,
    load_index,
    require,
    sha,
)

MASK = BASE / "contacts.npy"
PROOF = BASE / "contacts.json"


def incidences(table):
    n = table["owners"].list.len().to_numpy().astype(np.int64)
    owner = table["owners"].explode(empty_as_null=False).to_numpy()
    return owner, np.repeat(np.arange(len(n)), n)


def contacts(table, graphs):
    """A neutral open side of a neutral donor has a complementary side or H.

    If every possible complement has the same element the incidence is
    determined. Revisit the exact cut only for ambiguous owners.
    """
    owner, part = incidences(table)
    groups = np.argsort(owner, kind="stable")
    off = np.r_[0, np.cumsum(np.bincount(owner))]
    codes = table["drawing"].to_list()
    mass, atoms = (table[k].to_numpy() for k in ("mass", "atom"))
    bits = (1 << atoms).astype(np.int32)
    masks = table["partners"].to_numpy()[part].copy()
    ambiguous = (masks & (masks - 1)) != 0
    direct = 0
    for who, graph in enumerate(graphs):
        require(graph is not None, "missing original graph")
        if who + 1 >= len(off):
            continue
        rows = groups[off[who] : off[who + 1]]
        need = rows[ambiguous[rows]]
        if not len(need):
            continue
        donor = graph[0]
        work = need
        if not donor[:, 3].sum():
            parent_mass = ELEMENT_MASSES[donor[:, 0]].sum() + donor[:, 2].sum() * ELEMENT_MASSES[1]
            sides = part[rows]
            possible = part[need]
            complement = parent_mass - mass[possible]
            match = abs(complement[:, None] - mass[sides]) < 1e-7
            observed = np.bitwise_or.reduce(np.where(match, bits[sides], 0), axis=1)
            observed[abs(complement - ELEMENT_MASSES[1]) < 1e-7] |= 2
            observed &= masks[need]
            unique = (observed != 0) & ((observed & (observed - 1)) == 0)
            masks[need[unique]] = observed[unique]
            work = need[~unique]
        if len(work):
            direct += 1
            slots = {codes[part[i]]: i for i in work}
            masks[work] = 0
            for (drawing, _, _, charge), element in chain.from_iterable(cuts(graph)):
                if not charge and (i := slots.get(drawing.tobytes())) is not None:
                    masks[i] |= 1 << int(element)
    require((masks > 0).all(), "unresolved owner partner")
    start = np.flatnonzero(np.r_[True, np.diff(part) != 0])
    require(
        np.array_equal(np.bitwise_or.reduceat(masks, start), table["partners"].to_numpy()),
        "global partner mismatch",
    )
    return masks, direct


def subset(table, partner, keep):
    """Retain ground graph order. Map old IDs to contiguous positions in the projected reference."""
    who, part = incidences(table)
    require(len(partner) == len(who) and keep.dtype == bool, "invalid role axes")
    which = keep[who]
    require(which.any(), "empty fit")
    rows, start = np.unique(part[which], return_index=True)
    masks = np.bitwise_or.reduceat(partner[which], start)
    ids = (np.cumsum(keep, dtype=np.int32) - 1)[who[which]]
    import pyarrow as pa

    owners = pl.from_arrow(pa.ListArray.from_arrays(np.r_[start, len(ids)].astype(np.int32), pa.array(ids)))
    return table[rows].with_columns(owners.alias("owners"), pl.Series("partners", masks))


def main():
    scope = usage.Scope()
    require(not MASK.exists() and not PROOF.exists(), "new destination required")
    owners = FIT / "owners.parquet"
    require(sha(owners) == OWNER_SHA, "changed training owners")
    table = load_index(BASE, INDEX_SHA)
    mask, direct = contacts(table, drawings(pl.read_parquet(owners, columns=["smiles"])["smiles"]))
    require(subset(table, mask, np.ones(4492, bool)).equals(table), "identity projection drift")
    np.save(MASK, mask)
    report = {
        "index": INDEX_SHA,
        "contacts": sha(MASK),
        "rows": len(mask),
        "checked": direct,
        "source": sha(Path(__file__)),
        "usage": scope.report(),
        "process": usage.process(),
    }
    receipt.write(PROOF, report)
    print(sha(PROOF), report)


if __name__ == "__main__":
    main()
