"""Extend the compact role dictionary with reversible hydrogen and attachment exchanges."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
from numba import njit

from casmi import receipt, usage
from casmi.structure.certify import certificate, csr_of
from scripts.discovery.cross_source_grammar import ROOT
from scripts.discovery.far_proposer import INDEX_SHA, decode
from scripts.discovery.far_proposer_contacts import subset
from scripts.discovery.far_proposer_grammar import BASE, SITE, load_index, require, sha

MIX = ROOT / "mixed"
DIRECT = 1
SHIFT = 2


@njit(cache=True)
def capped_key(root, labels, ends, kinds):
    saturated = labels.copy()
    saturated[root] += 16  # restore one H
    off, nbr, bond = csr_of(len(saturated), ends, kinds)
    return certificate(saturated, off, nbr, bond).astype(np.uint32)


@njit(cache=True)
def moved(root, labels, ends, kinds):
    """One representative per capped graph. Each side retains exactly the original elemental composition."""
    capped = labels.copy()
    capped[root] += 16
    off, nbr, bond = csr_of(len(capped), ends, kinds)
    single = np.ones_like(bond)
    products = []
    for site, v in enumerate(capped):
        element = v & 15
        if element not in (2, 3) or ((v >> 8) & 63) != 16 or not ((v >> 4) & 15):
            continue
        capped[site] += SITE - 16
        drawing = certificate(capped, off, nbr, bond).astype(np.uint32)
        skeleton = certificate(capped & (SITE | 15), off, nbr, single).astype(np.uint32)
        products.append((drawing, skeleton, element))
        capped[site] -= SITE - 16
    return products


def expand(measured):
    """Deduplicate capped graphs before re-rooting. Preserve the reason for each owner incidence."""
    caps = {}
    fragments = {}
    for key, sk, mass, site, owners in measured.select(
        "drawing", "skeleton", "mass", "atom", "owners"
    ).iter_rows():
        graph = decode(key)
        cap = capped_key(*graph).tobytes()
        require(cap, "uncertified parent")
        row = caps.setdefault(cap, [key, mass, set()])
        require(row[1] == mass, "cap mass changed")
        row[2].update(owners)
        fragments[key] = (sk, mass, site, dict.fromkeys(owners, DIRECT))
    n_parents = len(caps)
    while caps:
        _, (key, mass, owners) = caps.popitem()
        for drawing, signature, atom in moved(*decode(key)):
            require(len(drawing) and len(signature), "unsupported reroot")
            sk = signature.tobytes()
            row = fragments.setdefault(drawing.tobytes(), (sk, mass, atom, {}))
            require(row[:3] == (sk, mass, atom), "mismatched skeleton")
            support = row[3]
            for i in owners:
                support[i] = support.get(i, 0) | SHIFT
    records = []
    while fragments:
        key, (sk, mass, atom, support) = fragments.popitem()
        owners = sorted(support)
        values = [support[i] for i in owners]
        records.append((key, sk, mass, atom, int(np.bitwise_or.reduce(values)), owners, values))
    schema = dict(measured.schema)
    schema["bits"] = pl.List(pl.Int32)
    table = pl.DataFrame(records, schema=schema, orient="row").sort("mass", "drawing")
    flags = table["bits"].explode(empty_as_null=False).to_numpy()
    return table.drop("bits"), flags, n_parents


def main():
    scope = usage.Scope()
    require(not MIX.exists(), "new output needed")
    measured = load_index(BASE, INDEX_SHA)
    table, flags, parents = expand(measured)
    require(subset(table, flags, np.ones(4492, bool)).equals(table), "identity projection drift")
    sites = table.filter((pl.col("partners") & DIRECT) == DIRECT)
    require(sites["drawing"].equals(measured["drawing"]), "source side drift")
    MIX.mkdir()
    table.write_parquet(MIX / "expanded.parquet")
    np.save(MIX / "roles.npy", flags)
    report = {
        "base": INDEX_SHA,
        "builder": sha(Path(__file__)),
        "products": sha(MIX / "expanded.parquet"),
        "roles": sha(MIX / "roles.npy"),
        "parents": parents,
        "rows": len(table),
        "incidences": len(flags),
        "source_sites": len(sites),
        "process": usage.process(),
        "usage": scope.report(),
    }
    receipt.write(MIX / "index.json", report)
    print(sha(MIX / "index.json"), report)


if __name__ == "__main__":
    main()
