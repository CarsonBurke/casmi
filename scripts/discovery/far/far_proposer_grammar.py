"""Measured-owner grammar. Its only external chemistry input is a graph lookup by exact spelling.

A fragment is an entire donor minus a single H, or one connected side of a
single bridge. It keeps the H counts, charge and bond orders of its drawing
and has exactly one free attachment. Certificates are canonical, reversible
binary graphs. A second, rooted heavy certificate is used by the judge only.
"""

from __future__ import annotations

from collections import Counter
from itertools import chain
from pathlib import Path

import numpy as np
import polars as pl
from numba import njit

from casmi import receipt, usage
from casmi.chem import ELEMENT_MASSES, ELEMENTS
from casmi.structure.certify import certificate, csr_of

BASE = Path("data/tmp/discovery_far_proposer_20261211")
FIT = Path("data/tmp/discovery_far_panel_20261211/frozen/fit")
OWNER_SHA = "662dcfa751061f3bbe64f4f47ed46f999bcb988f32759f81ac22a3f883ccf215"
SCAN_SHA = "71227d6769e465fd458be36e83fd7bfa596ec770642c310da97d728b0e9618fd"
SITE = 1 << 16
PAIR = ("parts.parquet", "index.json")
# One bit per ELEMENTS entry. Omit explicit hydrogen atoms, Na and K.
UNSUPPORTED = {ELEMENTS.index(sym) for sym in ("H", "Na", "K")}


def sha(path):
    return receipt.file_digest(path)["sha256"]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def drawings(smiles):
    """No appends or status-dependent fallback. Use only the requested drawings."""
    from casmi.structure.graph import graph_cache

    store = graph_cache()
    refs = dict(store.found(smiles).select("smiles", "row").iter_rows())
    cols = store.columns()
    for name in smiles:
        i = refs.get(name)
        if i is None or cols["status"][i] or "." in name:
            yield None
            continue
        atoms = cols["atom"][slice(*cols["atom_off"][i : i + 2])]
        if UNSUPPORTED.intersection(atoms[:, 0]):
            yield None
            continue
        bonds = slice(*cols["bond_off"][i : i + 2])
        yield (
            atoms.astype(np.int64),
            cols["bond"][bonds].astype(np.int64),
            cols["bond_feat"][bonds].astype(np.int64),
        )


@njit(cache=True)
def _side(root, blocked, off, nbr):
    """Vertices reachable from root after cutting root-blocked. A missing blocked atom denotes a lost H."""
    n = len(off) - 1
    order = np.empty(n, np.int64)
    order[0] = root
    used = np.zeros(n, np.bool_)
    used[root] = True
    if blocked >= 0:
        used[blocked] = True
    i, k = 0, 1
    while i < k:
        a = order[i]
        for e in range(off[a], off[a + 1]):
            b = nbr[e]
            if not used[b]:
                used[b] = True
                order[k] = b
                k += 1
        i += 1
    return order[:k]


@njit(cache=True)
def _part(atoms, ends, kinds, order, h_loss, judge):
    """First vertex always marks the open site. Judge views only connectivity."""
    n = len(order)
    place = np.full(len(atoms), -1, np.int64)
    labels = np.empty(n, np.int64)
    counts = np.zeros(len(ELEMENTS), np.int64)
    charge = 0
    for i, v in enumerate(order):
        element, h, q, arom = atoms[v, 0], atoms[v, 2], atoms[v, 3], atoms[v, 4]
        if i == 0 and h_loss:
            h -= 1
        charge += q
        counts[element] += 1
        counts[1] += h
        place[v] = i
        labels[i] = element | h << 4 | (q + 16) << 8 | arom << 14
    labels[0] |= SITE
    edges = np.empty_like(ends)
    codes = np.empty(len(ends), np.int64)
    k = 0
    for e in range(len(ends)):
        a, b = place[ends[e, 0]], place[ends[e, 1]]
        if a >= 0 and b >= 0:
            edges[k, 0] = a
            edges[k, 1] = b
            codes[k] = kinds[e]
            k += 1
    off, nbr, lab = csr_of(n, edges[:k], codes[:k])
    sk = certificate(labels & (SITE | 15), off, nbr, np.ones(len(nbr), np.int64))
    drawing = np.empty(0, np.int64) if judge or charge else certificate(labels, off, nbr, lab)
    return drawing.astype(np.uint32), sk.astype(np.uint32), counts, charge


def cuts(graph, *, judge=False):
    """Each pair is a cut in the same parent. Enumerate both directions to preserve rooting."""
    atoms, ends, feats = graph
    kinds = feats[:, 0].copy()
    off, nbr, _ = csr_of(len(atoms), ends, kinds)
    require(len(_side(0, -1, off, nbr)) == len(atoms), "disconnected donor")
    require(np.all((atoms[:, 2] >= 0) & (atoms[:, 2] <= 15) & (abs(atoms[:, 3]) < 16)), "atom encoding")
    for (a, b), (kind, _, ring) in zip(ends, feats, strict=True):
        if ring or (not judge and kind != 1):
            continue
        left, right = _side(a, b, off, nbr), _side(b, a, off, nbr)
        require(len(left) + len(right) == len(atoms), "invalid cut")
        yield (
            (_part(atoms, ends, kinds, left, False, judge), atoms[b, 0]),
            (_part(atoms, ends, kinds, right, False, judge), atoms[a, 0]),
        )
    if not judge:
        for site in np.flatnonzero(atoms[:, 2]):
            whole = _side(site, -1, off, nbr)
            yield ((_part(atoms, ends, kinds, whole, True, False), 1),)


def index(graphs):
    """Deduplicate *rooted* drawings. Count distinct owner support and historical neighbour elements."""
    acc = {}
    summary = Counter()
    for owner, graph in enumerate(graphs):
        if graph is None:
            summary["unknown"] += 1
            continue
        summary["used"] += 1
        for (drawing, sk, counts, charge), element in chain.from_iterable(cuts(graph)):
            if charge:
                summary["charged_parts"] += 1
                continue
            require(len(sk) and len(drawing), "uncertified side")
            summary["occurrences"] += 1
            key = drawing.tobytes()
            if key not in acc:
                site = int(drawing[1 : 1 + drawing[0]].max() & 15)
                acc[key] = [sk.tobytes(), counts @ ELEMENT_MASSES, site, 0, []]
            part = acc[key]
            part[3] |= 1 << int(element)
            if not part[4] or part[4][-1] != owner:
                part[4].append(owner)
    table = pl.DataFrame(
        [(key, *row) for key, row in acc.items()],
        schema={
            "drawing": pl.Binary,
            "skeleton": pl.Binary,
            "mass": pl.Float64,
            "atom": pl.Int32,
            "partners": pl.Int32,
            "owners": pl.List(pl.Int32),
        },
        orient="row",
    ).sort("mass", "drawing")
    summary.update(parts=len(table), skeletons=table["skeleton"].n_unique(), masses=table["mass"].n_unique())
    return table, dict(summary)


def load_index(root, digest):
    import json

    path, proof = (root / name for name in PAIR)
    require(sha(proof) == digest, "index receipt")
    meta = json.loads(proof.read_bytes())
    require(meta["owners"] == OWNER_SHA and meta["parts"] == sha(path), "index provenance")
    require(meta["builder"] == sha(Path(__file__)), "changed index implementation")
    return pl.read_parquet(path)


def build():
    scope = usage.Scope()
    path, proof = (BASE / name for name in PAIR)
    require(not proof.exists() and not path.exists(), "new output required")
    src = FIT / "owners.parquet"
    require(sha(src) == OWNER_SHA, "unknown training projection")
    owners = pl.read_parquet(src, columns=["molecule_id", "smiles"])
    require(owners["molecule_id"].n_unique() == len(owners) == 4492, "owner count")
    table, counts = index(drawings(owners["smiles"]))
    BASE.mkdir(parents=True, exist_ok=True)
    table.write_parquet(path, compression="zstd")
    report = {
        "owners": OWNER_SHA,
        "parts": sha(path),
        "builder": sha(Path(__file__)),
        "counts": counts,
        "usage": scope.report(),
        "process": usage.process(),
        "source": receipt.source_digests(),
    }
    receipt.write(proof, report)
    print(counts, report["usage"], report["process"], sha(proof))


if __name__ == "__main__":
    build()
