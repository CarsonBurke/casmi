"""Bivalent chemical regions generated independently of any training or query molecule."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.chem import ELEMENT_MASSES
from casmi.compile_cache import grant
from casmi.structure.certify import certificate, csr_of
from casmi.structure.graph import graph_cache
from scripts.discovery.far_proposer_grammar import SITE, drawings, require, sha

ROOT = Path("data/tmp/discovery_complement_20261211")
GRAMMAR = ROOT / "links.parquet"
RECEIPT = ROOT / "grammar.json"
END = SITE << 1


@dataclass(frozen=True)
class Connector:
    text: str
    acid: bool
    cost: float


def patterns():
    """The generated terminal is written first. Methyl groups mark both ends during indexing only."""
    roots = [
        ("N", True, 0.0),
        ("O", True, 0.45),
        ("N(C)", True, 0.6),
        ("S", True, 1.2),
        ("C(=O)", False, 0.0),
        ("C", False, 0.65),
        ("S(=O)(=O)", False, 1.05),
        ("P(=O)(O)", False, 1.15),
    ]
    for first, acid, penalty in roots:
        yield Connector(first, acid, penalty)
        for n in range(1, 6):
            yield Connector(first + "C" * n, acid, penalty + 0.15 * n)
        if penalty > 1:
            for tail in ("O", "N", "CCO", "CCN"):
                yield Connector(first + tail, acid, penalty + 0.4)
            continue
        for n in range(1, 4):
            for position in range(n):
                for branch, price in [
                    ("C", 0.35),
                    ("O", 0.35),
                    ("N", 0.6),
                    ("=O", 0.65),
                    ("C(=O)O", 0.35),
                    ("CO", 0.5),
                    ("C(=O)N", 0.65),
                ]:
                    fragment = "C" * position + "C(" + branch + ")" + "C" * (n - position - 1)
                    yield Connector(first + fragment, acid, penalty + 0.15 * n + price)
        for chain in (
            "CCO",
            "CCN",
            "CCCNC",
            "CCS",
            "CCOC",
            "COC",
            "CNC",
            "C=CC",
            "CC=C",
            "C=C",
            "C(=O)N",
            "C(=O)O",
            "CC(=O)N",
            "CC(=O)O",
            "C(C)C(C)",
            "C(O)C(O)",
        ):
            yield Connector(first + chain, acid, penalty + 1.0)
        if not acid:
            for chain in ("O", "N", "OC", "NC", "OCC", "NCC", "NC(C)", "OC(C)", "OC(=O)", "NC(=O)"):
                yield Connector(first + chain, acid, penalty + 0.5)
        for ring in ("c1ccccc1", "c1cc(ccc1)", "c1ccc(cc1)"):
            for stem in ("", "C", "CC"):
                yield Connector(first + stem + ring, acid, penalty + 1.2 + 0.1 * len(stem))


def port(graph, removed):
    atom, ends, features = graph
    require(tuple(atom[removed, :4]) == (0, 1, 3, 0), "must be methyl-capped")
    (ix,) = np.flatnonzero((ends == removed).any(axis=1))
    require(features[ix, 0] == 1, "aromatic or multiple external bond")
    return int(ends[ix].sum() - removed)


def describe(spec, graph):
    """Oriented graph, rooted heavy certificate, molecular mass and prefix fragment masses."""
    first = port(graph, 0)
    atom, bonds, types = graph
    last = port(graph, len(atom) - 1)
    select = (bonds > 0).all(axis=1) & (bonds < len(atom) - 1).all(axis=1)
    ends = bonds[select] - 1
    kinds = types[select, 0].copy()
    a = atom[1:-1]
    require(len(a) > 0 and not a[:, 3].any(), "unexpected linker charge")
    labels = a[:, 0] | a[:, 2] << 4 | (a[:, 3] + 16) << 8 | a[:, 4] << 14
    labels[first - 1] |= SITE
    labels[last - 1] |= END
    off, nbr, bond = csr_of(len(a), ends, kinds)
    heavy = certificate(labels & (SITE | END | 15), off, nbr, np.ones_like(bond))
    cert = certificate(labels, off, nbr, bond)
    require(len(heavy) and len(cert), "uncertified connector")
    weights = ELEMENT_MASSES[atom[:, 0]] + ELEMENT_MASSES[1] * atom[:, 2]
    positions = []
    for (x, y), (kind, _, ring) in zip(bonds, types, strict=True):
        if kind != 1 or ring or min(x, y) == 0 or max(x, y) == len(atom) - 1:
            continue
        side = {0}
        for _ in range(len(atom)):
            before = len(side)
            for i, j in bonds:
                if i == x and j == y:
                    continue
                if i in side or j in side:
                    side.update((i, j))
            if before == len(side):
                break
        if len(atom) - 1 not in side:
            positions.append(float(weights[sorted(side - {0})].sum()))
    return (
        cert.astype(np.uint32).tobytes(),
        heavy.astype(np.uint32).tobytes(),
        float(weights[1:-1].sum()),
        int(atom[first, 0]),
        int(atom[last, 0]),
        sorted(positions),
    )


def catalog(rules, graphs):
    keep = {}
    for spec in rules:
        graph = graphs["C" + spec.text + "C"]
        require(graph is not None, f"invalid independent rule {spec.text}")
        drawing, skeleton, mass, first, last, prefix = describe(spec, graph)
        role = (spec.acid, drawing)
        row = (spec.cost, spec.text, spec.acid, drawing, skeleton, mass, first, last, prefix)
        if role not in keep or row[:2] < keep[role][:2]:
            keep[role] = row
    schema = {
        "cost": pl.Float64,
        "text": pl.String,
        "acid": pl.Boolean,
        "drawing": pl.Binary,
        "skeleton": pl.Binary,
        "mass": pl.Float64,
        "first": pl.Int32,
        "last": pl.Int32,
        "prefix": pl.List(pl.Float64),
    }
    return pl.DataFrame(list(keep.values()), schema=schema, orient="row").sort("acid", "mass", "drawing")


def build():
    scope = usage.Scope()
    require(not GRAMMAR.exists() and not RECEIPT.exists(), "new output required")
    rules = list(patterns())
    names = pl.Series("smiles", sorted({"C" + s.text + "C" for s in rules}))
    store = graph_cache()
    known = len(store.found(names))
    store.rows(names, workers=grant())
    table = catalog(rules, dict(zip(names, drawings(names), strict=True)))
    ROOT.mkdir(exist_ok=True, parents=True)
    table.write_parquet(GRAMMAR)
    doc = {
        "grammar": sha(GRAMMAR),
        "builder": sha(Path(__file__)),
        "rules": len(rules),
        "parents": len(names),
        "known": known,
        "rows": len(table),
        "acids": int(table["acid"].sum()),
        "process": usage.process(),
        "usage": scope.report(),
    }
    receipt.write(RECEIPT, doc)
    print(sha(RECEIPT), doc)


if __name__ == "__main__":
    build()
