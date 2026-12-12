"""Derive attachment-ready units from elementary valence and substitution rules.

No input molecules. Only generated parent spellings are looked up in the shared
drawn graph cache. There is no query, reference library or database lookup.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from pathlib import Path

import polars as pl

from casmi import receipt, usage
from casmi.chem import ELEMENT_MASSES
from casmi.compile_cache import grant
from casmi.structure.certify import csr_of
from casmi.structure.graph import graph_cache
from scripts.discovery.far_proposer_grammar import _part, _side, drawings, require, sha

ROOT = Path("data/tmp/discovery_cross_source_20261211")
INDEX = ROOT / "primitives"
TABLES = ("acid.parquet", "base.parquet", "link.parquet")


@dataclass(frozen=True)
class Unit:
    role: str
    kind: str
    parent: str
    cost: float


def aliphatic(n, doubles=(), branches=None):
    """Tail of an n-carbon acid. Positions are numbered from the carboxyl carbon."""
    branches = branches or {}
    return "".join("C" + branches.get(i, "") + ("=" if i in doubles else "") for i in range(2, n + 1))


def lipids():
    """Constitutional changes span terminal groups, chain length, branches, oxidation and alkene positions."""
    for n in range(1, 31):
        prior = (0 if n in {2, 4, 6, 8, 10, 12, 14, 16, 18} else 0.4) + 0.5 * (n > 24)
        yield Unit("acid", "chain", "O=C(O)" + aliphatic(n), prior)
        if n < 2:
            continue
        for site in range(2, n + 1):
            cost = (0.55 if site in (2, 3, n) else 1.7) + prior
            yield Unit("acid", "hydroxy", "O=C(O)" + aliphatic(n, branches={site: "(O)"}), cost)
            if site in (2, 3, n - 1):
                yield Unit("acid", "oxo", "O=C(O)" + aliphatic(n, branches={site: "(=O)"}), cost + 0.4)
        if n > 2:
            for pos in sorted({2, max(2, n - 2), n - 1}):
                yield Unit("acid", "branched", "O=C(O)" + aliphatic(n, branches={pos: "(C)"}), prior + 0.7)
        for first in range(2, n):
            for degree in range(1, 7):
                sites = tuple(range(first, first + 3 * degree, 3))
                if sites[-1] >= n:
                    break
                omega = n - sites[-1]
                if degree > 1 and omega not in (3, 6, 9):
                    continue
                typical = (n, sites) in {
                    (16, (9,)),
                    (18, (9,)),
                    (18, (9, 12)),
                    (18, (9, 12, 15)),
                    (20, (5, 8, 11, 14)),
                    (20, (5, 8, 11, 14, 17)),
                    (22, (4, 7, 10, 13, 16, 19)),
                }
                cost = prior + (0.1 if typical else 0.7 if first in (2, 9) or omega in (3, 6, 9) else 1.6)
                yield Unit("acid", "unsaturated", "O=C(O)" + aliphatic(n, sites), cost)
                if first > 3:
                    yield Unit(
                        "acid", "hydroxy_alkene", "O=C(O)" + aliphatic(n, sites, {3: "(O)"}), cost + 0.8
                    )
                if first > 2 and (typical or omega in (3, 6, 9)):
                    yield Unit("base", "alkenylamine", "N" + aliphatic(n, sites), cost + 0.8)
        tail = "C" * n
        for root, kind, offset in [("N", "alkylamine", 0.45), ("O", "alcohol", 0.8)]:
            yield Unit("base", kind, root + tail, prior + offset)
        if n <= 12:
            for site in sorted({2, 3, n}):
                for branch in ("(C)", "(O)", "(N)"):
                    if site <= n:
                        head = aliphatic(n + 1, branches={site: branch})
                        yield Unit("base", "branched_amine", "N" + head, 1.2)
            yield Unit("base", "secondary", "N(C)" + tail, 0.95)
            for head, suffix in product(("N", "N(C)", "O"), ("N", "O", "C(=O)O", "S(=O)(=O)O", "P(=O)(O)O")):
                yield Unit("base", "polar", head + tail + suffix, 0.35 if n <= 3 and head == "N" else 1.45)
            yield Unit(
                "acid", "diacid", "O=C(O)" + ("C" * (n - 2)) + "C(=O)O", 0.8 if n in (3, 4, 5) else 1.2
            )
    yield Unit("base", "alkylamine", "NC", 0.15)
    yield Unit("base", "alcohol", "OC", 0.2)


def residues():
    """Side-chain algebra shared by carboxylic, amino, alcohol and internal residues."""
    chains = (
        "",
        "C",
        "CC",
        "C(C)C",
        "CC(C)C",
        "C(C)CC",
        "CO",
        "C(O)C",
        "CS",
        "CCSC",
        "CC(=O)O",
        "CCC(=O)O",
        "CC(=O)N",
        "CCC(=O)N",
        "CCCCN",
        "CCCNC(=N)N",
        "Cc1ccccc1",
        "Cc1ccc(O)cc1",
        "Cc1c[nH]c2ccccc12",
        "Cc1cnc[nH]1",
        "CCC",
        "CCCC",
        "CCO",
        "CCS",
        "CCCN",
        "C(O)c1ccccc1",
        "Cc1ccc(O)c(O)c1",
    )
    for i, side in enumerate(chains):
        cost = 0.15 if i < 20 else 0.9
        radical = f"C({side})" if side else "C"
        for root, offset in (("N", 0.0), ("O", 0.8)):
            unit = root + radical + "C(=O)"
            yield Unit("link", "residue", unit + "O", cost + offset)
            yield Unit("acid", "residue", "O=C(O)" + radical + root, cost + offset + 0.3)
            for cap, weight in (("O", 0.0), ("N", 0.9), ("OC", 1.1)):
                yield Unit("base", "residue", unit + cap, cost + offset + weight)
        yield Unit("base", "decarboxylated", "NC" + side, cost + 0.15)
        yield Unit("base", "amino_alcohol", "N" + radical + "CO", cost + 0.65)
        yield Unit("base", "secondary", "N(C)" + radical + "C(=O)O", cost + 0.85)
    for parent in ("N1CCCC1C(=O)O", "N1CC(O)CC1C(=O)O", "N1CCCCC1C(=O)O", "NCCC(=O)O"):
        yield Unit("base", "residue", parent, 0.35)
        yield Unit("link", "residue", parent, 0.55)
    for liquid in (
        "N",
        "NN",
        "NC(=N)N",
        "NC(=O)N",
        "NCCNC(=N)N",
        "NCCCCNC(=N)N",
        "NCCN(C)C",
        "N(CC)CC",
        "NCCS(=O)(=O)O",
        "NCCOP(=O)(O)O",
        "NCC(=O)N",
        "NCC(=O)NCC(=O)O",
        "NCCCNCCCCN",
        "NCCCCNCCCN",
        "N1CCCCC1",
        "N1CCCC1",
        "N1CCOCC1",
        "N1CCNCC1",
        "N(C)C",
        "NCCO",
        "OCCN",
        "OCC(O)CO",
        "OCC(=O)C",
        "OC(CO)CO",
        "OC(C[N+](C)(C)C)CC(=O)[O-]",
        "OCCOP(=O)(O)O",
        "OCC(O)COP(=O)(O)O",
        "OCC(O)COP(=O)([O-])OCC[N+](C)(C)C",
    ):
        yield Unit("base", "polar", liquid, 0.55)


def aromatic():
    """Vary substitution sites, linker oxidation and linkage length independently."""
    species = [
        ("c1ccccc1", 0.0),
        ("c1ccncc1", 0.8),
        ("c1cccnc1", 0.8),
        ("c1ccccn1", 0.8),
        ("c1cnc[nH]1", 0.5),
        ("c1c[nH]c2ccccc12", 0.25),
        ("c1c[nH]c2ccc(O)cc12", 0.5),
        ("c1ccc2ccccc2c1", 0.9),
        ("c1ccco1", 0.8),
        ("c1cccs1", 0.8),
        ("c1ccc2c(c1)OCO2", 0.9),
    ]
    for pos in ((2,), (3,), (4,), (2, 4), (2, 5), (3, 4), (3, 5), (3, 4, 5)):
        for groups in product(("O", "OC"), repeat=len(pos)):
            sub = dict(zip(pos, groups, strict=True))
            ring = "c1" + "".join("c" + (f"({sub[k]})" if k in sub else "") for k in range(2, 7)) + "1"
            species.append((ring, 0.3 if pos in ((4,), (3, 4), (3, 4, 5)) else 0.85))
    for ring, cost in species:
        for connector in ("", "C", "CC", "C=C", "C(O)", "C(O)C", "C(=O)C"):
            yield Unit(
                "acid",
                "aryl",
                "O=C(O)" + connector + ring,
                cost + (0.2 if connector in ("", "C", "C=C") else 0.7),
            )
        for head in ("N", "NC", "NCC", "NCCC", "NCC(O)", "N(C)CC", "N(C)CC(O)", "O", "OC", "OCC"):
            yield Unit("base", "aryl", head + ring, cost + (0.1 if head == "NCC" else 0.8))


def ring_units():
    """Fused sterane C1..C17 numbering, side-chain homologation and oxygenation choices."""
    for length in (1, 2, 3):
        for states in product(("", "(O)", "(=O)"), repeat=4):
            o3, o6, o7, o12 = states
            if sum(bool(x) for x in states) > 3 and length != 2:
                continue
            tail = "C" * length + "C(C)C1CCC2C3C" + o7 + "C" + o6 + "C4CC" + o3 + "CCC4(C)C3CC" + o12 + "C12C"
            cost = (
                0.2
                + 0.85 * (length != 2)
                + 0.75 * (o3 != "(O)")
                + 0.55 * bool(o6)
                + 0.55 * states.count("(=O)")
            )
            yield Unit("acid", "sterol", "O=C(O)" + tail, cost)
    for terminal in ("CO", "C", "C(=O)O"):
        for group in ("O", "NC(=O)C", "N"):
            yield Unit("sugar", "sugar", f"OC1OC({terminal})C(O)C(O)C1{group}", 0.55 if group == "O" else 1.2)
    for parent in ("OC1OCC(O)C(O)C1O", "OC1OC(CO)C(O)C1O", "OC1OCC(O)C1O"):
        yield Unit("sugar", "sugar", parent, 0.75)
    for parent in (
        "OCC1OC(O)C(O)C(O)C1O",
        "OC1C(O)C(O)C(O)C(O)C1O",
        "OCC(O)C(O)C(O)C(O)CO",
        "N1CCCC1",
        "OCC1OC(O)C(O)C1O",
        "OCC1OCC(O)C1O",
    ):
        yield Unit("base", "polyol", parent, 1.05)


def primitives():
    return [*lipids(), *residues(), *aromatic(), *ring_units()]


def open_unit(spec, graph):
    """Open the marked C-O or terminal X-H bond in the specified drawing."""
    atom, ends, feat = graph
    bond = feat[:, 0].copy()
    off, nbr, _ = csr_of(len(atom), ends, bond)
    if spec.role == "base":
        require(atom[0, 0] in (2, 3) and atom[0, 2] >= 1, "wrong nucleophile")
        root, loss, remove = 0, True, -1
    elif spec.role == "link":
        require(spec.parent.endswith("C(=O)O") and atom[0, 0] in (2, 3) and atom[0, 2] >= 1, "wrong linker")
        root, loss, remove = 0, True, len(atom) - 1
    else:
        root, loss, remove = 1, False, 2 if spec.role == "acid" else 0
        require(atom[root, 0] == 0, "expected carbonyl or glycosyl C")
    if remove >= 0:
        require(atom[remove, 0] == 3 and atom[remove, 2] == atom[remove, 1] == 1, "wrong hydroxyl loss")
    order = _side(root, remove, off, nbr)
    require(len(order) == len(atom) - int(remove >= 0), "unexpected disconnected unit")
    drawing, sk, counts, charge = _part(atom, ends, bond, order, loss, False)
    require(not charge and len(drawing) and len(sk), "unusable open site")
    return (drawing.tobytes(), sk.tobytes(), float(counts @ ELEMENT_MASSES), int(atom[root, 0]))


def catalog(specs, graphs):
    """One best generative cost per rooted drawing, including symmetry-equivalent substitutions."""
    rows = {"acid": {}, "base": {}, "link": {}}
    for spec in specs:
        graph = graphs[spec.parent]
        require(graph is not None, f"failed generated parent {spec.parent}")
        drawing, skeleton, mass, element = open_unit(spec, graph)
        role = "acid" if spec.role == "sugar" else spec.role
        text = spec.parent[:-1] if role == "link" else ""
        record = (spec.cost, spec.kind, drawing, skeleton, mass, element, text)
        if drawing not in rows[role] or record < rows[role][drawing]:
            rows[role][drawing] = record
    schema = {
        "cost": pl.Float64,
        "kind": pl.String,
        "drawing": pl.Binary,
        "skeleton": pl.Binary,
        "mass": pl.Float64,
        "element": pl.Int32,
        "text": pl.String,
    }
    return {
        k: pl.DataFrame(list(g.values()), schema=schema, orient="row").sort("mass", "drawing")
        for k, g in rows.items()
    }


def build():
    scope = usage.Scope()
    require(not INDEX.exists(), "use a clean destination")
    specs = primitives()
    names = pl.Series("smiles", sorted({v.parent for v in specs}))
    store = graph_cache()
    present = len(store.found(names))
    store.rows(names, workers=grant())
    views = dict(zip(names, drawings(names), strict=True))
    tables = catalog(specs, views)
    INDEX.mkdir(parents=True)
    for name, table in tables.items():
        table.write_parquet(INDEX / f"{name}.parquet")
    counts = {k: len(t) for k, t in tables.items()}
    report = {
        "builder": sha(Path(__file__)),
        "tables": {f: sha(INDEX / f) for f in TABLES},
        "counts": counts,
        "primitive_rules": len(specs),
        "parents": len(names),
        "already_cached": present,
        "modules": receipt.source_digests(),
        "process": usage.process(),
        "usage": scope.report(),
    }
    receipt.write(INDEX / "index.json", report)
    print(sha(INDEX / "index.json"), {k: v for k, v in report.items() if k != "modules"})


if __name__ == "__main__":
    build()
