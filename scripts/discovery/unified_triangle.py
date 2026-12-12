"""Find a legal atom permutation that reproduces each differing torsion channel."""

import json
from graphlib import CycleError, TopologicalSorter
from itertools import product

import numpy as np

from casmi import cache, usage
from casmi.inverse import invariant_torsion as torsion
from casmi.structure.certify import BOND_LABELS
from casmi.structure.digests import DigestStore
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import unified_grade as grade
from scripts.discovery import unified_parity as parity
from scripts.discovery import unified_writer as issue
from scripts.discovery.frontier_real import require

PARITY = "1bfe3e17a576b2f5b86de730d2b30d14a8e5baf936cf66977c66bcc61beefb6d"


def triangles(edges):
    adjacent = {}
    result = []
    for a, b in edges.tolist():
        first = adjacent.setdefault(a, set())
        last = adjacent.setdefault(b, set())
        result.extend((a, b, c) for c in sorted(first & last))
        first.add(b)
        last.add(a)
    return result


def permutations(n, cycles):
    """Root choices are legal exactly when their lower-index constraints are acyclic."""
    for roots in product(*cycles):
        order = TopologicalSorter()
        for root, loop in zip(roots, cycles, strict=True):
            for atom in loop:
                if atom != root:
                    order.add(atom, root)
        try:
            front = list(order.static_order())
        except CycleError:
            continue
        yield np.array(front + [i for i in range(n) if i not in front], np.int64)


def checked(graph, db_tt, generated_tt):
    atoms, edges, bonds = graph
    ends = np.asarray(edges, dtype=np.int64)
    cycles = triangles(ends)
    if not cycles:
        return 0, False
    v1, v2, test = np.empty((3, 128), np.uint8)
    torsion._row(atoms, ends, bonds, v1, v2)
    require(np.array_equal(v1, db_tt), "changed DB torsion reconstruction")
    for order in permutations(len(atoms), cycles):
        torsion._row(atoms[order], np.argsort(order)[ends], bonds, v1, test)
        require(np.array_equal(test, v2), "non-invariant torsions")
        if np.array_equal(v1, generated_tt):
            return len(cycles), True
    return len(cycles), False


def run():
    root = issue.ROOT
    proof = json.loads(grade.verified(root / "parity.json", PARITY).read_bytes())
    require(
        proof["grade"] == parity.GRADE and proof["code"] == grammar.digest(parity.__file__),
        "wrong comparison",
    )
    header = json.loads(grade.verified(root / "grade.json", parity.GRADE).read_bytes())
    with np.load(grade.verified(root / "decisions.npz", header["decisions"]), allow_pickle=False) as archive:
        audit, outcomes = archive["audit"], grade.credit(archive["counts"])
    menu, prices = issue.issued(header["issue"])
    receipt = issue.p.rotation_grade_issue.read_receipt(root / "menus.json", issue.MENU)
    bits = np.memmap(
        grade.verified(root / "bits.u8", receipt["bits"]),
        mode="r",
        dtype="u1",
        shape=(receipt["unique"], 1152),
    )
    bank, layout = grade.catalogue.open_bank(grade.catalogue.RECEIPT_SHA)
    tape, _, _ = grade.controls(bank, layout)
    ids = np.searchsorted(bank.owners, menu["owners"])
    columns = grammar.model.store_columns()
    store = DigestStore()
    store.check()
    identity = store.identity
    codes = grade.database.digests(menu["exact"])
    lost = (outcomes[:, 0, 1] == 1) & (outcomes[:, 2, 1] == 0)
    comparisons = []
    exposed = []
    for i, j in enumerate(ids):
        if not lost[i] and not audit[i, 2]:
            continue
        db = tape[layout.scores[j] : layout.scores[j + 1]]
        start = bank.rep_start[bank.group[j]]
        sl = slice(*menu["ptr"][i : i + 2])
        slots = menu["slots"][sl]
        repeated, local = parity.contacts(codes[slots], identity[start : start + len(db)], audit[i, 2])
        a = bank.bits[layout.starts[j] + local, 1024:]
        b = bits[slots[repeated], 1024:]
        for k in np.flatnonzero((a != b).any(1)):
            comparisons.append(checked(grammar.graph_arrays(columns, start + local[k]), a[k], b[k]))
        if lost[i]:
            remaining = np.flatnonzero(~repeated)
            ix = remaining[np.argmax(prices[sl][remaining])]
            witness = menu["exact"][slots[ix]]
            edges = witness[witness[0] + 1 : witness[-1]] // BOND_LABELS
            generated = triangles(np.column_stack(divmod(edges, witness[0])))
            indexed = triangles(grammar.graph_arrays(columns, start + np.argmax(db))[1])
            exposed.append((bool(indexed), bool(generated)))
        if i % 128 == 127:
            cache.release_random()
    cache.release_random()
    rings, reproduced = np.asarray(comparisons).T
    require(
        len(comparisons) == proof["matched"] - proof["exact_inputs"] and len(exposed) == 334,
        "wrong comparison rows",
    )
    return dict(
        parity=PARITY,
        code=grammar.digest(__file__),
        adapter=torsion.contract(),
        n=len(comparisons),
        ring_counts=np.bincount(rings).tolist(),
        reproduced=int(reproduced.sum()),
        head_triangle=np.asarray(exposed).sum(0).tolist(),
        both_clear=int((~np.any(exposed, axis=1)).sum()),
        allow_promotion=False,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        report = run()
    report.update(process=usage.process(), scope=scope.report())
    grammar.stamp(issue.ROOT / "triangle.json", report)
    print(report)
