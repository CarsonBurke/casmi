"""Direct deletion on every exceptional 41404 drawing."""

import numpy as np

from casmi import usage
from scripts.discovery import atom_local_two_issue as issued
from scripts.discovery.refit_model_data import require
from scripts.discovery.rotation_grade_issue import read_receipt


def audit():
    m = issued.inputs
    proof = read_receipt(m.data.ROOT / "inputs.json", m.local.literal.INPUT)
    first = read_receipt(m.local.ROOT / "bridges.json", m.local.BRIDGES)
    second = read_receipt(m.ROOT / "pairs.json", issued.PAIRS)
    g = m.data.archive.load(m.data.ROOT / "graphs.npz", proof["files"]["graphs"])
    a = m.data.archive.load(m.local.ROOT / "bridges.npz", first["sha256"])
    b = m.data.archive.load(m.ROOT / "pairs.npz", second["sha256"])
    graph = g.atom_off, g.bond_off, g.atom, g.bond
    counts = np.add.reduceat((g.bond >> 16) <= 8, g.bond_off[1:-1])
    override = np.flatnonzero(counts != np.diff(a.offsets)[1:]) + 1
    require(len(override) == 1, "different mismatch count")
    d = override[0]
    words = g.bond[g.bond_off[d] : g.bond_off[d + 1]]
    cuts = slice(a.offsets[d], a.offsets[d + 1])
    observed = set(zip(a.u[cuts], a.v[cuts], strict=True))
    expected = {(w & 255, (w >> 8) & 255) for w in words if (w >> 16) <= 8}
    require(len(expected ^ observed) == 2, "different bond mismatch")
    print(
        "id",
        d,
        "unflagged cyclic",
        expected - observed,
        "flagged bridge",
        observed - expected,
        "deletion",
        m.oracle.compare(graph, a, b, d),
    )
    for panel in m.data.PANELS:
        x = m.data.archive.load(m.data.ROOT / f"{panel}.npz", proof["files"][panel])
        print(panel, np.flatnonzero(x.index == d), x.owner[x.index == d])


if __name__ == "__main__":
    with usage.Scope() as scope:
        audit()
    print(usage.process(), scope.report())
