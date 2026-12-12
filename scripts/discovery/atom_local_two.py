"""Exact cyclic prefixes and DFS intervals on the 41372 H1+NP500 literal dictionary."""

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np

from casmi import usage
from casmi.compile_cache import grant
from scripts.discovery import atom_local_issue as local
from scripts.discovery import atom_segment as segment
from scripts.discovery import atom_two_build as make
from scripts.discovery import atom_two_oracle as oracle
from scripts.discovery.refit_model_data import digest, require
from scripts.discovery.rotation_grade_issue import read_receipt

data = local.data
ROOT = local.ROOT.parent / "discovery_atom_literal_two_20261212"


def binding():
    return dict(
        inputs=local.literal.INPUT,
        bridges=local.BRIDGES,
        adapter=digest(__file__),
        loader=digest(local.__file__),
        literal=digest(local.literal.__file__),
        builder=digest(make.__file__),
        ring=digest(make.cyclic.__file__),
        pair=digest(segment.two.__file__),
    )


def build(scope):
    spec = binding()
    graphs = read_receipt(data.ROOT / "inputs.json", spec["inputs"])
    bridge = read_receipt(local.ROOT / "bridges.json", spec["bridges"])
    require(
        graphs["code"] == digest(data.__file__)
        and graphs["archive"] == data.PREPARED
        and bridge["inputs"] == spec["inputs"]
        and bridge["code"] == digest(local.bridge.__file__)
        and bridge["builder"] == digest(make.build.__file__)
        and not any(d[k] for d in (bridge, graphs) for k in ("allow_evaluation", "allow_promotion")),
        "wrong literal sources",
    )
    g = data.archive.load(data.ROOT / "graphs.npz", graphs["files"]["graphs"])
    a = data.archive.load(local.ROOT / "bridges.npz", bridge["sha256"])
    graph = g.atom_off, g.bond_off, g.atom, g.bond
    first = a.offsets, a.u, a.v
    n = len(a.total)
    require(
        len(g.atom_off) == len(g.bond_off) == len(a.offsets) == n + 1
        and n == 325982
        and g.atom_off[1] == a.offsets[1] == 0
        and len(a.u) == len(a.v) == bridge["bridges"],
        "wrong K1 axis",
    )
    missing = tuple(
        np.empty(shape, dtype) for shape, dtype in [(0, "i4"), ((0, 24), "u1"), (0, "u1"), ((0, 2), "i4")]
    )
    for x in graph + first + missing:
        x.setflags(write=False)
    with ThreadPoolExecutor(max_workers=min(3, grant())) as pool:
        columns, stats = make.generate(pool, graph, first, missing, np.full(n, -1, np.int32))
    b = SimpleNamespace(**columns)
    ids = set(np.linspace(1, n - 1, 32, dtype=int))
    ids.update([np.diff(a.offsets).argmax(), np.diff(b.offsets).argmax(), b.layout[:, 1].argmax()])
    checks = [oracle.compare(graph, a, b, d) for d in sorted(ids)]
    x, y, e = zip(*checks, strict=True)
    stats.update(checked=len(ids), central=sum(x), cyclic=sum(y), max_error=float(max(e)))
    print(stats, flush=True)
    require(spec == binding(), "builder drift")
    ROOT.mkdir(exist_ok=False)
    pin = data.archive.save(ROOT / "pairs.npz", **columns)
    data.archive.publish(
        ROOT / "pairs.json",
        scope,
        sha256=pin,
        binding=spec,
        stats=stats,
        allow_evaluation=False,
        allow_promotion=False,
    )


def axes(pin):
    """Return measurements, menu, segment.Inputs, literal loc, depth by panel.

    loc indexes a padded [owner,slot] matrix in the original archive's row order.
    """
    doc = read_receipt(ROOT / "pairs.json", pin)
    require(
        doc["binding"] == binding() and not doc["allow_evaluation"] and not doc["allow_promotion"],
        "unmatched literal pairs",
    )
    extra = segment.two.TwoTable(**local.load(ROOT / "pairs.npz", doc["sha256"]))
    out = {}
    for role, (x, menu, table, loc, depth) in local.axes().items():
        joined = segment.Inputs(table.table, table.physical, extra)
        require(
            len(x) == len(menu.valid) == len(depth) and (np.diff(x.owner_offsets) > 0).all(),
            "unrepresented owner",
        )
        out[role] = (x, menu, joined, loc, depth)
    return out


if __name__ == "__main__":
    with usage.Scope() as scope:
        build(scope)
