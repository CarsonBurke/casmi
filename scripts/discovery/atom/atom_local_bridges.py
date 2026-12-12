"""Native lowlinks on the single shared signed H1 and NP500 graph dictionary."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np

from casmi import usage
from casmi.compile_cache import grant
from scripts.discovery import atom_bridge_build as build
from scripts.discovery import atom_literal_issue as literal
from scripts.discovery.refit_model_data import digest, require
from scripts.discovery.rotation_grade_issue import read_receipt

data = literal.data
ROOT = data.ROOT.parent / "discovery_atom_local_20261212"


def generate(scope):
    ROOT.mkdir(exist_ok=True)
    proof = read_receipt(data.ROOT / "inputs.json", literal.INPUT)
    require(
        proof["archive"] == data.PREPARED
        and proof["code"] == digest(data.__file__)
        and not proof["allow_promotion"]
        and not proof["allow_evaluation"],
        "wrong inputs",
    )
    graph = data.archive.load(data.ROOT / "graphs.npz", proof["files"]["graphs"])
    native = graph.atom_off, graph.bond_off, graph.atom, graph.bond
    n = len(graph.atom_off) - 1
    require(n == 325982 and graph.atom_off[1] == graph.bond_off[1] == 0, "wrong graph extent")
    for x in native:
        x.setflags(write=False)
    with ThreadPoolExecutor(max_workers=grant()) as pool:
        result = build.generate(pool, native, build.empty(), np.full(n, -1, np.int32))
    off = result["offsets"]
    require(
        off[1] == off[0] == result["total"][0] == 0
        and off[-1] == len(result["u"])
        and (np.diff(off) >= 0).all()
        and (result["total"][1:] > 0).all(),
        "misaligned offsets",
    )
    worst = 0.0
    for s in range(1, n, 8192):
        e = min(n, s + 8192)
        sl = slice(off[s], off[e])
        ids = np.repeat(np.arange(s, e), np.diff(off[s : e + 1]))
        size = graph.atom_off[ids + 1] - graph.atom_off[ids]
        pairs = result["mass"][sl]
        require(
            (np.maximum(result["u"][sl], result["v"][sl]) < size).all()
            and (result["u"][sl] != result["v"][sl]).all()
            and (pairs > 0).all(),
            "wrong endpoints",
        )
        expected = result["total"][ids].astype(float)
        worst = max(worst, float(np.max(abs(pairs.sum(axis=1, dtype=float) / expected - 1), initial=0.0)))
    require(worst < 2e-7, "mass conservation")
    pin = data.archive.save(ROOT / "bridges.npz", **result)
    data.archive.publish(
        ROOT / "bridges.json",
        scope,
        code=digest(__file__),
        builder=digest(build.__file__),
        inputs=literal.INPUT,
        sha256=pin,
        bridges=int(off[-1]),
        maximum=int(np.diff(off).max()),
        error=worst,
        allow_promotion=False,
        allow_evaluation=False,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        generate(scope)
