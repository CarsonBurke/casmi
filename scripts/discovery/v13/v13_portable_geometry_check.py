"""Check the staged relative package against signed H1 geometry and direct physical deletion."""

import importlib
import inspect
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
import torch

from casmi import usage

ROOT = Path("data/tmp/discovery_v13_portable_geometry_20261212")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def known():
    from scripts.discovery import atom_literal_council as literal
    from scripts.discovery import atom_three_store as store
    from scripts.discovery import v13_portable_ion as ion
    from scripts.discovery import v13_portable_verify as verify
    from scripts.discovery import writer_balanced as archive
    from scripts.discovery.rotation_grade_issue import read_receipt

    local = literal.issued.inputs
    spec = read_receipt(local.data.ROOT / "inputs.json", local.local.literal.INPUT)
    g = archive.load(local.data.ROOT / "graphs.npz", spec["files"]["graphs"])
    panel = archive.load(local.data.ROOT / "h1.npz", spec["files"]["h1"])
    one = read_receipt(local.local.ROOT / "bridges.json", local.local.BRIDGES)
    two = read_receipt(local.ROOT / "pairs.json", literal.issued.PAIRS)
    a = archive.load(local.local.ROOT / "bridges.npz", one["sha256"])
    b = archive.load(local.ROOT / "pairs.npz", two["sha256"])
    c = store.load("literal", store.PINS["literal"], "cpu")
    base = literal.incumbent("h1")
    qids = [20, 30, 34, 40, 44, 94, 132, 143]
    rows = np.array([np.flatnonzero(base.qid == i).item() for i in qids])
    top = base.top[rows].ravel()
    selected = literal.prefix.literal.slots("h1")["smiles"].gather(top).to_list()
    chosen = panel.index[top]
    live = verify.LIVE / "out/answers.parquet"
    require(verify.digest(live) == verify.EXPECTED[live], "different archive")
    table = pl.read_parquet(live)
    pref = ion.prefix(table, table["score"].to_numpy(), 1)
    require(np.array_equal(pref.qids, qids), "missing live prefix")
    live_names = [pref.smiles[i] for i in pref.positions.ravel()]
    print("identical by position", sum(s == t for s, t in zip(selected, live_names, strict=True)), flush=True)
    return (
        selected + live_names,
        dict(zip(selected, chosen, strict=True)),
        (g, a, b, c._make(v.numpy() for v in c)),
    )


def arrays(result):
    (first, second, _), (upper, g, _) = result.physical
    return (g, *(t._make(v.numpy() for v in t) for t in (first, second, upper)))


def compare(names, expected, ref, result):
    g, a, b, c = ref
    h, x, y, z = arrays(result)
    graph = tuple(getattr(h, k).numpy() for k in ("atom_off", "bond_off", "atom", "bond"))

    def equal(left, right, key):
        require(np.array_equal(left, right), "different " + key)

    checks = extra = ties = products = 0
    for name, d in zip(names, h.index.numpy(), strict=True):
        if name not in expected:
            if d > 0:
                from scripts.discovery import atom_three_verify as check3
                from scripts.discovery import atom_two_oracle as check2

                check2.compare(graph, x, y, d)
                check3.verify(np.array([d], np.int32), graph, z.offsets, z.path, z.mass)
                extra += 1
            continue
        u = expected[name]
        require(d > 0, "unavailable drawing")
        for k in ("atom", "bond"):
            old, new = getattr(g, k + "_off"), getattr(h, k + "_off")
            equal(getattr(g, k)[old[u] : old[u + 1]], getattr(h, k).numpy()[new[d] : new[d + 1]], k)
        equal(a.total[u], x.total[d], "K1 total")
        for r, s, keys in [(a, x, ("u", "v", "mass")), (b, y, ("u", "v", "prefix")), (c, z, ("mass",))]:
            p = slice(r.offsets[u], r.offsets[u + 1])
            q = slice(s.offsets[d], s.offsets[d + 1])
            for k in keys:
                equal(getattr(r, k)[p], getattr(s, k)[q], k)
        equal(b.span[a.offsets[u] : a.offsets[u + 1]], y.span[x.offsets[d] : x.offsets[d + 1]], "span")
        v, n = b.layout[u]
        w, m = y.layout[d]
        equal(b.pairs[v : v + n], y.pairs[w : w + m], "K2 pairs")
        p = slice(c.offsets[u], c.offsets[u + 1])
        q = slice(z.offsets[d], z.offsets[d + 1])
        ties += int(not np.array_equal(c.path[p], z.path[q]))
        equal(
            c.path[p][np.lexsort((c.path[p], c.mass[p]))],
            z.path[q][np.lexsort((z.path[q], z.mass[q]))],
            "K3 paths",
        )
        products += len(z.path[q])
        checks += 1
    print(dict(exact=checks, extra=extra, ties=ties, products=products), flush=True)
    require(checks >= 120 and checks + extra == len(names), "short parity")


def run(tmp):
    from scripts.discovery import v13_portable_geometry as geometry

    package = Path(tmp) / "portable_geometry"
    package.mkdir()
    files = geometry.modules()
    files.update(
        {
            "atom_segment.py": ("import torch\n" + inspect.getsource(geometry.triangle)).encode(),
            "__init__.py": b"",
        }
    )
    for k, src in files.items():
        (package / k).write_bytes(src)
    sys.path.insert(0, tmp)
    stage = importlib.import_module("portable_geometry.geometry")
    print("staged", len(files), sum(map(len, files.values())), usage.process(), flush=True)
    names, expected, ref = known()
    positions = np.arange(len(names), dtype=np.int64).reshape(-1, 15)
    real = stage.build(names, positions, device="cpu")
    compare(names, expected, ref, real)
    require(bool((real.lengths(torch.from_numpy(positions.ravel())) > 0).all()), "unsupported real")
    # Exercise serving without any committed masks, including unsupported and padded inputs.
    stage._cached = lambda *_: None
    cold = stage.build(names, positions, device="cpu")
    compare(names, expected, ref, cold)
    pos = np.full((1, 15), -1, np.int64)
    pos[0, :3] = [0, 1, 0]
    tiny = stage.build(["CCO", "CC.O"], pos, device="cpu")
    expect = np.where(pos.ravel() == 0, 3, 0)
    require(np.array_equal(tiny.lengths(torch.from_numpy(pos.ravel())).numpy(), expect), "invalid sentinel")
    batch, _, _ = tiny.gather(torch.from_numpy(pos.ravel()), 24)
    require(np.array_equal(batch.valid.sum(1).numpy(), expect), "wrong lengths")
    print(usage.process(), flush=True)


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    with usage.Scope() as scope, TemporaryDirectory(dir=ROOT) as tmp:
        run(tmp)
    print(scope.report(), flush=True)
