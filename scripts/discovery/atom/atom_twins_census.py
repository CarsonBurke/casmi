"""Choose fixed physical switches using training targets only, without a pooled donor table."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from casmi import usage
from casmi.compile_cache import grant
from scripts.discovery import atom_bridge_build as native
from scripts.discovery import atom_menu_inputs as inputs
from scripts.discovery import atom_twins_graph as edits
from scripts.discovery import writer_balanced as archive
from scripts.discovery.refit_model_data import digest, require, sha
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = Path("data/tmp/discovery_atom_twins_20261212")
PIN = native.graphs.PINS["fit"]


def binding():
    return dict(
        menu=inputs.MENU,
        target=inputs.TARGET,
        graph=PIN,
        program=digest(__file__),
        edits=digest(edits.__file__),
        coordinates=digest(edits.tree.__file__),
        width=edits.WIDTH,
    )


def targets(pool):
    menu, y = inputs.fit()
    root = native.graphs.ROOT / "fit"
    doc = read_receipt(root / "receipt.json", PIN)
    require(menu.identity() == doc["menu"], "wrong target identity")
    index = native.read(root, doc, "index", "<i4", (doc["counts"]["index"],)).reshape(menu.valid.shape)
    require(np.array_equal(index > 0, menu.valid), "wrong native menu")
    graph = native.native(pool, root, doc)
    return menu.owners, y, index, graph


def select(pool, y, index, graph, held):
    rows = np.flatnonzero(y.validation if held else y.train)
    ids, restore = np.unique(index[rows, y.target[rows]], return_inverse=True)
    require(len(rows) == (4008 if held else 61952) and ids.min() > 0, "wrong donor partition")
    moves = np.full((len(ids), edits.WIDTH, 5), -1, np.int16)
    keys = np.zeros(moves.shape[:2], np.uint64)

    def task(i):
        edits.select(i, min(i + 512, len(ids)), ids, graph, moves, keys)

    list(pool.map(task, range(0, len(ids), 512)))
    valid = moves[restore, :, 0] >= 0
    n = valid.sum(1)
    keep = n > 0
    rank = moves[restore[keep], 0]
    host = graph[2][graph[0][ids[restore[keep]]] + rank[:, 1]]
    hist = np.bincount(n, minlength=9)
    stats = dict(
        held=held,
        owners=len(rows),
        drawings=len(ids),
        eligible=int(keep.sum()),
        histogram=hist.tolist(),
        positions=int(n.sum()),
        aromatic=int(((host >> 16) & 1).sum()),
        exchange=int((rank[:, 3] >= 0).sum()),
        equivalent_sites=int((rank[:, 4] > 1).sum()),
        orbit_max=int(n.max()),
        distinct_drawings=int((moves[:, :, 0] >= 0).sum()),
    )
    print("selection", stats, usage.process(), flush=True)
    return dict(
        rows=rows.astype(np.int32), ids=ids, restore=restore.astype(np.int32), moves=moves, keys=keys
    ), stats


def run(pool, scope):
    owners, y, index, graph = targets(pool)
    result, stats = select(pool, y, index, graph, False)
    ROOT.mkdir(exist_ok=False)
    pin = archive.save(ROOT / "training.npz", **result)
    archive.publish(
        ROOT / "training.json",
        scope,
        sha256=pin,
        stats=stats,
        binding=binding(),
        owners=sha(owners),
        train=sha(y.train),
        allow_evaluation=False,
        allow_promotion=False,
    )


if __name__ == "__main__":
    with usage.Scope() as scope, ThreadPoolExecutor(max_workers=min(4, grant())) as pool:
        run(pool, scope)
