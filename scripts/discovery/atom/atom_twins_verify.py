"""Verify the exact loaded graph/physical axes and full reciprocal rule after layout shuffling."""

import numpy as np
import torch
from numba import njit

from casmi import usage
from scripts.discovery import atom_menu_inputs as inputs
from scripts.discovery import atom_three_verify as check3
from scripts.discovery import atom_twins_graph as edits
from scripts.discovery import atom_twins_store as store
from scripts.discovery import atom_two_oracle as check2
from scripts.discovery import writer_balanced as archive
from scripts.discovery.refit_model_data import require


@njit(cache=True)
def reselect(index, graph):
    ao, bo, a, b = graph
    order = np.empty((8, 5), np.int16)
    keys = np.empty(8, np.uint64)
    seen = np.empty(8, np.uint64)
    complete = 0
    bad = np.zeros(len(ao) - 1, np.int32)
    for ids in index:
        n = 0
        for d in ids:
            if d == 0:
                break
            seen[n] = edits.fingerprint(a[ao[d] : ao[d + 1]], b[bo[d] : bo[d + 1]], True)
            n += 1
        for d in ids[:n]:
            order.fill(-1)
            atom = a[ao[d] : ao[d + 1]].copy()
            bond = b[bo[d] : bo[d + 1]].copy()
            edits.choose(atom, bond, order, keys)
            if (order[:, 0] >= 0).sum() != n:
                bad[d] = 1
                continue
            for i, s, t, j, _ in order[:n]:
                edits.edit(atom, bond, i, s, t, j)
                key = edits.fingerprint(atom, bond, True)
                edits.edit(atom, bond, i, t, s, j)
                if not np.any(seen[:n] == key):
                    bad[d] = 2
            complete += 1
    return complete, bad


def run():
    base, y = inputs.fit()
    owners = base.owners
    del base
    menu, table = store.load(store.PIN, "cpu", True)
    require(np.array_equal(menu.owners, owners), "changed owners")
    active = menu.valid[:, 0]
    require(
        (active & y.train).sum() == 48641 and (active & y.validation).sum() == 3134 and active.sum() == 51775,
        "bad split",
    )
    pos = torch.from_numpy(menu.positions)
    ids = table.table._ids(pos.ravel()).view(pos.shape).numpy()
    lengths = table.lengths(pos.ravel()).view(pos.shape).numpy()
    require(
        np.array_equal(ids > 0, menu.valid) and np.all(~menu.valid | (lengths == lengths[:, :1])),
        "padding mismatch",
    )
    low, (third, g, _) = table.physical
    first, second, _ = low
    graph = tuple(getattr(g, k).numpy() for k in ("atom_off", "bond_off", "atom", "bond"))
    _, blocks = store._manifest(store.PIN)
    offset = 0
    selected = []
    for key, spec in blocks.items():
        block = archive.load(store.ROOT / key / "graph.npz", spec["files"]["graph"])
        require(
            np.array_equal(ids[block.rows], np.where(block.index > 0, block.index + offset, 0)),
            "different addresses",
        )
        selected.extend(ids[block.rows[[0, -1]], :2].ravel())
        selected.extend((offset + 1, offset + spec["stats"]["positions"]))
        offset += spec["stats"]["positions"]
    pick = np.unique(selected)
    check3.verify(pick, graph, third.offsets.numpy(), third.path.numpy(), third.mass.numpy())
    for d in pick:
        check2.compare(
            graph, first._make(t.numpy() for t in first), second._make(t.numpy() for t in second), d
        )
    test = torch.from_numpy(menu.positions[active][::503].ravel())
    batch, raw, _ = table.gather(test, int(lengths.max()))
    require(
        torch.equal(batch.valid.sum(1), table.lengths(test)) and torch.equal(raw, g._ids(test)),
        "batch padding",
    )
    count, bad = reselect(ids[active], graph)
    print("reselected", count, np.bincount(bad), "rows", len(pick), usage.process(), flush=True)
    print("affected", np.flatnonzero(bad)[:40], np.flatnonzero(bad[ids].any(1))[:40], flush=True)
    for tag, group in [("train", y.train), ("held", y.validation)]:
        print(tag, np.sum(group & bad[ids].any(1)), np.sum(group & bad[ids[:, 0]].astype(bool)), flush=True)
    for owner in np.flatnonzero(bad[ids].any(1))[:3]:
        for d in ids[owner]:
            if d == 0:
                continue
            ao, bo, a, b = graph
            atom, bond = a[ao[d] : ao[d + 1]].copy(), b[bo[d] : bo[d + 1]].copy()
            order = np.full((8, 5), -1, np.int16)
            keys = np.zeros(8, np.uint64)
            edits.choose(atom, bond, order, keys)
            print("choice", int(d), bad[d], order[0], sorted(map(int, keys[keys != 0])), flush=True)

    other, small = store.load(store.PIN, "cpu", False)
    require(
        np.array_equal(menu.positions, other.positions) and torch.equal(small.table.index, g.index),
        "changed K2 axis",
    )
    print(usage.process(), flush=True)


if __name__ == "__main__":
    with usage.Scope() as scope:
        run()
    print(scope.report())
