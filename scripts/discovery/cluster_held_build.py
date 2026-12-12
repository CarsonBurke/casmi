"""Reuse 42074 and project only missing ordered graphs of held FIT rivals."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from casmi import usage
from casmi.compile_cache import grant
from scripts.discovery import cluster_held as held
from scripts.discovery import cluster_order as orders
from scripts.discovery import cluster_order_build as base
from scripts.discovery import cluster_order_check as audit
from scripts.discovery import poly_rivals as rivals
from scripts.discovery import poly_rivals_build as prior
from scripts.discovery import writer_balanced as archive
from scripts.discovery.refit_model_data import digest, require, sha
from scripts.discovery.rotation_grade_issue import read_receipt


def extend(pool, old, pos, index, graph):
    ao, bo, bond = graph
    old_ids = index[old.position]
    ids, restore = np.unique(index[pos], return_inverse=True)
    require(ids.min() > 0 and len(np.unique(old_ids)) == len(old_ids), "invalid prior graph IDs")
    nold = len(old_ids)
    keys = np.r_[old_ids, ids]
    reps = prior.representatives(keys, *graph)[nold:]
    new = np.flatnonzero(reps >= nold)
    new = new[reps[new] == new + nold]
    # Representatives are exact ordered bond streams and local atom counts.
    # Prefer the very same native ID when several prior graphs alias.
    left, matched, legacy = np.intersect1d(ids, old_ids, assume_unique=True, return_indices=True)
    lookup = np.full(len(keys), -1, np.int32)
    lookup[:nold] = np.arange(nold)
    lookup[nold + new] = nold + np.arange(len(new))
    row = lookup[reps][restore]
    require(np.all(row >= 0), "missing representative")
    if len(left):
        direct = np.full(len(ids), -1, np.int32)
        direct[matched] = legacy
        row = np.where(direct[restore] >= 0, direct[restore], row)
    order = old.order
    starts = old.atom_off[:-1]
    widths = old.width
    unresolved = []
    if len(new):
        fresh, stats, _ = base.solve(pool, new, ids[new], graph)
        starts = np.r_[starts, len(order) + fresh.atom_off[:-1]]
        order = np.r_[order, fresh.order]
        widths = np.r_[widths, fresh.width]
        unresolved = np.bincount(stats[stats[:, 0] != stats[:, 4], 0]).tolist()
    g = ids[restore]
    a, atoms = base.lookup(starts[row], ao[g + 1] - ao[g])
    b, edges = base.lookup(bo[g], bo[g + 1] - bo[g])
    words = bond[edges]
    x = orders.Graphs(
        pos,
        a,
        b,
        (words & 255).astype(np.uint8),
        ((words >> 8) & 255).astype(np.uint8),
        order[atoms],
        widths[row],
    )
    cost = audit.replay(x, g, *graph)
    stats = dict(
        native=len(ids),
        added=len(new),
        same_ids=len(matched),
        same_id_slots=int(np.isin(g, left).sum()),
        reused=int((row < nold).sum()),
        new_unresolved=unresolved,
        width=np.bincount(x.width).tolist(),
        max_peak=int(cost[:, 2].max()),
        peak=int(cost[:, 2].sum()),
        volume=int(cost[:, 1].sum()),
    )
    return x, stats


def run(pool, root, scope):
    receipt = read_receipt(rivals.ROOT / "receipt.json", rivals.PIN)
    require(receipt["binding"] == prior.binding() and receipt["training_only"], "changed rivals")
    require(
        read_receipt(orders.ROOT / "receipt.json", orders.PIN)["binding"] == base.binding(), "changed orders"
    )
    menu, y = base.source.menus.fit()
    rows = np.flatnonzero(y.train | y.validation)
    slots = rivals.positions(menu, y)
    require(sha(rows) == receipt["owners"] and sha(slots) == receipt["positions"], "wrong rival axis")
    selected = y.validation[rows]
    positions = slots[selected]
    old = orders.load("fit")
    target = rows * menu.valid.shape[1] + y.target[rows]
    require(
        np.array_equal(old.position, target)
        and positions.shape == (4008, 15)
        and np.all((positions == target[selected, None]).sum(axis=1) == 1),
        "wrong answers",
    )
    pos = np.sort(positions[positions >= 0]).astype(np.int32)
    require(len(pos) == 60120 and np.all(np.diff(pos) > 0), "invalid slots")
    index, graph = base.source.context(pool, menu)
    x, stats = extend(pool, old, pos, index, graph)
    require(stats["same_id_slots"] >= 4008, "lost answers")
    meta = base.save(root, "held", x)
    print(meta, stats, usage.process(), flush=True)
    archive.publish(
        root / "receipt.json",
        scope,
        schema=1,
        binding=dict(
            rivals=rivals.PIN, orders=orders.PIN, source=digest(__file__), audit=digest(audit.__file__)
        ),
        held_rows=sha(rows[selected]),
        slate=sha(positions),
        validation_only=True,
        allow_promotion=False,
        allow_evaluation=False,
        **meta,
        **stats,
    )


if __name__ == "__main__":
    with usage.Scope() as scope, ThreadPoolExecutor(max_workers=min(grant(), 2)) as pool:
        held.ROOT.mkdir(exist_ok=True)
        require(not any(held.ROOT.iterdir()), "nonempty held root")
        with TemporaryDirectory(dir=held.ROOT) as tmp:
            root = Path(tmp)
            run(pool, root, scope)
            for name in ("held.bin", "receipt.json"):
                (root / name).rename(held.ROOT / name)
