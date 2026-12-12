"""Project the exact 42050 training slots, reusing both verified FIT dictionaries."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple

import numpy as np

from casmi import usage
from casmi.compile_cache import grant
from scripts.discovery import cluster_held_build as verified
from scripts.discovery import cluster_train_order as io
from scripts.discovery import writer_balanced as archive
from scripts.discovery.refit_model_data import digest, require, sha
from scripts.discovery.rotation_grade_issue import read_receipt


class Schedules(NamedTuple):
    position: np.ndarray
    atom_off: np.ndarray
    order: np.ndarray
    width: np.ndarray


def dictionary(index, positive, held):
    slots = np.r_[positive.position, held.position]
    ids, keep = np.unique(index[slots], return_index=True)
    require(
        ids.min() > 0 and np.count_nonzero(keep < len(positive.position)) == len(positive.position),
        "lost FIT positive drawing",
    )
    start = np.r_[positive.atom_off[:-1], len(positive.order) + held.atom_off]
    order = np.r_[positive.order, held.order]
    offsets, where = verified.base.lookup(start[keep], np.diff(start)[keep])
    widths = np.r_[positive.width, held.width]
    return Schedules(slots[keep], offsets, order[where], widths[keep])


def inputs():
    rivals = verified.rivals
    receipt = read_receipt(rivals.ROOT / "receipt.json", rivals.PIN)
    require(
        receipt["binding"] == verified.prior.binding() and receipt["training_only"], "changed FIT protocol"
    )
    orders = io.cluster_order
    require(
        read_receipt(orders.ROOT / "receipt.json", orders.PIN)["binding"] == verified.base.binding(),
        "changed order protocol",
    )
    prior = read_receipt(io.cluster_held.ROOT / "receipt.json", io.cluster_held.PIN)
    require(
        prior["binding"]
        == dict(
            rivals=rivals.PIN,
            orders=orders.PIN,
            source=digest(verified.__file__),
            audit=digest(verified.audit.__file__),
        )
        and prior["validation_only"],
        "changed validation inputs",
    )
    menu, y = verified.base.source.menus.fit()
    rows = np.flatnonzero(y.train | y.validation)
    slots = rivals.positions(menu, y)
    require(sha(rows) == receipt["owners"] and sha(slots) == receipt["positions"], "wrong rival axis")
    held = io.cluster_held.load()
    selected = y.train[rows]
    require(
        sha(rows[~selected]) == prior["held_rows"]
        and sha(slots[~selected]) == prior["slate"]
        and np.array_equal(held.position, np.sort(slots[~selected].ravel())),
        "different held positions",
    )
    positive = orders.load("fit")
    target = rows * menu.valid.shape[1] + y.target[rows]
    require(
        np.array_equal(positive.position, target) and np.all((slots == target[:, None]).sum(axis=1) == 1),
        "wrong answers",
    )
    slate = slots[selected]
    owners = rows[selected]
    pos = np.sort(slate.ravel()).astype(np.int32)
    require(
        slate.shape == (61952, 15)
        and pos[0] >= 0
        and np.all(np.diff(pos) > 0)
        and np.array_equal(
            pos.reshape(-1, 15) // menu.valid.shape[1], np.broadcast_to(owners[:, None], slate.shape)
        ),
        "invalid TRAIN slots",
    )
    return menu, positive, held, pos, sha(owners), sha(slate)


def run(pool, root, scope):
    menu, positive, held, pos, owners, slate = inputs()
    index, graph = verified.base.source.context(pool, menu)
    old = dictionary(index, positive, held)
    print("prior", len(old.position), usage.process(), flush=True)
    x, stats = verified.extend(pool, old, pos, index, graph)
    require(stats["same_id_slots"] >= 61952, "lost positive positions")
    meta = verified.base.save(root, "train", x)
    tails = dict(
        above_three=x.position[x.width > 3].tolist(),
        largest_atoms=int(np.diff(x.atom_off).max()),
        largest_edges=int(np.diff(x.bond_off).max()),
    )
    print(meta, stats, tails, usage.process(), flush=True)
    archive.publish(
        root / "receipt.json",
        scope,
        schema=1,
        binding=dict(
            orders=io.cluster_order.PIN,
            held=io.cluster_held.PIN,
            rivals=verified.rivals.PIN,
            source=digest(__file__),
            extension=digest(verified.__file__),
        ),
        train_rows=owners,
        slate=slate,
        prior_graphs=len(old.position),
        training_only=True,
        allow_promotion=False,
        allow_evaluation=False,
        **meta,
        **stats,
        **tails,
    )


if __name__ == "__main__":
    with usage.Scope() as scope, ThreadPoolExecutor(max_workers=min(grant(), 4)) as pool:
        io.ROOT.mkdir(exist_ok=True)
        require(not any(io.ROOT.iterdir()), "nonempty train root")
        with TemporaryDirectory(dir=io.ROOT) as tmp:
            root = Path(tmp)
            run(pool, root, scope)
            for name in ("train.bin", "receipt.json"):
                (root / name).rename(io.ROOT / name)
