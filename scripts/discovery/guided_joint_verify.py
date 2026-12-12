"""Replay all public and generated physical joins independently of the release builder."""

import numpy as np

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import guided_joint_store as store
from scripts.discovery.refit_model_data import digest, require
from scripts.discovery.rotation_grade_issue import read_receipt

PIN = "1b564d250f2e36e83c4d0b8d2eca37ab50488a30f065b4c784c49bd9a5e8e5d8"


def run(scope):
    b = store.load(PIN)
    donor = store.guided.original
    io = store.guided.io
    graph = donor.geometry.graphs
    d = read_receipt(graph.ROOT / "fit" / "receipt.json", graph.PINS["fit"])
    db = np.memmap(
        checked(graph.ROOT / "fit" / "index", d["files"]["index"]), "<i4", "r", shape=(len(b.owners), 128)
    )

    def idx(source, pin):
        return io.load(source.ROOT / "graphs.npz", source.receipt(pin)["graphs"]).index

    present = np.column_stack((db, idx(donor, store.H), idx(store.guided, store.G))) > 0
    require(np.array_equal(present[:, :128].sum(1), b._count), "incomplete DB")
    n = len(b.owners)
    rows = np.arange(n)
    active = 0
    for k in range(16):
        # Each owner sees all 16 interventions, mixed across the batch.
        deleted = (rows + k) % 16
        v = b.view(deleted)
        require(
            np.array_equal(v.target, b.target(deleted)) and np.array_equal(v.valid, v.position >= 0),
            "wrong labels",
        )
        for start in range(0, n, 4096):
            s = slice(start, start + 4096)
            who, slot = np.nonzero(v.valid[s])
            p = v.position[s][who, slot]
            owner, raw = np.divmod(p, 160)
            omit = deleted[owner] - 1
            require(
                (owner == start + who).all() and present[owner, raw].all() and (raw != omit).all(),
                "hidden/invalid position",
            )
            expected = np.where(
                slot < 128,
                slot + ((omit >= 0) & (slot >= omit)),
                np.where(
                    slot < 136,
                    128 + slot % 8 + 4 * ((omit >= 0) & (omit <= slot % 8 // 4)),
                    144 + slot % 8 + 8 * (omit == 0),
                ),
            )
            require(np.array_equal(raw, expected), "bad physical stride")
            active += len(p)
    require(active == sum(q["slots"] for q in store.receipt(PIN)["counts"]), "wrong total")
    print(active, flush=True)
    io.publish(store.ROOT / "verified.json", scope, release=PIN, program=digest(__file__), active=active)


if __name__ == "__main__":
    with usage.Scope() as scope:
        run(scope)
