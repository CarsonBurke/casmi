"""Contract all selected guided equations to one graph per physical parent."""

import json
import numpy as np

from casmi import usage
from casmi.eval.transfer import checked
from casmi.inverse import analog_parent_graphs as graphs
from scripts.discovery import guided_fit_nearest as near
from scripts.discovery import observed_sites, observed_writer_control as ctrl
from scripts.discovery.refit_model_data import digest, require

ROOT = near.ROOT
io = near.io
PIN = "f511ee2789e31bd9dc7ba57d904f2c063dc6ab69dd8ea14ef46f185967032cc9"
DEPTH = 2


def nominations():
    doc = json.loads(checked(ROOT / "nearest.json", PIN).read_bytes())
    require(
        doc["program"] == digest(near.__file__) and doc["plan"] == near.PIN and not doc["promotion"],
        "foreign neighbors",
    )
    x = io.load(ROOT / "nearest.npz", doc["payload"])
    axis = near.plan.blind.load(near.plan.PLAN)
    require(np.array_equal(axis.sid[:, :2], x.ref), "wrong leader")
    chosen = x.sid[:, :, 1:, :DEPTH].copy()
    # Rank 1 controls all views except when rank 1 itself is hidden.
    collisions = np.zeros((len(chosen), 16), bool)
    for k in range(1, 16):
        collisions[:, k] = (chosen[:, int(k == 1)] == axis.sid[:, k - 1, None, None]).any((1, 2))
    print("omitted precursor collisions", collisions.sum(), flush=True)
    live = chosen >= 0
    sid, rec = np.unique(chosen[live], return_inverse=True)
    ix = np.full(chosen.shape, -1, np.int32)
    ix[live] = rec
    return dict(
        sid=sid, index=ix, ref=x.ref, similarity=x.sim[:, :, 1:, :DEPTH].copy(), collisions=collisions
    )


def issue(scope):
    data = nominations()
    sid = data["sid"]
    print(len(sid), data["index"].shape, flush=True)
    parts = []
    for sl, t in observed_sites.ordered(ctrl.mount.CATALOGUE / "graph", sid, ctrl.GRAPH):
        require(not t["status"].any(), "refused source")
        parts.append(
            graphs.compact(*(t[name] for name in ("atom_off", "atom", "bond_off", "bond", "bond_feat")))
        )
    for j, name in enumerate(("ao", "atom", "bo", "bond", "kind")):
        if j in (0, 2):
            data[name] = np.r_[0, np.concatenate([np.diff(p[j]) for p in parts]).cumsum()].astype(np.int32)
        else:
            data[name] = np.concatenate([p[j] for p in parts])
    require(
        data["ao"][-1] == len(data["atom"])
        and data["bo"][-1] == len(data["bond"])
        and len(data["ao"]) == len(data["bo"]) == len(sid) + 1,
        "graph dimensions",
    )
    del parts
    payload = io.save(ROOT / "geometry.npz", **data)
    io.publish(
        ROOT / "geometry.json",
        scope,
        program=digest(__file__),
        nominations=PIN,
        depth=DEPTH,
        graph=ctrl.GRAPH,
        decoder=digest(graphs.__file__),
        payload=payload,
        parents=len(sid),
        conflicts=int(data["collisions"].sum()),
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        issue(scope)
