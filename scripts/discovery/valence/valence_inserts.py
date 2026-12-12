"""Issue exact, keyed interventions on archived W1 and unmasked Duplex top25 lists."""

import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import chem, usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from scripts.discovery import observed_issue_rank as lookup
from scripts.discovery import v13_scalar_s2 as published
from scripts.discovery import valence_global as stage
from scripts.discovery import writer_balanced as io
from scripts.discovery.refit_model_data import digest, require, sha

ROOT = Path("data/tmp/discovery_valence_inserts_20261212")
SOURCES = ("c", "external")
POLICIES = ("double", "ordinal", "protect", "four", "leader")
BASES = ("archive", "catalogue", "joint")


def archive(owners):
    doc = json.loads(checked(published.ROOT / "swaps.json", published.PIN).read_bytes())
    x = io.load(published.ROOT / "swaps.npz", doc["payload"])
    require(np.array_equal(x.owners, owners) and doc["owners"] == sha(owners), "wrong archive order")
    return x.order[published.swap.ALL.index("v13")].astype("S14")


def materialize(db, x, p, sources, generated_only):
    """Keep generated-only proposals in their joint ordinal positions, with holes."""
    orders = []
    for source in sources:
        price = getattr(p, source)
        ix = np.argsort(-price, axis=1, kind="stable")[:, :25]
        orders.append(np.where(np.isfinite(np.take_along_axis(price, ix, axis=1)), ix, -1))
    slots = np.stack(orders)
    owner = np.broadcast_to(np.arange(len(db.owners))[None, :, None], slots.shape)
    keys = np.full(slots.shape, b"", "S14")
    if not generated_only:
        for field, pin in lookup.KEY_TABLES.items():
            checked(lookup.catalogue.ISO / (field + ".npy"), pin)
        live = (slots >= 0) & (slots < 128)
        sid, back = np.unique(db.sid[owner[live], slots[live]], return_inverse=True)
        require((sid >= 0).all(), "invalid catalogue")
        keys[live] = lookup.witnesses(sid)[back.ravel()]
    fresh = slots >= 128
    ids, back = np.unique(x.index[owner[fresh], slots[fresh] - 128], return_inverse=True)
    require((ids > 0).all(), "missing generated address")
    if ids.size:
        smiles = [x.raw[x.off[i] : x.off[i + 1]].tobytes().decode("ascii") for i in ids]
        keys[fresh] = chem.metric_keys(smiles, workers=grant())[back.ravel()]
    return dict(zip(sources, keys, strict=True)), dict(
        active=int(fresh.sum()), distinct=len(ids), blank=int((keys[fresh] == b"").sum())
    )


def insert(incumbent, offers, policy):
    """No transfers of a key in the original paid set, even when a prior insert displaced it."""
    rules = dict(double=(2, 1, 25), ordinal=(1, 1, 25), protect=(1, 2, 25), four=(4, 1, 25), leader=(1, 2, 1))
    scale, floor, limit = rules[policy]
    n, width = incumbent.shape
    out = incumbent.copy()
    occupied = np.zeros(n, dtype=np.int32)
    for j in range(min(limit, width // scale)):
        key = offers[:, j]
        pos = np.maximum(occupied, max(floor, scale * (j + 1)) - 1)
        fresh = (
            (key != b"") & (pos < width) & (incumbent != key[:, None]).all(1) & (out != key[:, None]).all(1)
        )
        rows = np.flatnonzero(fresh)
        if len(rows):
            ix = np.minimum(pos[rows], (out[rows] != b"").sum(1))
            col = np.arange(width)
            out[rows] = np.take_along_axis(out[rows], col - (col > ix[:, None]), axis=1)
            out[rows, ix] = key[rows]
            occupied[rows] = ix + 1
    return out


def run(role):
    db, x, p = stage.exposure("balanced", role)
    offers, details = materialize(db, x, p, SOURCES, True)
    if role == "history":
        bases = dict(archive=archive(db.owners))
    else:
        other, y, z = stage.exposure("duplex", role)
        require(np.array_equal(other.owners, db.owners), "misaligned benchmark")
        inputs, details["control"] = materialize(other, y, z, ("db", "external"), False)
        bases = dict(catalogue=inputs["db"], joint=inputs["external"])
    outputs = {**offers}
    for name, base in bases.items():
        ordered = np.sort(base, axis=1)
        require(not ((ordered[:, 1:] == ordered[:, :-1]) & (ordered[:, 1:] != b"")).any(), "duplicate key")
        require(not ((base[:, 1:] != b"") & (base[:, :-1] == b"")).any(), "non-trailing blanks")
        outputs[name] = base
        for source, keys in offers.items():
            for policy in POLICIES:
                outputs[f"{name}_{source}_{policy}"] = insert(base, keys, policy)
    print(role, details, flush=True)
    return dict(
        payload=io.save(ROOT / f"{role}.npz", **outputs),
        owners=sha(db.owners),
        details=details,
        bases=list(bases),
    )


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    with usage.Scope() as scope, threadpool_limits(limits=1):
        reports = {role: run(role) for role in io.ROLES}
        io.publish(
            ROOT / "receipt.json", scope, reports=reports, program=digest(__file__), sources=stage.SETS
        )
