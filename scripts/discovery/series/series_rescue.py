"""Issue missing-formula proposals without observing label or membership outcomes."""

import json
from functools import lru_cache

import numpy as np
from numba import njit

from casmi import chem, usage
from casmi.chem import ELEMENT_MASSES
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from casmi.inverse import completion_raw_export as export
from casmi.structure.pickled import ELEMENT_OF
from scripts.discovery import atom_menu_inputs
from scripts.discovery import series_products as products
from scripts.discovery import series_v13 as version
from scripts.discovery import valence_global as stage

io, ROOT = products.io, products.ROOT
GATES = ("primary", "head", "multiple")


@njit(cache=True)
def masses(raw, off):
    result = np.zeros(len(off) - 1)
    for i in range(len(result)):
        j = off[i]
        for v in raw[j + 1 : j + 1 + raw[j]]:
            result[i] += ELEMENT_MASSES[ELEMENT_OF[v & 255]] + ELEMENT_MASSES[1] * ((v >> 13) & 31)
    return result


def offers(centers, prior, proposed):
    """proposed holds (mass, cut votes) in the original series-product order."""
    out = np.full((3, 3), -1, np.int32)
    if not len(centers):
        return out
    centers = np.asarray(centers)

    def err(m):
        return np.min(np.abs(m[:, None] - centers) / np.maximum(0.0005, centers * 1e-6), axis=1)

    old = err(np.asarray(prior))
    miss = old.min() > 8
    if not miss and old[0] <= 3:
        return out
    fits = err(proposed[:, 0]) <= 2
    novel = np.min(np.abs(proposed[:, 0, None] - prior), axis=1) > 1.0e-5
    valid = fits & novel
    for i, apply in enumerate((miss, old[0] > 3, miss)):
        if apply:
            ix = np.flatnonzero(valid & ((proposed[:, 1] >= 2) if i == 2 else True))[:3]
            out[i, : len(ix)] = ix
    return out


@lru_cache(maxsize=10000)
def neutral(formula):
    # An unreadable or unsupported previous candidate is never evidence for conflict.
    try:
        return chem.formula_mass(chem.parse_formula(formula)) if formula else np.nan
    except (KeyError, ValueError):
        return np.nan


def incumbent():
    owners, rows, _, loc, _ = atom_menu_inputs.literal(("score", "formula"))
    owner = loc[0]
    idx = np.lexsort((rows["ik14"].to_numpy(), -rows["score"].to_numpy(), owner))
    n = np.bincount(owner)
    live = np.arange(25) < n[:, None]
    pos = np.where(live, idx[np.where(live, (n.cumsum() - n)[:, None] + np.arange(25), 0)], -1)
    fm = rows["formula"].to_numpy()
    m = np.array([neutral(k) for k in fm[pos.ravel()]]).reshape(pos.shape)
    m[~live] = np.inf
    raw = products.issue.inputs.raw("history")
    io.require(np.array_equal(owners, raw.ids), "wrong historical owner")
    db, _, p = stage.exposure("duplex", "prospective")
    io.require(
        np.array_equal(db.owners, products.issue.inputs.raw("prospective").ids), "wrong prospective owner"
    )
    rank = np.argsort(-p.external, axis=1, kind="stable")[:, :25]
    live = np.isfinite(np.take_along_axis(p.external, rank, axis=1))
    g = np.take_along_axis(p.group, rank, axis=1)
    pm = (p.formula @ ELEMENT_MASSES)[g]
    return np.vstack([m, np.where(live, pm, np.inf)]), pos, rank


def run(scope):
    doc = json.loads(checked(ROOT / "products.json", version.PIN).read_bytes())
    io.require(
        doc["offers"] == products.PIN and doc["program"] == io.digest(products.__file__), "foreign bank"
    )
    x = io.load(ROOT / "products.npz", doc["payload"])
    s, _ = products.offers()
    old, w1, duplex = incumbent()
    pins, (n, _, q, centers, _) = products.issue.precursors()
    io.require(pins == doc["axes"] and old.shape == (n, 25), "unaligned")
    mass = masses(x.raw, x.off)
    selected = np.full((n, 3, 3), -1, np.int32)
    for i, row in enumerate(x.idx[0]):
        ix = row >= 0
        if not ix.any():
            continue
        ids, first, count = np.unique(row[ix], return_index=True, return_counts=True)
        order = np.lexsort((-s.global_score[i, ix][first], -count))
        ids = ids[order]
        positions = offers(np.unique(centers[q == i]), old[i], np.column_stack((mass[ids], count[order])))
        selected[i] = np.where(positions >= 0, ids[positions], -1)
    valid = selected >= 0
    ids, back = np.unique(selected[valid], return_inverse=True)
    print("slots", valid.sum((0, 2)), len(ids), flush=True)
    texts = export.literals(x.raw, x.off, ids, grant())
    keys = np.full(selected.shape, b"", dtype="S14")
    if len(ids):
        keys[valid] = chem.metric_keys([s or None for s in texts], workers=grant())[back.ravel()]
    payload = io.save(ROOT / "rescue.npz", selected=selected, keys=keys, w1=w1, duplex=duplex)
    io.publish(
        ROOT / "rescue.json",
        scope,
        program=io.digest(__file__),
        payload=payload,
        products=version.PIN,
        incumbent=stage.SETS["duplex"],
        gates=list(GATES),
        empty=int((valid & (keys == b"")).sum()),
        rows=len(ids),
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        run(scope)
