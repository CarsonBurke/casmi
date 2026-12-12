"""Pack edited products and conservatively remove every skeleton shared with its FIT menu."""

import numpy as np
import polars as pl
from numba import njit

from casmi import chem, graph_records, usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from casmi.structure import digests, graph
from scripts.discovery import atom_context_build as pack
from scripts.discovery import atom_context_store as context
from scripts.discovery import atom_siblings_lookup as lookup
from scripts.discovery.refit_model_data import digest, require, sha
from scripts.discovery.rotation_grade_issue import read_receipt

routes = lookup.routes
ROOT = routes.ROOT
ADDRESSES = "ccb3e6dccf0a147285c204f2833a6594a54a162f6bcaa11e45811d098808b567"
H = chem.ELEMENT_INDEX["H"]


def addresses():
    doc = read_receipt(ROOT / "addresses.json", ADDRESSES)
    require(doc["code"] == digest(lookup.__file__) and doc["offers"] == lookup.OFFERS, "wrong map")
    return pl.read_parquet(checked(ROOT / "addresses.parquet", doc["sha256"]))


def physical(table):
    cache = graph.graph_cache()
    drawn = table["drawn"].to_numpy().copy()
    inverse = table["inverse"].to_numpy()
    data, _, off = graph_records.graph_cache().arrays()
    old = np.flatnonzero(inverse >= 0)
    legacy = []
    ids = []
    for s in range(0, len(old), 4096):
        records = []
        for i in old[s : s + 4096]:
            record = graph._molgraph_record(data, off, inverse[i])
            if record is not None:
                records.append(record)
                ids.append(i)
        if records:
            cols, sizes = graph._columns(records)
            for k, lengths in sizes.items():
                cols[k] = np.r_[0, lengths.cumsum()]
            legacy.append(cols)
    del data, off
    todo = drawn < 0
    todo[ids] = False
    work = np.flatnonzero(todo)
    print("inverse", len(ids), "fill", len(work), usage.process(), flush=True)
    if len(work):
        drawn[work] = cache.rows(table["smiles"].gather(work), workers=grant())
    live = np.flatnonzero(drawn >= 0)
    order = live[np.argsort(drawn[live])]
    require(
        len(live) + len(ids) == len(table) and (drawn[live] >= pack.native.PHYSICAL).all(),
        "unexpected catalogue product",
    )
    cols = cache.columns()

    def blocks():
        for s in range(0, len(order), 8192):
            yield None, pack.drawings.gather(cols, drawn[order[s : s + 8192]])
        for block in legacy:
            yield None, block

    return pack.graph.reader.join(blocks()), np.r_[order, np.asarray(ids, np.int64)], drawn


@njit(cache=True)
def supported(ao, a, bo, b, formula):
    valid = np.zeros(len(formula), np.bool_)
    count = np.zeros(16, np.int32)
    roots = np.zeros(128, np.int32)
    for r in range(len(formula)):
        n = ao[r + 1] - ao[r]
        if n < 2 or n > 112 or bo[r + 1] - bo[r] > 2 * n:
            continue
        count[:] = 0
        for j in range(n):
            roots[j] = j
            count[a[ao[r] + j, 0]] += 1
            count[H] += a[ao[r] + j, 2]
        if not np.array_equal(count, formula[r]):
            continue
        components = n
        for j in range(bo[r], bo[r + 1]):
            u, v = b[j]
            while roots[u] != u:
                u = roots[u]
            while roots[v] != v:
                v = roots[v]
            if u != v:
                roots[u] = v
                components -= 1
        valid[r] = components == 1
    return valid


@njit(cache=True)
def unique(index, skel, db):
    kept = np.zeros_like(index)
    for i in range(len(index)):
        for j in range(index.shape[1]):
            key = skel[index[i, j]]
            if key and key not in db[i] and key not in skel[kept[i, :j]]:
                kept[i, j] = index[i, j]
    return kept


def build(scope):
    table = addresses()
    x, doc = lookup.offers()
    product = table["product"].to_numpy()
    require(np.array_equal(product, np.unique(x.product[x.product >= 0])), "wrong selected names")
    joined, order, drawn = physical(table)
    print("assembled", len(order), usage.process(), flush=True)
    require(np.array_equal(np.sort(order), np.arange(len(product))), "invalid dictionary")
    group = routes.array("product_group")[product[order]]
    require((group >= 0).all(), "unknown formula")
    formula = routes.catalogue._read("group_formula")[group]
    valid = supported(*(joined[k] for k in ("atom_off", "atom", "bond_off", "bond")), formula)
    valid &= joined["status"] == 0
    store = digests.DigestStore()
    store.check()
    idx = drawn[order]
    cached = (idx >= 0) & (idx < len(store)) & valid
    skel = np.zeros(len(order) + 1, np.uint64)
    skel[1:][cached] = store.skeleton[idx[cached]]
    miss = np.flatnonzero(valid & ~cached)
    if len(miss):
        values, _, flags = digests.graph_digests(joined, miss)
        skel[miss + 1] = np.where(flags == 0, values, 0)
    base = routes.fit.load(routes.menu.MENU)
    require(sha(base.owners) == doc["owners"], "different FIT owners")
    db = routes.catalogue._read("skel")
    prior = np.where(base.valid, db[base.sid], 0)
    restore = np.argsort(order).astype(np.int32) + 1
    index = np.where(x.product >= 0, restore[np.searchsorted(product, x.product)], 0)
    filtered = unique(index, skel, prior)
    used, restore = np.unique(filtered, return_inverse=True)
    require(used[0] == 0 and len(used) > 1, "empty support")
    index = restore.reshape(filtered.shape).astype(np.int32)
    selected = order[used[1:] - 1]
    pid = np.r_[np.int32(-1), product[selected]]
    mask = index > 0
    require(np.array_equal(pid[index[mask]], x.product[mask]), "address drift")
    part = pack.drawings.gather(joined, used[1:] - 1)
    atom, bond, isolated, split = pack.encode(
        *(part[k] for k in ("atom_off", "atom", "bond_off", "bond", "bond_feat"))
    )
    require(isolated == split == 0, "disconnected graph")
    payload = dict(
        atom=atom,
        bond=bond,
        index=index,
        **{k: np.r_[0, part[k]].astype(np.int32) for k in ("atom_off", "bond_off")},
    )
    stats = dict(
        unique=len(selected),
        positions=int(mask.sum()),
        owners=int(mask.any(1).sum()),
        local=int(((x.anchor >= 0) & mask).any(1).sum()),
        bad=int((~valid).sum()),
        digest=int((skel[1:] == 0).sum()),
        maximum=int(np.diff(payload["atom_off"]).max()),
    )
    print(stats, flush=True)
    axes = routes.archive.save(
        ROOT / "axes.npz",
        product=pid,
        skel=skel[used],
        group=np.where(mask, x.group, -1),
        anchor=np.where(mask, x.anchor, -1),
        regenerated=x.regenerated,
    )
    receipt = routes.archive.save(ROOT / "graphs.npz", **payload)
    routes.archive.publish(
        ROOT / "graphs.json",
        scope,
        code=digest(__file__),
        addresses=ADDRESSES,
        offers=lookup.OFFERS,
        sha256=receipt,
        axes=axes,
        fit=context.PINS["fit"],
        owners=sha(base.owners),
        menu=routes.menu.MENU,
        stats=stats,
        allow_evaluation=False,
        allow_promotion=False,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        build(scope)
