"""Gather only affected native atoms. Verify every bond by direct path enumeration."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from numba import njit

from casmi import usage
from casmi.inverse import cleavage_overlay as sparse
from scripts.discovery import (
    ion_bridge,
    ion_bridge_graph,
    ion_bridge_live,
    ion_bridge_live_release,
    ion_bridge_release,
    observed_bridge_issue,
    observed_bridge_release,
    observed_physical_extend,
    observed_physical_products,
    observed_physical_products_issue,
    observed_sites,
    rel_site_inputs,
)
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_cleavage_overlay_20261212")
TARGET = ROOT / "raw"
KEYS = ("sid", "offsets", "roots", "counts")


def binding():
    return dict(
        schema="casmi.cleavage.overlay.v1",
        fit=ion_bridge_release.FIT,
        receiver=ion_bridge_release.RECEIVER,
        historical=ion_bridge_live_release.PIN,
        roles=observed_bridge_release.PINS,
        extended=observed_physical_products.EXTENDED,
        products=observed_physical_products_issue.INPUTS,
        graph=observed_bridge_issue.GRAPH_PIN,
        producer=data.digest(__file__),
        features=data.digest(sparse.__file__),
        allow_promotion=False,
    )


def supports():
    for role in ("history", "prospective"):
        x = observed_bridge_issue.load(role)
        rows = sparse.affected(x, x.sites)
        yield role, x.sid[rows], x.whole[rows, 5]
        del x
    for name, mod, pin in (
        ("full", observed_physical_extend, observed_physical_products.EXTENDED),
        ("products", observed_physical_products, observed_physical_products_issue.INPUTS),
    ):
        x = mod.load(pin)[0]["history"][1].source
        rows = sparse.affected(x, x.sites)
        yield name, x.sid[rows], x.whole[rows, 5]
        del x
    for role in ("receiver", "fit"):
        x = ion_bridge.load(role)
        sites = rel_site_inputs.load(role)
        require(x.menu == sites.menu and np.array_equal(x.index, sites.index), "different physical role")
        rows = sparse.affected(x, sites.unique)
        yield role, x.sid[rows], x.whole[rows, 5]
        del x, sites


def historical():
    x = ion_bridge_live.load()
    ids = sparse.affected(x, ion_bridge_live.unique_sites())
    return x.sid[ids], x.whole[ids, 5]


def literal_parts(ids):
    live = ion_bridge_live.live
    physical = live.inverse_live_issue.load()["pooled"]
    names = live.drawing_names(live.source.offers()[2]["smiles"].to_numpy(), physical.drawing)
    names = names.gather(ids)
    common = live.graph.graph_cache()
    extra = live.graph.DrawnCache(live.ROOT / "overlay" / common.root.name)
    row = ion_bridge_graph.addresses(extra, names)
    shared = np.flatnonzero(row < 0)
    ext = np.flatnonzero(row >= 0)
    main = ion_bridge_graph.addresses(common, names.gather(shared))
    require(np.all(main >= 0), "missing historical raw drawing")
    yield shared, main, ion_bridge_graph.columns()
    yield ext, row[ext], extra.columns()


@njit(cache=True, inline="always")
def _add(dst, atom, order, second, via_pi):
    # Independent explicit traversal in the native graph, without aggregates.
    elem = atom[0]
    dst[0] += 1
    if elem == 2:
        dst[1] += 1
    if elem == 3:
        dst[2] += 1
    if second:
        if elem == 4 or elem == 5:
            dst[3] += 1
        if 2 <= elem <= 5 and via_pi:
            dst[4] += 1
    else:
        if elem == 4:
            dst[3] += 1
        if elem == 5:
            dst[4] += 1
    if elem not in (0, 2, 3, 4, 5):
        dst[5] += 1
    dst[6] += atom[2]
    if elem in (2, 3, 5) and atom[2]:
        dst[7] += 1
    if atom[3] > 0:
        dst[8] += 1
    if atom[3] < 0:
        dst[9] += 1
    if atom[4]:
        dst[10] += 1
    elif atom[7] == 2:
        dst[11] += 1
    elif atom[7] == 1:
        dst[11] += 2
    dst[12] += atom[5]
    if atom[1] > 2:
        dst[13] += atom[1] - 2
    if order == 4:
        dst[15] += 1
    elif order == 3:
        dst[14] += 2
    elif order == 2:
        dst[14] += 1


@njit(cache=True)
def _audit(rows, slots, offsets, roots, counts, ao, atom, bo, bond, feat):
    neighbors = np.empty((128, 128), np.int32)
    orders = np.empty_like(neighbors)
    degree = np.empty(128, np.int32)
    found = np.empty(32, np.int32)
    edges = high = 0
    for ki in range(len(rows)):
        row = rows[ki]
        start = ao[row]
        n = ao[row + 1] - start
        offset = offsets[slots[ki]]
        if n != offsets[slots[ki] + 1] - offset:
            raise ValueError("wrong graph size")
        degree[:n] = 0
        for j in range(bo[row], bo[row + 1]):
            u, v = bond[j]
            for a, b in ((u, v), (v, u)):
                neighbors[a, degree[a]] = b
                orders[a, degree[a]] = feat[j, 0]
                degree[a] += 1
        for u in range(n):
            root = roots[offset + u]
            f = atom[start + u]
            if not (
                root[0] == 1 + f[0]
                and root[1] == 64 + 8 * f[3] + f[2]
                and root[2] == f[1] + 8 * f[4] + 16 * f[5]
                and root[3] == f[6] + 16 * f[7]
            ):
                raise ValueError("raw atom mismatch")
            high = max(high, degree[u])
            for k in range(degree[u]):
                v = neighbors[u, k]
                order = orders[u, k]
                found[:] = 0
                for j in range(degree[u]):
                    a = neighbors[u, j]
                    if a == v:
                        continue
                    mid = atom[start + a]
                    _add(found, mid, orders[u, j], False, False)
                    planar = mid[4] != 0 or mid[7] in (1, 2)
                    for p in range(degree[a]):
                        target = neighbors[a, p]
                        if target != u:
                            _add(found[16:], atom[start + target], orders[a, p], True, planar)
                left = counts[offset + u]
                right = counts[offset + v]
                for p in range(16):
                    extra = (order - 1 if order < 4 else 0) if p == 14 else int(order == 4 and p == 15)
                    if found[p] != left[1, p] - right[0, p] - extra:
                        raise ValueError("wrong native one-hop summary")
                    subtract = right[1, p] - left[0, p] - extra
                    if p == 3:
                        subtract = right[1, 3:5].sum() - left[0, 3:5].sum()
                    if p == 4:
                        dest = atom[start + v]
                        subtract = (
                            right[1, 1:5].sum() - left[0, 1:5].sum()
                            if dest[4] != 0 or dest[7] in (1, 2)
                            else 0
                        )
                    if found[p + 16] != left[2, p] - subtract:
                        raise ValueError("wrong native two-hop summary")
                edges += 1
    return edges, high


def audit(raw, parts):
    count = high = atoms = 0
    for slots, rows, cols in parts:
        total, maximum = _audit(
            np.asarray(rows, np.int64),
            np.asarray(slots, np.int64),
            raw.offsets,
            raw.roots,
            raw.counts,
            *(cols[k] for k in ("atom_off", "atom", "bond_off", "bond", "bond_feat")),
        )
        count += total
        high = max(high, int(maximum))
        atoms += int((cols["atom_off"][rows + 1] - cols["atom_off"][rows]).sum())
    require(atoms == len(raw.roots), "incomplete native audit")
    return dict(atoms=atoms, directed=count, max_degree=high)


def dump(stage, name, raw, stats):
    result = dict(drawings=len(raw.sid), **stats)
    for key in KEYS:
        x = getattr(raw, key)
        path = stage / (name + "." + key + ".npy")
        np.save(path, x, allow_pickle=False)
        result[key] = dict(sha=data.digest(path), size=path.stat().st_size)
    return result


def publish(scope):
    start = perf_counter()
    proof = binding()
    require(not TARGET.exists() and not TARGET.is_symlink(), "already published")
    sources = list(supports())
    ids = np.concatenate([a for _, a, _ in sources])
    sizes = np.concatenate([b for _, _, b in sources])
    sid, take, back = np.unique(ids, return_index=True, return_inverse=True)
    require(np.array_equal(sizes[take][back], sizes), "inconsistent native sizes")
    sectors = {name: dict(drawings=len(a), atoms=int(b.sum())) for name, a, b in sources}
    print("affected", sectors, flush=True)
    owner = sparse.Builder(sid, sizes[take])
    # Build from signed mounted assets, compare against the pinned independent
    # native graph cache in raw physical coordinates for every affected bond.
    for span, cols in observed_sites.ordered(
        observed_bridge_issue.GRAPH, sid, observed_bridge_issue.GRAPH_PIN
    ):
        slots = np.arange(span.start, span.stop)
        owner.add(slots, np.arange(len(slots)), cols)
    native = owner.finish()
    checked = audit(native, [(np.arange(len(sid)), sid, ion_bridge_graph.columns())])
    print("catalogue", checked, flush=True)
    sid, n = historical()
    hist = sparse.Builder(sid, n)
    for slots, rows, cols in literal_parts(sid):
        hist.add(slots, rows, cols)
    raw = hist.finish()
    local = audit(raw, literal_parts(sid))
    print("literal", local, flush=True)
    ROOT.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=ROOT) as temp:
        stage = Path(temp) / "raw"
        stage.mkdir()
        stats = dict(
            catalogue=dump(stage, "catalogue", native, checked), literal=dump(stage, "literal", raw, local)
        )
        require(binding() == proof, "changed producer during staging")
        report = dict(
            binding=proof,
            stats=stats,
            sectors=sectors,
            elapsed=perf_counter() - start,
            process=usage.process(),
            scope=scope.report(),
        )
        (stage / "receipt.json").write_text(json.dumps(report, indent=2) + "\n")
        for f in stage.iterdir():
            f.chmod(0o444)
        stage.rename(TARGET)
    print("released", data.digest(TARGET / "receipt.json"), stats, flush=True)


if __name__ == "__main__":
    with usage.Scope() as scope:
        publish(scope)
    print(usage.process(), scope.report())
