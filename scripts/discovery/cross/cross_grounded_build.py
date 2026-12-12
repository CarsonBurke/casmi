"""Join 41207/41382 catalogue coordinates, packing only the absent drawings."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np

from casmi import usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from scripts.discovery import atom_bridge_build as lowlink
from scripts.discovery import atom_bridge_store as bridges
from scripts.discovery import atom_context_build as pack
from scripts.discovery import atom_menu_inputs as menus
from scripts.discovery import cross_grounded as io
from scripts.discovery import route_training
from scripts.discovery.refit_model_data import digest, require, sha
from scripts.discovery.rotation_grade_issue import read_receipt

graphs = bridges.graphs
ROOT, ROLE = io.ROOT, io.ROLE
OFFSETS = {"atom_off": ("atom",), "bond_off": ("bond",), "offsets": ("u", "v", "mass")}


def plan(x, original, prior=None):
    """Score each owner and drawing once. Restore all eligible slots in release order."""
    valid = x.member & x.allowed
    require(np.array_equal(x.owners, original.owners) and valid.any(), "empty or foreign axis")
    sid, owner = x.sid[valid], x.owner[valid]
    require((sid >= 0).all() and (owner >= 0).all() and owner.max() < len(x.owners), "bad address")
    key, restore = np.unique((owner.astype(np.int64) << 32) + sid, return_inverse=True)
    owner = key >> 32
    sid = key.astype(np.int32)
    loc = np.flatnonzero(original.valid.ravel())
    old = ((loc // original.sid.shape[1]) << 32) + original.sid.ravel()[loc]
    require(len(np.unique(old)) == len(old), "ambiguous original")
    if prior is not None:
        require(np.array_equal(prior.owners, x.owners), "foreign prior axis")
        keep = np.flatnonzero(prior.valid)
        more = (prior.owner[keep].astype(np.int64) << 32) + prior.sid[keep]
        loc = np.r_[loc, original.sid.size + keep]
        old = np.r_[old, more]
    # The original tape takes precedence over a prior replay for exact shared options.
    order = old.argsort(kind="stable")
    j = order[np.searchsorted(old[order], key).clip(max=len(old) - 1)]
    shared = old[j] == key
    original_pos = np.where(shared, loc[j], -1)
    run = ~shared
    common = np.flatnonzero(shared)
    require(len(common) > 0, "no control positions")
    run[common[np.unique(owner[common], return_index=True)[1]]] = True
    return SimpleNamespace(original=original_pos, restore=restore, run=run, owner=owner[run], sid=sid[run])


def rows(off, ids):
    n = off[ids + 1] - off[ids]
    ends = np.cumsum(n, dtype=np.int32)
    loc = np.repeat(off[ids] + n - ends, n) + np.arange(ends[-1], dtype=np.int32)
    return ends, loc


def cached(role, known, ids):
    g, b = graphs.ROOT / role, bridges.ROOT / role
    doc = read_receipt(g / "receipt.json", graphs.PINS[role])
    require(doc["unique"] == sha(known) and doc["source"] == pack.graph.GRAPH, "wrong graph names")
    bridge = bridges._read(role, bridges.PINS[role], graphs.PINS[role])

    def col(name):
        root, proof = (g, doc) if name in doc["files"] else (b, bridge)
        dtype = {"mass": "<f4", "total": "<f4", "u": "u1", "v": "u1"}.get(name, "<i4")
        x = np.memmap(checked(root / name, proof["files"][name]), dtype=dtype, mode="r")
        return x.reshape(-1, 2) if name == "mass" else x

    ids = ids + 1
    out = dict(total=col("total")[ids])
    for key, fields in OFFSETS.items():
        out[key], loc = rows(col(key), ids)
        for name in fields:
            out[name] = col(name)[loc]
    return out


def fresh(ids):
    blocks = []
    for s, cols in pack.native.ordered(pack.graph.mount.CATALOGUE / "graph", ids, pack.graph.GRAPH):
        a, b, isolated, split = pack.encode(
            *(cols[k] for k in ("atom_off", "atom", "bond_off", "bond", "bond_feat"))
        )
        require(not (isolated or split or cols["status"].any()), "invalid native graph")
        blocks.append(dict(atom=a, bond=b, atom_off=cols["atom_off"][1:], bond_off=cols["bond_off"][1:]))
        require(len(blocks[-1]["atom_off"]) == s.stop - s.start, "native extent")
    graph = combine(blocks)
    native = tuple(graph[name] for name in ("atom_off", "bond_off", "atom", "bond"))
    require(len(graph["atom_off"]) == len(ids) + 1, "native rows")
    for a in native:
        a.setflags(write=False)
    with ThreadPoolExecutor(max_workers=grant()) as pool:
        physical = lowlink.generate(pool, native, lowlink.empty(), np.full(len(ids), -1, np.int32))
    return {k: v[1:] if k in OFFSETS else v for k, v in (graph | physical).items()}


def combine(blocks):
    out = {}
    for name in blocks[0]:
        parts = [b[name] for b in blocks]
        if name in OFFSETS:
            total = 0
            ends = [np.zeros(1, np.int32)]
            for p in parts:
                total += int(p[-1])
                ends.append(p.astype(np.int32) + (total - int(p[-1])))
            parts = ends
        out[name] = np.concatenate(parts)
    return out


def inputs(unique, products, previous=None):
    blocks, dictionaries, counts = [], [], {}
    unseen = unique
    if previous is not None:
        order = previous.names.argsort()
        idx = order[np.searchsorted(previous.names[order], unseen).clip(max=len(order) - 1)]
        match = previous.names[idx] == unseen
        counts["literal"] = int(match.sum())
        if match.any():
            ids = idx[match] + 1
            out = dict(total=previous.total[ids])
            for key, fields in OFFSETS.items():
                out[key], loc = rows(getattr(previous, key), ids)
                for name in fields:
                    out[name] = getattr(previous, name)[loc]
            blocks.append(out)
            dictionaries.append(unseen[match])
            unseen = unseen[~match]
    for role in (ROLE, "history", "fit"):
        if not len(unseen):
            break
        sid = products[role].sid if role in products else route_training.extras(menus.MENU, ("sid",))["sid"]
        known = np.unique(sid[sid >= 0])
        j = np.searchsorted(known, unseen).clip(max=len(known) - 1)
        match = known[j] == unseen
        counts[role] = int(match.sum())
        if match.any():
            blocks.append(cached(role, known, j[match]))
            dictionaries.append(unseen[match])
            unseen = unseen[~match]
    counts["new"] = len(unseen)
    print("graph sources", counts, flush=True)
    if len(unseen):
        dictionaries.append(unseen)
        blocks.append(fresh(unseen))
    merged = combine(blocks)
    for key in OFFSETS:
        merged[key] = np.r_[np.int32(0), merged[key]]
    merged["total"] = np.r_[np.float32(0), merged["total"]]
    names = np.concatenate(dictionaries)
    require(np.array_equal(np.sort(names), unique), "bad joins")
    return merged, names, counts


def binding(literal=None):
    role = "exclusion" if literal is not None else ROLE
    return dict(
        role=role,
        literal=literal,
        sid=io.cross_sid.PINS[role],
        graphs=graphs.PINS,
        bridges=bridges.PINS,
        native=pack.graph.GRAPH,
        code=[digest(m.__file__) for m in (io, pack, pack.native, lowlink, menus)],
        builder=digest(__file__),
    )


def validate(graph, names):
    """Check the joined columns for every coordinate source, including previously unseen graphs."""
    for off, fields in OFFSETS.items():
        ptr = graph[off]
        require(
            ptr.dtype == np.int32
            and len(ptr) == len(names) + 2
            and ptr[0] == ptr[1] == 0
            and (np.diff(ptr) >= 0).all()
            and all(len(graph[k]) == ptr[-1] for k in fields),
            "bad " + off,
        )
    require(
        (graph["total"][1:] > 0).all() and np.diff(graph["atom_off"]).max() <= 112, "unsupported geometry"
    )
    n = np.diff(graph["atom_off"])
    require((n[1:] > 0).all() and (np.diff(graph["bond_off"]) <= 2 * n).all(), "bad graph extents")
    require(graph["total"].shape == n.shape and graph["total"][0] == 0, "wrong mass axis")
    ptr = graph["offsets"]
    for start in range(1, len(n), 4096):
        end = min(len(n), start + 4096)
        region = slice(ptr[start], ptr[end])
        ids = np.repeat(np.arange(start, end), np.diff(ptr[start : end + 1]))
        u, v, mass = (graph[k][region] for k in ("u", "v", "mass"))
        require((u != v).all() and (np.maximum(u, v) < n[ids]).all(), "bad endpoints")
        require(
            (mass > 0).all()
            and np.allclose(mass.sum(1, dtype=float), graph["total"][ids], rtol=2e-7, atol=0),
            "mass mismatch",
        )
        # Check every directed endpoint contact against its native undirected edge in original order.
        lo, hi = graph["bond_off"][start], graph["bond_off"][end]
        edge = graph["bond"][lo:hi] & 65535
        parents = np.repeat(np.arange(start, end), np.diff(graph["bond_off"][start : end + 1]))
        pairs = (ids << 16) + (v.astype(np.int64) << 8) + u
        require(np.isin(pairs, (parents << 16) + edge, kind="sort").all(), "missing bridge bond")


def build(scope, literal=None):
    proof = binding(literal)
    root = io.directory(proof["role"])
    x = io.cross_sid.load(proof["role"])
    products = menus.products()
    prior = previous = None
    if literal is not None:
        prior = io.load(literal)
        receipt = read_receipt(ROOT / "issue.json", literal)
        geometry = read_receipt(ROOT / "geometry.json", receipt["geometry"])
        require(geometry["binding"] == binding(), "changed literal geometry")
        previous = menus.archive.load(ROOT / "geometry.npz", geometry["payload"])
    p = plan(x, products[ROLE], prior)
    graph, names, counts = inputs(np.unique(p.sid), products, previous)
    validate(graph, names)
    require(proof == binding(literal), "source drift")
    root.mkdir(exist_ok=True)
    pin = menus.archive.save(root / "geometry.npz", **graph, names=names)
    menus.archive.publish(
        root / "geometry.json",
        scope,
        binding=proof,
        payload=pin,
        sources=counts,
        slots=len(p.restore),
        shared=int((p.original >= 0).sum()),
        run=len(p.sid),
        allow_evaluation=False,
        allow_promotion=False,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--literal")
    args = parser.parse_args()
    with usage.Scope() as scope:
        build(scope, args.literal)
