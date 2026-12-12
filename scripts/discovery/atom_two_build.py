"""Build DFS intervals and interned ring product coordinates on 41207 and 41331."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from numba import njit

from casmi import usage
from casmi.compile_cache import grant
from scripts.discovery import atom_bridge_build as build
from scripts.discovery import atom_bridge_store as k1
from scripts.discovery import ion_two_cut_graph as cyclic
from scripts.discovery.refit_model_data import digest, require

ROOT = Path("data/tmp/discovery_atom_two_20261212")
FIT = "971f9dc664767c0bea35b77e91b8ba53fbfe617e365905ff03b6b1096c67368f"
SHIFT = build.graphs.SHIFT
MASK = build.graphs.MASK


@njit(cache=True, nogil=True)
def intervals(start, end, ao, bo, bonds, off, u, v, span):
    """A bridge always joins a DFS vertex to a child. Its child subtree is contiguous."""
    adj = np.empty((128, 8), np.int32)
    degree = np.empty(128, np.int32)
    parent = np.empty_like(degree)
    enter = np.empty_like(degree)
    leave = np.empty_like(degree)
    for d in range(start, end):
        if off[d] == off[d + 1]:
            continue
        n = ao[d + 1] - ao[d]
        if n > 128 or n < 2:
            raise ValueError("invalid DFS size")
        for t in range(n):
            enter[t] = -1
            degree[t] = 0
        for e in range(bo[d], bo[d + 1]):
            w = bonds[e]
            a, b = w & 255, (w >> 8) & 255
            if a >= n or b >= n or degree[a] >= 8 or degree[b] >= 8:
                raise ValueError("invalid DFS bond")
            adj[a, degree[a]] = b
            adj[b, degree[b]] = a
            degree[a] += 1
            degree[b] += 1
        t = tick = 0
        enter[0], parent[0] = 0, -1
        while t >= 0:
            if degree[t]:
                degree[t] -= 1
                a = adj[t, degree[t]]
                if enter[a] < 0:
                    tick += 1
                    enter[a], parent[a] = tick, t
                    t = a
            else:
                leave[t] = tick
                t = parent[t]
        if tick != n - 1:
            raise ValueError("disconnected DFS")
        for e in range(off[d], off[d + 1]):
            a, b = u[e], v[e]
            if a >= n or b >= n:
                raise ValueError("invalid bridge endpoint")
            right = parent[b] == a
            if not right and parent[a] != b:
                raise ValueError("not a DFS edge")
            child = b if right else a
            span[e] = enter[child] | (leave[child] << 7) | (int(right) << 14)


@njit(cache=True)
def uncached(atomic, bonds, u, v, ring, group):
    atoms = np.empty((len(atomic), 9), np.int8)
    edges = np.empty((len(bonds), 2), np.int64)
    feat = np.empty((len(bonds), 3), np.int8)
    for i, w in enumerate(atomic):
        for k in range(9):
            atoms[i, k] = (w >> SHIFT[k]) & MASK[k]
        atoms[i, 3] -= 16
    p = 0
    for i, w in enumerate(bonds):
        a, b = w & 255, (w >> 8) & 255
        edges[i, 0], edges[i, 1] = a, b
        code = (w >> 16) - 1
        bridge = p < len(u) and u[p] == a and v[p] == b
        p += int(bridge)
        feat[i, 0], feat[i, 1], feat[i, 2] = 1 + (code & 3), (code >> 2) & 1, int(not bridge)
    if p != len(u):
        raise ValueError("wrong native order")
    ring[: len(bonds)].fill(0)
    empty = np.empty(0, np.uint64)
    return cyclic._ring(atoms, edges, feat, False, empty, empty, p, ring, group)


@njit(cache=True)
def copy_runs(ring, group, n, base, u, v, prefix, order, length):
    """Sort by class length, preserving the physical cyclic order inside each class."""
    k = count = 0
    pos = 0
    while pos < len(group):
        end = pos + 1
        while end < len(group) and group[end] == group[pos]:
            end += 1
        size = end - pos
        if size < 2 or k >= 128:
            raise ValueError("invalid series class")
        j = k
        while j and length[j - 1] < size:
            order[j], length[j] = order[j - 1], length[j - 1]
            j -= 1
        order[j], length[j] = pos, size
        count += size * (size - 1)
        pos = end
        k += 1
    for j in range(k):
        for t in range(length[j]):
            row = ring[order[j] + t]
            u[base], v[base] = row[2], row[3]
            prefix[base] = build._mass(row)
            if row[2] >= n or row[3] >= n or row[2] == row[3]:
                raise ValueError("invalid cyclic endpoint")
            if (t == 0 and prefix[base] != 0) or (t > 0 and prefix[base] <= prefix[base - 1]):
                raise ValueError("unordered prefix")
            base += 1
    return count


@njit(cache=True, nogil=True)
def project(start, end, graph, bridge, prior, lookup, out):
    ao, bo, atoms, bonds = graph
    off, a, b = bridge
    oldoff, ring, group, exposure = prior
    offsets, u, v, prefix, actual = out
    raw = np.empty((256, 24), np.uint8)
    labels = np.empty(256, np.uint8)
    order = np.empty(128, np.int32)
    length = np.empty_like(order)
    for d in range(start, end):
        n, m = ao[d + 1] - ao[d], bo[d + 1] - bo[d]
        cap = offsets[d + 1] - offsets[d]
        k = off[d + 1] - off[d]
        if cap > 256 or m > 256 or cap < 0:
            raise ValueError("overflowing class index")
        old = lookup[d]
        if old >= 0:
            if exposure[old, 0] != k * (k - 1) // 2:
                raise ValueError("different K1 exposure")
            expected = exposure[old, 1]
            lo, hi = oldoff[old], oldoff[old + 1]
            size = hi - lo
            count = copy_runs(ring[lo:hi], group[lo:hi], n, offsets[d], u, v, prefix, order, length)
        elif cap:
            size, expected = uncached(
                atoms[ao[d] : ao[d + 1]],
                bonds[bo[d] : bo[d + 1]],
                a[off[d] : off[d + 1]],
                b[off[d] : off[d + 1]],
                raw,
                labels,
            )
            if size > cap:
                raise ValueError("insufficient cyclic allocation")
            count = copy_runs(raw[:size], labels[:size], n, offsets[d], u, v, prefix, order, length)
        else:
            size = count = expected = 0
        if count != expected:
            raise ValueError("different cyclic exposure")
        actual[d] = size


@njit(cache=True)
def intern(offsets, u, v, prefix, actual):
    """Four exact class-end bitsets identify any partition with up to 256 rows."""
    layout = np.empty((len(actual), 2), np.int32)
    masks = np.zeros(4, np.uint64)
    seen = {}
    cursor = dst = classes = 0
    for d in range(len(actual)):
        src = offsets[d]
        offsets[d] = dst
        size = int(actual[d])
        masks.fill(0)
        count = k = length = 0
        for t in range(size):
            p = src + t
            if dst != src:
                u[dst + t], v[dst + t], prefix[dst + t] = u[p], v[p], prefix[p]
            count += length
            length += 1
            if t + 1 == size or prefix[p + 1] == 0:
                masks[t >> 6] |= np.uint64(1) << np.uint64(t & 63)
                length = 0
                k += 1
        classes = max(classes, k)
        key = (masks[0], masks[1], masks[2], masks[3])
        if key not in seen:
            seen[key] = cursor
            cursor += count
        layout[d, 0] = seen[key]
        layout[d, 1] = count
        dst += size
    offsets[-1] = dst
    pairs = np.empty(cursor, np.int16)
    cursor = 0
    for d in range(len(actual)):
        if layout[d, 0] == cursor and layout[d, 1]:
            first = 0
            for i in range(actual[d]):
                if prefix[offsets[d] + i] == 0:
                    first = i
                for j in range(first, i):
                    pairs[cursor] = i | (j << 8)
                    cursor += 1
            if cursor != layout[d, 0] + layout[d, 1]:
                raise ValueError("layout inconsistency")
    if cursor != len(pairs):
        raise ValueError("incomplete template")
    return layout, pairs, len(seen), classes


def generate(pool, graph, bridge, prior, lookup):
    n = len(lookup)
    ao, bo, _, bonds = graph
    off, u, v = bridge
    span = np.empty(off[n], np.int16)
    cap = np.diff(bo[: n + 1]) - np.diff(off[: n + 1])
    if len(prior[0]):
        cached = lookup >= 0
        if cached.all() and np.array_equal(lookup, np.arange(n, dtype=np.int32)):
            cap = np.diff(prior[0][: n + 1])
        else:
            cap[cached] = np.diff(prior[0])[lookup[cached]]
    require(cap.min() >= 0 and cap.max() <= 256 and cap.sum() < 2**31, "ring size")
    offsets = np.zeros(n + 1, np.int32)
    np.cumsum(cap, out=offsets[1:])
    actual = np.empty(n, np.uint16)
    ru, rv, prefix = (np.empty(offsets[-1], dt) for dt in (np.uint8, np.uint8, np.float32))

    def task(start):
        end = min(n, start + 16384)
        intervals(start, end, ao, bo, bonds, off, u, v, span)
        project(start, end, graph, bridge, prior, lookup, (offsets, ru, rv, prefix, actual))

    list(pool.map(task, range(0, n, 16384)))
    layout, pairs, templates, classes = intern(offsets, ru, rv, prefix, actual)
    rows = offsets[-1]
    out = dict(
        span=span, offsets=offsets, u=ru[:rows], v=rv[:rows], prefix=prefix[:rows], layout=layout, pairs=pairs
    )
    stats = dict(
        drawings=n,
        bridges=len(span),
        rows=int(rows),
        addresses=len(pairs),
        templates=templates,
        max_classes=classes,
        max_rows=int(actual.max()),
        max_pairs=int(layout[:, 1].max()),
        pair_count=int(layout[:, 1].sum()),
        bytes=sum(x.nbytes for x in out.values()),
    )
    return out, stats


def inputs(pool, role):
    prior_pin = None
    if role == "deployment":
        from scripts.discovery import atom_bridge_deployment as dep

        gpath, gpin = dep.graphs.inputs.ROOT, dep.extra.PIN
        root, prior_pin = dep.inventory.ROOT, dep.PIN
        doc = build.read_receipt(gpath / "receipt.json", gpin)
        old = build.read_receipt(root / "receipt.json", prior_pin)
        require(
            doc["binding"] == dep.graphs.binding() and old["binding"]["deployment_only"], "production only"
        )
        lookup = dep.mapping(doc, old)
        meta = old["stats"]["graph"]
        m, rows = meta["distinct"] + 1, meta["rings"]
        bpin = k1.DEPLOYMENT
    else:
        gpath, gpin = build.graphs.ROOT / role, build.graphs.PINS[role]
        doc = build.read_receipt(gpath / "receipt.json", gpin)
        bpin = k1.PINS[role]
        n = doc["counts"]["atom_off"] - 1
        if role == "fit":
            from scripts.discovery import fit_routes_two as fit

            root, prior_pin = fit.ROOT, FIT
            old = build.read_receipt(root / "receipt.json", prior_pin)
            source = build.read_receipt(fit.first.ISSUE / "receipt.json", build.K1)
            m, rows = old["size"]["n"], old["size"]["rows"]
            require(
                old["binding"]["bridge"] == build.K1
                and old["sid"] == source["files"]["sid"]
                and source["files"]["physical"] == doc["files"]["index"]
                and n == m,
                "wrong FIT drawings",
            )
            lookup = np.arange(n, dtype=np.int32)
        else:
            lookup = np.full(n, -1, np.int32)
            old = None
            root = None
            m = rows = 0
    graph = build.native(pool, gpath, doc, tail=role == "deployment")
    proof = k1._read(role, bpin, gpin)
    n, c = proof["drawings"], proof["bridges"]
    require(len(lookup) == n == len(graph[0]) - 1, "unmatched axes")

    def get(source, receipt, spec):
        def load(item):
            key, dtype, shape = item
            x = build.read(source, receipt, key, dtype, shape) if receipt else np.empty(shape, dtype)
            x.setflags(write=False)
            return x

        return tuple(pool.map(load, spec))

    prior = get(
        root,
        old,
        [
            ("ring_off", "<i4", (m + 1 if m else 0,)),
            ("ring", "u1", (rows, 24)),
            ("group", "u1", (rows,)),
            ("exposure", "<i4", (m, 2)),
        ],
    )
    bridge = get(k1.ROOT / role, proof, [("offsets", "<i4", (n + 1,)), ("u", "u1", (c,)), ("v", "u1", (c,))])
    if m:
        require(
            lookup.max() < m and prior[0][0] == 0 and prior[0][-1] == rows and np.diff(prior[0]).min() >= 0,
            "wrong inventory",
        )
    return (
        graph,
        bridge,
        prior,
        lookup,
        dict(bridge=bpin, graph=gpin, prior=prior_pin, deployment_only=role == "deployment"),
    )


def run(pool, role, profile):
    t = perf_counter()
    graph, bridge, prior, lookup, sources = inputs(pool, role)
    if profile:
        lookup = lookup[: 131073 if role == "fit" else 16385]
    ready = perf_counter()
    arrays, stats = generate(pool, graph, bridge, prior, lookup)
    built = perf_counter()
    print(role, stats, "loaded", ready - t, "project", built - ready, flush=True)
    if profile:
        return
    doc = dict(
        role=role,
        program=digest(__file__),
        ring_code=digest(cyclic.__file__),
        sources=sources,
        cached=int((lookup >= 0).sum()),
        files={},
        **stats,
    )
    with TemporaryDirectory(dir=ROOT) as tmp:
        path = Path(tmp)
        for key, x in arrays.items():
            dest = path / key
            x.tofile(dest)
            dest.chmod(0o400)
            doc["files"][key] = digest(dest)
        receipt = path / "receipt.json"
        receipt.write_text(json.dumps(doc, indent=2))
        receipt.chmod(0o400)
        require(not (ROOT / role).exists(), "existing role")
        path.rename(ROOT / role)
        print(role, digest(ROOT / role / "receipt.json"), "elapsed", perf_counter() - t, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["profile", "build", "deployment"])
    mode = parser.parse_args().stage
    ROOT.mkdir(exist_ok=True)
    roles = {
        "profile": ["fit", "w1"],
        "build": ["fit", "history", "prospective", "w1"],
        "deployment": ["deployment"],
    }
    with usage.Scope() as scope, ThreadPoolExecutor(max_workers=min(4, grant())) as pool:
        for role in roles[mode]:
            run(pool, role, mode == "profile")
    print(usage.process(), scope.report())
