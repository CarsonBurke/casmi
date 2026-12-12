"""Project signed component inventories, with a linear spanning-tree fallback on native graph words."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from numba import njit

from casmi import chem, usage
from casmi.compile_cache import grant
from scripts.discovery import atom_context_store as graphs
from scripts.discovery import path_archive
from scripts.discovery.refit_model_data import digest, require
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = Path("data/tmp/discovery_atom_bridge_20261212")
K1 = "d0a1bca582274c2208c45a53e8f5aa2ca005b5877e5adfb39911459f4d54e038"
MASSES = chem.ELEMENT_MASSES


def read(root, doc, key, dtype, shape):
    return path_archive.Column("bridge", root / key, doc["files"][key], dtype, shape).read()[0]


def native(pool, root, doc, tail=False):
    def load(k):
        x = read(root, doc, k, "<i4", (doc["counts"][k],))
        if tail and k.endswith("_off"):
            x = np.r_[np.int32(0), x]
        x.setflags(write=False)
        return x

    atom, bond, ao, bo = pool.map(load, ("atom", "bond", "atom_off", "bond_off"))
    require(len(ao) == len(bo) and ao[-1] == len(atom) and bo[-1] == len(bond), "native extents")
    return ao, bo, atom, bond


def inventory(pool, root, doc, n, c):
    layout = dict(whole=("u1", (n, 24)), cuts=("u1", (c, 24)), cut_off=("<i4", (n + 1,)))

    def load(k):
        return read(root, doc, k, *layout[k])

    return tuple(pool.map(load, layout))


def empty():
    arrays = (np.empty((0, 24), np.uint8), np.empty((0, 24), np.uint8), np.zeros(1, np.int32))
    for a in arrays:
        a.setflags(write=False)
    return arrays


@njit(cache=True, nogil=True)
def topology(lo, hi, ao, bo, bond, keep, count, changed):
    """Lowlinks on actual native connectivity, including metal/dative cyclic edges."""
    adj = np.empty((128, 8), np.int32)
    degree = np.empty(128, np.int32)
    entered = np.empty_like(degree)
    low = np.empty_like(degree)
    parent = np.empty_like(degree)
    edge = np.empty_like(degree)
    for row in range(lo, hi):
        n = ao[row + 1] - ao[row]
        if not n:
            continue
        if n > 128:
            raise ValueError("oversized graph")
        for x in range(n):
            entered[x] = -1
            degree[x] = 0
        for j in range(bo[row], bo[row + 1]):
            w = bond[j]
            u, v = w & 255, (w >> 8) & 255
            if u >= n or v >= n or u == v or degree[u] >= 8 or degree[v] >= 8:
                raise ValueError("invalid native edge")
            adj[u, degree[u]] = adj[v, degree[v]] = j
            degree[u] += 1
            degree[v] += 1
        u = 0
        entered[0] = low[0] = 0
        parent[0] = edge[0] = -1
        tick = 1
        while u >= 0:
            if degree[u]:
                degree[u] -= 1
                j = adj[u, degree[u]]
                if j == edge[u]:
                    continue
                w = bond[j]
                v = (w & 255) ^ ((w >> 8) & 255) ^ u
                if entered[v] == -1:
                    entered[v] = low[v] = tick
                    tick += 1
                    parent[v] = u
                    edge[v] = j
                    u = v
                else:
                    low[u] = min(low[u], entered[v])
            else:
                v = parent[u]
                if v >= 0:
                    if low[u] > entered[v]:
                        keep[edge[u]] = True
                        count[row + 1] += 1
                    low[v] = min(low[v], low[u])
                u = v
        if tick != n:
            raise ValueError("disconnected native graph")
        for j in range(bo[row], bo[row + 1]):
            if keep[j] != (bond[j] >> 16 <= 8):
                changed[row] += 1


@njit(cache=True, inline="always")
def _mass(row):
    z = 0.0
    for i in range(16):
        z += row[i + 8] * MASSES[i]
    return z


@njit(cache=True, nogil=True)
def project(lo, hi, ao, bo, atoms, bonds, whole, cuts, off, lookup, keep, offset, u, v, mass, total):
    # The traversal is needed for side masses only on graphs lacking an inventory.
    adj = np.empty((128, 8), np.int32)
    degree = np.empty(128, np.int32)
    parent = np.empty(128, np.int32)
    order = np.empty(128, np.int32)
    subtotal = np.empty(128, np.float64)
    for i in range(lo, hi):
        n = ao[i + 1] - ao[i]
        p = offset[i]
        old = lookup[i]
        if n == 0:
            if i != 0 or p != offset[i + 1]:
                raise ValueError("unexpected empty graph")
            total[i] = 0.0
            continue
        if n > 128 or offset[i + 1] - p >= n:
            raise ValueError("invalid bridge count")
        if old >= 0:
            if whole[old, 0] or whole[old, 5] != n or off[old + 1] - off[old] != offset[i + 1] - p:
                raise ValueError("different inventory geometry")
            a = _mass(whole[old])
            j = off[old]
        else:
            a = 0.0
            j = 0
            for t in range(n):
                w = atoms[ao[i] + t]
                subtotal[t] = MASSES[w & 15] + MASSES[1] * ((w >> 7) & 15)
                a += subtotal[t]
                parent[t] = -1
                degree[t] = 0
            if p != offset[i + 1]:
                for k in range(bo[i], bo[i + 1]):
                    w = bonds[k]
                    x, y = w & 255, (w >> 8) & 255
                    if x >= n or y >= n or degree[x] >= 8 or degree[y] >= 8:
                        raise ValueError("invalid graph")
                    adj[x, degree[x]] = y
                    adj[y, degree[y]] = x
                    degree[x] += 1
                    degree[y] += 1
                order[0] = parent[0] = 0
                m = 1
                for k in range(n):
                    if k >= m:
                        raise ValueError("disconnected native graph")
                    x = order[k]
                    for z in range(degree[x]):
                        y = adj[x, z]
                        if parent[y] < 0:
                            order[m] = y
                            parent[y] = x
                            m += 1
                for k in range(n - 1, 0, -1):
                    x = order[k]
                    subtotal[parent[x]] += subtotal[x]
        total[i] = a
        for k in range(bo[i], bo[i + 1]):
            w = bonds[k]
            if not keep[k]:
                continue
            x, y = w & 255, (w >> 8) & 255
            if old >= 0:
                # K1 stores the component excluding native vertex zero first.
                # Return the original endpoint order in every graph table.
                if cuts[j, 4] != (1 + (((w >> 16) - 1) & 3)):
                    raise ValueError("unmatched native order")
                s = _mass(cuts[j])
                if cuts[j, 2] == y and cuts[j, 3] == x:
                    s = a - s
                elif cuts[j, 2] != x or cuts[j, 3] != y:
                    raise ValueError("unmatched native endpoints")
                j += 1
            elif parent[x] == y:
                s = subtotal[x]
            elif parent[y] == x:
                s = a - subtotal[y]
            else:
                raise ValueError("non-tree bridge", i, k, x, y, n, old)
            if not 0.0 < s < a:
                raise ValueError("impossible component mass")
            u[p] = x
            v[p] = y
            mass[p, 0] = s
            mass[p, 1] = a - s
            p += 1
        if p != offset[i + 1]:
            raise ValueError("missing edge")


def generate(pool, graph, prior, lookup):
    ao, bo, atom, bond = graph
    n = len(lookup)
    keep = np.zeros(int(bo[n]), np.bool_)
    offset = np.zeros(n + 1, np.int32)
    changed = np.zeros(n, np.int32)

    def partition(start):
        topology(start, min(start + 32768, n), ao, bo, bond, keep, offset, changed)

    list(pool.map(partition, range(0, n, 32768)))
    np.cumsum(offset, out=offset)
    lookup[changed > 0] = -1
    print("topology overrides", np.count_nonzero(changed), int(changed.sum()), flush=True)
    c = int(offset[-1])
    output = dict(
        offsets=offset,
        u=np.empty(c, np.uint8),
        v=np.empty(c, np.uint8),
        mass=np.empty((c, 2), np.float32),
        total=np.empty(n, np.float32),
    )

    def task(start):
        project(start, min(start + 32768, n), ao, bo, atom, bond, *prior, lookup, keep, *output.values())

    list(pool.map(task, range(0, n, 32768)))
    return output


def publish(role, pin, arrays, parent, lookup, started):
    doc = dict(
        role=role,
        graph=pin,
        prior=parent,
        program=digest(__file__),
        masses=MASSES.tolist(),
        cached=int((lookup >= 0).sum()),
        drawings=len(lookup),
        bridges=len(arrays["u"]),
        hist=np.bincount(np.diff(arrays["offsets"])).tolist(),
        files={},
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
        require(not (ROOT / role).exists(), "existing bridge role")
        path.rename(ROOT / role)
        print(
            role,
            digest(ROOT / role / "receipt.json"),
            len(lookup),
            doc["cached"],
            doc["bridges"],
            len(doc["hist"]) - 1,
            perf_counter() - started,
            flush=True,
        )


def build(pool, role, profile):
    t = perf_counter()
    pin = graphs.PINS[role]
    root = graphs.ROOT / role
    doc = read_receipt(root / "receipt.json", pin)
    graph = native(pool, root, doc)
    n = doc["counts"]["atom_off"] - 1
    if role == "fit":
        from scripts.discovery import fit_routes_bridge as old

        proof = read_receipt(old.ISSUE / "receipt.json", K1)
        require(
            proof["files"]["physical"] == doc["files"]["index"]
            and proof["size"]["n"] == n
            and proof["binding"]["prefixes"]["masses"] == MASSES.tolist(),
            "unmatched FIT inventory",
        )
        prior = inventory(pool, old.ISSUE, proof, n, proof["size"]["c"])
        lookup = np.arange(n, dtype=np.int32)
    else:
        prior = empty()
        lookup = np.full(n, -1, np.int32)
    if profile:
        lookup = lookup[:131073]
    loaded = perf_counter()
    result = generate(pool, graph, prior, lookup)
    if profile:
        print("profile", role, len(lookup), len(result["u"]), loaded - t, perf_counter() - loaded, flush=True)
        if role == "fit":
            # Check independent tree side sums against the retained element inventories.
            reference = generate(pool, graph, empty(), np.full_like(lookup, -1))
            for k in result:
                require(np.array_equal(result[k], reference[k]), "different tree column " + k)
    else:
        publish(role, pin, result, K1 if role == "fit" else None, lookup, t)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("profile", "build"))
    profile = p.parse_args().stage == "profile"
    ROOT.mkdir(exist_ok=True)
    with usage.Scope() as scope, ThreadPoolExecutor(max_workers=min(grant(), 4)) as pool:
        for role in ("fit", "w1") if profile else ("fit", "history", "prospective", "w1"):
            build(pool, role, profile)
    print(usage.process(), scope.report())
