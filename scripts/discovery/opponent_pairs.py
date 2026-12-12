"""Order-invariant K1 comparisons on immutable, answer-free nomination axes."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from numba import njit
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import atom_contest_data as menus
from scripts.discovery import head_contest as one
from scripts.discovery import path_archive
from scripts.discovery.refit_model_data import digest, require, sha
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = Path("data/tmp/discovery_opponent_20261212")
IO = menus.inputs.archive
NAMES = (
    "atom",
    "side",
    "cuts",
    "cut_gap",
    "shared",
    "changed",
    "exclusive",
    "imbalance",
    "strong",
    "strong_gap",
    "changed_strong",
)
CONTEXT = ("pmz", "negative", "scans", "peaks", "bright", "known_energy", "mean_energy")


@njit(cache=True)
def overlap(a, b):
    """Dice on multisets of atom codes or rounded directed fragment masses."""
    if len(a) + len(b) == 0:
        return 1.0
    i = j = shared = 0
    while i < len(a) and j < len(b):
        if a[i] == b[j]:
            shared += 1
            i += 1
            j += 1
        elif a[i] < b[j]:
            i += 1
        else:
            j += 1
    return 2.0 * shared / (len(a) + len(b))


@njit(cache=True)
def mix(left, right):
    x = (np.uint64(left) << np.uint64(32)) + np.uint64(right)
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


@njit(cache=True)
def project(ids, mz, weights, bright, atom_off, atom, off, mass, u, v):
    """One sparse range join per owner, using the incumbent head-contest convention."""
    result = np.zeros((len(ids), 11), np.float32)
    reference = np.zeros(len(mz), np.uint64)
    work = np.zeros_like(reference)
    found = np.empty(len(mz), np.int64)
    head_atoms = np.sort(atom[atom_off[ids[0]] : atom_off[ids[0] + 1]])
    head_mass = np.sort(np.rint(mass[off[ids[0]] : off[ids[0] + 1]].flatten().astype(np.float64) * 1000))
    head_sum = 0.0
    head_count = 0
    for j in range(len(ids)):
        d = ids[j]
        if d <= 0:
            continue
        start = atom_off[d]
        a, z = off[d], off[d + 1]
        codes = np.sort(atom[start : atom_off[d + 1]])
        sides = np.sort(np.rint(mass[a:z].flatten().astype(np.float64) * 1000))
        touched = 0
        for e in range(a, z):
            for flip in range(2):
                left, right = atom[start + u[e]], atom[start + v[e]]
                h = mix(left, right) if flip == 0 else mix(right, left)
                for k in range(-1, 2):
                    q = mass[e, flip] + k * 1.00782503
                    tol = max(0.003, q * 1e-5)
                    i = np.searchsorted(mz, q - tol)
                    while i < len(mz) and mz[i] <= q + tol:
                        if work[i] == 0:
                            found[touched] = i
                            touched += 1
                        work[i] += h
                        i += 1
        shared = changed = exclusive = 0.0
        bright_shared = bright_exclusive = changed_strong = 0
        for r in range(touched):
            i = found[r]
            if j == 0:
                reference[i] = work[i]
                head_sum += weights[i]
                head_count += int(bright[i])
            if reference[i]:
                shared += weights[i]
                bright_shared += int(bright[i])
                if work[i] != reference[i]:
                    changed += weights[i]
                    changed_strong |= int(bright[i])
            else:
                exclusive += weights[i]
                bright_exclusive += int(bright[i])
            work[i] = 0
        lost = max(0.0, head_sum - shared)
        opposed = head_count - bright_shared
        result[j, 0] = overlap(head_atoms, codes)
        result[j, 1] = overlap(head_mass, sides)
        result[j, 2] = (len(head_mass) + len(sides)) / 4
        result[j, 3] = abs(len(head_mass) - len(sides)) / 2
        result[j, 4] = shared
        result[j, 5] = changed
        result[j, 6] = exclusive + lost
        result[j, 7] = abs(exclusive - lost)
        result[j, 8] = bright_exclusive + opposed
        result[j, 9] = abs(bright_exclusive - opposed)
        result[j, 10] = changed_strong
    return result


def symmetric(d):
    n, a, b = (d[k].astype(float) for k in ("bridges", "exclusive", "lost"))
    s, t = d["strong"], d["opposed"]
    return np.stack(
        (
            d["environment"],
            d["side"],
            (n + n[:, :1]) / 2,
            abs(n - n[:, :1]),
            d["shared"],
            d["changed"],
            a + b,
            abs(a - b),
            s + t,
            abs(s - t),
            d["changed_strong"],
        ),
        -1,
    ).astype(np.float32)


def context(x, i):
    a, b = x.owner_offsets[i : i + 2]
    assert b > a
    begin = x.peak_off[a]
    raw = x.intensity[begin : x.peak_off[b]]
    sizes = np.diff(x.peak_off[a : b + 1])
    high = np.maximum.reduceat(raw.astype(float), x.peak_off[a:b] - begin)
    strong = raw >= np.repeat(high, sizes) * 0.1
    ce = x.ce[a:b]
    known = ce > 0
    return (
        np.median(x.pmz[a:b]),
        np.mean(x.charge[a:b] < 0),
        b - a,
        len(raw),
        strong.sum(),
        known.any(1).mean(),
        ce[known].mean() if known.any() else 0,
    )


def geometry(menu):
    role = menu.role
    g, b = one.graphs, one.bridges
    doc = read_receipt(g.ROOT / role / "receipt.json", g.PINS[role])
    require(doc["menu"] == menu.identity() and list(menu.sid.shape) == doc["shape"], "different graph")
    bridge = b._read(role, b.PINS[role], g.PINS[role])

    def array(root, proof, key, dtype, *shape):
        return path_archive.Column(role, root / role / key, proof["files"][key], dtype, shape).read()[0]

    ix, ao, atoms = (array(g.ROOT, doc, k, "<i4", doc["counts"][k]) for k in ("index", "atom_off", "atom"))
    count = bridge["bridges"]
    off = array(b.ROOT, bridge, "offsets", "<i4", len(ao))
    mass = array(b.ROOT, bridge, "mass", "<f4", count, 2)
    u, v = (array(b.ROOT, bridge, k, "u1", count) for k in ("u", "v"))
    require(off[-1] == count and np.array_equal(ix.reshape(menu.sid.shape) > 0, menu.valid), "support")
    return ix.reshape(menu.sid.shape), (ao, atoms, off, mass, u, v)


def source(role):
    if role == "fit":
        from scripts.discovery import fit_routes_menu as fit

        m = fit.load(menus.inputs.MENU)
        menu = menus.inputs.Menu(
            role, m.owners, m.sid, m.groups, m.valid, m.scores.astype(np.float32), m.native
        )
        # Stable owner sampling. No truth availability filter.
        key = menu.owners.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)
        ids = np.flatnonzero((key >> 61) == 0)
        return menu, ids, np.broadcast_to(np.arange(128), menu.valid.shape)
    menu = menus.inputs.products()[role]
    head, scores = menus.axes(menu)
    order = np.lexsort((menu.sid, -np.where(menu.valid, scores, -np.inf)), axis=1)
    require(np.array_equal(order[:, :15][head >= 0], head[head >= 0] % 128), "different prefix")
    return menu, np.arange(len(menu.owners)), order


def check(x, i, ds, graph, actual):
    ao, atoms, off, mass, u, v = graph
    d = one.chemistry(
        x, i, ds, SimpleNamespace(atom_off=ao, atom=atoms), SimpleNamespace(offsets=off, mass=mass, u=u, v=v)
    )
    expected = symmetric({k: v[None] for k, v in d.items()})[0]
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-7)


def run(role, scope):
    ROOT.mkdir(exist_ok=True)
    program = digest(__file__)
    menu, ids, order = source(role)
    x = one.scans.load(role)
    require(np.array_equal(menu.owners, x.owners), "crossed scans")
    draws, graph = geometry(menu)
    order = order[ids]
    ds = np.take_along_axis(draws[ids], order, 1)
    group = np.take_along_axis(menu.groups[ids], order, 1)
    valid = ds > 0
    same = valid & (group == group[:, :1])
    pair = np.zeros((*ds.shape, len(NAMES)), np.float32)
    env = np.zeros((len(ids), len(CONTEXT)))
    count = 0
    for r, i in enumerate(ids):
        if not valid[r, 0]:
            continue
        peaks, weight, bright = one.spectrum(x, i)
        idx = peaks.argsort()
        env[r] = context(x, i)
        pair[r] = project(ds[r], peaks[idx], weight[idx], bright[idx], *graph)
        if count < 4:
            n = min(valid[r].sum(), 15)
            check(x, i, ds[r, :n], graph, pair[r, :n])
            count += 1
    require(count == 4 and digest(__file__) == program and np.isfinite(pair).all(), "incomplete")
    print(role, len(ids), valid.sum(), same.sum(), pair[:, 1].mean(0), usage.process(), flush=True)
    path = ROOT / (role + ".npz")
    pin = IO.save(
        path,
        ids=ids,
        owner=menu.owners[ids],
        order=order.astype(np.uint8),
        valid=valid,
        same=same,
        context=env,
        pair=pair,
    )
    IO.publish(
        path.with_suffix(".json"),
        scope,
        role=role,
        program=program,
        payload=pin,
        names=NAMES,
        context=CONTEXT,
        menu=menu.identity(),
        scan=x.sha256,
        graph=one.graphs.PINS[role],
        bridge=one.bridges.PINS[role],
        reference=digest(one.__file__),
        allow_evaluation=False,
    )


if __name__ == "__main__":
    require(sys.argv[1:] in (["history"], ["prospective"], ["fit"]), "role")
    with usage.Scope() as scope, threadpool_limits(limits=1):
        run(sys.argv[1], scope)
