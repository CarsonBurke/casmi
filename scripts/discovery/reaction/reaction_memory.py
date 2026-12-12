"""Complementary single-cut observations on training targets and identical-support rivals."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from numba import njit

from casmi import chem, usage
from casmi.compile_cache import grant
from scripts.discovery import atom_bridge_store as bridges
from scripts.discovery import atom_measurement_release as physical
from scripts.discovery import atom_twins_census as inventory
from scripts.discovery import writer_balanced as archive
from scripts.discovery.masked_partners_build import _mix
from scripts.discovery.refit_model_data import digest, require, sha

ROOT = Path("data/tmp/discovery_reaction_memory_20261212")
H = chem.MONOISOTOPIC["H"]
PROTON = H - chem.ELECTRON
MIN_SIDE = 60.0
MASS_WINDOW = 0.0002


@njit(cache=True)
def directed(atom, bond):
    """At edge e endpoint a, hash the neighborhood on a's side, excluding e."""
    fields = np.empty((len(bond), 2, 3), np.uint64)
    sums = np.empty(len(atom), np.uint64)
    for i, w in enumerate(bond):
        for side in range(2):
            a = (w >> (8 * side)) & 255
            fields[i, side, 0] = _mix(atom[a] + 1)
    for level in range(2):
        sums[:] = 0
        for i, w in enumerate(bond):
            code = np.uint64(w >> 16)
            for side in range(2):
                a = (w >> (8 * side)) & 255
                sums[a] += _mix(fields[i, 1 - side, level] + code)
        for i, w in enumerate(bond):
            code = np.uint64(w >> 16)
            for side in range(2):
                a = (w >> (8 * side)) & 255
                other = _mix(fields[i, 1 - side, level] + code)
                fields[i, side, level + 1] = _mix(sums[a] - other + _mix(fields[i, side, level]))
    return fields


@njit(cache=True)
def unique_split(mass, i):
    low = min(mass[i, 0], mass[i, 1])
    if low < MIN_SIDE:
        return False
    width = 2 * max(0.003, 1.0e-5 * (mass[i, 0] + mass[i, 1] + PROTON))
    # Any two hydrogen shifts may differ by as many as six hydrogen masses.
    for j in range(len(mass)):
        for side in range(2):
            if j == i and mass[i, side] == low and mass[i, 1 - side] != low:
                continue
            d = mass[j, side] - low
            h = round(d / H)
            if -6 <= h <= 6 and abs(d - h * H) <= width:
                return False
    return True


@njit(cache=True, nogil=True)
def project(start, stop, ids, offset, graph, k1, hashes, split):
    ao, bo, atoms, bonds = graph
    off, u, v, mass = k1
    for t in range(start, stop):
        row = ids[t]
        native = mass[off[row] : off[row + 1]]
        atom = atoms[ao[row] : ao[row + 1]]
        bond = bonds[bo[row] : bo[row + 1]]
        env = directed(atom, bond)
        for j in range(len(native)):
            if not unique_split(native, j):
                continue
            e = off[row] + j
            side = int(native[j, 1] < native[j, 0])
            light = v[e] if side else u[e]
            heavy = u[e] if side else v[e]
            for b, w in enumerate(bond):
                a, c = w & 255, (w >> 8) & 255
                if (a == light and c == heavy) or (a == heavy and c == light):
                    code = np.uint64(w >> 16)
                    if code == 1 or code == 5:
                        k = offset[t] + j
                        split[k, 0] = native[j, side]
                        split[k, 1] = native[j, 1 - side]
                        for r in range(3):
                            left = env[b, int(c == light), r]
                            right = env[b, int(c == heavy), r]
                            hashes[k, r] = _mix(_mix(left + code) + right)
                    break
            else:
                raise ValueError("cut is not a bonded pair")


@njit(cache=True)
def hit(scan, side, other, z, peaks):
    """Detect a product and the loss equated to the opposite side by the same H shift."""
    off, mz, amplitude, precursor = peaks
    p = precursor[scan]
    tol = max(0.003, p * 1.0e-5)
    best = 0
    target = side + z * PROTON
    for i in range(off[scan], off[scan + 1]):
        if amplitude[i] < 0.01:
            continue
        d = mz[i] - target
        if abs(d) > 3 * H + tol:
            continue
        shift = round(d / H) * H
        error = max(abs(d - shift), abs(p - mz[i] - other + shift))
        if error <= tol:
            if amplitude[i] >= 0.05 and error <= 0.5 * tol:
                return 2
            best = 1
    return best


@njit(cache=True, nogil=True)
def observe(
    start, stop, rows, ids, offset, split, total, queries, peaks, owner, site, rival, mode, marked, reliable
):
    owner_off, adducts = queries
    off, mz, power, precursor = peaks
    for i in range(start, stop):
        row = rows[i]
        a = ids[i, 0]
        b = ids[i, 1]
        lo, hi = owner_off[row], owner_off[row + 1]
        scans = np.empty(hi - lo, np.int32)
        for sign in (0, 1):
            z = 1 if sign == 0 else -1
            source = 6 if sign == 0 else 19
            n = 0
            count = 0
            for s in range(lo, hi):
                p = precursor[s]
                if (
                    adducts[s] != source
                    or abs(p - total[a] - z * PROTON) > max(0.003, 1.0e-5 * p)
                    or off[s + 1] - off[s] < 4
                ):
                    continue
                scans[n] = s
                n += 1
                for j in range(off[s], off[s + 1]):
                    if power[j] >= 0.01:
                        count += 1
            if n == 0:
                continue
            for j in range(offset[a], offset[a + 1]):
                if split[j, 0] == 0:
                    continue
                k = 2 * j + sign
                owner[k] = i
                site[k] = j
                left, right = split[j, 0], split[j, 1]
                opportunity = (
                    sign
                    + 2 * int(n >= 3)
                    + 4 * int(count >= 30)
                    + 8 * int(total[a] > 350)
                    + 16 * int(left < 0.28 * total[a])
                )
                mode[k] = opportunity
                for direction in range(2):
                    strength = 0
                    for r in range(n):
                        strength += hit(scans[r], split[j, direction], split[j, 1 - direction], z, peaks)
                        if strength >= 2:
                            break
                    marked[k] |= int(strength >= 1) << direction
                    reliable[k] |= int(strength >= 2) << direction
                for t in range(offset[b], offset[b + 1]):
                    if abs(split[t, 0] - left) <= MASS_WINDOW and abs(split[t, 1] - right) <= MASS_WINDOW:
                        if rival[k] != -1:
                            raise ValueError("ambiguous rival site")
                        rival[k] = t


def data(pool):
    build = inventory.native
    menu, y = inventory.inputs.fit()
    rows = np.flatnonzero(y.train)
    target = y.target[rows]
    actual = menu.groups[rows, target]
    valid = menu.groups[rows] == actual[:, None]
    valid[np.arange(len(rows)), target] = False
    rival = np.where(valid, menu.native[rows], -np.inf).argmax(1)
    have = valid.any(1)
    graph_root = build.graphs.ROOT / "fit"
    doc = build.read_receipt(graph_root / "receipt.json", inventory.PIN)
    require(menu.identity() == doc["menu"], "modified menu")
    index = build.read(graph_root, doc, "index", "<i4", (doc["counts"]["index"],)).reshape(menu.valid.shape)
    graph_id = np.column_stack([index[rows, target], np.where(have, index[rows, rival], 0)])
    require((graph_id[:, 0] > 0).all() and (graph_id[have, 0] != graph_id[have, 1]).all(), "duplicate rival")
    # Reuse the unique drawing coordinates for all graph appearances.
    uid, mapping = np.unique(np.r_[0, graph_id.ravel()], return_inverse=True)
    mapping = mapping[1:].reshape(graph_id.shape)
    require(uid[0] == 0 and len(np.unique(mapping[:, 0])) == len(rows), "non-unique donor drawing")
    inputs = dict(
        rows=rows,
        owners=menu.owners[rows],
        family=y.family[rows],
        fold=y.folds[rows],
        formula=actual,
        sid=menu.sid[rows, target],
        rival_sid=np.where(have, menu.sid[rows, rival], -1),
        gap=np.where(have, menu.native[rows, target] - menu.native[rows, rival], 0),
    )
    full = menu.owners
    del menu, y, valid
    graph = build.native(pool, graph_root, doc)
    x = physical.load("fit")
    pin = physical.PINS["fit"]
    proof = build.read_receipt(physical.store.ROOT / "fit" / "receipt.json", pin)
    require(
        np.array_equal(full, x.owners) and proof["vocab"][6] == "[M+H]+" and proof["vocab"][19] == "[M-H]-",
        "wrong acquisition",
    )
    d = bridges._read("fit", bridges.PINS["fit"], inventory.PIN)
    n = d["drawings"] + 1
    e = d["bridges"]
    layout = {
        "offsets": ("<i4", (n,)),
        "u": ("u1", (e,)),
        "v": ("u1", (e,)),
        "mass": ("<f4", (e, 2)),
        "total": ("<f4", (n - 1,)),
    }

    def read(k):
        return build.read(bridges.ROOT / "fit", d, k, *layout[k])

    off, u, v, mass, total = pool.map(read, layout)
    require(off[-1] == e and len(off) == len(graph[0]) and len(total) + 1 == len(off), "disconnected release")
    return inputs, uid, mapping, graph, (off, u, v, mass), total[uid], x


def run(scope, pool):
    inputs, uid, ids, graph, k1, total, x = data(pool)
    off = k1[0]
    offset = np.r_[0, np.cumsum(off[uid + 1] - off[uid], dtype=np.int64)]
    size = offset[-1]
    print("ready", len(uid), size, usage.process(), flush=True)
    hashes = np.zeros((size, 3), np.uint64)
    split = np.zeros((size, 2), np.float32)
    n = 2 * size
    owner = np.full(n, -1, np.int32)
    site = np.empty(n, np.int32)
    rival = np.full(n, -1, np.int32)
    mode, marked, reliable = np.zeros((3, n), np.uint8)
    rows = inputs["rows"]

    def build(a, b):
        project(a, b, uid, offset, graph, k1, hashes, split)

    def acquire(a, b):
        observe(
            a,
            b,
            rows,
            ids,
            offset,
            split,
            total,
            (x.owner_offsets, x.adduct),
            (x.peak_off, x.mz, x.intensity, x.pmz),
            owner,
            site,
            rival,
            mode,
            marked,
            reliable,
        )

    times = {}
    for f, n in ((build, len(uid)), (acquire, len(rows))):
        t = perf_counter()
        f(0, 1)
        warm = perf_counter()
        f(1, 2048)
        full = perf_counter()
        list(pool.map(lambda a, f=f, n=n: f(a, min(a + 512, n)), range(2048, n, 512)))
        times[f.__name__] = [warm - t, full - warm, perf_counter() - full]
        print(f.__name__, times[f.__name__], usage.process(), flush=True)
    keep = owner >= 0
    owner, site, rival, mode, marked, reliable = (
        v[keep] for v in (owner, site, rival, mode, marked, reliable)
    )
    common = rival >= 0
    selected = np.unique(np.r_[site, rival[common]])
    site = np.searchsorted(selected, site).astype(np.int32)
    rival[common] = np.searchsorted(selected, rival[common])
    hashes = hashes[selected]
    split = split[selected]
    require((split >= MIN_SIDE).all() and np.array_equal(reliable & marked, reliable), "invalid outcome")
    changed = common & (hashes[site, 2] != hashes[rival, 2])
    counts = {}
    for name, m in dict(
        valid=owner >= 0,
        common=common,
        changed=changed,
        positive=changed & (marked != 0),
        strong=changed & (reliable != 0),
    ).items():
        counts[name] = dict(
            owners=len(np.unique(owner[m])), hits=np.bincount(marked[m], minlength=4).tolist()
        )
    print(counts, flush=True)
    ROOT.mkdir(exist_ok=True)
    payload = archive.save(
        ROOT / "events.npz",
        **inputs,
        hashes=hashes,
        split=split,
        owner=owner,
        site=site,
        rival=rival,
        mode=mode,
        marked=marked,
        reliable=reliable,
    )
    archive.publish(
        ROOT / "events.json",
        scope,
        payload=payload,
        program=digest(__file__),
        owners=sha(inputs["owners"]),
        menu=inventory.inputs.MENU,
        target=inventory.inputs.TARGET,
        graph=inventory.PIN,
        k1=bridges.PINS["fit"],
        measurements=physical.PINS["fit"],
        counts=counts,
        times=times,
        graphs=len(uid) - 1,
        sites=int(size),
        rivals=int((ids[:, 1] > 0).sum()),
    )


if __name__ == "__main__":
    with usage.Scope() as scope, ThreadPoolExecutor(max_workers=min(4, grant())) as pool:
        run(scope, pool)
