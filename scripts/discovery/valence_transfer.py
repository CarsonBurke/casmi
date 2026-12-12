"""Transfer rooted pair chemistry onto the frozen 40125 C proposals before grading."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from numba import njit

from casmi import usage
from casmi.compile_cache import grant
from casmi.structure import certify, pickled
from scripts.discovery import valence_junction as junction
from scripts.discovery import valence_junction_fit as fit
from scripts.discovery import writer_balanced as writer
from scripts.discovery import writer_balanced_prices as incumbent
from scripts.discovery.frontier_repair import _component
from scripts.discovery.refit_model_data import require
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = Path("data/tmp/discovery_valence_transfer_20261212")
IO = junction.io
VA = junction.audit.va
HELD = "c7c69c5e64d725cf1735c2371b4e51b265c69cfea78420c5671c0719792254ef"
PRICES = "c32ae37df432b7a01dde921765760fcaaf4c31a941fbc9abcc6cbcca1b48fcf7"
RENDER = dict(
    history="3d0c05fba1865821016bc291d8fcf182b75169a2cf0b20c957ebe499e3f3ef69",
    prospective="d0c4f5ed97d5ae6abf051a9ace18ca509f3ab9626605bfdaaabc795470e92914",
)


def binding():
    return dict(
        source=IO.digest(__file__),
        junction=IO.digest(junction.__file__),
        held=HELD,
        prices=PRICES,
        render=RENDER,
        archive=junction.audit.bank.ARCHIVE,
        bank=junction.audit.BANK,
        promotion=False,
        roles=list(writer.ROLES),
    )


@njit(cache=True)
def tags(data, off, keys):
    hashed = np.empty(len(keys), np.uint64)
    for j, k in enumerate(keys):
        hashed[j] = certify.digest(data[off[k] : off[k + 1]])
    return hashed


def directory(table, bank):
    key = table["terminal"][:, :2]
    keys = np.unique(key)
    count = np.zeros(len(table["off"]) - 1, np.int32)
    count[bank["keys"]] = bank["counts"].sum(0)
    owner = np.repeat(np.arange(len(table["route"])), np.diff(table["terminal_off"]))
    source = np.full(len(count), -1, np.int32)
    source[key.ravel()] = np.repeat(owner, 2)
    raw, off = table["data"], table["off"]
    hashed = tags(raw, off, keys)
    order = np.argsort(hashed)
    return raw, off, hashed[order], keys[order], count, source


@njit(cache=True)
def lookup(code, data, off, hashes, keys):
    h = certify.digest(code)
    j = np.searchsorted(hashes, h)
    while j < len(hashes) and hashes[j] == h:
        k = keys[j]
        if np.array_equal(data[off[k] : off[k + 1]], code):
            return k
        j += 1
    return -1


@njit(cache=True)
def joints(atom, edges, feat, archive):
    data, off, hashes, keys, count, source = archive
    n = len(atom)
    result = np.empty((len(edges), 2), np.int32)
    if n < 6:
        return result[:0]
    labels = np.empty(n, np.int64)
    for i in range(n):
        z = pickled.ATOMIC_NUMBERS[atom[i, 0]]
        if z <= 1:
            return result[:0]
        labels[i] = (
            z
            + ((int(atom[i, 3]) + 16) << 8)
            + (int(atom[i, 2]) << 13)
            + IO.RING * (atom[i, 5] > 0)
            + IO.AROMATIC * int(atom[i, 4])
        )
    ind, nbr, edge = certify.csr_of(n, edges, np.arange(len(edges)))
    queue = np.empty(n, np.int64)
    seen = np.empty(n, np.bool_)
    k = 0
    for j in range(len(edges)):
        if feat[j, 0] != 1 or feat[j, 2]:
            continue
        u, v = edges[j]
        seen[:] = False
        a = _component(u, ind, nbr, edge, j, j, seen, queue)
        if min(a, n - a) < max(3, (n + 2) // 3):
            continue
        if seen[v] or _component(v, ind, nbr, edge, j, j, seen, queue[a:]) != n - a:
            return result[:0]
        x = lookup(VA._write(labels, edges, feat, queue[:a], u), data, off, hashes, keys)
        if x < 0:
            continue
        y = lookup(VA._write(labels, edges, feat, queue[a:], v), data, off, hashes, keys)
        if y < 0 or (source[x] == source[y] and count[x] == count[y] == 1):
            continue
        result[k, 0], result[k, 1] = min(x, y), max(x, y)
        k += 1
    return result[:k]


@njit(cache=True, nogil=True)
def batch(indices, ao, atom, bo, bond, feat, archive):
    width = 0
    for i in indices:
        width += bo[i + 1] - bo[i]
    out = np.empty((width, 3), np.int32)
    cursor = 0
    for i in indices:
        left, right = bo[i], bo[i + 1]
        pairs = joints(atom[ao[i] : ao[i + 1]], bond[left:right], feat[left:right], archive)
        for row in pairs:
            out[cursor, 0] = i
            out[cursor, 1] = row[0]
            out[cursor, 2] = row[1]
            cursor += 1
    return out[:cursor].copy()


def paths(columns, index, archive):
    ids = np.unique(index[index > 0]) - 1
    require(len(ids) > 0 and not columns.status[ids].any(), "invalid C dictionary")

    def work(group):
        return batch(
            group, columns.atom_off, columns.atom, columns.bond_off, columns.bond, columns.bond_feat, archive
        )

    start = perf_counter()
    chunks = [work(ids[::64])]
    elapsed = perf_counter() - start
    print("profile", len(ids[::64]), len(chunks[0]), elapsed, flush=True)
    require(elapsed < 28, "unexpected compilation or contact cost")
    rest = ids[np.arange(len(ids)) % 64 != 0]
    with ThreadPoolExecutor(grant()) as pool:
        chunks.extend(pool.map(work, (rest[i : i + 1024] for i in range(0, len(rest), 1024))))
    records = np.concatenate(chunks)
    order = np.argsort(records[:, 0], kind="stable")
    return records[order], elapsed


def expand(index, records):
    """Recover each physical dictionary once, then expand only the query-facing incidences."""
    off = np.r_[0, np.bincount(records[:, 0] + 1, minlength=index.max() + 1).cumsum()]
    count = np.diff(off)[index.ravel()]
    positions = np.repeat(np.arange(len(count)), count)
    pointers = off[index.ravel()] - np.r_[0, count.cumsum()[:-1]]
    return positions, np.arange(len(positions)) + pointers[positions]


def transfer(role, table, bank, archive, shape, beta):
    t0 = perf_counter()
    root = writer.ROOT / role
    doc = incumbent.inputs.read(role, "render", RENDER[role])
    db, x, prices = incumbent.sealed(role, PRICES)
    live = np.isfinite(prices.external[:, 128:256])
    index = np.where(live, x.index[:, :128], 0)
    require((index[live] > 0).all() and db.values.shape[1:] == (96, 16), "invalid active C projection")
    graph = writer.load(root / "columns.npz", doc["graph"])
    records, wall = paths(graph, index, archive)
    del graph
    at, which = expand(index, records)
    pairs, back = np.unique(records[:, 1:], axis=0, return_inverse=True)
    require(
        len(pairs) > 0 and np.array_equal(records[which, 0] + 1, index.ravel()[at]), "wrong dictionary join"
    )
    # Order-invariant per-drawing chemistry. Use only the all-term fit slopes.
    size = table["data"][table["off"][pairs]]
    counts = archive[-2][pairs]
    rep = np.sort(np.log(counts), axis=1)
    small = size.min(1)
    individual = np.column_stack((small, small / size.sum(1), rep.sum(1), rep, (counts > 1).sum(1)))
    local = junction.pair_features(shape, table["terminal"][:, :2], pairs)
    chemical = np.column_stack((individual, local)) @ beta[: len(junction.CHEMISTRY)]
    seed = back.ravel()[which]
    mass = np.zeros(len(shape))
    mass[bank["keys"]] = bank["inventory"][:, :16].astype(float) @ junction.ELEMENT_MASSES
    values = np.sort(mass[pairs], axis=1)[seed]
    r = at // 128
    code = np.rec.fromarrays((r, values[:, 0], values[:, 1]), names=("owner", "a", "b"))
    _, chosen, reverse = np.unique(code, return_index=True, return_inverse=True)
    obs = junction.marks(db.values, r[chosen], values[chosen], junction.ELEMENT_MASSES[1], junction.ELECTRON)
    physical = obs @ beta[len(junction.CHEMISTRY) :]
    out = np.full((3, index.size), -np.inf)
    a, b = chemical[seed], physical[reverse.ravel()]
    for j, increment in enumerate((a, b, a + b)):
        np.maximum.at(out[j], at, increment)
    out = out.reshape(3, *index.shape)
    require(
        np.array_equal(np.isfinite(out[0]), np.isfinite(out[2])) and not np.isfinite(out[:, ~live]).any(),
        "unauthorized shift",
    )
    pin = writer.save(ROOT / (role + ".npz"), increments=out, index=index, owners=db.owners)
    return dict(
        payload=pin,
        drawings=len(np.unique(index[live])),
        active=int(live.sum()),
        profile=wall,
        pairs=len(pairs),
        incidences=len(at),
        supported=int(np.isfinite(out[0]).sum()),
        elapsed=perf_counter() - t0,
    )


def run():
    doc = read_receipt(fit.ROOT / "held.json", HELD)
    require(doc["binding"] == fit.binding(), "different linear model")
    beta = np.mean([line["beta"][fit.ARMS.index("all")] for line in doc["trace"]], axis=0)
    table = VA.load(junction.audit.bank.ARCHIVE)
    bank = junction.audit.bank.load(junction.audit.BANK)
    archive = directory(table, bank)
    shape = junction.encode(table)
    reports = {}
    for role in writer.ROLES:
        reports[role] = transfer(role, table, bank, archive, shape, beta[len(junction.NATIVE) :])
        print(role, reports[role], flush=True)
    return dict(binding=binding(), reports=reports)


if __name__ == "__main__":
    with usage.Scope() as scope:
        result = run()
    result.update(scope=scope.report(), process=usage.process())
    print(result["process"])
    IO.stamp(ROOT / "projection.json", result)
