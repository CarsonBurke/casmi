"""Count all H-bridge products without materializing the complete edit expansion."""

import json
from time import perf_counter

import numpy as np
from numba import njit

from casmi import usage
from casmi.eval.transfer import checked
from casmi.inverse import completion_placement as law
from casmi.inverse.convergent_products import CODES
from scripts.discovery import atom_context_store as graphs
from scripts.discovery import rival_mask as blind
from scripts.discovery.refit_model_data import digest, require, sha

PIN = "78dcc93975ae6947d789cb4982d8181efb534861f55b544a7117ea6fd1888963"
ROOT = blind.ROOT
STRIDE = 256


def axes():
    plan = blind.load(PIN)
    root = graphs.ROOT / "fit"
    doc = json.loads(checked(root / "receipt.json", graphs.PINS["fit"]).read_bytes())
    m = blind.menus.load(blind.MENU)
    require(
        doc["menu"] == dict(role="fit", owners=sha(plan.owner), sid=sha(m.sid), groups=sha(m.groups))
        and doc["shape"] == list(m.sid.shape)
        and np.array_equal(m.sid[:, : plan.sid.shape[1]], plan.sid)
        and doc["widths"] == list(graphs.ATOM_SIZES)
        and doc["shifts"] == [0, 4, 7, 11, 16, 17, 19, 23, 26]
        and doc["disconnected"] == 0,
        "changed graph inventory",
    )

    def read(k):
        return np.memmap(checked(root / k, doc["files"][k]), "<i4", "r", shape=(doc["counts"][k],))

    index = read("index").reshape(m.sid.shape)[:, : plan.sid.shape[1]]
    sid, first, rec = np.unique(plan.sid.ravel(), return_index=True, return_inverse=True)
    row = index.ravel()[first]
    require(
        sid[0] >= 0
        and row.min() > 0
        and np.array_equal(row[rec], index.ravel())
        and len(np.unique(row)) == len(row),
        "foreign physical address",
    )
    return (
        sid,
        row,
        rec.reshape(index.shape).astype(np.int32),
        tuple(read(k) for k in ("atom_off", "bond_off", "atom", "bond")),
    )


@njit(cache=True)
def unpack(row, graph):
    ao, bo, atom, bond = graph
    n = ao[row + 1] - ao[row]
    m = bo[row + 1] - bo[row]
    z = np.empty(n, np.int64)
    ends = np.empty((m, 2), np.int64)
    orders = np.empty(m, np.int64)
    for i in range(n):
        w = atom[ao[row] + i]
        z[i] = (
            CODES[w & 15]
            | (((w >> 11) & 31) << 8)
            | (((w >> 7) & 15) << 13)
            | (int(((w >> 17) & 3) > 0) << 18)
            | (((w >> 16) & 1) << 19)
        )
    for i in range(m):
        w = bond[bo[row] + i]
        ends[i, 0] = w & 255
        ends[i, 1] = (w >> 8) & 255
        orders[i] = 1 + (((w >> 16) - 1) & 3)
    return z, ends, orders


@njit(cache=True)
def count(z, ends, order):
    n = len(z)
    cycles, ok = law.local._cycles(n, ends, *law.certify.csr_of(n, ends, np.arange(len(ends))))
    if not ok or n > 128 or len(ends) > 511:
        raise ValueError("inadmissible graph")
    available = ((z >> 13) & 31) > 0
    total = available.sum()
    moves = 0
    for j in range(len(ends)):
        if not cycles[j] and order[j] == 1:
            moves += total - int(available[ends[j, 0]]) - int(available[ends[j, 1]])
    return moves


@njit(cache=True, nogil=True)
def counts(index, graph):
    sizes = np.empty(len(index), np.int32)
    for j, row in enumerate(index):
        sizes[j] = count(*unpack(row, graph))
    return sizes


@njit(cache=True, nogil=True)
def products(index, size, graph):
    digest = np.empty(np.sum(size), np.uint64)
    op = np.empty((len(digest), 4), np.int16)
    off = np.zeros(len(index) + 1, np.int32)
    for i, r in enumerate(index):
        keys, handles, n, own, lost = law.alternatives(*unpack(r, graph), law.EXCHANGE)
        if lost or n != size[i] or len(keys) > n - own:
            raise ValueError("inexact expansion")
        a = off[i]
        b = a + len(keys)
        digest[a:b] = keys
        op[a:b] = handles
        off[i + 1] = b
    return off, digest[: off[-1]], op[: off[-1]]


def run(scope):
    sid, row, rec, source = axes()
    t = perf_counter()
    count_all = counts(row, source)
    sample = np.arange(0, len(row), STRIDE, dtype=np.int32)
    before = perf_counter()
    offsets, keys, op = products(row[sample], count_all[sample], source)
    elapsed = perf_counter() - before
    estimate = {}
    for k in blind.DEPTHS:
        pool = rec[:, : k + 1]
        freq = np.bincount(pool.ravel(), minlength=len(row))
        distinct = np.flatnonzero(freq)
        selected = freq[sample] > 0
        upper = int(count_all[distinct].sum())
        n = int(count_all[sample[selected]].sum())
        compact = int(np.diff(offsets)[selected].sum())
        estimate[k] = dict(
            distinct=len(distinct),
            legal=upper,
            terms=int(count_all @ freq),
            zero=int((count_all[distinct] == 0).sum()),
            sampled=int(selected.sum()),
            sampled_legal=n,
            sampled_compact=compact,
            estimated_compact=round(upper * compact / n),
        )
    print(estimate, flush=True)
    payload = blind.io.save(
        ROOT / "geometry.npz",
        sid=sid,
        row=row,
        index=rec,
        legal=count_all,
        sample=sample,
        offsets=offsets,
        keys=keys,
        op=op,
    )
    blind.io.publish(
        ROOT / "geometry.json",
        scope,
        plan=PIN,
        graph=graphs.PINS["fit"],
        estimate=estimate,
        program=digest(__file__),
        payload=payload,
        count_seconds=before - t,
        profile_seconds=elapsed,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        run(scope)
