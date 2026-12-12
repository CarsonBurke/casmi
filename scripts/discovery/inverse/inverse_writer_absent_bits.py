"""Physical bridge fragment projection, including generalized product graphs."""

import json
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np
from numba import njit

from casmi import usage
from casmi.compile_cache import grant
from casmi.structure import pickled
from casmi.structure.certify import csr_of
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import inverse_writer_absent as wide
from scripts.discovery import inverse_writer_bits as bits
from scripts.discovery import site_choice
from scripts.discovery.frontier_real import require

ROOT = wide.ROOT
LEX = "c1d40663ecd63d19019b2dc06c2a3ae54018822fb94737c997ad59cf9c802264"
CAP = np.array([1, 6 + (16 << 8) + (3 << 13) + grammar.PORT], np.int32)


def load():
    raw = (ROOT / "lex.json").read_bytes()
    require(grammar.sha(raw) == LEX, "unknown vocabulary")
    doc = json.loads(raw)
    path = ROOT / "lex.npz"
    require(
        doc["role"] == wide.ROLE
        and doc["code"] == grammar.digest(wide.__file__)
        and doc["pieces"] == grammar.digest(path)
        and doc["allow_promotion"] is False,
        "changed vocab",
    )
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


@njit(cache=True)
def projection(labels, edges, order, row, counts, touched):
    n, m = len(labels), len(edges)
    atoms = np.zeros((n, 9), np.int8)
    features = np.zeros((m, 3), np.int8)
    features[:, 0] = order
    off, nbr, edge = csr_of(n, edges, np.arange(m))
    deg = np.diff(off)
    z = labels & 255
    hs = (labels >> 13) & 31
    charge = ((labels >> 8) & 31) - 16
    nring = (labels >> 18) & 1
    aromatic = (labels >> 19) & 1
    code = np.empty(n, np.int64)
    for i in range(n):
        pi = 0
        for pos in range(off[i], off[i + 1]):
            pi += order[edge[pos]] - 1
        if aromatic[i]:
            pi = 1
        elif (z[i] == 16 or z[i] == 15) and deg[i] >= 3:
            pi = 0
        code[i] = (deg[i] % 7) | ((pi % 3) << 3) | (pickled.AP_TYPE[z[i]] << 5)
        atoms[i, 0] = pickled.ELEMENT_OF[z[i]]
        atoms[i, 2] = hs[i]
        atoms[i, 3] = charge[i]
        atoms[i, 5] = nring[i]
    for idx in site_choice._bits(atoms, edges, features, hs):
        bits.put(row, idx)
    types = order.copy()
    types[order == 4] = 12
    nt = pickled._morgan(n, m, z, charge, hs, deg, nring, off, nbr, edge, types, counts, touched, 0)
    nt = pickled._pairs_torsions(n, m, z, code, edges[:, 0], edges[:, 1], off, nbr, counts, touched, nt)
    for k in range(nt):
        idx = touched[k]
        bits.put(row, 2048 + idx)
        counts[idx] = 0


@njit(cache=True, nogil=True)
def encode(keys, length, left, right):
    counts = np.zeros(pickled.FP_DIM, np.int64)
    touched = np.zeros(pickled.FP_DIM, np.int64)
    packed = np.zeros((len(left), bits.WIDTH), np.uint8)
    for i in range(len(left)):
        a, b = left[i], right[i]
        x = keys[a, : length[a]]
        y = CAP if b < 0 else keys[b, : length[b]]
        labels, edges, order = bits.stitch(x, y)
        projection(labels, edges, order, packed[i], counts, touched)
    return packed


def parallel(path, keys, length, left, right):
    require(not path.exists() and not path.is_symlink(), "occupied feature shard")
    out = np.memmap(path, mode="w+", dtype=np.uint8, shape=(len(left), bits.WIDTH))

    def tile(start):
        sl = slice(start, start + 4096)
        out[sl] = encode(keys, length, left[sl], right[sl])

    start = perf_counter()
    tile(0)
    first = perf_counter() - start
    with ThreadPoolExecutor(max_workers=grant()) as pool:
        list(pool.map(tile, range(4096, len(left), 4096)))
    out.flush()
    return dict(count=len(left), first_s=first, elapsed_s=perf_counter() - start, sha=grammar.digest(path))


def run():
    lex = load()
    n = len(lex["key"])
    result = parallel(
        ROOT / "cap.u8", lex["key"], lex["length"], np.arange(n, dtype=np.int32), np.full(n, -1, np.int32)
    )
    return dict(vocab=LEX, producer=grammar.digest(__file__), projection=result, allow_promotion=False)


if __name__ == "__main__":
    with usage.Scope() as scope:
        result = run()
    result.update(process=usage.process(), scope=scope.report())
    grammar.stamp(ROOT / "cap.json", result)
    print(result)
