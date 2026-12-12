"""Recover catalogue presence bits from the same immutable drawn graph vocabulary."""

from __future__ import annotations

import json

import numpy as np
from numba import njit

from casmi.structure import pickled
from casmi.structure.certify import BOND_LABELS, certificate, csr_of
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import site_choice
from scripts.discovery.frontier_real import require

PIECES = "b4c51cac780144da434223c436e653708db9b5f1d63e206a5e1e426de9bd7fe4"
WIDTH = 1152


def load():
    raw = (grammar.ROOT / "pieces.json").read_bytes()
    require(grammar.sha(raw) == PIECES, "unverified bridge lexicon")
    doc = json.loads(raw)
    path = grammar.ROOT / "pieces.npz"
    require(
        doc["pieces"] == grammar.digest(path)
        and doc["code"] == grammar.digest(grammar.__file__)
        and doc["receiver"] == grammar.DRAFT
        and doc["teacher"] == [0]
        and doc["allow_promotion"] is False,
        "changed grammar",
    )
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


@njit(cache=True)
def unpack(code, labels, edges, types, base, k):
    n = code[0]
    port = -1
    for i in range(n):
        value = code[i + 1]
        if value & grammar.PORT:
            if port >= 0:
                raise ValueError("multiple free sites")
            port = base + i
        labels[base + i] = value & (grammar.PORT - 1)
    if port < 0:
        raise ValueError("missing connection")
    for i in range(n + 1, len(code)):
        edge = code[i] // BOND_LABELS
        edges[k, 0], edges[k, 1] = base + edge // n, base + edge % n
        types[k] = code[i] % BOND_LABELS
        k += 1
    return port, k


@njit(cache=True)
def stitch(x, y):
    n = x[0] + y[0]
    m = len(x) + len(y) - n - 1
    labels = np.empty(n, np.int64)
    edges = np.empty((m, 2), np.int64)
    types = np.empty(m, np.int64)
    u, k = unpack(x, labels, edges, types, 0, 0)
    v, k = unpack(y, labels, edges, types, x[0], k)
    edges[k, 0], edges[k, 1] = u, v
    types[k] = 1
    return labels, edges, types


@njit(cache=True, nogil=True)
def certificates(keys, length, first, last, skeleton=False):
    """One canonical row per decomposition. Skeleton mode runs only after exact dedup."""
    # n ≤ 14, at most 2n heavy bonds with C4. Last row unit reserves code length.
    out = np.zeros((len(first), 44), np.int32)
    for i in range(len(first)):
        a, b = first[i], last[i]
        labels, edges, order = stitch(keys[a, : length[a]], keys[b, : length[b]])
        if skeleton:
            labels &= 255
            order[:] = 1
        else:
            labels &= grammar.RING - 1
        code = certificate(labels, *csr_of(len(labels), edges, order))
        if not len(code) or len(code) >= 44:
            raise ValueError("unavailable certificate")
        out[i, : len(code)] = code
        out[i, -1] = len(code)
    return out


@njit(cache=True, inline="always")
def put(row, idx):
    row[idx >> 3] |= 128 >> (idx & 7)


@njit(cache=True)
def project(labels, edges, order, row, counts, touched):
    """Exact R2/R3/pair/torsion channels on supported neutral CHNO graphs."""
    n, m = len(labels), len(edges)
    atoms = np.zeros((n, 9), np.int8)
    features = np.zeros((m, 3), np.int8)
    features[:, 0] = order
    off, nbr, edge = csr_of(n, edges, np.arange(m))
    deg = np.diff(off)
    z = labels & 255
    hs = (labels >> 13) & 31
    nring = (labels >> 18) & 1
    aromatic = (labels >> 19) & 1
    code = np.empty(n, np.int64)
    for i in range(n):
        pi = 1 if aromatic[i] else 10 - z[i] - deg[i] - hs[i]
        if pi < 0 or z[i] < 6 or z[i] > 8:
            raise ValueError("unsupported atom")
        code[i] = (deg[i] % 7) | ((pi % 3) << 3) | (pickled.AP_TYPE[z[i]] << 5)
        atoms[i, 0] = 0 if z[i] == 6 else z[i] - 5
        atoms[i, 2] = hs[i]
        atoms[i, 5] = nring[i]
    for idx in site_choice._bits(atoms, edges, features, hs):
        put(row, idx)
    types = order.copy()
    types[order == 4] = 12
    nt = pickled._morgan(
        n, m, z, np.zeros(n, np.int64), hs, deg, nring, off, nbr, edge, types, counts, touched, 0
    )
    nt = pickled._pairs_torsions(n, m, z, code, edges[:, 0], edges[:, 1], off, nbr, counts, touched, nt)
    for k in range(nt):
        idx = touched[k]
        put(row, 2048 + idx)
        counts[idx] = 0


@njit(cache=True, nogil=True)
def encode(keys, length, first, last):
    counts = np.zeros(pickled.FP_DIM, np.int64)
    touched = np.zeros(pickled.FP_DIM, np.int64)
    bits = np.zeros((len(first), WIDTH), np.uint8)
    for i in range(len(first)):
        a, b = first[i], last[i]
        labels, edges, order = stitch(keys[a, : length[a]], keys[b, : length[b]])
        project(labels, edges, order, bits[i], counts, touched)
    return bits


def payload(lex):
    index = grammar.postings(lex["inventory"])
    left, right = [], []
    for f, count in zip(lex["formulas"], lex["counts"], strict=True):
        n = 0
        for a, b in grammar.joins(index, f, lex["source"], lex["freq"]):
            n += len(a)
            left.append(a)
            right.append(b)
        require(n == count, "changed donor join")
    return np.concatenate(left), np.concatenate(right)


def unique(codes):
    """Codes are exact integer certificates, including their physical length."""
    view = codes.view(f"V{codes.shape[1] * 4}").ravel()
    _, take, rev = np.unique(view, return_index=True, return_inverse=True)
    return take, rev.ravel()
