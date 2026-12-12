"""Opt-in refit v2 packed inputs with permutation-invariant three-ring torsions.

Pass only signed, role-limited v1 presence bytes and their exact drawn graph
addresses. Project once before a fit or by retrieval tile. Store the binding
returned by for_fit with the new model and pass it to for_retrieval on every
tile. No new chemistry, lookup by metric key, or mutation of the v1 cache.

For a triangle, the legacy four-atom path starts and ends at the lowest atom
index. Use the lexicographically smallest atom-code sequence over all roots
and reversals instead. The repeated endpoint therefore has the lowest atom
code and the interior codes are in ascending order. Rebuild every ordinary
path in the affected row too, preserving hash collisions with the old closure.
"""

from __future__ import annotations

import hashlib
import mmap
from dataclasses import InitVar, dataclass
from pathlib import Path

import numpy as np
from numba import njit

from casmi.chem import ELEMENT_INDEX
from casmi.structure import graph, pickled

V1_CHANNELS = ("morgan2-2048", "morgan3-4096", "atompair-2048", "torsion-1024")
CHANNELS = (*V1_CHANNELS[:-1], "torsion-1024-cycle-min-v2")
SCHEMA = "casmi.inverse.refit.cycle-min.v2"
WIDTH = 1152
PREFIX = 1024
STORE = "graph_drawn_a9_b3_387346d8e26b"
HYB_SP3 = 3
H = ELEMENT_INDEX["H"]
Z = np.array(pickled.ATOMIC_NUMBERS, np.int64)
SOURCE = hashlib.sha256(Path(__file__).read_bytes() + Path(pickled.__file__).read_bytes()).hexdigest()
_ISSUER = object()


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _digest(payload):
    return hashlib.sha256(payload).hexdigest()


def contract():
    """Exact header to persist inside a signed v2 model receipt."""
    return dict(schema=SCHEMA, channels=list(CHANNELS), bitorder="big", source=SOURCE, store=STORE)


@njit(inline="always")
def _bit(a, b, c, d):
    # Minimize over forward and reverse paths, as for the unchanged RDKit path.
    if a > d or (a == d and b > c):
        a, b, c, d = d, c, b, a
    h = pickled._combine(np.uint64(0), a)
    h = pickled._combine(h, b)
    h = pickled._combine(h, c)
    return np.int64(pickled._combine(h, d) & np.uint64(1023))


@njit(inline="always")
def _put(data, bit):
    data[bit >> 3] |= 128 >> (bit & 7)


@njit(cache=True)
def _row(atom, ends, features, before, after):
    """Recreate the old channel and corrected one, with exact presence folding."""
    n = len(atom)
    neighbors = np.empty((n, 6), np.int64)
    degree = np.zeros(n, np.int64)
    order_sum = np.zeros(n, np.int64)
    for k in range(len(ends)):
        i, j = np.int64(ends[k, 0]), np.int64(ends[k, 1])
        kind = features[k, 0]
        if (
            i == j
            or i < 0
            or j < 0
            or i >= n
            or j >= n
            or degree[i] >= 6
            or degree[j] >= 6
            or not 1 <= kind <= 4
        ):
            raise ValueError("invalid or clipped bond graph")
        for p in range(degree[i]):
            if neighbors[i, p] == j:
                raise ValueError("repeated bond")
        neighbors[i, degree[i]], neighbors[j, degree[j]] = j, i
        degree[i] += 1
        degree[j] += 1
        order_sum[i] += kind
        order_sum[j] += kind
    # numPi = explicit_valence - explicit_H - degree
    #       = total_valence - total_H - degree. Graph H is exact.
    code = np.empty(n, np.uint64)
    for i in range(n):
        e, d, h, ar, hyb, v = atom[i, 0], degree[i], atom[i, 2], atom[i, 4], atom[i, 7], atom[i, 8]
        if e < 0 or e >= len(Z) or d != atom[i, 1] or h < 0 or ar < 0 or ar > 1 or v < 0 or v > 6:
            raise ValueError("invalid atom state")
        if not ar and hyb != HYB_SP3 and v == 6 and order_sum[i] + h != 6:
            raise ValueError("ambiguous clipped valence")
        pi = 1 if ar else (0 if hyb == HYB_SP3 else v - h - d)
        if pi < 0:
            raise ValueError("negative pi-electron count")
        raw = (d % 7) | ((pi % 3) << 3) | (pickled.AP_TYPE[Z[e]] << 5)
        code[i] = pickled._u32(raw - 2) % np.uint64(pickled.CODE_LIMIT) + np.uint64(1)
    before[:] = 0
    after[:] = 0
    triangles = 0
    for edge in range(len(ends)):
        u, v = np.int64(ends[edge, 0]), np.int64(ends[edge, 1])
        if atom[u, 0] == H or atom[v, 0] == H:
            continue
        b, c = code[u], code[v]
        for j in range(degree[u]):
            x = neighbors[u, j]
            if x == v or atom[x, 0] == H:
                continue
            a = code[x]
            for k in range(degree[v]):
                y = neighbors[v, k]
                if y == u or atom[y, 0] == H:
                    continue
                old = _bit(a, b - np.uint64(1), c - np.uint64(1), code[y])
                if x != y:
                    new = old
                elif x < u and x < v:
                    # This is the unique opposite edge of the v1 root x.
                    triangles += 1
                    low, mid, high = a, b, c
                    if low > mid:
                        low, mid = mid, low
                    if mid > high:
                        mid, high = high, mid
                    if low > mid:
                        low, mid = mid, low
                    new = _bit(low, mid - np.uint64(1), high - np.uint64(1), low)
                else:
                    continue
                _put(before, old)
                _put(after, new)
    return triangles


@njit(cache=True, nogil=True)
def _patch(out, rows, order, status, atom_off, atom, bond_off, ends, features, strict):
    before = np.empty(128, np.uint8)
    after = np.empty(128, np.uint8)
    candidates = changed = triangles = 0
    for pos in order:
        row = rows[pos]
        if row < 0 or row >= len(status) or status[row] != 0:
            raise ValueError("unavailable drawn graph")
        lo, hi = atom_off[row], atom_off[row + 1]
        a, b = bond_off[row], bond_off[row + 1]
        if lo < 0 or hi <= lo or hi > len(atom) or hi - lo > 128 or a < 0 or b < a or b > len(ends):
            raise ValueError("invalid graph offsets")
        marked = False
        for i in range(lo, hi):
            if atom[i, 6] == 3:
                marked = True
                break
        if not strict and not marked:
            continue
        found = _row(atom[lo:hi], ends[a:b], features[a:b], before, after)
        if (found > 0) != marked:
            raise ValueError("inconsistent three-ring flag")
        candidates += int(marked)
        triangles += found
        different = False
        for i in range(len(before)):
            if out[pos, PREFIX + i] != before[i]:
                raise ValueError("legacy torsion does not match this ordered graph")
            if before[i] != after[i]:
                different = True
                out[pos, PREFIX + i] = after[i]
        changed += int(different)
    return candidates, changed, triangles


@dataclass(frozen=True, slots=True, eq=False, repr=False)
class Packet:
    """Immutable transformed bytes and their ordered graph/feature evidence."""

    _issuer: InitVar[object]
    _payload: bytes
    graph_sha256: str
    input_sha256: str
    triangle_rows: int
    changed_rows: int
    triangles: int

    def __post_init__(self, _issuer):
        _check(_issuer is _ISSUER, "use project() to issue v2 features")

    def __reduce__(self):
        # Never attach the current contract to bytes unpickled from a prior law.
        raise TypeError("v2 packets are ephemeral, persist the signed fit evidence")

    def _view(self):
        return np.frombuffer(self._payload, np.uint8).reshape(-1, WIDTH)

    def evidence(self):
        """Include alongside the independently signed role and candidate axes."""
        return dict(
            contract=contract(),
            rows=len(self._payload) // WIDTH,
            graph_rows=self.graph_sha256,
            input_sha256=self.input_sha256,
            output_sha256=_digest(self._payload),
            triangle_rows=self.triangle_rows,
            changed_rows=self.changed_rows,
            triangles=self.triangles,
        )


def for_fit(packet: Packet):
    """Return a read-only packed target matrix and the binding to sign in the fit."""
    _check(type(packet) is Packet and len(packet._payload) > 0, "fit requires a nonempty v2 packet")
    return packet._view(), packet.evidence()


def for_retrieval(packet: Packet, fit_binding: dict):
    """Check the exact feature evidence from an independently authenticated fit."""
    hashes = ("graph_rows", "input_sha256", "output_sha256")
    counts = ("rows", "triangle_rows", "changed_rows", "triangles")
    _check(
        type(packet) is Packet
        and type(fit_binding) is dict
        and set(fit_binding) == {"contract", *hashes, *counts}
        and fit_binding.get("contract") == contract()
        and all(type(fit_binding[k]) is int for k in counts)
        and fit_binding["rows"] > 0
        and 0 <= fit_binding["changed_rows"] <= fit_binding["triangle_rows"] <= fit_binding["rows"]
        and fit_binding["triangles"] >= fit_binding["triangle_rows"]
        and bool(fit_binding["triangles"]) == bool(fit_binding["triangle_rows"])
        and (fit_binding["input_sha256"] != fit_binding["output_sha256"]) == bool(fit_binding["changed_rows"])
        and all(
            type(fit_binding[k]) is str
            and len(fit_binding[k]) == 64
            and all(c in "0123456789abcdef" for c in fit_binding[k])
            for k in hashes
        ),
        "retrieval requires matched v2 fit and candidate contracts",
    )
    return packet._view()


def project(bits: np.ndarray, rows: np.ndarray, *, channels, strict=False) -> Packet:
    """Upgrade one authorized v1 slice. Rows are drawn graph IDs, never DB ordinals.

    Select the exact model role first. In production project once per bounded
    contiguous candidate block, not per candidate or optimization step. The
    fast path relies on authenticated graph-store minimum ring sizes and
    retains other v1 rows. strict also rebuilds and compares those rows.
    """
    _check(
        tuple(channels) == V1_CHANNELS
        and isinstance(bits, np.ndarray)
        and bits.dtype == np.uint8
        and bits.ndim == 2
        and bits.shape[1] == WIDTH
        and bits.flags.c_contiguous,
        "expected packed legacy v1 features",
    )
    _check(
        isinstance(rows, np.ndarray)
        and rows.dtype.kind in "iu"
        and rows.shape == (len(bits),)
        and type(strict) is bool,
        "ordered drawn graph IDs required",
    )
    rows = np.ascontiguousarray(rows, dtype="<i8")
    store = graph.graph_cache()
    _check(store.root.name == STORE, "unexpected graph address space")
    col = store.columns()
    names = ("status", "atom_off", "atom", "bond_off", "bond", "bond_feat")
    source = [col[k] for k in names]
    status, ao, atom, bo, bond, bf = source
    _check(
        len(ao) == len(bo) == len(status) + 1
        and status.ndim == ao.ndim == bo.ndim == 1
        and status.dtype == np.uint8
        and len(bond) == len(bf)
        and atom.shape == (len(atom), 9)
        and bond.shape == (len(bond), 2)
        and bf.shape == (len(bf), 3)
        and atom.dtype == np.int8
        and bond.dtype == np.uint8
        and bf.dtype == np.int8
        and ao.dtype == bo.dtype == np.int64,
        "invalid physical graph layout",
    )
    order = np.argsort(rows, kind="stable") if np.any(rows[1:] < rows[:-1]) else np.arange(len(rows))
    pages = [v._mmap for v in source if isinstance(v, np.memmap) and v.mode == "r"]
    sparse = len(rows) and int(rows[order[-1]]) - int(rows[order[0]]) > 4 * len(rows)
    for page in pages:
        page.madvise(mmap.MADV_RANDOM if sparse else mmap.MADV_SEQUENTIAL)
    out = bits.copy()
    total = changed = closed = 0
    try:
        for start in range(0, len(rows), 8192):
            n, k, t = _patch(out, rows, order[start : start + 8192], *source, strict)
            total += n
            changed += k
            closed += t
            for page in pages:
                page.madvise(mmap.MADV_DONTNEED)
    finally:
        for page in pages:
            page.madvise(mmap.MADV_NORMAL)
    return Packet(_ISSUER, out.tobytes(), _digest(rows), _digest(bits), total, changed, closed)
