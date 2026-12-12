"""Screen shared edits by an isomorphism invariant, then certify every admitted reconstruction.

A single-parent proposal is eligible only on the narrow beam. On the wide
beam a drawing needs two different equations, so an equation with no shared
signature cannot contribute. False positives cost extra certification, while
symmetries and sibling counts are resolved only by exact canonical comparison.
"""

from __future__ import annotations

import numpy as np
from numba import njit

from casmi.inverse import completion_branch_features as features
from casmi.inverse import convergent_products as products
from casmi.inverse import local_drawings
from casmi.inverse import local_transduction as law
from casmi.structure import certify, pickled


@njit(cache=True, nogil=True)
def compact(ao, atom, bo, bond, bond_feat):
    """Keep only the columns used by legal edit generation for the two passes."""
    labels = np.empty(len(atom), np.int32)
    for j, a in enumerate(atom):
        labels[j] = (
            products.CODES[a[0]] | ((np.int64(a[3]) + 16) << 8) | (np.int64(a[2]) << 13)
            | ((a[5] > 0) << 18) | (np.int64(a[4]) << 19)
        )
    return ao, labels, bo, bond, bond_feat[:, 0].copy()


@njit(cache=True)
def _native(i, ao, labels, bo, bond, kind):
    return (
        labels[ao[i] : ao[i + 1]].astype(np.int64),
        bond[bo[i] : bo[i + 1]].astype(np.int64),
        kind[bo[i] : bo[i + 1]].astype(np.int64),
    )


@njit(cache=True, inline="always")
def _proxy(labels, ends, order, current, next_state):
    # An unordered multiset sum remains invariant to every parent labelling,
    # bond orientation and order. Ignore derived ring flags, as in law.code.
    salt = np.uint64(0x9E3779B97F4A7C15)
    for i, label in enumerate(labels):
        current[i] = certify._mix(np.uint64(label & (law.RING - 1)))
    for _ in range(2):
        for i in range(len(labels)):
            next_state[i] = salt * current[i]
        for j in range(len(order)):
            u, v = ends[j, 0], ends[j, 1]
            kind = np.uint64(order[j]) * salt
            next_state[u] += certify._mix(current[v] + kind)
            next_state[v] += certify._mix(current[u] + kind)
        current, next_state = next_state, current
    result = np.uint64(0)
    for j in range(len(labels)):
        result += certify._mix(current[j])
    return result


@njit(cache=True, nogil=True)
def screen(index, shift, native):
    lengths = np.empty(len(index), np.int32)
    out = np.empty(16 * len(index), np.uint64)
    pos = 0
    for i, row in enumerate(index):
        labels, bonds, kind = _native(row, *native)
        k = shift[i]
        moves = law._sites(labels, bonds, kind, products.RULE[products.OFF[k] : products.OFF[k + 1]])
        lengths[i] = len(moves)
        if pos + len(moves) > len(out):
            tmp = np.empty(max(pos + len(moves), 2 * len(out)), np.uint64)
            tmp[:pos] = out[:pos]
            out = tmp
        current = np.empty(len(labels) + 1, np.uint64)
        scratch = np.empty_like(current)
        for move in moves:
            atom, edges, order = law._edit(labels, bonds, kind, move)
            out[pos] = _proxy(atom, edges, order, current, scratch)
            pos += 1
    return lengths, out[:pos].copy()


@njit(cache=True, nogil=True)
def common(ptr, eq, narrow_ptr, narrow_eq, access, signature):
    """Find any possible same-owner agreement and keep all singleton beam actions."""
    hit = np.zeros(len(signature), np.bool_)
    for e in narrow_eq:
        hit[access[e] : access[e + 1]] = True
    for owner in range(len(ptr) - 1):
        candidates = np.concatenate((eq[ptr[owner] : ptr[owner + 1]],
                                     narrow_eq[narrow_ptr[owner] : narrow_ptr[owner + 1]]))
        total = 0
        for e in candidates:
            total += access[e + 1] - access[e]
        if not total:
            continue
        size = 1
        while size < 2 * total:
            size *= 2
        first = np.full(size, -1, np.int32)
        which = np.empty(size, np.int32)
        for e in candidates:
            for i in range(access[e], access[e + 1]):
                key = signature[i]
                j = np.int64(key & np.uint64(size - 1))
                while first[j] >= 0 and signature[first[j]] != key:
                    j = (j + 1) & (size - 1)
                if first[j] < 0:
                    first[j] = i
                    which[j] = e
                elif which[j] != e:
                    which[j] = -1
        # Mark every site in a collision group, including equal signatures
        # for distinct products of a single equation.
        for e in candidates:
            for i in range(access[e], access[e + 1]):
                key = signature[i]
                j = np.int64(key & np.uint64(size - 1))
                while signature[first[j]] != key:
                    j = (j + 1) & (size - 1)
                if which[j] < 0:
                    hit[i] = True
    return hit


@njit(cache=True, nogil=True)
def exact(index, shift, native, access, hit):
    """Count all certified siblings of a relevant parent, keeping only required products."""
    ao, _, bo, _, _ = native
    capacity = count = 0
    for i, row in enumerate(index):
        retain = np.count_nonzero(hit[access[i] : access[i + 1]])
        count += retain
        capacity += retain * (ao[row + 1] - ao[row] + bo[row + 1] - bo[row] + 4)
    sizes = np.zeros(len(index), np.int32)
    legal = np.zeros_like(sizes)
    lengths = np.empty(count, np.int32)
    digest = np.empty(count, np.uint64)
    raw = np.empty(capacity, np.int32)
    position = words = refused = certified = 0
    for i, row in enumerate(index):
        a, b = access[i], access[i + 1]
        active = hit[a:b]
        if not active.any():
            continue
        k = shift[i]
        labels, ends, order = _native(row, *native)
        codes, keys, _ = law.products(labels, ends, order, products.RULE[products.OFF[k] : products.OFF[k + 1]])
        if len(keys) != len(active):
            raise ValueError("screen and certificate action order differ")
        certified += len(keys)
        keep = np.zeros(len(keys), np.bool_)
        previous = -1
        for j in np.argsort(keys):
            length = codes[j, -1]
            if keys[j] == 0:
                if length:
                    raise ValueError("invalid refused certificate")
                refused += 1
                continue
            if previous >= 0 and keys[previous] == keys[j]:
                if length != codes[previous, -1] or not np.array_equal(codes[j, :length], codes[previous, :length]):
                    raise ValueError("ambiguous local digest")
                if active[j] != active[previous]:
                    raise ValueError("noninvariant graph screen")
                if j < previous:
                    keep[previous] = False
                    previous = j
                    keep[j] = active[j]
            else:
                previous = j
                legal[i] += 1
                keep[j] = active[j]
        for j in range(len(keys)):
            if keep[j]:
                n = codes[j, -1]
                lengths[position] = n
                digest[position] = keys[j]
                raw[words : words + n] = codes[j, :n]
                sizes[i] += 1
                words += n
                position += 1
    return sizes, legal, lengths[:position], digest[:position], raw[:words], certified, refused


@njit(cache=True, nogil=True)
def encode(raw, off, indices):
    """One compact representation per distinct unlisted graph."""
    result = np.zeros((len(indices), 1152), np.uint8)
    counts = np.zeros(pickled.FP_DIM, np.int64)
    touched = np.zeros_like(counts)
    for i, s in enumerate(indices):
        labels, bonds, order = local_drawings.graph(raw[off[s] : off[s + 1]])
        features.encode(labels, bonds, order, result[i], counts, touched)
    return result


@njit(cache=True, nogil=True)
def formulas(raw, off):
    result = np.zeros((len(off) - 1, 16), np.int16)
    for j in range(len(result)):
        start = off[j]
        for p in range(start + 1, start + raw[start] + 1):
            value = raw[p]
            element = pickled.ELEMENT_OF[value & 255]
            if element < 0:
                raise ValueError("unknown transducer element")
            result[j, element] += 1
            result[j, 1] += (value >> 13) & 31
    return result
