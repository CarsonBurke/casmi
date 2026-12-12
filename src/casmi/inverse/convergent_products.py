"""Compact identities for many graph edits. A move is only a handle, never a chemical identity."""

import numpy as np
from numba import njit

from casmi.inverse import local_parent as parent
from casmi.inverse import local_transduction as transducer
from casmi.structure.pickled import ATOMIC_NUMBERS

CODES = np.asarray(ATOMIC_NUMBERS, np.int64)
OFF = np.r_[0, np.cumsum(list(map(len, parent.RULES)))]
RULE = np.concatenate(parent.RULES).astype(np.int64)


@njit(cache=True, nogil=True)
def encode(move):
    """Four signed local coordinates, with -1 denoting an omitted vertex or bond."""
    packed = np.uint64(0)
    for j in range(4):
        if move[j] < -1 or move[j] > 65534:
            raise ValueError("unrepresentable move")
        packed |= np.uint64(move[j] + 1) << (16 * j)
    return packed


@njit(cache=True, nogil=True)
def decode(packed):
    move = np.empty(4, np.int64)
    for j in range(4):
        move[j] = np.int64((packed >> (16 * j)) & np.uint64(65535)) - 1
    return move


@njit(cache=True, nogil=True)
def native(i, ao, atoms, bo, bond, bond_feat):
    labels = np.empty(ao[i + 1] - ao[i], np.int64)
    for j in range(len(labels)):
        a = atoms[ao[i] + j]
        labels[j] = (
            CODES[a[0]]
            | ((np.int64(a[3]) + 16) << 8)
            | (np.int64(a[2]) << 13)
            | ((a[5] > 0) << 18)
            | (np.int64(a[4]) << 19)
        )
    edges = bond[bo[i] : bo[i + 1]].astype(np.int64)
    order = bond_feat[bo[i] : bo[i + 1], 0].astype(np.int64)
    return labels, edges, order


@njit(cache=True, nogil=True)
def compress(codes, keys, moves, out):
    """One canonical product per source equation regardless of the number of equivalent sites."""
    order = np.argsort(keys)
    n = 0
    for j, k in enumerate(order):
        if keys[k] == 0 or codes[k, -1] == 0:
            raise ValueError("refused physical graph")
        if j and keys[k] == keys[order[j - 1]]:
            previous = order[j - 1]
            if codes[k, -1] != codes[previous, -1]:
                raise ValueError("unequal products share digest")
            for h in range(codes[k, -1]):
                if codes[k, h] != codes[previous, h]:
                    raise ValueError("unequal products share digest")
            continue
        out[n, 0] = keys[k]
        out[n, 1] = encode(moves[k])
        n += 1
    return n


@njit(cache=True, nogil=True)
def batch(index, shift, ao, atom, bo, bond, bond_feat):
    """Use bounded output buffers. Keep one physical equation in canonical form at a time."""
    out = np.empty((16 * len(index), 2), np.uint64)
    counts = np.empty(len(index), np.int32)
    used = 0
    volume = refused = 0
    for j, i in enumerate(index):
        attributes, edges, order = native(i, ao, atom, bo, bond, bond_feat)
        q = shift[j]
        codes, keys, moves = transducer.products(attributes, edges, order, RULE[OFF[q] : OFF[q + 1]])
        volume += len(keys)
        if (keys == 0).any():
            # Terminal symmetry can exceed the exact certificate leaf limit.
            # An unknown product never becomes a collision or a support vote.
            live = keys != 0
            if np.any((codes[:, -1] > 0) != live):
                raise ValueError("inconsistent refusal or missing digest")
            refused += len(keys) - live.sum()
            codes, keys, moves = codes[live], keys[live], moves[live]
        stop = used + len(keys)
        if stop > len(out):
            bigger = np.empty((max(stop, 2 * len(out)), 2), np.uint64)
            bigger[:used] = out[:used]
            out = bigger
        size = compress(codes, keys, moves, out[used:stop])
        counts[j] = size
        used += size
    return counts, out[:used], volume, refused


def process(index, shift, table):
    return batch(
        index, shift, table["atom_off"], table["atom"], table["bond_off"], table["bond"], table["bond_feat"]
    )
