"""Raw seed edits, scoring only distinct drawings on the original Structure channels."""

import numpy as np
from numba import njit

from casmi.inverse import completion
from casmi.structure import pickled
from casmi.structure.certify import certificate, csr_of
from scripts.discovery import inverse_writer_absent_bits as pack


def inputs(graph):
    atoms, ends, state = graph
    labels = np.asarray(pickled.ATOMIC_NUMBERS, dtype=np.int64)[atoms[:, 0]]
    labels |= (atoms[:, 3].astype(np.int64) + 16) << 8
    labels |= atoms[:, 2].astype(np.int64) << 13
    labels |= (atoms[:, 5] > 0).astype(np.int64) << 18
    labels |= atoms[:, 4].astype(np.int64) << 19
    return labels, ends.astype(np.int64), state[:, 0].astype(np.int64)


@njit(cache=True, nogil=True)
def candidates(labels, edges, orders, width):
    if len(labels) + len(edges) + 2 > width:
        raise ValueError("certificate capacity")
    moves = completion.repairs(labels, edges, orders, 0, True)
    exact = np.zeros((len(moves), width), np.int32)
    handle = np.zeros((len(moves), 4), np.int32)
    n = 0
    for j, side, old, dest in moves:
        if j < 0:
            continue
        labels[old] += completion.H
        labels[dest] -= completion.H
        edges[j, side] = dest
        code = certificate(labels & (completion.RING - 1), *csr_of(len(labels), edges, orders))
        edges[j, side] = old
        labels[dest] += completion.H
        labels[old] -= completion.H
        if not len(code):
            continue
        exact[n, : len(code)] = code
        exact[n, -1] = len(code)
        handle[n, :] = (j, side, old, dest)
        n += 1
    return exact[:n], handle[:n]


@njit(cache=True, nogil=True)
def encode(labels, edges, orders, moves):
    counts = np.zeros(pickled.FP_DIM, np.int64)
    touched = np.zeros(pickled.FP_DIM, np.int64)
    packed = np.zeros((len(moves), pack.bits.WIDTH), np.uint8)
    for k in range(len(moves)):
        j, side, old, dest = moves[k]
        if edges[j, side] != old:
            raise ValueError("stale move")
        labels[old] += completion.H
        labels[dest] -= completion.H
        edges[j, side] = dest
        pack.projection(labels, edges, orders, packed[k], counts, touched)
        edges[j, side] = old
        labels[dest] += completion.H
        labels[old] -= completion.H
    return packed
