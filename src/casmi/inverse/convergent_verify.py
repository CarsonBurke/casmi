"""Check contributing paths by their complete canonical drawings before pricing any graph."""

import numpy as np
from numba import njit

from casmi.inverse import convergent_products as products
from casmi.inverse import local_parent as chemistry
from casmi.inverse import local_transduction as law

DELTA = chemistry.INDEX.ravel()


def slots(old, proposed):
    """Address the old physical prefix and the proposal extension. Identities are checked later."""
    order = np.argsort(old)
    if not len(order) or not np.all(old[order][1:] > old[order][:-1]):
        raise ValueError("ambiguous original product")
    index = order[np.minimum(np.searchsorted(old[order], proposed), len(order) - 1)]
    fresh = old[index] != proposed
    extra, new = np.unique(proposed[fresh], return_inverse=True)
    index[fresh] = len(old) + new.ravel()
    return index.astype(np.int32), np.r_[old, extra]


def actions(requests, candidates, index, original):
    """One replay per new equation and product, even across repeated private queries."""
    physical = np.repeat(index, np.diff(candidates["path"]))
    eq = requests["eq"][candidates["request"]]
    covered = requests["reused"][eq] >= 0
    if np.any(physical[covered] >= original):
        raise ValueError("old path with unknown product")
    k = np.flatnonzero(~covered)
    k = k[np.lexsort((physical[k], eq[k]))]
    if not len(k):
        raise ValueError("no fresh paths")
    same = (np.diff(eq[k]) == 0) & (np.diff(physical[k]) == 0)
    if not np.array_equal(candidates["move"][k[:-1][same]], candidates["move"][k[1:][same]]):
        raise ValueError("same equation twice with changed motion")
    k = k[np.r_[True, ~same]]
    return eq[k], candidates["move"][k], physical[k]


@njit(cache=True, nogil=True)
def codes(index, shift, move, digest, ao, atom, bo, bond, bond_feat):
    capacity = 0
    for j in index:
        capacity += int(ao[j + 1] - ao[j] + bo[j + 1] - bo[j] + 4)
    data = np.empty(capacity, np.int32)
    widths = np.empty(len(index), np.int32)
    p = 0
    for i, j in enumerate(index):
        labels, edges, order = products.native(j, ao, atom, bo, bond, bond_feat)
        action = products.decode(move[i])
        if action[0] < 0 or action[0] >= len(DELTA) or DELTA[action[0]] != shift[i]:
            raise ValueError("wrong displacement")
        code = law.code(*law._edit(labels, edges, order, action))
        if not len(code) or law.digest(code) != digest[i] or p + len(code) > capacity:
            raise ValueError("different product on replay")
        data[p : p + len(code)] = code
        widths[i] = len(code)
        p += len(code)
    return widths, data[:p]


def verify(index, shift, move, digest, columns):
    return codes(
        index,
        shift,
        move,
        digest,
        columns["atom_off"],
        columns["atom"],
        columns["bond_off"],
        columns["bond"],
        columns["bond_feat"],
    )
