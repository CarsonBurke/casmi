"""Compact exact conditional rosters. The unit of choice is (parent, operator, product)."""

import numpy as np
from numba import njit

from casmi.inverse import convergent_products as native
from casmi.inverse import local_parent as law

N_RULE = len(law.INDEX)
N_SHIFT = len(law.RULES)
SHIFTS = law.INDEX.ravel().astype(np.int16)
RULES = native.RULE.astype(np.int16)
LENGTH = np.diff(native.OFF).astype(np.int16)


def expand(shift):
    widths = LENGTH[shift]
    ptr = np.r_[0, widths.cumsum()]
    offsets = np.repeat(native.OFF[shift] - ptr[:-1], widths)
    return ptr, RULES[offsets + np.arange(ptr[-1])]


def plan(owner, sid, shift):
    """One projection per physical operator even across policies and observations."""
    if (
        owner.ndim != 1
        or owner.shape != sid.shape
        or owner.shape != shift.shape
        or not len(sid)
        or min(owner.min(), sid.min(), shift.min()) < 0
        or shift.max() >= N_SHIFT
    ):
        raise ValueError("invalid donor addresses")
    key = sid.astype(np.int64) * N_SHIFT + shift
    pairs, inverse = np.unique(key, return_inverse=True)
    inverse = inverse.ravel()
    order = np.lexsort((owner, inverse))
    if ((np.diff(owner[order]) == 0) & (np.diff(inverse[order]) == 0)).any():
        raise ValueError("duplicate owner, parent and shift")
    parent, delta = np.divmod(pairs, N_SHIFT)
    by, rule = expand(delta)
    ptr = np.r_[0, LENGTH[shift].cumsum()]
    idx = np.repeat(by[inverse] - ptr[:-1], LENGTH[shift]) + np.arange(ptr[-1])
    question = idx.astype(np.int32)
    if not np.array_equal(idx, question):
        raise OverflowError("operator ordinal")
    return dict(
        sid=np.repeat(parent, np.diff(by)).astype(np.int32),
        rule=rule,
        group=question,
        ptr=ptr,
    )


@njit(cache=True)
def unique(codes, keys, handles, target):
    """Preserve the first symmetry representative exactly, including atom ordering."""
    count = refused = 0
    seen = {np.uint64(0): -1}
    seen.clear()
    for i in range(len(keys)):
        k = keys[i]
        n = codes[i, -1]
        if n == 0:
            if k:
                raise ValueError("identity without certificate")
            refused += 1
            continue
        if not k:
            raise ValueError("invalid graph key")
        if k in seen:
            h = seen[k]
            if n != codes[h, -1] or not np.array_equal(codes[i, :n], codes[h, :n]):
                raise ValueError("distinct children with equal digest")
            continue
        seen[k] = i
        target[count, 0] = k
        target[count, 1] = native.encode(handles[i])
        count += 1
    return count, refused


@njit(cache=True, nogil=True)
def batch(sid, rule, graph):
    """The operation changes composition, so identity cannot equal the parent."""
    n = len(sid)
    stats = np.zeros((n, 3), np.int32)
    data = np.empty((n * 16, 2), np.uint64)
    offset = 0
    for i in range(n):
        if i == 0 or sid[i - 1] != sid[i]:
            atom, ends, order = native.native(sid[i], *graph)
        j = rule[i]
        if not 0 <= j < len(native.transducer.ALL):
            raise ValueError("operator outside formula-changing support")
        c, k, h = native.transducer.products(atom, ends, order, native.transducer.ALL[j : j + 1])
        if offset + len(k) > len(data):
            b = np.empty((max(2 * len(data), offset + len(k)), 2), np.uint64)
            b[:offset] = data[:offset]
            data = b
        count, refused = unique(c, k, h, data[offset:])
        stats[i, 0] = len(k)
        stats[i, 1] = refused
        stats[i, 2] = count
        offset += count
    return stats, data[:offset]


def encode_numpy(handles):
    arr = np.ascontiguousarray(handles, dtype="<i4") + 1
    if arr.ndim != 2 or arr.shape[1] != 4 or not ((arr >= 0) & (arr <= 65535)).all():
        raise ValueError("invalid physical operator handles")
    return arr.astype("<u2").view("<u8").ravel()


def decode_numpy(handles):
    return np.ascontiguousarray(handles, dtype="<u8").view("<u2").reshape(-1, 4).astype("<i4") - 1
