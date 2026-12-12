"""Pure chemistry and index operations shared with the frozen Writer tree."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from numba import njit, prange
from numba.extending import intrinsic

ROOT = Path(os.environ.get("CASMI_LINEAGE_OUTPUT", "data/tmp/discovery_lineage_20261211"))
MANIFEST = "54727b31aa5a339bc1a372526a6482d998121e543257db9f3ddee8568bfeb51f"
WRITER = "bc7e722b36bea61ad8dd2b40dcf9bfd04816b0324f89cfc1764ecb4f08fb0998"
THRESHOLD = 0.65


def check(ok, message):
    if not ok:
        raise ValueError(message)


@intrinsic
def _popcount(typingctx, x):
    """Express the exact integer reduction so LLVM can vectorize the word axis."""

    def codegen(context, builder, signature, args):
        return builder.ctpop(args[0])

    return x(x), codegen


@njit(cache=True, parallel=True)
def _score(target, other, nt, no, role, blocked, n_roles):
    # One kernel over shared rows. Each query only needs the best observed
    # overlap per role, a family veto for each owner and no pair matrix.
    nblocks = (len(other) + 511) // 512
    maxima = np.zeros((nblocks, n_roles, len(target)), np.float32)
    for block in prange(nblocks):
        for i in range(len(target)):
            for j in range(block * 512, min(len(other), (block + 1) * 512)):
                shared = np.uint64(0)
                for k in range(32):
                    shared += _popcount(target[i, k] & other[j, k])
                den = nt[i] + no[j] - int(shared)
                if shared * 100 >= den * 65:
                    blocked[j] = True
                score = np.float32(shared / den)
                for k in range(n_roles):
                    if role[k, j] and score > maxima[block, k, i]:
                        maxima[block, k, i] = score
    return maxima


def nearest(target, other, roles):
    """Both directions for exact Morgan Tanimoto, including integer .65 ties."""
    check(target.dtype == other.dtype == np.uint64, "bad bit type")
    check(target.shape[1:] == other.shape[1:] == (32,), "bad bit shape")
    check(roles.dtype == bool and roles.ndim == 2 and roles.shape[1] == len(other), "bad roles")
    nt, no = [np.bitwise_count(a).sum(axis=1, dtype=np.int32) for a in (target, other)]
    check(nt.min() > 0 and no.min(initial=1) > 0, "unknown fingerprint")
    blocked = np.zeros(len(other), bool)
    peaks = _score(target, other, nt, no, roles, blocked, len(roles))
    return peaks.max(axis=0, initial=0), blocked


def occupied(ids, scores, lengths, capacity, slots=4):
    """Slot order of fill_analog_slots(..., preserve_slots=False)."""
    check(ids.ndim == 2 and scores.shape == (*ids.shape, 2), "bad nomination shape")
    check(ids.min() >= -1 and ids.max() < len(lengths), "bad nomination index")
    keep = (ids >= 0) & (lengths[ids] > 0) & (lengths[ids] <= capacity)
    rank = np.cumsum(keep, axis=1)
    i, j = np.nonzero(keep & (rank <= slots))
    pos = rank[i, j] - 1
    owners = np.full((len(ids), slots), -1, dtype=ids.dtype)
    values = np.zeros((len(ids), slots, 2), dtype=scores.dtype)
    owners[i, pos] = ids[i, j]
    values[i, pos] = scores[i, j]
    check(np.isfinite(values).all(), "invalid similarity")
    return owners, values


def filtered_index(index, allowed):
    """Rebuild both sorted postings after global deletion, preserving rank ties."""
    check(len(index) == 10 and allowed.dtype == bool, "bad index layout")
    fields = []
    for start in (0, 5):
        offsets, mol, mass, value, norm = index[start : start + 5]
        check(offsets[0] == 0 and offsets[-1] == len(mol) == len(mass) == len(value), "bad CSR")
        check(mol.min(initial=0) >= 0 and mol.max(initial=0) < len(allowed), "bad donor")
        keep = allowed[mol]
        cumulative = np.empty(len(keep) + 1, offsets.dtype)
        cumulative[0] = 0
        np.cumsum(keep, dtype=offsets.dtype, out=cumulative[1:])
        masked_norm = norm.copy()
        masked_norm.reshape(len(allowed), -1)[~allowed] = 0
        fields.extend((cumulative[offsets], mol[keep], mass[keep], value[keep], masked_norm))
    return tuple(fields)


def same_context(left, right):
    owners, scores = left
    check(owners.shape == right[0].shape and owners.dtype == right[0].dtype, "slot order")
    check(scores.shape == right[1].shape and scores.dtype == right[1].dtype, "slot score")
    equal = np.asarray([np.ascontiguousarray(s).view(np.uint8) for s in (scores, right[1])])
    return (owners == right[0]).all(axis=1) & (equal[0] == equal[1]).all(axis=(1, 2))
