"""Put generated keys into Direct's generated slots. NumPy only, no grader inputs."""

from typing import NamedTuple

import numpy as np


class Assignment(NamedTuple):
    direct: np.ndarray
    order: np.ndarray
    logits: np.ndarray


def assign(start, keys, generated, direct, evidence):
    """Return integer row permutations and the inherited logits in input key order.

    For owner q, slice order[start[q]:start[q+1]] to index its original keys.
    Use this explicit permutation for output. Sorting inherited logits by key
    after assignment can disturb a catalogue position in a tied block.
    """
    start, keys, generated, direct, evidence = map(np.asarray, (start, keys, generated, direct, evidence))
    if not (
        keys.ndim == 1
        and keys.dtype.kind in "OU"
        and all(isinstance(k, str) and k for k in keys)
        and generated.shape == direct.shape == evidence.shape == keys.shape
        and generated.dtype == bool
        and direct.dtype.kind in "if"
        and evidence.dtype.kind in "if"
        and np.isfinite(direct).all()
        and np.isfinite(evidence[generated]).all()
        and start.ndim == 1
        and start.dtype.kind in "iu"
        and len(start)
        and start[0] == 0
        and start[-1] < len(keys)
        and (start[1:] > start[:-1]).all()
    ):
        raise ValueError("misaligned or invalid generated candidates")
    owner = np.repeat(np.arange(len(start)), np.diff(np.r_[start.astype(np.int64), len(keys)]))
    axis = np.lexsort((keys, owner))
    if ((owner[axis[1:]] == owner[axis[:-1]]) & (keys[axis[1:]] == keys[axis[:-1]])).any():
        raise ValueError("duplicate canonical key within owner")
    # The writer never sets a position, changes a probability or sees a
    # catalogue candidate. It supplies only an ordering over eligible keys.
    original = np.lexsort((keys, -direct.astype(float, copy=False), owner))
    order = original.copy()
    rows = np.flatnonzero(generated)
    ranked = np.lexsort((keys[rows], -evidence[rows].astype(float, copy=False), owner[rows]))
    order[generated[original]] = rows[ranked]
    logits = np.empty_like(direct)
    logits[order] = direct[original]
    return Assignment(original, order, logits)
