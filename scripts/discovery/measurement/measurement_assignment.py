"""Conditional permutation likelihoods and exact repeated-acquisition supports."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations

import numpy as np
import torch
from numba import njit


@dataclass(frozen=True)
class Loss:
    """Nats per row of each square batch member. The two parts sum to individual."""

    individual: torch.Tensor
    assignment: torch.Tensor
    distinct: torch.Tensor


@lru_cache(maxsize=8)
def _layers(width):
    """Subset transitions. Row r chooses one column from the current subset of size r+1."""
    previous = {(): 0}
    layers = []
    for count in range(1, width + 1):
        subsets = list(combinations(range(width), count))
        sources = [[previous[cols[:j] + cols[j + 1 :]] for j in range(count)] for cols in subsets]
        layers.append((torch.tensor(sources), torch.tensor(subsets)))
        previous = {cols: i for i, cols in enumerate(subsets)}
    return layers


def loss(logits: torch.Tensor) -> Loss:
    """All permutations in O(n 2**n) operations.

    Input shape (batch, n, n) with the genuine assignment on the diagonal.
    Consumers must already have verified a balanced support of distinct targets.
    Half precision inputs use FP32 for the subtraction and subset reductions.
    """
    if (
        logits.ndim != 3
        or logits.shape[1] != logits.shape[2]
        or not 1 <= logits.shape[1] <= 8
        or not logits.is_floating_point()
        or not torch.isfinite(logits).all()
    ):
        raise ValueError("expected finite real square matrices of size 1 to 8")
    batch, n, _ = logits.shape
    if logits.element_size() < 4:
        logits = logits.float()
    # Moving the diagonal to zero eliminates large constants from each complete permutation.
    z = logits - logits.diagonal(dim1=1, dim2=2).unsqueeze(-1)
    independent = z.logsumexp(-1).mean(-1)
    log_mass = z.new_zeros((batch, 1))
    for row, (previous, cols) in enumerate(_layers(n)):
        log_mass = (log_mass[:, previous] + z[:, row, cols]).logsumexp(-1)
    conditional = log_mass[:, 0] / n
    return Loss(independent, conditional, independent - conditional)


def _groups(table):
    return np.unique(table, axis=0, return_inverse=True)[1].reshape(-1)


def partitions(group):
    """Each rectangular output holds all groups of one exact cardinality."""
    if group.ndim != 1 or group.dtype.kind not in "iu":
        raise ValueError("expected integer group indices")
    order = np.argsort(group, kind="stable")
    sizes = np.unique(group[order], return_counts=True)[1]
    starts = np.cumsum(sizes) - sizes
    for width in np.unique(sizes):
        yield order[starts[sizes == width, None] + np.arange(width)]


def pairs(formula, component):
    """One unordered comparison per same-formula pair outside linked components."""
    if formula.ndim != 2 or component.shape != (len(formula),):
        raise ValueError("misaligned identity axes")
    chunks = [np.empty((2, 0), np.int64)]
    for rows in partitions(_groups(formula)):
        if rows.shape[1] > 1:
            lo, hi = np.triu_indices(rows.shape[1], 1)
            chunks.append(np.stack((rows[:, lo].ravel(), rows[:, hi].ravel())))
    a, b = np.concatenate(chunks, axis=1)
    keep = component[a] != component[b]
    return a[keep], b[keep]


@njit(cache=True)
def _intersects(a, b, starts, sorted_codes):
    output = np.zeros(len(a), dtype=np.bool_)
    for i in range(len(a)):
        x, y = a[i], b[i]
        u, v = starts[x], starts[y]
        # Negative codes are ineligible, including matching missing settings.
        while u < starts[x + 1] and v < starts[y + 1]:
            left, right = sorted_codes[u], sorted_codes[v]
            if left < right or left < 0:
                u += 1
            elif right < left:
                v += 1
            else:
                output[i] = True
                break
    return output


@dataclass(frozen=True)
class Context:
    carrier: np.ndarray
    energy: np.ndarray
    bundle: np.ndarray


def contexts(a, b, offsets, library, domain, adduct, ce):
    """Compare carrier contexts, then measured CE, then the complete scan multiset.

    A bundle ID of -1 is ineligible. Preserve setting order within a scan,
    ignore acquisition ordering across a bundle and retain scan multiplicity.
    """
    n = len(offsets) - 1
    if (
        offsets[0] != 0
        or not np.all(np.diff(offsets) > 0)
        or ce.ndim != 2
        or len(ce) != offsets[-1]
        or any(v.shape != (len(ce),) for v in (library, domain, adduct))
        or np.isinf(ce).any()
        or a.shape != b.shape
        or any((v < 0).any() or (v >= n).any() for v in (a, b))
    ):
        raise ValueError("invalid acquisition geometry")
    known = (library >= 0) & (domain >= 0) & (adduct >= 0)
    measured = np.isfinite(ce)
    energized = known & measured.any(1) & ((ce > 0) | ~measured).all(1)
    coarse = _groups(np.column_stack((library, domain, adduct)))
    settings = _groups(np.column_stack((coarse, np.where(measured, ce, np.inf))))
    owner = np.repeat(np.arange(n), np.diff(offsets))

    def ordered(codes, valid):
        x = np.where(valid, codes, -1)
        return x[np.lexsort((x, owner))]

    carrier = _intersects(a, b, offsets, ordered(coarse, known))
    full = ordered(settings, energized)
    energy = _intersects(a, b, offsets, full)
    usable = np.flatnonzero(full[offsets[:-1]] >= 0)
    bundle = np.full(n, -1, np.int64)
    first = 0
    sizes = np.diff(offsets)[usable]
    for width in np.unique(sizes):
        ix = usable[sizes == width]
        keys = _groups(full[offsets[ix, None] + np.arange(width)])
        bundle[ix] = keys + first
        first += keys.max() + 1
    return Context(carrier, energy, bundle)
