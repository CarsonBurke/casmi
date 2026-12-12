"""Vectorized abundance and carrier law on arbitrary fixed elemental offers."""

from __future__ import annotations

import numpy as np

from casmi.inverse import universal_rank as rank


def convention(x, vocab):
    """An additive price for even/odd formula parity, once per owner."""
    if x.counts.ndim != 1 or (x.counts < 0).any() or x.counts.sum() != len(x.adduct):
        raise ValueError("invalid measurement counts")
    ad = x.adduct
    if ad.ndim != 1 or ad.dtype.kind not in "iu" or np.any(ad < 0) or np.any(ad >= len(vocab)):
        raise ValueError("bad carrier")
    price = np.array([rank.parity(np.array([k]), vocab) for k in range(len(vocab))])
    total = np.zeros((len(x.counts), 2))
    q = np.repeat(np.arange(len(x.counts)), x.counts)
    if len(q):
        np.add.at(total, q, price[ad])
    return total / x.counts.clip(min=1)[:, None]


def prior(vectors):
    return rank.chemical(vectors, vectors @ rank.lattice.MASS, np.zeros(2))


def transport(charges, owner, vectors):
    """The same count vector gets exactly the same charge prior for each owner."""
    if (
        charges.ndim != 2
        or charges.shape[1] != 2
        or owner.ndim != 1
        or owner.dtype.kind not in "iu"
        or vectors.shape != (len(owner), 16)
        or vectors.dtype.kind not in "iu"
        or np.any(owner < 0)
        or np.any(owner >= len(charges))
        or np.any(vectors < 0)
        or np.any(vectors > 65535)
        or np.any(vectors[:, 0] == 0)
    ):
        raise ValueError("invalid formula axis")
    atoms = np.ascontiguousarray(vectors, np.int32)
    total = prior(atoms)
    return total - charges[owner, (atoms @ rank.VALENCE) & 1]
