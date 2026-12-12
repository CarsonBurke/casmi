"""Ring products from two measured bridge parts. Input graphs are exact donor drawings."""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from casmi.structure.certify import certificate, csr_of
from scripts.discovery.far_proposer import decode, spelling
from scripts.discovery.far_proposer_grammar import SITE, require


@lru_cache(maxsize=8192)
def sites(raw):
    """Secondary sites can include the bridge root when it has a remaining hydrogen."""
    _, labels, _, _ = decode(raw)
    return tuple(np.flatnonzero((labels >> 4) & 15).tolist())


def ring_identity(a, x, b, y):
    """Canonicalize the complete graph independently of its assembly history."""
    i, al, ae, ak = decode(a)
    j, bl, be, bk = decode(b)
    require(x in sites(a) and y in sites(b), "missing hydrogen")
    require(x != i or y != j, "parallel edge")
    n = len(al)
    labels = np.concatenate((al, bl))
    labels[x] -= 1 << 4
    labels[n + y] -= 1 << 4
    ends = np.vstack((ae, be + n, [[i, n + j], [x, n + y]]))
    bonds = np.concatenate((ak, bk, [1, 1]))
    canon = certificate(labels, *csr_of(len(labels), ends, bonds))
    require(len(canon), "uncertified ring product")
    # The writer expects a rooted certificate. A completed graph can start anywhere.
    canon[1] |= SITE
    return canon.astype(np.uint32).tobytes()


def ring_product(a, x, b, y):
    return spelling(ring_identity(a, x, b, y))
