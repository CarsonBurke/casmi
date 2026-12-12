"""Issue the registered Direct and open-support policies without the answer tape."""

from __future__ import annotations

import hashlib

import numpy as np


def align(uid, offered):
    """Return offsets into a possibly permuted, complete set of opaque owner IDs."""
    lookup = {token: i for i, token in enumerate(offered)}
    wanted = [hashlib.sha256(f"v33.raw.1/{u}".encode()).hexdigest()[:20] for u in uid]
    if not (len(lookup) == len(offered) == len(wanted) and lookup.keys() == set(wanted)):
        raise ValueError("Different owner axes or duplicate owner")
    return np.fromiter((lookup[token] for token in wanted), dtype=np.int64, count=len(wanted))
