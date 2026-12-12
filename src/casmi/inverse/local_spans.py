"""Address each requested parent price without materializing owner-catalogue pair grids."""

from __future__ import annotations

import numpy as np
from numba import njit


@njit(cache=True, nogil=True)
def _index(cols, starts, widths, query, n_query, n_graph, tile):
    """A stable counting sort by graph tile. Each tile owns only its live query rows."""
    n = (n_graph + tile - 1) // tile
    support = np.zeros((n, n_query), np.int32)
    sizes = np.zeros(n + 1, np.int64)
    for j in range(len(query)):
        for i in range(starts[j], starts[j] + widths[j]):
            group = cols[i] // tile
            support[group, query[j]] = 1
            sizes[group + 1] += 1
    ptr = np.cumsum(sizes)
    counts = np.zeros(n + 1, np.int64)
    owners = np.empty(support.sum(), np.int32)
    p = 0
    for g in range(n):
        for r in range(n_query):
            if support[g, r]:
                owners[p] = r
                support[g, r] = p - counts[g]
                p += 1
        counts[g + 1] = p
    cursor = ptr[:-1].copy()
    source = np.empty(ptr[-1], np.int32)
    destination = np.empty(ptr[-1], np.int32)
    entry = 0
    for j in range(len(query)):
        for i in range(starts[j], starts[j] + widths[j]):
            g, pos = divmod(cols[i], tile)
            k = cursor[g]
            source[k] = support[g, query[j]] * min(tile, n_graph - g * tile) + pos
            destination[k] = entry
            cursor[g] += 1
            entry += 1
    return ptr, counts, owners, source, destination


def index(columns, starts, widths, query, n_query, n_graph, tile):
    """Return physical block pointers, live-owner pointers and gather/scatter addresses."""
    if not (
        tile >= 1
        and 1 <= n_graph < 2**31
        and n_query * tile < 2**31
        and all(a.dtype.kind == "i" and a.ndim == 1 for a in (columns, starts, widths, query))
        and starts.shape == widths.shape == query.shape
        and np.all((columns >= 0) & (columns < n_graph))
        and np.all((query >= 0) & (query < n_query))
        and np.all((starts >= 0) & (widths > 0) & (starts + widths <= len(columns)))
        and widths.sum() < 2**31
    ):
        raise ValueError("unaddressable pricing spans")
    return _index(columns, starts, widths, query, n_query, n_graph, tile)
