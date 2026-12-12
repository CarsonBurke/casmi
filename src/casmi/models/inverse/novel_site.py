"""A normalized distribution over complete product graphs from branching proposals."""

import numpy as np
from numba import njit


@njit(cache=True, nogil=True)
def marginal(ptr, child, code, graph, start, first, last, operators, sites, pairs):
    """Multiply operator and position probabilities, summing distinct routes to one graph.

    `ptr` partitions operator rows by owner. `child` locates their legal product
    slots in `code` and `start` locates the matching slots in the full position
    table. `graph` partitions consecutive unique graph ordinals by owner. Output
    rows cover owners [first,last) in graph order. Columns select (operator,
    position) hypotheses. The two stages share the latent operation, never
    compare logits from different normalizations.
    """
    if first < 0 or first >= last or last >= len(ptr):
        raise ValueError("invalid owner block")
    n, d = operators.shape
    if (
        len(ptr) != len(graph)
        or ptr[-1] != n
        or len(start) != n
        or len(child) != n + 1
        or child[-1] != len(code)
    ):
        raise ValueError("different parent or product axes")
    methods = sites.shape[1]
    laws = len(pairs)
    for a, b in pairs:
        if not 0 <= a < d or not 0 <= b < methods:
            raise ValueError("price column outside roster")
    out = np.empty((graph[last] - graph[first], laws), np.float32)
    k = np.max(np.diff(graph[first : last + 1]))
    out64 = np.empty((k, laws), np.float64)
    weights = np.empty((np.max(np.diff(ptr[first : last + 1])), d), np.float64)
    positions = np.empty((np.max(np.diff(child[ptr[first] : ptr[last] + 1])), methods), np.float64)
    totals = np.empty(methods, np.float64)
    worst = 0.0
    for u in range(first, last):
        i, j = ptr[u], ptr[u + 1]
        g, h = graph[u], graph[u + 1]
        if i == j or g == h:
            raise ValueError("cannot normalize an empty observation")
        out64[: h - g] = 0.0
        for col in range(d):
            top = np.max(operators[i:j, col])
            total = 0.0
            for r in range(i, j):
                w = np.exp(np.float64(operators[r, col]) - top)
                weights[r - i, col] = w
                total += w
            for r in range(i, j):
                weights[r - i, col] /= total
        for r in range(i, j):
            width = child[r + 1] - child[r]
            offset = start[r]
            if width < 1 or offset < 0 or offset + width > len(sites):
                raise ValueError("missing or truncated roster")
            totals[:] = 0.0
            for row in range(width):
                for col in range(methods):
                    p = np.exp(np.float64(sites[offset + row, col]))
                    totals[col] += p
                    positions[row, col] = p
            for col in range(methods):
                residual = abs(totals[col] - 1.0)
                if not residual < 1e-5:
                    raise ValueError("conditional probability leakage")
                worst = max(worst, residual)
            for row in range(width):
                ident = code[child[r] + row] - g
                if not 0 <= ident < h - g:
                    raise ValueError("graph belongs to another owner")
                for arm in range(laws):
                    parent, mode = pairs[arm, 0], pairs[arm, 1]
                    out64[ident, arm] += weights[r - i, parent] * positions[row, mode] / totals[mode]
        for col in range(laws):
            if not abs(out64[: h - g, col].sum() - 1.0) < 1e-9:
                raise ValueError("incomplete graph distribution")
        for row in range(h - g):
            for col in range(laws):
                if not out64[row, col] > 0:
                    raise ValueError("unpriced graph")
                out[g - graph[first] + row, col] = np.log(out64[row, col])
    return out, worst
