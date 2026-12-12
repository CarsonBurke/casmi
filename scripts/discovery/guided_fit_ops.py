"""Six composition-changing v13 guided operators on packed, neutral reaction centres."""

import numpy as np
from numba import njit

from casmi.inverse.local_transduction import AROMATIC, H, NEUTRAL


@njit(cache=True)
def sites(z, e, b, op):
    """Skip charged centres. Avoid shifts on conjugated aromatic carbon and alternate valences."""
    if not 1 <= op <= 6:
        raise ValueError("unknown operator")
    out = np.empty(max(len(z), len(b)), np.int16)
    count = 0
    if op in (3, 4):
        for i in range(len(b)):
            if b[i] != (2 if op == 3 else 1):
                continue
            a, c = e[i, 0], e[i, 1]
            if (z[a] & 255) != 6:
                a, c = c, a
            if (
                (z[a] & 255) != 6
                or (z[c] & 255) not in (6, 8)
                or ((z[a] | z[c]) & AROMATIC)
                or (z[a] & (31 << 8)) != NEUTRAL
                or (z[c] & (31 << 8)) != NEUTRAL
            ):
                continue
            if op == 4 and (not (z[a] & (31 << 13)) or not (z[c] & (31 << 13))):
                continue
            if (z[c] & 255) == 8:
                ok = True
                for j in range(len(b)):
                    if j == i:
                        continue
                    u, v = e[j, 0], e[j, 1]
                    if (
                        u == c
                        or v == c
                        or (op == 3 and (u == a or v == a) and (z[u + v - a] & 255) in (7, 8))
                    ):
                        ok = False
                        break
                if not ok:
                    continue
            out[count] = i
            count += 1
    else:
        for i, val in enumerate(z):
            element = val & 255
            if (val & (31 << 8)) != NEUTRAL or not (val & (31 << 13)):
                continue
            if (
                (op == 1 and element in (6, 7, 8))
                or (op == 6 and element in (7, 8))
                or (op in (2, 5) and element == 6)
            ):
                out[count] = i
                count += 1
    return out[:count]


@njit(cache=True)
def draw(z, e, b, op, i):
    if op in (3, 4):
        h = H if op == 3 else -H
        a = z.copy()
        c = b.copy()
        a[e[i, 0]] += h
        a[e[i, 1]] += h
        c[i] = 3 - c[i]
        return a, e, c
    add = 1 if op <= 2 else op - 3
    n, m = len(z), len(e)
    a = np.empty(n + add, np.int64)
    f = np.empty((m + add, 2), np.int64)
    c = np.ones(m + add, np.int64)
    a[:n] = z
    a[i] -= H
    f[:m] = e
    c[:m] = b
    f[m, 0] = i
    f[m, 1] = n
    methyl = 6 + NEUTRAL + 3 * H
    if op == 1:
        a[n] = methyl
    elif op == 2:
        a[n] = 8 + NEUTRAL + H
    elif op in (5, 6):
        a[n] = (8 if op == 5 else 6) + NEUTRAL
        a[n + 1] = methyl
        f[m + 1, 0] = n
        f[m + 1, 1] = n + 1
        if op == 6:
            a[n + 2] = 8 + NEUTRAL
            f[m + 2, 0] = n
            f[m + 2, 1] = n + 2
            c[m + 2] = 2
    else:
        raise ValueError("unknown op")
    return a, f, c
