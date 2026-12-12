"""Additional physical parents of already proposed structures, independent of query scores."""

import numpy as np
from numba import njit

from casmi.e2s.isomers import formula_keys
from casmi.inverse import local_drawings, local_transduction

NAMES = ("outside", "all_curated", "np", "templates", "selected")


def probe(ptr, scores, width=25):
    """The support correction never sees a wider prefix or another query's chosen structures."""
    result = []
    for a, b in zip(ptr[:-1], ptr[1:], strict=True):
        active = np.flatnonzero(np.isfinite(scores[a:b])) + a
        order = np.argsort(-scores[active], kind="stable")
        result.append(active[order[:width]])
    return np.concatenate(result)


def rules(target, available, chunk=2048):
    """Select reverse actions with at least one eligible parent of the implied composition."""
    key = formula_keys(available)
    order = np.argsort(key)
    key = key[order]
    if len(available) == 0 or (key[1:] == key[:-1]).any():
        raise ValueError("ambiguous or empty inventory")
    valid = np.zeros((len(target), len(local_transduction.RULES)), bool)
    for i in range(0, len(target), chunk):
        group = target[i : i + chunk]
        f = (group[:, None] + local_transduction.DELTA).reshape(-1, target.shape[1])
        where = np.minimum(np.searchsorted(key, formula_keys(f)), len(key) - 1)
        keep = np.all(f == available[order[where]], 1)
        valid[i : i + chunk] = keep.reshape(len(group), -1)
    return valid


@njit(cache=True, nogil=True)
def search(code, legal, ordered):
    """Return exact reverse certificates on digest hits only. Verify against the parent before use."""
    graph = local_drawings.graph(code)
    rows, keys, move = local_transduction.products(*graph, legal)
    pos = np.empty(len(keys), np.int64)
    live = np.empty(len(keys), np.int64)
    n = 0
    for k in range(len(keys)):
        if keys[k] == 0:
            raise ValueError("uncertified alternative")
        i = np.searchsorted(ordered, keys[k])
        if i < len(ordered) and ordered[i] == keys[k]:
            pos[n] = i
            live[n] = k
            n += 1
    # The stored rule identifies a parent-to-product action.
    return len(keys), pos[:n], move[live[:n], 0] ^ 1, rows[live[:n]]


def counts(physical, sid, rule, query, probed, excluded, initial, natural):
    """Every site spelling and every beam path to one physical parent have a single vote.

    physical indexes the distinct probed products, sid the verified catalogue neighbours.
    query and probed hold the private placements of these products. excluded is a
    tuple (first owner of each role, corresponding veto arrays). initial is a
    two-column (owner, catalogue sid) table, including any covered spectral anchor.
    """
    bound, masks = excluded
    if not (
        np.all(physical[1:] >= physical[:-1])
        and len(physical) == len(sid) == len(rule)
        and np.all((sid >= 0) & (sid < 2**31))
        and len(query) == len(probed)
        and bound[0] == 0
        and len(bound) == len(masks)
    ):
        raise ValueError("different verified contact axes")
    left, right = np.searchsorted(physical, probed), np.searchsorted(physical, probed + 1)
    size = right - left
    case = np.repeat(np.arange(len(probed), dtype=np.int64), size)
    ix = np.arange(len(case)) + (right - size.cumsum())[case]
    ok = np.ones(len(ix), bool)
    role = np.searchsorted(bound, query[case], side="right") - 1
    for k, veto in enumerate(masks):
        rows = role == k
        ok[rows] = ~np.isin(sid[ix[rows]], veto)
    case, ix = case[ok], ix[ok]
    candidate = sid[ix].astype(np.int64)
    seed = initial[:, 0].astype(np.int64) * 2**31 + initial[:, 1]
    prefix = case * 2**31
    known = np.isin(query[case].astype(np.int64) * 2**31 + candidate, seed, kind="sort")
    ids, first = np.unique(prefix + candidate, return_index=True)
    coverage = np.unique(prefix + rule[ix])
    q = ids // 2**31
    result = np.zeros((len(probed), len(NAMES)), np.int32)
    result[:, 0] = np.bincount(q[~known[first]], minlength=len(probed))
    result[:, 1] = np.bincount(q, minlength=len(probed))
    result[:, 2] = np.bincount(q[natural[candidate[first]]], minlength=len(probed))
    result[:, 3] = np.bincount(coverage // 2**31, minlength=len(probed))
    result[:, 4] = result[:, 1] - result[:, 0]
    return result
