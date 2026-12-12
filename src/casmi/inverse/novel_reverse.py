"""Sparse, training-only cross-composition parent labels with exact two-way graph checks."""

import numpy as np
from numba import njit

from casmi.e2s.isomers import formula_keys
from casmi.inverse import convergent_products as products
from casmi.inverse import local_parent as parent
from casmi.inverse import local_transduction as law
from casmi.structure.pickled import ELEMENT_OF


def permitted(formulas, public):
    """Check every shifted count vector against the allowed *parent* composition index."""
    ids = formula_keys(public)
    order = np.argsort(ids)
    ids = ids[order]
    if len(ids) == 0 or not np.all(ids[1:] > ids[:-1]):
        raise ValueError("empty or ambiguous source composition")
    valid = np.empty((len(formulas), len(law.ALL)), bool)
    for start in range(0, len(formulas), 2048):
        source = formulas[start : start + 2048].astype(np.int16)
        vectors = (source[:, None] + parent.DELTA).reshape(-1, source.shape[1])
        rows = np.flatnonzero((vectors >= 0).all(1))
        shifted = formula_keys(vectors[rows])
        j = np.minimum(np.searchsorted(ids, shifted), len(ids) - 1)
        found = np.zeros(len(vectors), bool)
        found[rows] = (ids[j] == shifted) & (public[order[j]] == vectors[rows]).all(1)
        valid[start : start + len(source)] = found.reshape(len(source), -1)[:, parent.INDEX.ravel()]
    return valid


@njit(cache=True)
def _formula(labels):
    formula = np.zeros(16, np.int64)
    for label in labels:
        e = ELEMENT_OF[label & 255]
        if e < 0:
            raise ValueError("unsupported atom")
        formula[e] += 1
        formula[1] += (label >> 13) & 31
    return formula


@njit(cache=True, nogil=True)
def routes(target, rules, keys, sids, hidden):
    """Retrieve a shortlist of parent drawings, merging only equivalent placements."""
    rows, addresses, moves = law.products(*target, rules)
    hits = [(np.int64(0), np.int64(0), np.int64(0))]
    hits.pop()
    refused = excluded = 0
    for j, key in enumerate(addresses):
        if not key:
            if rows[j, -1]:
                raise ValueError("uncertified address")
            refused += 1
            continue
        k = np.searchsorted(keys, key)
        rule = moves[j, 0] ^ 1
        while k < len(keys) and keys[k] == key:
            sid = sids[k]
            k += 1
            if sid == hidden:
                excluded += 1
                continue
            duplicate = False
            for prev, r, first in hits:
                if sid == prev and rule == r and np.array_equal(rows[first], rows[j]):
                    duplicate = True
                    break
            if not duplicate:
                hits.append((np.int64(sid), rule, np.int64(j)))
    return rows, hits, refused, excluded


@njit(cache=True, nogil=True)
def certify(source, rule, short, target):
    """Check the full parent drawing and one legal forward route on the native graph."""
    code = law.code(*source)
    if not len(code) or len(code) != short[-1] or not np.array_equal(code, short[: len(code)]):
        return -1, -1, -1
    for move in law._sites(*source, law.ALL[rule : rule + 1]):
        if np.array_equal(law.code(*law._edit(*source, move)), target):
            return move[1], move[2], move[3]
    raise ValueError("accepted parent without a reversible edit")


@njit(cache=True, nogil=True)
def block(owners, rows, truth, formulas, groups, permitted, keys, sids, status, ao, atom, bo, bond, feat):
    """Thread-safe read from the shared graph and digest stores. No label-dependent proposals."""
    contacts = [(np.int64(0), np.int64(0), np.int64(0), np.int64(0), np.int64(0), np.int64(0))]
    contacts.pop()
    stats = np.zeros((len(owners), 6), np.int32)
    for p, i in enumerate(owners):
        target = products.native(rows[i], ao, atom, bo, bond, feat)
        if not np.array_equal(_formula(target[0]), formulas[groups[i]]):
            raise ValueError("target composition disagrees with graph")
        allowed = law.ALL[permitted[groups[i]]]
        positions, hits, refused, hidden = routes(target, allowed, keys, sids, truth[i])
        stats[p, 0] = len(positions)
        stats[p, 1] = refused
        stats[p, 2] = len(hits)
        stats[p, 3] = hidden
        if not len(hits):
            continue
        native = law.code(*target)
        if not len(native):
            stats[p, 4] = len(hits)
            continue
        for sid, k, j in hits:
            if status[sid]:
                stats[p, 4] += 1
                continue
            source = products.native(sid, ao, atom, bo, bond, feat)
            a, b, c = certify(source, k, positions[j], native)
            if a < 0:
                stats[p, 5] += 1
                continue
            contacts.append((np.int64(i), sid, k, a, b, c))
    return stats, contacts
