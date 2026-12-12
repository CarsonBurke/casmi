"""Fit local energies on the signed teacher graphs only."""

from __future__ import annotations

import hashlib
from collections import Counter

import numpy as np
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import expit

from casmi import cache as column_cache
from casmi.structure.certify import atom_label, certificate, csr_of
from scripts.discovery import frontier_real_search as search

PENALTY = 32.0


def seed(key):
    return int.from_bytes(hashlib.blake2s(str(key).encode(), digest_size=4).digest(), "little")


def store_columns():
    from casmi.structure.graph import graph_cache
    from scripts.discovery import panel_targets

    cache = graph_cache()
    if cache.root.name != panel_targets.GRAPH:
        raise ValueError("changed drawing store")
    columns = cache.columns()
    for a in columns.values():
        column_cache.random_access(a)
    return columns


def read(columns, row):
    if row < 0 or row >= len(columns["status"]) or columns["status"][row] != 0:
        raise ValueError("invalid TRAIN graph")
    atoms = columns["atom"][slice(*columns["atom_off"][row : row + 2])]
    bonds = slice(*columns["bond_off"][row : row + 2])
    ends = columns["bond"][bonds]
    g = np.zeros((len(atoms), len(atoms)), np.int8)
    u, v = ends.T
    g[u, v] = g[v, u] = columns["bond_feat"][bonds, 0]
    # Explicit H atoms are outside this heavy-graph grammar.
    if not np.isin(atoms[:, 0], (0, 2, 3)).all():
        return None
    z = np.array([0, -1, 1, 2], np.int32)[atoms[:, 0]]
    return z, atoms[:, 2].astype(np.int32), atoms[:, 3].astype(np.int32), g


def forms(z, h, charge, raw):
    """Enumerate feasible aromatic single/double refinements, preserving local H.

    A necessary aromatic double bond is a matching on deficient vertices.
    No aromatic inference or rewriting of generated graphs takes place.
    """
    if np.any(charge) or np.any(raw > 4) or np.any(raw < 0):
        return
    aromatic = raw == 4
    g = raw.copy()
    g[aromatic] = 1
    need = 4 - z - h - g.sum(1)
    if np.any(need < 0) or np.any(need > 1):
        return

    def visit():
        pending = np.flatnonzero(need)
        if not len(pending):
            yield g.copy()
            return
        i = pending[0]
        need[i] = 0
        for j in np.flatnonzero(aromatic[i] & (need == 1)):
            need[j] = 0
            g[i, j] = g[j, i] = 2
            yield from visit()
            g[i, j] = g[j, i] = 1
            need[j] = 1
        need[i] = 1

    yield from visit()


def key(z, g, h=None, charge=None, *, skeleton=False):
    """Unambiguous bytes including graph size. Avoid generic graph hashes."""
    u, v = np.where(np.triu(g, 1))
    ends = np.column_stack((u, v))
    bonds = np.ones(len(u), np.int64) if skeleton else g[u, v].astype(np.int64)
    znum = z.astype(np.int64) + 6
    if skeleton:
        labels = znum
    else:
        if h is None:
            h = 4 - z - g.sum(1)
        zero = np.zeros(len(z), np.int64)
        labels = atom_label(znum, zero if charge is None else charge, h, zero, zero)
    code = certificate(labels, *csr_of(len(z), ends, bonds))
    if not len(code):
        raise ValueError("certificate limit exceeded")
    # The terminal byte survives NumPy S padding removal.
    return code.astype("<i4").tobytes() + b"!"


def matrix(rows):
    ptr = np.concatenate(([0], np.cumsum([len(x) for x in rows], dtype=np.int64)))
    index = np.concatenate(rows) if rows else np.empty(0, np.int32)
    x = sparse.csr_matrix((np.ones(len(index)), index, ptr), shape=(len(rows), search.WIDTH))
    x.sum_duplicates()
    return x


def examples(rows, formulas):
    """The only graph reads during modeling are supplied teacher rows."""
    columns = store_columns()
    stats = Counter()
    accepted = []
    features = []
    for order, idx in enumerate(np.argsort(rows)):
        if order and order % 512 == 0:
            column_cache.release_random()
        row = rows[idx]
        item = read(columns, row)
        if item is None:
            stats["element"] += 1
            continue
        z, h, charge, raw = item
        c, y, n, o = formulas[idx]
        if not np.array_equal(np.bincount(z, minlength=3), [c, n, o]) or h.sum() != y:
            stats["different_inventory"] += 1
            continue
        g = next(forms(z, h, charge, raw), None)
        if g is None:
            stats["unsupported_state"] += 1
            continue
        out = np.empty(10 * len(z), np.int32)
        if search._codes(z, g, out) < 0:
            stats["disconnected"] += 1
            continue
        graphs = search._perturb(z, g, seed((int(idx), "walk")))
        for a in graphs:
            stop = search._codes(z, a, out)
            if stop <= 0:
                raise ValueError("invalid perturbation")
            features.append(out[:stop].copy())
        accepted.append(idx)
    column_cache.release_random()
    if not accepted:
        raise ValueError("no supported teacher graphs")
    x = matrix(features)
    ind = 7 * np.arange(len(accepted))[:, None]
    diff = x[np.repeat(ind[:, 0], 6)] - x[(ind + np.arange(1, 7)).ravel()]
    diff.eliminate_zeros()
    stats.update(
        dict(
            usable=len(accepted),
            all=len(rows),
            nonzero_contrasts=int((np.diff(diff.indptr) > 0).sum()),
            terms=int(diff.nnz),
        )
    )
    return np.asarray(accepted), diff, dict(stats)


def fit(diff, center=None, sample_weights=None):
    if center is None:
        center = np.zeros(search.WIDTH)
    if sample_weights is None:
        sample_weights = np.ones(diff.shape[0])
    if (
        diff.shape != (len(sample_weights), len(center))
        or not np.isfinite(sample_weights).all()
        or np.any(sample_weights < 0)
    ):
        raise ValueError("invalid training weights")

    def objective(w):
        linear = diff @ w
        residual = w - center
        loss = sample_weights @ np.logaddexp(0, -linear) + 0.5 * PENALTY * (residual @ residual)
        grad = PENALTY * residual - diff.T @ (sample_weights * expit(-linear))
        return loss, grad

    result = minimize(objective, center, jac=True, method="L-BFGS-B", options=dict(maxiter=160, ftol=1e-8))
    if not result.success or not np.isfinite(result.x).all():
        raise RuntimeError(f"failed energy fit: {result.message}")
    return result.x


def adapt(prior, diff, cosine):
    if (
        len(cosine) * 6 != diff.shape[0]
        or not np.isfinite(cosine).all()
        or np.any(cosine < -1e-6)
        or np.any(cosine > 1.0001)
    ):
        raise ValueError("inconsistent measured evidence")
    ids = np.argsort(-cosine, kind="stable")[:256]
    weights = np.square(cosine[ids].astype(float))
    if not weights.sum():
        return prior.copy()
    contrasts = (ids[:, None] * 6 + np.arange(6)).ravel()
    return fit(diff[contrasts], prior, np.repeat(weights / weights.mean(), 6))
