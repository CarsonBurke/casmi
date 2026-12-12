"""CPU preparation of typed atom correspondence and spectrum-alignment arrays."""

from __future__ import annotations

import numpy as np
from numba import njit, prange

from casmi.analog_ctx.alignment import align_peaks
from casmi.analog_evidence import shift_usable
from casmi.analogs import TOL_DA
from casmi.chem import parse_adduct
from casmi.forward.reference import MAPPED_RADIUS, WL_RADIUS, wl_hashes

MAX_ATOMS = 128
MAX_DEGREE = 8


@njit(cache=True, nogil=True)
def pack_graphs(rows, all_atoms, atom_off, all_edges, all_bonds, bond_off, width):
    atoms = np.zeros((len(rows), width, all_atoms.shape[1]), dtype=np.int8)
    n_atoms = np.zeros(len(rows), dtype=np.uint8)
    adjacent = np.full((len(rows), width, MAX_DEGREE), -1, dtype=np.int8)
    bonds = np.zeros((len(rows), width, MAX_DEGREE, all_bonds.shape[1]), dtype=np.int8)
    hashes = np.zeros((len(rows), width, WL_RADIUS + 1), dtype=np.uint64)
    for i, row in enumerate(rows):
        a0, a1 = atom_off[row], atom_off[row + 1]
        b0, b1 = bond_off[row], bond_off[row + 1]
        n = a1 - a0
        if n == 0 or n > width:
            continue
        degree = np.zeros(n, dtype=np.int8)
        for u, v in all_edges[b0:b1]:
            degree[u] += 1
            degree[v] += 1
        if degree.max() > MAX_DEGREE:
            continue
        n_atoms[i] = n
        atoms[i, :n] = all_atoms[a0:a1]
        degree[:] = 0
        for edge in range(b0, b1):
            u, v = all_edges[edge]
            adjacent[i, u, degree[u]], adjacent[i, v, degree[v]] = v, u
            bonds[i, u, degree[u]], bonds[i, v, degree[v]] = all_bonds[edge], all_bonds[edge]
            degree[u] += 1
            degree[v] += 1
        hashes[i, :n] = wl_hashes(atoms[i, :n], all_edges[b0:b1].astype(np.int64),
                                  all_bonds[b0:b1, 0].astype(np.int64), WL_RADIUS)
    return atoms, n_atoms, adjacent, bonds, hashes


@njit(cache=True, nogil=True)
def _seed(t_hash, r_hash, mapping, used):
    t, r = len(t_hash), len(r_hash)
    for radius in range(t_hash.shape[1] - 1, MAPPED_RADIUS - 1, -1):
        for a in range(t):
            if mapping[a] >= 0:
                continue
            h = t_hash[a, radius]
            if np.count_nonzero(t_hash[:, radius] == h) != 1:
                continue
            match = -1
            for b in range(r):
                if r_hash[b, radius] != h:
                    continue
                if match >= 0:
                    match = -1
                    break
                match = b
            if match >= 0 and not used[match]:
                mapping[a] = match
                used[match] = True


@njit(cache=True, nogil=True)
def atom_map(target, donor, atoms, n_atoms, adjacent, bonds, hashes, mapping, changed):
    """Align unique WL seeds and grow a one-to-one typed bonded correspondence."""
    nt, nr = int(n_atoms[target]), int(n_atoms[donor])
    if not nt or not nr:
        return
    t_hash, r_hash = hashes[target, :nt], hashes[donor, :nr]
    t_adj, r_adj = adjacent[target], adjacent[donor]
    used = np.zeros(nr, dtype=np.bool_)
    _seed(t_hash, r_hash, mapping, used)
    while True:
        ta, ra, best_hash, best_bond = -1, -1, -1, -1
        for a in range(nt):
            b = mapping[a]
            if b < 0:
                continue
            for ti, a_next in enumerate(t_adj[a]):
                if a_next < 0:
                    break
                if mapping[a_next] >= 0:
                    continue
                for ri, b_next in enumerate(r_adj[b]):
                    if b_next < 0:
                        break
                    if (used[b_next] or bonds[target, a, ti, 0] != bonds[donor, b, ri, 0] or
                            atoms[target, a_next, 0] != atoms[donor, b_next, 0]):
                        continue
                    agreement = 0
                    for depth in range(t_hash.shape[1]):
                        if t_hash[a_next, depth] != r_hash[b_next, depth]:
                            break
                        agreement += 1
                    if agreement < best_hash:
                        continue
                    shared = 0
                    for neighbor in t_adj[a_next]:
                        if neighbor >= 0 and mapping[neighbor] >= 0:
                            shared += np.any(r_adj[b_next] == mapping[neighbor])
                    if (agreement > best_hash or shared > best_bond or
                            (shared == best_bond and (a_next < ta or (a_next == ta and b_next < ra)))):
                        ta, ra, best_hash, best_bond = a_next, b_next, agreement, shared
        if ta < 0:
            break
        mapping[ta], used[ra] = ra, True
    for a in range(nt):
        b = mapping[a]
        changed[a] = b < 0 or t_hash[a, 1] != r_hash[b, 1]


@njit(cache=True, parallel=True, nogil=True)
def pack_correspondence(candidates, donors, eligible, atoms, n_atoms, adjacent, bonds, hashes):
    n_query, n_candidate = candidates.shape
    shape = (n_query, n_candidate, donors.shape[1], atoms.shape[1])
    mapping = np.full(shape, -1, dtype=np.int8)
    changed = np.zeros(shape, dtype=np.bool_)
    for q in prange(len(candidates)):
        for c, candidate in enumerate(candidates[q]):
            if candidate < 0:
                continue
            for k, donor in enumerate(donors[q]):
                if donor >= 0 and eligible[q, c, k]:
                    atom_map(candidate, donor, atoms, n_atoms, adjacent, bonds, hashes,
                             mapping[q, c, k], changed[q, c, k])
    return mapping, changed


@njit(cache=True, parallel=True, nogil=True)
def pack_flat_correspondence(candidates, context, donors, eligible, atoms, n_atoms, adjacent, bonds, hashes):
    shape = (len(candidates), donors.shape[1], atoms.shape[1])
    mapping = np.full(shape, -1, dtype=np.int8)
    changed = np.zeros(shape, dtype=np.bool_)
    for i in prange(len(candidates)):
        candidate = candidates[i]
        for k, donor in enumerate(donors[context[i]]):
            if donor >= 0 and eligible[i, k]:
                atom_map(candidate, donor, atoms, n_atoms, adjacent, bonds, hashes, mapping[i, k], changed[i, k])
    return mapping, changed


def peak_features(query: np.ndarray, donor: np.ndarray, query_precursor: float, donor_precursor: float,
                  query_adduct: str, donor_adduct: str, exact_delta: float, limit: int) -> np.ndarray:
    """Selected query peaks with explicit direct, exact-shift and neutral-loss channels."""
    order = np.sort(np.argsort(-query[:, 1], kind="stable")[:limit])
    qm = query[order, 0].astype(np.float64)
    measured = query_precursor - donor_precursor
    ad = parse_adduct(query_adduct)
    same = query_adduct == donor_adduct and ad is not None and ad.n_mol == 1 and abs(ad.charge) == 1
    shifted = shift_usable(query_adduct, donor_adduct, exact_delta) and abs(measured - exact_delta) <= TOL_DA
    a = align_peaks(qm, donor[:, 0], exact_delta if shifted else None, measured if same else None)
    result = np.zeros((len(qm), 11), np.float32)
    result[:, 0] = qm / 1000
    result[:, 1] = (query_precursor - qm) / 1000
    result[:, 2] = np.sqrt(query[order, 1])
    if len(donor):
        for c in range(3):
            present = a.donor[:, c] >= 0
            result[present, 3 + c * 2] = np.sqrt(donor[a.donor[present, c], 1])
            result[present, 4 + c * 2] = a.residual[present, c] / TOL_DA
    result[:, 9] = shifted
    result[:, 10] = (measured - exact_delta) / TOL_DA if shifted else 0
    return result
