"""Formula-conserving constrained bond-frontier state for whole-graph molecular decoding.

Maintains exact heavy-atom inventory, certified zero-radical RDKit valences, formal charge
conservation, hydrogen reachability (min_H <= H_rem <= max_H and non-stranding), and
Union-Find connectedness at every bond-addition step. Supports both empty-start de-novo
assembly and partial-graph completion from a preserved donor subgraph.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from numba import njit, prange
from rdkit import Chem, rdBase
from rdkit.Chem import rdMolDescriptors

from casmi.chem import ELEMENT_INDEX, ELEMENT_MASSES, ELEMENTS, metric_key_mol, parse_formula

_PERIODIC = Chem.GetPeriodicTable()
_ATOMIC = tuple(_PERIODIC.GetAtomicNumber(symbol) for symbol in ELEMENTS)
_ATOMIC_TO_ELEM_IDX = {z: i for i, z in enumerate(_ATOMIC)}
_HYDROGEN_IDX = ELEMENT_INDEX["H"]
_HEAVY_ATOMIC = frozenset(_ATOMIC) - {1}
_MAX_Z = max(_ATOMIC)
_BONDS_RDKIT = (None, Chem.BondType.SINGLE, Chem.BondType.DOUBLE, Chem.BondType.TRIPLE, Chem.BondType.AROMATIC)

# Monoisotopic atomic masses indexed by atomic number Z (0.._MAX_Z)
_MASS_BY_Z = np.zeros(_MAX_Z + 1, dtype=np.float32)
for _sym, _z, _m in zip(ELEMENTS, _ATOMIC, ELEMENT_MASSES, strict=True):
    _MASS_BY_Z[_z] = float(_m)
_H_MASS = float(ELEMENT_MASSES[_HYDROGEN_IDX])

# (Z, formal_charge) pairs whose RDKit GetValenceList produces radical electrons (verified empirically)
_RADICAL_STATES = frozenset({(11, 2), (19, 2)})


def _build_certified_valence_table() -> tuple[dict[tuple[int, int], tuple[int, ...]], np.ndarray, np.ndarray]:
    """Build exact RDKit-certified zero-radical isoelectronic valence lookup for all ELEMENTS."""
    table: dict[tuple[int, int], tuple[int, ...]] = {}
    for z in sorted(_HEAVY_ATOMIC):
        for q in range(-2, 3):
            if (z, q) in _RADICAL_STATES or z - q <= 0:
                continue
            vals = tuple(sorted({int(v) for v in _PERIODIC.GetValenceList(z - q) if v >= 0}))
            if vals:
                table[(z, q)] = vals
    max_w = max(len(v) for v in table.values())
    arr = np.full((_MAX_Z + 1, 5, max_w), -1, dtype=np.int8)
    org_max = np.zeros((_MAX_Z + 1, 5), dtype=np.int8)
    for (z, q), vals in table.items():
        arr[z, q + 2, : len(vals)] = vals
        # Organic hypervalent headroom: S(q=0) -> 6, P(q=0) -> 5; all other pairs default to minimal certified valence
        if z == 16 and q == 0:
            org_max[z, q + 2] = 6
        elif z == 15 and q == 0:
            org_max[z, q + 2] = 5
        else:
            org_max[z, q + 2] = vals[0]
    return table, arr, org_max


CERTIFIED_VALENCE_DICT, CERTIFIED_VALENCE_TABLE, ORGANIC_MAX_VALENCE_TABLE = _build_certified_valence_table()


@lru_cache(maxsize=32768)
def formula_to_heavy_inventory(formula: str) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Return `(heavy_atomic_numbers_sorted, formula_vector_16)` for a molecular formula string."""
    counts = parse_formula(formula)
    if not counts or set(counts).difference(ELEMENTS):
        return (), (0,) * len(ELEMENTS)
    vec = tuple(int(counts.get(e, 0)) for e in ELEMENTS)
    atoms = tuple(
        z
        for z, cnt in sorted(zip(_ATOMIC, vec, strict=True))
        if z != 1
        for _ in range(cnt)
    )
    return atoms, vec


def formula_vector_to_heavy_inventory(formula_vec: np.ndarray | tuple[int, ...]) -> tuple[int, ...]:
    """Return sorted heavy atomic numbers from a length-16 `ELEMENTS` count vector."""
    return tuple(
        z
        for z, cnt in sorted(zip(_ATOMIC, formula_vec, strict=True))
        if z != 1
        for _ in range(int(cnt))
    )


def kekulize_drawn_bonds(
    elements_z: np.ndarray,
    charges_signed: np.ndarray,
    hydrogens: np.ndarray,
    bonds_mat: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert a bond matrix with optional code 4 (aromatic) into `(kekule_0123, is_aromatic_bool)`.

    If no bond has code 4, returns `(bonds_mat.astype(np.int8), zeros_bool)` without invoking RDKit.
    """
    bonds_i8 = np.asarray(bonds_mat, dtype=np.int8)
    arom_mask = bonds_i8 == 4
    if not np.any(arom_mask):
        return bonds_i8.copy(), arom_mask
    n = len(elements_z)
    rw = Chem.RWMol()
    for z, q, h in zip(elements_z, charges_signed, hydrogens, strict=True):
        a = Chem.Atom(int(z))
        a.SetFormalCharge(int(q))
        a.SetNumExplicitHs(int(h))
        a.SetNoImplicit(True)
        rw.AddAtom(a)
    us, vs = np.nonzero(np.triu(bonds_i8, 1))
    for u, v in zip(us.tolist(), vs.tolist(), strict=True):
        code = int(bonds_i8[u, v])
        rw.AddBond(u, v, _BONDS_RDKIT[code])
        if code == 4:
            rw.GetAtomWithIdx(u).SetIsAromatic(True)
            rw.GetAtomWithIdx(v).SetIsAromatic(True)
    mol = rw.GetMol()
    with rdBase.BlockLogs():
        mol.UpdatePropertyCache(strict=False)
        Chem.Kekulize(mol, clearAromaticFlags=True)
    kek = np.zeros((n, n), dtype=np.int8)
    for b in mol.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        order = int(round(b.GetBondTypeAsDouble()))
        kek[u, v] = kek[v, u] = order
    return kek, arom_mask


# ---------------------------------------------------------------------------
# Numba-compiled Union-Find & Exact Constrained Bond-Frontier Kernels
# ---------------------------------------------------------------------------


@njit(cache=True, nogil=True)
def _uf_find(roots: np.ndarray, x: int) -> int:
    while roots[x] != x:
        roots[x] = roots[roots[x]]
        x = roots[x]
    return x


@njit(cache=True, nogil=True)
def _top3_rem(rem: np.ndarray) -> tuple[int, int, int, int, int, int]:
    """Return `(m1, i1, m2, i2, m3, i3)` of the 3 largest values in `rem` in O(N)."""
    m1 = -1
    i1 = -1
    m2 = -1
    i2 = -1
    m3 = -1
    i3 = -1
    for i in range(len(rem)):
        v = int(rem[i])
        if v >= m1:
            m3, i3 = m2, i2
            m2, i2 = m1, i1
            m1, i1 = v, i
        elif v >= m2:
            m3, i3 = m2, i2
            m2, i2 = v, i
        elif v >= m3:
            m3, i3 = v, i
    return m1, i1, m2, i2, m3, i3


@njit(cache=True, nogil=True)
def _new_max_after_move(
    u: int,
    v: int,
    delta: int,
    rem: np.ndarray,
    m1: int,
    i1: int,
    m2: int,
    i2: int,
    m3: int,
) -> int:
    """Exact `max_k rem'[k]` after subtracting `delta` from `rem[u]` and `rem[v]`, in O(1)."""
    ru_new = int(rem[u]) - delta
    rv_new = int(rem[v]) - delta
    if u != i1 and v != i1:
        other = m1
    elif (u == i1 and v == i2) or (u == i2 and v == i1):
        other = m3
    else:
        other = m2
    res = other
    if ru_new > res:
        res = ru_new
    if rv_new > res:
        res = rv_new
    return res


@njit(cache=True, nogil=True)
def _init_components(
    bonds: np.ndarray,
    rem: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Compute Union-Find `roots`, `comp_rem`, and `n_comp` from `(bonds, rem)`."""
    n = len(rem)
    roots = np.arange(n, dtype=np.int32)
    comp_rem = rem.astype(np.int16).copy()
    n_comp = n
    for i in range(n):
        for j in range(i + 1, n):
            if bonds[i, j] > 0:
                ri = _uf_find(roots, i)
                rj = _uf_find(roots, j)
                if ri != rj:
                    roots[rj] = ri
                    comp_rem[ri] += comp_rem[rj]
                    comp_rem[rj] = 0
                    n_comp -= 1
    return roots, comp_rem, n_comp


@njit(cache=True, nogil=True)
def _compute_legal_mask(
    bonds: np.ndarray,
    rem: np.ndarray,
    roots: np.ndarray,
    comp_rem: np.ndarray,
    n_comp: int,
    e_rem: int,
    h_target: int,
    forbidden_pairs: np.ndarray,
) -> np.ndarray:
    """Return exact `(n, n, 4)` bool mask where `mask[u, v, delta]` (`delta in 1..3`) is legal."""
    n = len(rem)
    legal = np.zeros((n, n, 4), dtype=np.bool_)
    if e_rem <= 0:
        return legal
    m1, i1, m2, i2, m3, _ = _top3_rem(rem)
    for u in range(n):
        if rem[u] <= 0:
            continue
        ru = _uf_find(roots, u)
        for v in range(u + 1, n):
            if rem[v] <= 0 or forbidden_pairs[u, v]:
                continue
            old = int(bonds[u, v])
            max_d = 3 - old
            if rem[u] < max_d:
                max_d = int(rem[u])
            if rem[v] < max_d:
                max_d = int(rem[v])
            if e_rem < max_d:
                max_d = e_rem
            if max_d <= 0:
                continue
            rv = _uf_find(roots, v)
            cross = ru != rv
            new_c = n_comp - 1 if cross else n_comp
            for delta in range(1, max_d + 1):
                new_e = e_rem - delta
                # Connectivity budget invariant: enough bond units left to merge remaining components
                if new_e < new_c - 1:
                    break
                # Component open-valence invariant: never seal off a component while >1 components remain
                if cross:
                    new_cr = int(comp_rem[ru]) + int(comp_rem[rv]) - 2 * delta
                else:
                    new_cr = int(comp_rem[ru]) - 2 * delta
                if new_c > 1 and new_cr < 1:
                    break
                # Non-stranding invariant: no single atom can exceed H_target + E_rem'
                if _new_max_after_move(u, v, delta, rem, m1, i1, m2, i2, m3) > h_target + new_e:
                    continue
                legal[u, v, delta] = True
                legal[v, u, delta] = True
    return legal


@njit(cache=True, nogil=True)
def _is_connected_after_swap(bonds: np.ndarray, a: int, b: int, u: int, v: int) -> bool:
    """Check in O(N^2) if decrementing `(a,b)` and incrementing `(u,a),(v,b)` keeps graph connected."""
    n = len(bonds)
    roots = np.arange(n, dtype=np.int32)
    comps = n
    for i in range(n):
        for j in range(i + 1, n):
            w = int(bonds[i, j])
            if (i == a and j == b) or (i == b and j == a):
                w -= 1
            if (i == u and j == a) or (i == a and j == u):
                w += 1
            if (i == v and j == b) or (i == b and j == v):
                w += 1
            if w > 0:
                ri = _uf_find(roots, i)
                rj = _uf_find(roots, j)
                if ri != rj:
                    roots[rj] = ri
                    comps -= 1
    return comps == 1


@njit(cache=True, nogil=True)
def _frontier_reroute(
    scores: np.ndarray,
    bonds: np.ndarray,
    rem: np.ndarray,
    roots: np.ndarray,
    comp_rem: np.ndarray,
    n_comp: int,
    e_rem: int,
    h_target: int,
    forbidden_pairs: np.ndarray,
) -> tuple[bool, int]:
    """Algebraic 1-unit reroute when direct additions exhaust (e.g., remaining valence on triple-bonded pair).

    Finds open endpoints `(u, v)` and existing bond `(a, b)` such that decrementing `(a, b)` by 1
    and incrementing `(u, a)` and `(v, b)` by 1 consumes 1 unit of `e_rem` while preserving
    exact formula, valence bounds, and connectedness.
    """
    n = len(rem)
    u = -1
    v = -1
    for i in range(n):
        if rem[i] >= 2:
            u = i
            v = i
            break
        if rem[i] >= 1:
            if u < 0:
                u = i
            else:
                v = i
                break
    if u < 0 or v < 0:
        return False, n_comp

    best = -1e30
    best_a = -1
    best_b = -1
    for a in range(n):
        if a in (u, v) or bonds[u, a] >= 3 or forbidden_pairs[u, a]:
            continue
        for b in range(n):
            if b in (a, u, v) or bonds[a, b] <= 0 or bonds[v, b] >= 3 or forbidden_pairs[v, b]:
                continue
            if n_comp == 1 and bonds[a, b] == 1 and not _is_connected_after_swap(bonds, a, b, u, v):
                continue
            old_ua = int(bonds[u, a])
            old_vb = int(bonds[v, b])
            old_ab = int(bonds[a, b])
            gain = (
                float(scores[u, a, old_ua + 1]) - float(scores[u, a, old_ua])
                + float(scores[v, b, old_vb + 1]) - float(scores[v, b, old_vb])
                + float(scores[a, b, old_ab - 1]) - float(scores[a, b, old_ab])
            )
            if gain > best:
                best = gain
                best_a = a
                best_b = b
    if best_a < 0:
        return False, n_comp

    bonds[best_a, best_b] -= 1
    bonds[best_b, best_a] -= 1
    bonds[u, best_a] += 1
    bonds[best_a, u] += 1
    bonds[v, best_b] += 1
    bonds[best_b, v] += 1
    rem[u] -= 1
    rem[v] -= 1

    # Recompute components cleanly after reroute
    new_roots, new_crem, new_nc = _init_components(bonds, rem)
    for i in range(n):
        roots[i] = new_roots[i]
        comp_rem[i] = new_crem[i]
    return True, new_nc


@njit(cache=True, nogil=True)
def _obs_min_val_ge_deg(
    z: int,
    q_signed: int,
    deg: int,
    val_table: np.ndarray,
) -> int:
    """Smallest certified valence >= `deg` for `(z, q_signed)` strictly from observed state."""
    if z <= 0 or z >= val_table.shape[0]:
        return deg
    qi = q_signed + 2
    if qi < 0 or qi > 4:
        qi = 2
    w = val_table.shape[2]
    last_valid = -1
    for k in range(w):
        v = int(val_table[z, qi, k])
        if v < 0:
            break
        last_valid = v
        if v >= deg:
            return v
    return last_valid if last_valid >= deg else deg


@njit(cache=True, nogil=True)
def compute_observed_partial_features(
    atoms_z: np.ndarray,
    bonds: np.ndarray,
    donor_mask: np.ndarray,
    donor_charges: np.ndarray,
    h_target: int,
    val_table: np.ndarray,
    org_max_table: np.ndarray,
    mass_by_z: np.ndarray,
    h_mass: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Compute 100% target-leak-free observed features from the partial graph ONLY.

    Depends STRICTLY on `(atoms_z, bonds, donor_mask, donor_charges, h_target)`:
    ZERO target valence, ZERO target charge, ZERO target bond information.

    Returns `(obs_rem, max_rem, comp_mass, progress, obs_charges_encoded, n_comp)`.
    """
    n = len(atoms_z)
    obs_rem = np.zeros(n, dtype=np.int16)
    max_rem = np.zeros(n, dtype=np.int16)
    obs_q_enc = np.full(n, 5, dtype=np.int64)  # MASK_CHARGE = 5 for non-donor atoms
    sum_v_min = 0
    b_cur = 0

    for i in range(n):
        z = int(atoms_z[i])
        if z <= 0:
            continue
        deg = 0
        for j in range(n):
            deg += int(bonds[i, j])
            if j > i:
                b_cur += int(bonds[i, j])
        q_obs = int(donor_charges[i]) if donor_mask[i] else 0
        if donor_mask[i]:
            obs_q_enc[i] = q_obs + 2
        v_obs = _obs_min_val_ge_deg(z, q_obs, deg, val_table)
        qi = q_obs + 2
        if qi < 0 or qi > 4:
            qi = 2
        v_max = int(org_max_table[z, qi]) if (0 < z < org_max_table.shape[0]) else v_obs
        if v_max < v_obs:
            v_max = v_obs
        r_obs = v_obs - deg
        if r_obs < 0:
            r_obs = 0
        r_max = v_max - deg
        if r_max < r_obs:
            r_max = r_obs
        obs_rem[i] = r_obs if r_obs <= 6 else 6
        max_rem[i] = r_max if r_max <= 6 else 6
        v_base = int(val_table[z, qi, 0]) if (0 < z < val_table.shape[0] and int(val_table[z, qi, 0]) >= 0) else v_obs
        sum_v_min += v_base

    # Union-Find components strictly from observed `bonds`
    roots = np.arange(n, dtype=np.int32)
    n_comp = n
    for i in range(n):
        for j in range(i + 1, n):
            if bonds[i, j] > 0:
                ri = _uf_find(roots, i)
                rj = _uf_find(roots, j)
                if ri != rj:
                    roots[rj] = ri
                    n_comp -= 1

    comp_m_root = np.zeros(n, dtype=np.float32)
    for i in range(n):
        z = int(atoms_z[i])
        if z <= 0:
            continue
        r = _uf_find(roots, i)
        comp_m_root[r] += mass_by_z[z] + float(obs_rem[i]) * h_mass
    comp_mass = np.zeros(n, dtype=np.float32)
    for i in range(n):
        if atoms_z[i] > 0:
            comp_mass[i] = comp_m_root[_uf_find(roots, i)]

    b_est = (sum_v_min - h_target) // 2
    if b_est < n - 1:
        b_est = n - 1
    if b_est < 1:
        b_est = 1
    e_rem_frac = float(b_est - b_cur) / float(b_est)
    if e_rem_frac < 0.0:
        e_rem_frac = 0.0
    elif e_rem_frac > 1.5:
        e_rem_frac = 1.5
    comp_frac = float(n_comp) / float(n if n > 1 else 1)

    c_cnt = 0.0
    n_cnt = 0.0
    p_cnt = 0.0
    hal_cnt = 0.0
    for i in range(n):
        z = int(atoms_z[i])
        if z == 6:
            c_cnt += 1.0
        elif z == 7:
            n_cnt += 1.0
        elif z == 15:
            p_cnt += 1.0
        elif z == 9 or z == 17 or z == 35 or z == 53:
            hal_cnt += 1.0
    dbe = c_cnt - 0.5 * float(h_target) + 0.5 * (n_cnt + p_cnt) - 0.5 * hal_cnt + 1.0
    denom_n = float(n if n > 1 else 1)
    progress = np.empty(4, dtype=np.float32)
    progress[0] = e_rem_frac
    progress[1] = comp_frac
    progress[2] = float(h_target) / denom_n
    progress[3] = dbe / denom_n
    return obs_rem, max_rem, comp_mass, progress, obs_q_enc, n_comp


@njit(cache=True, nogil=True, parallel=True)
def compute_observed_partial_features_batch(
    atoms_z: np.ndarray,
    bonds: np.ndarray,
    donor_mask: np.ndarray,
    donor_charges: np.ndarray,
    h_target: np.ndarray,
    n_atoms: np.ndarray,
    val_table: np.ndarray,
    org_max_table: np.ndarray,
    mass_by_z: np.ndarray,
    h_mass: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Batch version of `compute_observed_partial_features` (identical train/serve features!)."""
    b, n_max = atoms_z.shape
    obs_rem_b = np.full((b, n_max), 7, dtype=np.int64)
    max_rem_b = np.full((b, n_max), 7, dtype=np.int64)
    comp_mass_b = np.zeros((b, n_max), dtype=np.float32)
    progress_b = np.zeros((b, 4), dtype=np.float32)
    obs_q_b = np.full((b, n_max), 5, dtype=np.int64)
    for idx in prange(b):
        n = int(n_atoms[idx])
        if n <= 0:
            continue
        orem, mrem, cm, prog, oq, _ = compute_observed_partial_features(
            atoms_z[idx, :n],
            bonds[idx, :n, :n],
            donor_mask[idx, :n],
            donor_charges[idx, :n],
            int(h_target[idx]),
            val_table,
            org_max_table,
            mass_by_z,
            h_mass,
        )
        for i in range(n):
            obs_rem_b[idx, i] = orem[i]
            max_rem_b[idx, i] = mrem[i]
            comp_mass_b[idx, i] = cm[i]
            obs_q_b[idx, i] = oq[i]
        for k in range(4):
            progress_b[idx, k] = prog[k]
    return obs_rem_b, max_rem_b, comp_mass_b, progress_b, obs_q_b


@njit(cache=True, nogil=True)
def _pair_capacity(bonds: np.ndarray, rem: np.ndarray, forbidden_pairs: np.ndarray) -> int:
    n = len(rem)
    cap_sum = 0
    for i in range(n):
        ri = int(rem[i])
        if ri <= 0:
            continue
        for j in range(i + 1, n):
            rj = int(rem[j])
            if rj <= 0 or forbidden_pairs[i, j]:
                continue
            c = 3 - int(bonds[i, j])
            if ri < c:
                c = ri
            if rj < c:
                c = rj
            if c > 0:
                cap_sum += c
    return cap_sum


@njit(cache=True, nogil=True)
def _try_adjust_hypervalent_single(
    atoms_z: np.ndarray,
    charges: np.ndarray,
    valences: np.ndarray,
    bonds: np.ndarray,
    rem: np.ndarray,
    roots: np.ndarray,
    comp_rem: np.ndarray,
    n_comp: int,
    e_rem: int,
    h_target: int,
    forbidden_pairs: np.ndarray,
    v_logp: np.ndarray,
    temperature: float,
    rng_seed: int,
) -> tuple[int, int]:
    """Dynamically expand/contract hypervalent `S(2<->4<->6)` and `P(3<->5)` while preserving ALL invariants."""
    n = len(atoms_z)
    changed = 0
    state_rng = np.uint64(rng_seed) * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)

    for i in range(n):
        z = int(atoms_z[i])
        if (z != 16 and z != 15) or int(charges[i]) != 0:
            continue
        v_cur = int(valences[i])
        # Build candidate hypervalent step (+2 or -2) strictly within certified neutral ladder
        # S(0): 2 <-> 4 <-> 6; P(0): 3 <-> 5
        best_v = v_cur
        best_sc = float(v_logp[i, v_cur]) if v_cur < v_logp.shape[1] else -1e9
        if temperature > 0.0:
            state_rng = state_rng * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)
            u0 = float(state_rng >> np.uint64(11)) * (1.0 / 9007199254740992.0)
            if u0 < 1e-7:
                u0 = 1e-7
            elif u0 > 1.0 - 1e-7:
                u0 = 1.0 - 1e-7
            best_sc -= temperature * 0.35 * np.log(-np.log(u0))

        for step in (2, -2):
            v_new = v_cur + step
            if z == 16 and not (v_new == 2 or v_new == 4 or v_new == 6):
                continue
            if z == 15 and not (v_new == 3 or v_new == 5):
                continue
            if v_new >= v_logp.shape[1]:
                continue
            sc = float(v_logp[i, v_new])
            if temperature > 0.0:
                state_rng = state_rng * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)
                u1 = float(state_rng >> np.uint64(11)) * (1.0 / 9007199254740992.0)
                if u1 < 1e-7:
                    u1 = 1e-7
                elif u1 > 1.0 - 1e-7:
                    u1 = 1.0 - 1e-7
                sc -= temperature * 0.35 * np.log(-np.log(u1))
            if sc > best_sc + 0.15:
                best_sc = sc
                best_v = v_new

        if best_v == v_cur:
            continue

        ri = _uf_find(roots, i)
        if best_v > v_cur:
            # Upgrade by +2 => e_rem += 1, rem[i] += 2
            new_e = e_rem + 1
            rem[i] += 2
            max_r = 0
            for k in range(n):
                if int(rem[k]) > max_r:
                    max_r = int(rem[k])
            if max_r <= h_target + new_e and _pair_capacity(bonds, rem, forbidden_pairs) >= new_e:
                valences[i] = best_v
                comp_rem[ri] += 2
                e_rem = new_e
                changed += 1
            else:
                rem[i] -= 2
        else:
            # Downgrade by -2 => e_rem -= 1, rem[i] -= 2
            if int(rem[i]) < 2:
                continue
            new_e = e_rem - 1
            if new_e < n_comp - 1:
                continue
            if n_comp > 1 and int(comp_rem[ri]) - 2 < 1:
                continue
            rem[i] -= 2
            max_r = 0
            for k in range(n):
                if int(rem[k]) > max_r:
                    max_r = int(rem[k])
            if max_r <= h_target + new_e and _pair_capacity(bonds, rem, forbidden_pairs) >= new_e:
                valences[i] = best_v
                comp_rem[ri] -= 2
                e_rem = new_e
                changed += 1
            else:
                rem[i] += 2
    return e_rem, changed


@njit(cache=True, nogil=True, parallel=True)
def adjust_hypervalent_batch(
    atoms_z: np.ndarray,
    charges: np.ndarray,
    valences: np.ndarray,
    bonds: np.ndarray,
    rem: np.ndarray,
    roots: np.ndarray,
    comp_rem: np.ndarray,
    n_comp: np.ndarray,
    e_rem: np.ndarray,
    h_target: np.ndarray,
    n_atoms: np.ndarray,
    forbidden_pairs: np.ndarray,
    v_logp: np.ndarray,
    temperatures: np.ndarray | None = None,
    base_seed: int = 0,
    draw_seeds: np.ndarray | None = None,
) -> None:
    """Batch dynamic hypervalent `S(2<->4<->6)` / `P(3<->5)` adjustment."""
    b = len(n_atoms)
    for idx in prange(b):
        n = int(n_atoms[idx])
        if n <= 1:
            continue
        temp = 0.0 if temperatures is None else float(temperatures[idx])
        eff_seed = (int(draw_seeds[idx]) ^ int(base_seed)) if draw_seeds is not None else (base_seed + idx * 1307)
        new_e, _ = _try_adjust_hypervalent_single(
            atoms_z[idx, :n],
            charges[idx, :n],
            valences[idx, :n],
            bonds[idx, :n, :n],
            rem[idx, :n],
            roots[idx, :n],
            comp_rem[idx, :n],
            int(n_comp[idx]),
            int(e_rem[idx]),
            int(h_target[idx]),
            forbidden_pairs[idx, :n, :n],
            v_logp[idx, :n],
            temp,
            eff_seed,
        )
        e_rem[idx] = new_e


@njit(cache=True, nogil=True)
def _is_non_bridge_decrement(bonds: np.ndarray, u: int, v: int, delta: int) -> bool:
    """True iff `(u, v)` stays connected after subtracting `delta` bond units from `(u, v)`."""
    if int(bonds[u, v]) - delta > 0:
        return True
    n = len(bonds)
    visited = np.zeros(n, dtype=np.bool_)
    queue = np.empty(n, dtype=np.int32)
    head = 0
    tail = 0
    visited[u] = True
    queue[tail] = u
    tail += 1
    while head < tail:
        cur = int(queue[head])
        head += 1
        for nb in range(n):
            if visited[nb]:
                continue
            w = int(bonds[cur, nb])
            if (cur == u and nb == v) or (cur == v and nb == u):
                w -= delta
            if w > 0:
                if nb == v:
                    return True
                visited[nb] = True
                queue[tail] = nb
                tail += 1
    return False


@njit(cache=True, nogil=True)
def _is_non_bridge_single(bonds: np.ndarray, u: int, v: int) -> bool:
    """True iff `(u, v)` stays connected after decrementing single bond `(u, v)` by 1."""
    return _is_non_bridge_decrement(bonds, u, v, 1)


@njit(cache=True, nogil=True, parallel=True)
def try_reversible_edits_batch(
    bonds: np.ndarray,
    rem: np.ndarray,
    roots: np.ndarray,
    comp_rem: np.ndarray,
    n_comp: np.ndarray,
    e_rem: np.ndarray,
    h_target: np.ndarray,
    n_atoms: np.ndarray,
    donor_mask: np.ndarray,
    forbidden_pairs: np.ndarray,
    scores: np.ndarray,
    rev_threshold: float = 2.5,
) -> None:
    """Optionally undo up to 1 strongly-disfavored non-bridge bond unit per graph (preserves 100% invariants)."""
    b = len(n_atoms)
    for idx in prange(b):
        n = int(n_atoms[idx])
        if n <= 2 or e_rem[idx] <= 0:
            continue
        best_gain = rev_threshold
        best_u = -1
        best_v = -1
        cur_e = int(e_rem[idx])
        cur_h = int(h_target[idx])
        for u in range(n):
            for v in range(u + 1, n):
                old = int(bonds[idx, u, v])
                if old <= 0:
                    continue
                # Never break locked donor core edges unless a double/triple bond order is clearly wrong
                if donor_mask[idx, u] and donor_mask[idx, v] and old == 1:
                    continue
                gain = float(scores[idx, u, v, old - 1]) - float(scores[idx, u, v, old])
                if gain <= best_gain:
                    continue
                if int(rem[idx, u]) + 1 > cur_h + cur_e + 1 or int(rem[idx, v]) + 1 > cur_h + cur_e + 1:
                    continue
                if old == 1 and not _is_non_bridge_single(bonds[idx, :n, :n], u, v):
                    continue
                best_gain = gain
                best_u = u
                best_v = v
        if best_u >= 0:
            bonds[idx, best_u, best_v] -= 1
            bonds[idx, best_v, best_u] -= 1
            rem[idx, best_u] += 1
            rem[idx, best_v] += 1
            ru = _uf_find(roots[idx, :n], best_u)
            comp_rem[idx, ru] += 2
            e_rem[idx] = cur_e + 1


@njit(cache=True, nogil=True, parallel=True)
def try_core_rewrite_batch(
    bonds: np.ndarray,
    rem: np.ndarray,
    roots: np.ndarray,
    comp_rem: np.ndarray,
    n_comp: np.ndarray,
    e_rem: np.ndarray,
    h_target: np.ndarray,
    n_atoms: np.ndarray,
    donor_mask: np.ndarray,
    donor_charges: np.ndarray,
    donor_pair_state: np.ndarray,
    forbidden_pairs: np.ndarray,
    scores: np.ndarray,
    rewrite_thresholds: np.ndarray,
    max_breaks: np.ndarray,
    broken_mask: np.ndarray,
    allow_donor_single: bool = True,
    allow_bridge: bool = True,
    temperatures: np.ndarray | None = None,
    base_seed: int = 0,
    draw_seeds: np.ndarray | None = None,
) -> np.ndarray:
    """Unlocked invariant-preserving core-rewrite kernel (GC v4): breaks up to `max_breaks[idx]`
    disfavored bond units/bonds (including donor single bonds, ring openings, and bridge/linker/
    substituent detaches!) while mathematically guaranteeing 100.00% preservation of all
    `BondFrontierState` invariants (exact formula, zero-radical valence, H-reachability,
    non-stranding, connectivity budget `e_rem >= n_comp - 1`, open-component valence, and pair
    capacity).

    Returns `(B,)` int32 array of bond-break events executed per graph.
    """
    b = len(n_atoms)
    n_broken_out = np.zeros(b, dtype=np.int32)
    for idx in prange(b):
        n = int(n_atoms[idx])
        lim = int(max_breaks[idx])
        thresh = float(rewrite_thresholds[idx])
        if n <= 2 or lim <= 0 or thresh > 1e8:
            continue
        temp = 0.0 if temperatures is None else float(temperatures[idx])
        eff_seed = (
            np.uint64(draw_seeds[idx]) ^ np.uint64(base_seed)
            if draw_seeds is not None
            else np.uint64(base_seed + idx * 3571)
        )
        state_rng = eff_seed * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)
        cur_e = int(e_rem[idx])
        cur_h = int(h_target[idx])
        cur_nc = int(n_comp[idx])
        did_break = 0
        need_uf_rebuild = False

        for _step in range(lim):
            best_gain = thresh
            best_u = -1
            best_v = -1
            best_delta = 0

            for u in range(n):
                for v in range(u + 1, n):
                    old = int(bonds[idx, u, v])
                    if old <= 0 or forbidden_pairs[idx, u, v]:
                        continue
                    if (not allow_donor_single) and donor_mask[idx, u] and donor_mask[idx, v] and old == 1:
                        continue
                    s_old = float(scores[idx, u, v, old])
                    s_dec = float(scores[idx, u, v, old - 1])
                    s_zero = float(scores[idx, u, v, 0])
                    if old >= 2 and s_zero > s_dec + 0.5:
                        cand_delta = old
                        gain = s_zero - s_old
                    else:
                        cand_delta = 1
                        gain = s_dec - s_old

                    if temp > 0.0:
                        state_rng = state_rng * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)
                        u_r = float(state_rng >> np.uint64(11)) * (1.0 / 9007199254740992.0)
                        if u_r < 1e-7:
                            u_r = 1e-7
                        elif u_r > 1.0 - 1e-7:
                            u_r = 1.0 - 1e-7
                        gain -= temp * 0.25 * np.log(-np.log(u_r))

                    if gain <= best_gain:
                        continue
                    # Non-stranding invariant check (always holds for valid state, checked explicitly for safety)
                    if (
                        int(rem[idx, u]) + cand_delta > cur_h + cur_e + cand_delta
                        or int(rem[idx, v]) + cand_delta > cur_h + cur_e + cand_delta
                    ):
                        continue
                    # Optional bridge check if caller disables bridge-breaking (test FULL cand_delta decrement!)
                    if (
                        (not allow_bridge)
                        and (old - cand_delta == 0)
                        and (not _is_non_bridge_decrement(bonds[idx, :n, :n], u, v, cand_delta))
                    ):
                        continue
                    best_gain = gain
                    best_u = u
                    best_v = v
                    best_delta = cand_delta

            if best_u < 0:
                break

            old_b = int(bonds[idx, best_u, best_v])
            new_b = old_b - best_delta
            bonds[idx, best_u, best_v] = new_b
            bonds[idx, best_v, best_u] = new_b
            rem[idx, best_u] += best_delta
            rem[idx, best_v] += best_delta
            cur_e += best_delta
            broken_mask[idx, best_u, best_v] = True
            broken_mask[idx, best_v, best_u] = True
            did_break += 1

            if new_b == 0:
                need_uf_rebuild = True
                donor_pair_state[idx, best_u, best_v] = 0
                donor_pair_state[idx, best_v, best_u] = 0
                # If a neutral donor atom becomes completely detached (deg==0), release its donor tag
                # AND clear its entire incident donor_pair_state row/column so no stale donor-nonbond remains!
                for end_a in (best_u, best_v):
                    if donor_mask[idx, end_a] and int(donor_charges[idx, end_a]) == 0:
                        deg_a = 0
                        for k in range(n):
                            deg_a += int(bonds[idx, end_a, k])
                        if deg_a == 0:
                            donor_mask[idx, end_a] = False
                            for k in range(n):
                                donor_pair_state[idx, end_a, k] = 0
                                donor_pair_state[idx, k, end_a] = 0
            else:
                if not need_uf_rebuild:
                    ru = _uf_find(roots[idx, :n], best_u)
                    comp_rem[idx, ru] += 2 * best_delta

        if did_break > 0:
            e_rem[idx] = cur_e
            if need_uf_rebuild:
                new_roots, new_crem, new_nc = _init_components(bonds[idx, :n, :n], rem[idx, :n])
                for i in range(n):
                    roots[idx, i] = new_roots[i]
                    comp_rem[idx, i] = new_crem[i]
                n_comp[idx] = new_nc
            else:
                n_comp[idx] = cur_nc
            n_broken_out[idx] = did_break
    return n_broken_out


@njit(cache=True, nogil=True)
def _softmax_prob_4(s0: float, s1: float, s2: float, s3: float, target: int) -> float:
    """Numerically exact 4-class softmax probability for class `target in 0..3`."""
    mx = s0
    if s1 > mx:
        mx = s1
    if s2 > mx:
        mx = s2
    if s3 > mx:
        mx = s3
    e0 = np.exp(s0 - mx) if s0 - mx > -50.0 else 0.0
    e1 = np.exp(s1 - mx) if s1 - mx > -50.0 else 0.0
    e2 = np.exp(s2 - mx) if s2 - mx > -50.0 else 0.0
    e3 = np.exp(s3 - mx) if s3 - mx > -50.0 else 0.0
    denom = e0 + e1 + e2 + e3
    if denom <= 0.0:
        return 0.25
    if target == 0:
        return e0 / denom
    if target == 1:
        return e1 / denom
    if target == 2:
        return e2 / denom
    return e3 / denom


@njit(cache=True, nogil=True)
def _advance_frontier_single(
    atoms_z: np.ndarray,
    donor_mask: np.ndarray,
    bonds: np.ndarray,
    rem: np.ndarray,
    roots: np.ndarray,
    comp_rem: np.ndarray,
    n_comp: int,
    e_rem: int,
    h_target: int,
    scores: np.ndarray,
    attach: np.ndarray,
    forbidden_pairs: np.ndarray,
    k_steps: int,
    attach_weight: float,
    prefer_frontier: bool,
    temperature: float = 0.0,
    top_k: int = 8,
    rng_seed: int = 0,
) -> tuple[int, int, int, float, int]:
    """Commit up to `k_steps` bond-order units into `(bonds, rem, roots, comp_rem)` in-place.

    Uses exact symmetry-equivalent legal-action probability aggregation over isolated identical-element
    slots so Top-K holds chemically distinct moves (never flooded by duplicate isolated carbons!),
    materializes on the highest-scoring member of the chosen equivalence class (preserving `slot_emb`
    consistency), and returns taken-frontier log-prob stats.

    Returns `(new_n_comp, new_e_rem, units_added, taken_logp_sum, taken_steps)`.
    """
    n = len(rem)
    added = 0
    taken_logp_sum = 0.0
    taken_steps = 0
    state_rng = np.uint64(rng_seed) * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)
    k_cap = top_k if top_k > 1 else 1
    top_sc = np.empty(k_cap, dtype=np.float64)
    top_lp = np.empty(k_cap, dtype=np.float64)
    top_u = np.empty(k_cap, dtype=np.int32)
    top_v = np.empty(k_cap, dtype=np.int32)
    top_d = np.empty(k_cap, dtype=np.int32)

    deg = np.zeros(n, dtype=np.int16)
    for i in range(n):
        s_d = 0
        for j in range(n):
            s_d += int(bonds[i, j])
        deg[i] = s_d

    cls_rep = np.empty(n, dtype=np.int32)
    cls_second = np.empty(n, dtype=np.int32)
    is_iso = np.zeros(n, dtype=np.bool_)

    while added < k_steps and e_rem > 0:
        m1, i1, m2, i2, m3, _ = _top3_rem(rem)
        has_active = False
        for i in range(n):
            iso_i = (deg[i] == 0) and (not donor_mask[i])
            is_iso[i] = iso_i
            if prefer_frontier and n_comp > 1 and rem[i] > 0 and deg[i] > 0:
                has_active = True
            cls_rep[i] = i
            cls_second[i] = -1

        # Group isolated non-donor atoms by identical `(atoms_z, rem)` into canonical equivalence classes
        for i in range(n):
            if not is_iso[i] or rem[i] <= 0:
                continue
            found_rep = -1
            for prev in range(i):
                if (
                    is_iso[prev]
                    and rem[prev] == rem[i]
                    and atoms_z[prev] == atoms_z[i]
                    and cls_rep[prev] == prev
                ):
                    found_rep = prev
                    break
            if found_rep >= 0:
                cls_rep[i] = found_rep
                if cls_second[found_rep] < 0:
                    cls_second[found_rep] = i

        n_top = 0
        min_pos = 0
        min_sc = -1e30
        best_score = -1e30
        best_lp = -1e30
        best_u = -1
        best_v = -1
        best_d = 0

        for u in range(n):
            if rem[u] <= 0:
                continue
            if is_iso[u] and cls_rep[u] != u:
                continue
            ru = _uf_find(roots, u)
            for v in range(u + 1, n):
                if rem[v] <= 0 or forbidden_pairs[u, v]:
                    continue
                if is_iso[v]:
                    if is_iso[u] and cls_rep[v] == u:
                        if v != cls_second[u]:
                            continue
                    else:
                        if cls_rep[v] != v:
                            continue

                old = int(bonds[u, v])
                max_d = 3 - old
                if rem[u] < max_d:
                    max_d = int(rem[u])
                if rem[v] < max_d:
                    max_d = int(rem[v])
                if e_rem < max_d:
                    max_d = e_rem
                if max_d <= 0:
                    continue
                rv = _uf_find(roots, v)
                cross = ru != rv
                new_c = n_comp - 1 if cross else n_comp
                for delta in range(1, max_d + 1):
                    new_e = e_rem - delta
                    if new_e < new_c - 1:
                        break
                    if cross:
                        new_cr = int(comp_rem[ru]) + int(comp_rem[rv]) - 2 * delta
                    else:
                        new_cr = int(comp_rem[ru]) - 2 * delta
                    if new_c > 1 and new_cr < 1:
                        break
                    if _new_max_after_move(u, v, delta, rem, m1, i1, m2, i2, m3) > h_target + new_e:
                        continue

                    mat_u = u
                    mat_v = v
                    if (not is_iso[u]) and (not is_iso[v]):
                        p_new = _softmax_prob_4(
                            float(scores[u, v, 0]),
                            float(scores[u, v, 1]),
                            float(scores[u, v, 2]),
                            float(scores[u, v, 3]),
                            old + delta,
                        )
                        raw_lp = np.log(p_new if p_new > 1e-9 else 1e-9)
                        gain = float(scores[u, v, old + delta]) - float(scores[u, v, old])
                        att_bonus = float(attach[u]) + float(attach[v])
                    elif (not is_iso[u]) and is_iso[v]:
                        log_not_any = 0.0
                        best_member_sc = -1e30
                        best_w = v
                        cnt_cls = 0
                        for w in range(v, n):
                            if is_iso[w] and cls_rep[w] == v and not forbidden_pairs[u, w]:
                                p_w = _softmax_prob_4(
                                    float(scores[u, w, 0]),
                                    float(scores[u, w, 1]),
                                    float(scores[u, w, 2]),
                                    float(scores[u, w, 3]),
                                    delta,
                                )
                                if p_w > 0.999999:
                                    p_w = 0.999999
                                log_not_any += np.log(1.0 - p_w)
                                m_sc = float(scores[u, w, delta]) - float(scores[u, w, 0])
                                if m_sc > best_member_sc:
                                    best_member_sc = m_sc
                                    best_w = w
                                cnt_cls += 1
                        mat_v = best_w
                        if cnt_cls <= 1:
                            p_new = _softmax_prob_4(
                                float(scores[u, mat_v, 0]),
                                float(scores[u, mat_v, 1]),
                                float(scores[u, mat_v, 2]),
                                float(scores[u, mat_v, 3]),
                                delta,
                            )
                            raw_lp = np.log(p_new if p_new > 1e-9 else 1e-9)
                            gain = best_member_sc
                        else:
                            p_union = 1.0 - np.exp(log_not_any)
                            if p_union < 1e-9:
                                p_union = 1e-9
                            elif p_union > 1.0 - 1e-9:
                                p_union = 1.0 - 1e-9
                            raw_lp = np.log(p_union)
                            gain = raw_lp - np.log(1.0 - p_union)
                        att_bonus = float(attach[u]) + float(attach[mat_v])
                    elif is_iso[u] and (not is_iso[v]):
                        log_not_any = 0.0
                        best_member_sc = -1e30
                        best_w = u
                        cnt_cls = 0
                        for w in range(u, n):
                            if is_iso[w] and cls_rep[w] == u and not forbidden_pairs[w, v]:
                                p_w = _softmax_prob_4(
                                    float(scores[w, v, 0]),
                                    float(scores[w, v, 1]),
                                    float(scores[w, v, 2]),
                                    float(scores[w, v, 3]),
                                    delta,
                                )
                                if p_w > 0.999999:
                                    p_w = 0.999999
                                log_not_any += np.log(1.0 - p_w)
                                m_sc = float(scores[w, v, delta]) - float(scores[w, v, 0])
                                if m_sc > best_member_sc:
                                    best_member_sc = m_sc
                                    best_w = w
                                cnt_cls += 1
                        mat_u = best_w
                        if cnt_cls <= 1:
                            p_new = _softmax_prob_4(
                                float(scores[mat_u, v, 0]),
                                float(scores[mat_u, v, 1]),
                                float(scores[mat_u, v, 2]),
                                float(scores[mat_u, v, 3]),
                                delta,
                            )
                            raw_lp = np.log(p_new if p_new > 1e-9 else 1e-9)
                            gain = best_member_sc
                        else:
                            p_union = 1.0 - np.exp(log_not_any)
                            if p_union < 1e-9:
                                p_union = 1e-9
                            elif p_union > 1.0 - 1e-9:
                                p_union = 1.0 - 1e-9
                            raw_lp = np.log(p_union)
                            gain = raw_lp - np.log(1.0 - p_union)
                        att_bonus = float(attach[mat_u]) + float(attach[v])
                    else:
                        log_not_any = 0.0
                        best_member_sc = -1e30
                        best_w1 = u
                        best_w2 = v
                        cnt_pairs = 0
                        if cls_rep[v] == u:
                            for w1 in range(u, n):
                                if not (is_iso[w1] and cls_rep[w1] == u):
                                    continue
                                for w2 in range(w1 + 1, n):
                                    if not (is_iso[w2] and cls_rep[w2] == u) or forbidden_pairs[w1, w2]:
                                        continue
                                    p_w = _softmax_prob_4(
                                        float(scores[w1, w2, 0]),
                                        float(scores[w1, w2, 1]),
                                        float(scores[w1, w2, 2]),
                                        float(scores[w1, w2, 3]),
                                        delta,
                                    )
                                    if p_w > 0.999999:
                                        p_w = 0.999999
                                    log_not_any += np.log(1.0 - p_w)
                                    m_sc = float(scores[w1, w2, delta]) - float(scores[w1, w2, 0])
                                    if m_sc > best_member_sc:
                                        best_member_sc = m_sc
                                        best_w1 = w1
                                        best_w2 = w2
                                    cnt_pairs += 1
                        else:
                            for w1 in range(u, n):
                                if not (is_iso[w1] and cls_rep[w1] == u):
                                    continue
                                for w2 in range(v, n):
                                    if not (is_iso[w2] and cls_rep[w2] == v) or forbidden_pairs[w1, w2]:
                                        continue
                                    p_w = _softmax_prob_4(
                                        float(scores[w1, w2, 0]),
                                        float(scores[w1, w2, 1]),
                                        float(scores[w1, w2, 2]),
                                        float(scores[w1, w2, 3]),
                                        delta,
                                    )
                                    if p_w > 0.999999:
                                        p_w = 0.999999
                                    log_not_any += np.log(1.0 - p_w)
                                    m_sc = float(scores[w1, w2, delta]) - float(scores[w1, w2, 0])
                                    if m_sc > best_member_sc:
                                        best_member_sc = m_sc
                                        best_w1 = w1
                                        best_w2 = w2
                                    cnt_pairs += 1
                        mat_u = best_w1
                        mat_v = best_w2
                        if cnt_pairs <= 1:
                            p_new = _softmax_prob_4(
                                float(scores[mat_u, mat_v, 0]),
                                float(scores[mat_u, mat_v, 1]),
                                float(scores[mat_u, mat_v, 2]),
                                float(scores[mat_u, mat_v, 3]),
                                delta,
                            )
                            raw_lp = np.log(p_new if p_new > 1e-9 else 1e-9)
                            gain = best_member_sc
                        else:
                            p_union = 1.0 - np.exp(log_not_any)
                            if p_union < 1e-9:
                                p_union = 1e-9
                            elif p_union > 1.0 - 1e-9:
                                p_union = 1.0 - 1e-9
                            raw_lp = np.log(p_union)
                            gain = raw_lp - np.log(1.0 - p_union)
                        att_bonus = float(attach[mat_u]) + float(attach[mat_v])

                    if attach_weight != 0.0:
                        gain += attach_weight * att_bonus
                    if has_active and cross and ((not is_iso[u]) or (not is_iso[v])):
                        gain += 0.10
                    if gain > best_score:
                        best_score = gain
                        best_lp = raw_lp
                        best_u = mat_u
                        best_v = mat_v
                        best_d = delta
                    if temperature > 0.0:
                        if n_top < k_cap:
                            top_sc[n_top] = gain
                            top_lp[n_top] = raw_lp
                            top_u[n_top] = mat_u
                            top_v[n_top] = mat_v
                            top_d[n_top] = delta
                            n_top += 1
                            if n_top == k_cap:
                                min_pos = 0
                                min_sc = top_sc[0]
                                for t in range(1, k_cap):
                                    if top_sc[t] < min_sc:
                                        min_sc = top_sc[t]
                                        min_pos = t
                        elif gain > min_sc:
                            top_sc[min_pos] = gain
                            top_lp[min_pos] = raw_lp
                            top_u[min_pos] = mat_u
                            top_v[min_pos] = mat_v
                            top_d[min_pos] = delta
                            min_pos = 0
                            min_sc = top_sc[0]
                            for t in range(1, k_cap):
                                if top_sc[t] < min_sc:
                                    min_sc = top_sc[t]
                                    min_pos = t

        if best_u >= 0:
            chosen_u = best_u
            chosen_v = best_v
            chosen_d = best_d
            chosen_lp = best_lp
            if temperature > 0.0 and n_top > 1:
                inv_t = 1.0 / temperature
                w_sum = 0.0
                for t in range(n_top):
                    val = (top_sc[t] - best_score) * inv_t
                    w = np.exp(val) if val > -40.0 else 0.0
                    top_sc[t] = w
                    w_sum += w
                if w_sum > 0.0:
                    state_rng = state_rng * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)
                    u_rand = float(state_rng >> np.uint64(11)) * (1.0 / 9007199254740992.0)
                    thresh = u_rand * w_sum
                    acc = 0.0
                    pick = n_top - 1
                    for t in range(n_top):
                        acc += top_sc[t]
                        if acc >= thresh:
                            pick = t
                            break
                    chosen_u = int(top_u[pick])
                    chosen_v = int(top_v[pick])
                    chosen_d = int(top_d[pick])
                    chosen_lp = float(top_lp[pick])

            bonds[chosen_u, chosen_v] += chosen_d
            bonds[chosen_v, chosen_u] += chosen_d
            deg[chosen_u] += chosen_d
            deg[chosen_v] += chosen_d
            rem[chosen_u] -= chosen_d
            rem[chosen_v] -= chosen_d
            ru = _uf_find(roots, chosen_u)
            rv = _uf_find(roots, chosen_v)
            if ru != rv:
                roots[rv] = ru
                comp_rem[ru] = comp_rem[ru] + comp_rem[rv] - 2 * chosen_d
                comp_rem[rv] = 0
                n_comp -= 1
            else:
                comp_rem[ru] -= 2 * chosen_d
            e_rem -= chosen_d
            added += chosen_d
            taken_logp_sum += chosen_lp
            taken_steps += 1
        else:
            ok, n_comp = _frontier_reroute(
                scores, bonds, rem, roots, comp_rem, n_comp, e_rem, h_target, forbidden_pairs
            )
            if not ok:
                break
            # Refresh degrees after reroute
            for i in range(n):
                s_d = 0
                for j in range(n):
                    s_d += int(bonds[i, j])
                deg[i] = s_d
            e_rem -= 1
            added += 1
            taken_logp_sum += -2.5
            taken_steps += 1
    return n_comp, e_rem, added, taken_logp_sum, taken_steps


@njit(cache=True, nogil=True, parallel=True)
def advance_frontier_batch(
    atoms_z: np.ndarray,
    donor_mask: np.ndarray,
    bonds: np.ndarray,
    rem: np.ndarray,
    roots: np.ndarray,
    comp_rem: np.ndarray,
    n_comp: np.ndarray,
    e_rem: np.ndarray,
    h_target: np.ndarray,
    n_atoms: np.ndarray,
    scores: np.ndarray,
    attach: np.ndarray,
    forbidden_pairs: np.ndarray,
    k_steps: np.ndarray,
    taken_logp_sum: np.ndarray,
    taken_steps: np.ndarray,
    attach_weight: float = 0.15,
    prefer_frontier: bool = True,
    temperatures: np.ndarray | None = None,
    top_k: int = 8,
    base_seed: int = 0,
    draw_seeds: np.ndarray | None = None,
) -> None:
    """Advance a batch of `B` frontier states in-place via symmetry-aggregated Numba Top-K loop."""
    b = len(n_atoms)
    for idx in prange(b):
        n = int(n_atoms[idx])
        if n <= 1 or e_rem[idx] <= 0 or k_steps[idx] <= 0:
            continue
        temp = 0.0 if temperatures is None else float(temperatures[idx])
        eff_seed = (int(draw_seeds[idx]) ^ int(base_seed)) if draw_seeds is not None else (base_seed + idx * 1009)
        nc, er, _, lp_s, st_c = _advance_frontier_single(
            atoms_z[idx, :n],
            donor_mask[idx, :n],
            bonds[idx, :n, :n],
            rem[idx, :n],
            roots[idx, :n],
            comp_rem[idx, :n],
            int(n_comp[idx]),
            int(e_rem[idx]),
            int(h_target[idx]),
            scores[idx, :n, :n],
            attach[idx, :n],
            forbidden_pairs[idx, :n, :n],
            int(k_steps[idx]),
            attach_weight,
            prefer_frontier,
            temp,
            top_k,
            eff_seed,
        )
        n_comp[idx] = nc
        e_rem[idx] = er
        taken_logp_sum[idx] += lp_s
        taken_steps[idx] += st_c


@njit(cache=True, nogil=True)
def compute_component_masses_batch(
    atoms_z: np.ndarray,
    rem: np.ndarray,
    roots: np.ndarray,
    n_atoms: np.ndarray,
    mass_by_z: np.ndarray,
    h_mass: float,
) -> np.ndarray:
    """Compute `(B, N_max)` exact monoisotopic mass of each atom's current connected component."""
    b, n_max = atoms_z.shape
    out = np.zeros((b, n_max), dtype=np.float32)
    for idx in range(b):
        n = int(n_atoms[idx])
        if n <= 0:
            continue
        comp_m = np.zeros(n, dtype=np.float32)
        for i in range(n):
            r = _uf_find(roots[idx, :n], i)
            comp_m[r] += mass_by_z[atoms_z[idx, i]] + float(rem[idx, i]) * h_mass
        for i in range(n):
            r = _uf_find(roots[idx, :n], i)
            out[idx, i] = comp_m[r]
    return out


# ---------------------------------------------------------------------------
# Exact Charge & Valence Feasibility Solver
# ---------------------------------------------------------------------------


def _solve_feasible_charges_and_valences(
    atoms: np.ndarray,
    h_target: int,
    q_target: int,
    donor_bonds: np.ndarray,
    donor_charges: np.ndarray | None,
    donor_mask: np.ndarray,
    charge_logits: np.ndarray | None,
    valence_logits: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Project predicted `(charge_logits, valence_logits)` onto the exact feasible manifold.

    Guarantees:
      1. `sum(charges) == q_target`, preserving `donor_charges` on `donor_mask` when feasible,
      2. `valences[i] in CERTIFIED_VALENCE_DICT[(atoms[i], charges[i])]`,
      3. `valences[i] >= max(donor_deg[i], int(n > 1))`,
      4. `(sum(valences) - h_target) % 2 == 0` and `e_rem_0 = (sum(V) - h_target)//2 - B_0 >= C_0 - 1`,
      5. If `C_0 > 1`, every existing component has `comp_rem >= 1`,
      6. Non-stranding: `max_i (V_i - donor_deg[i]) <= h_target + e_rem_0`,
      7. Pair capacity: `sum_{i<j} min(3 - b_0[i, j], rem_0[i], rem_0[j]) >= e_rem_0`.
    """
    n = len(atoms)
    if n == 0 or h_target < 0:
        return None
    d0 = donor_bonds.sum(axis=1).astype(np.int16)
    b0 = int(np.triu(donor_bonds, 1).sum())
    min_deg = 1 if n > 1 else 0
    lower_v = np.maximum(d0, min_deg)

    # Connected components of initial donor graph
    init_roots = np.arange(n, dtype=np.int32)
    c0 = n
    for i in range(n):
        for j in range(i + 1, n):
            if donor_bonds[i, j] > 0:
                ri = int(_uf_find(init_roots, i))
                rj = int(_uf_find(init_roots, j))
                if ri != rj:
                    init_roots[rj] = ri
                    c0 -= 1
    comp_members: dict[int, list[int]] = {}
    for i in range(n):
        r = int(_uf_find(init_roots, i))
        comp_members.setdefault(r, []).append(i)

    def _allowed_vals(i: int, q: int) -> tuple[int, ...]:
        vs = CERTIFIED_VALENCE_DICT.get((int(atoms[i]), int(q)), ())
        return tuple(v for v in vs if v >= int(lower_v[i]))

    def _try_with_charges(charges: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        if int(charges.sum()) != q_target:
            return None
        opts: list[tuple[int, ...]] = []
        for i in range(n):
            av = _allowed_vals(i, int(charges[i]))
            if not av:
                return None
            opts.append(av)

        # Pick initial valence per atom (best logit if provided, else minimal)
        val = np.empty(n, dtype=np.int16)
        for i in range(n):
            av = opts[i]
            if valence_logits is not None:
                best_v = av[0]
                best_s = float(valence_logits[i, min(best_v, valence_logits.shape[1] - 1)])
                for v in av[1:]:
                    s = float(valence_logits[i, min(v, valence_logits.shape[1] - 1)])
                    if s > best_s:
                        best_s, best_v = s, v
                val[i] = best_v
            else:
                val[i] = av[0]

        # Enforce component open-valence >= 1 when c0 > 1
        if c0 > 1:
            for members in comp_members.values():
                crem = sum(int(val[i] - d0[i]) for i in members)
                if crem < 1:
                    best_i = -1
                    best_v = 0
                    best_cost = np.inf
                    for i in members:
                        old_v = int(val[i])
                        for v in opts[i]:
                            if v > old_v:
                                cost = (
                                    0.0
                                    if valence_logits is None
                                    else float(valence_logits[i, min(old_v, 6)] - valence_logits[i, min(v, 6)])
                                ) / (v - old_v)
                                if cost < best_cost:
                                    best_cost, best_i, best_v = cost, i, v
                    if best_i < 0:
                        return None
                    val[best_i] = best_v

        min_sum_v = h_target + 2 * (b0 + max(c0 - 1, 0))
        sum_v = int(val.sum())

        # Upgrade valences if sum_v < min_sum_v or parity is wrong
        while sum_v < min_sum_v or (sum_v - h_target) % 2 != 0:
            need_parity = sum_v >= min_sum_v
            best_i = -1
            best_v = 0
            best_cost = np.inf
            for i in range(n):
                old_v = int(val[i])
                for v in opts[i]:
                    dv = v - old_v
                    if dv <= 0 or (need_parity and dv % 2 == 0):
                        continue
                    cost = (
                        float(dv)
                        if valence_logits is None
                        else float(valence_logits[i, min(old_v, 6)] - valence_logits[i, min(v, 6)]) / dv
                    )
                    if cost < best_cost:
                        best_cost, best_i, best_v = cost, i, v
            if best_i < 0:
                return None
            sum_v += best_v - int(val[best_i])
            val[best_i] = best_v

        # Downgrade valences if non-stranding or pair capacity is violated (e.g. over-predicted hypervalent S/P)
        for _ in range(2 * n):
            e_rem0 = (sum_v - h_target) // 2 - b0
            rem0 = val - d0
            max_rem0 = int(rem0.max()) if n > 0 else 0
            # Check pair capacity bound
            cap_sum = 0
            for i in range(n):
                if rem0[i] <= 0:
                    continue
                for j in range(i + 1, n):
                    if rem0[j] <= 0:
                        continue
                    c_ij = min(3 - int(donor_bonds[i, j]), int(rem0[i]), int(rem0[j]))
                    if c_ij > 0:
                        cap_sum += c_ij
            if max_rem0 <= h_target + e_rem0 and cap_sum >= e_rem0 and e_rem0 >= c0 - 1:
                return charges.copy(), val
            # Try downgrading an atom's valence by an even amount >= 2
            best_i = -1
            best_v = 0
            best_cost = np.inf
            for i in range(n):
                old_v = int(val[i])
                for v in opts[i]:
                    dv = old_v - v
                    if dv <= 0 or dv % 2 != 0:
                        continue
                    if sum_v - dv < min_sum_v:
                        continue
                    if c0 > 1:
                        r_i = int(_uf_find(init_roots, i))
                        crem_new = sum(int(val[k] - d0[k]) for k in comp_members[r_i]) - dv
                        if crem_new < 1:
                            continue
                    cost = (
                        float(dv)
                        if valence_logits is None
                        else float(valence_logits[i, min(old_v, 6)] - valence_logits[i, min(v, 6)]) / dv
                    )
                    if cost < best_cost:
                        best_cost, best_i, best_v = cost, i, v
            if best_i < 0:
                return None
            sum_v -= int(val[best_i]) - best_v
            val[best_i] = best_v
        return None

    # Candidate 1: predicted formal charges (preserving donor charges on donor_mask) balanced to q_target
    q_cand = np.zeros(n, dtype=np.int8)
    fixed = donor_mask.copy()
    if donor_charges is not None:
        q_cand[fixed] = donor_charges[fixed]
    if charge_logits is not None:
        for i in range(n):
            if fixed[i]:
                continue
            best_q = 0
            best_s = -np.inf
            for q in (0, 1, -1, 2, -2):
                if not _allowed_vals(i, q):
                    continue
                s = float(charge_logits[i, q + 2])
                if s > best_s:
                    best_s, best_q = s, q
            q_cand[i] = best_q

    # Balance sum(q_cand) == q_target by greedily adjusting free atoms
    def _balance_charges(q_arr: np.ndarray, free_mask: np.ndarray) -> np.ndarray | None:
        q_cur = q_arr.copy()
        for _ in range(4 * n):
            diff = q_target - int(q_cur.sum())
            if diff == 0:
                return q_cur
            step = 1 if diff > 0 else -1
            best_i = -1
            best_cost = np.inf
            for i in range(n):
                if not free_mask[i]:
                    continue
                nq = int(q_cur[i]) + step
                if -2 <= nq <= 2 and _allowed_vals(i, nq):
                    cost = (
                        abs(nq)
                        if charge_logits is None
                        else float(charge_logits[i, int(q_cur[i]) + 2] - charge_logits[i, nq + 2])
                    )
                    if cost < best_cost:
                        best_cost, best_i = cost, i
            if best_i < 0:
                return None
            q_cur[best_i] += step
        return None

    free = ~fixed
    q_bal = _balance_charges(q_cand, free)
    if q_bal is not None:
        res = _try_with_charges(q_bal)
        if res is not None:
            return res

    # Candidate 2: neutral on all free atoms (preserving donor charges), balanced to q_target
    q_neut = np.zeros(n, dtype=np.int8)
    if donor_charges is not None:
        q_neut[fixed] = donor_charges[fixed]
    q_bal2 = _balance_charges(q_neut, free)
    if q_bal2 is not None:
        res = _try_with_charges(q_bal2)
        if res is not None:
            return res

    # Candidate 3: fully neutral (unfixing donor charges if needed, e.g., zwitterion adjustment)
    q_zero = np.zeros(n, dtype=np.int8)
    q_bal3 = _balance_charges(q_zero, np.ones(n, dtype=np.bool_))
    if q_bal3 is not None:
        res = _try_with_charges(q_bal3)
        if res is not None:
            return res

    # Candidate 4: allow a single (+1, -1) zwitterion pair (e.g., nitro [N+](=O)[O-] or [O+]-[B-])
    for i in range(n):
        if not _allowed_vals(i, 1):
            continue
        for j in range(n):
            if j == i or not _allowed_vals(j, -1):
                continue
            q_zw = np.zeros(n, dtype=np.int8)
            q_zw[i] = 1
            q_zw[j] = -1
            if q_target != 0:
                q_zw = _balance_charges(q_zw, np.ones(n, dtype=np.bool_))
                if q_zw is None:
                    continue
            res = _try_with_charges(q_zw)
            if res is not None:
                return res
    return None


# ---------------------------------------------------------------------------
# Public `BondFrontierState` API
# ---------------------------------------------------------------------------


@dataclass
class BondFrontierState:
    """Constrained bond-frontier state guaranteeing 100% exact-formula connected graphs.

    Invariants maintained at every step:
      - Exact heavy-atom inventory `atoms` matching `formula` (all non-H elements),
      - Certified zero-radical `(charges[i], valences[i])` with `sum(charges) == q_target`,
      - `rem[i] = valences[i] - sum_j bonds[i, j] >= 0`,
      - `sum(rem) == h_target + 2 * e_rem` (`H_rem` reachability: `h_target <= sum(rem)`),
      - `max_i rem[i] <= h_target + e_rem` (non-stranding),
      - `e_rem >= n_components - 1` and `comp_rem[r] >= 1` for every component when `n_components > 1`.
    """

    atoms: np.ndarray            # (n,) int16 atomic numbers
    formula: tuple[int, ...]     # (16,) int counts matching ELEMENTS
    h_target: int
    q_target: int
    charges: np.ndarray          # (n,) int8 signed formal charges (-2..+2)
    valences: np.ndarray         # (n,) int16 certified total valences
    bonds: np.ndarray            # (n, n) int8 symmetric Kekule bond orders (0..3)
    rem: np.ndarray              # (n,) int16 remaining open valence (= final H when e_rem == 0)
    roots: np.ndarray            # (n,) int32 Union-Find roots
    comp_rem: np.ndarray         # (n,) int16 open valence per component root
    n_components: int
    e_rem: int
    donor_mask: np.ndarray       # (n,) bool atoms seeded from partial donor subgraph
    forbidden_pairs: np.ndarray  # (n, n) bool pairs forbidden from bonding (optional locked donor non-bonds)

    @property
    def n_atoms(self) -> int:
        return int(len(self.atoms))

    @property
    def h_current(self) -> int:
        return int(self.rem.sum())

    @property
    def h_bounds(self) -> tuple[int, int]:
        """Exact reachable `(min_H, max_H)` from the current state (always contains `h_target`)."""
        return self.h_target, self.h_current

    @property
    def is_complete(self) -> bool:
        return self.e_rem == 0 and self.n_components == 1 and int(self.rem.sum()) == self.h_target

    @classmethod
    def from_formula(
        cls,
        formula: str | tuple[int, ...],
        *,
        q_target: int = 0,
        charge_logits: np.ndarray | None = None,
        valence_logits: np.ndarray | None = None,
        donor_atoms: np.ndarray | tuple[int, ...] | None = None,
        donor_bonds: np.ndarray | None = None,
        donor_charges: np.ndarray | None = None,
        lock_donor_nonbonds: bool = False,
    ) -> BondFrontierState:
        """Instantiate an exact-formula frontier state (empty-start or partial-donor-seeded)."""
        if isinstance(formula, str):
            full_atoms, f_vec = formula_to_heavy_inventory(formula)
        else:
            f_vec = tuple(int(x) for x in formula)
            full_atoms = formula_vector_to_heavy_inventory(f_vec)
        if not full_atoms:
            raise ValueError(f"Unsupported or empty formula: {formula!r}")

        n = len(full_atoms)
        h_target = int(f_vec[_HYDROGEN_IDX])

        # Align optional partial donor subgraph in slots 0..m-1, residual heavy atoms in m..n-1
        donor_mask = np.zeros(n, dtype=np.bool_)
        init_bonds = np.zeros((n, n), dtype=np.int8)
        init_donor_charges: np.ndarray | None = None
        forbidden = np.zeros((n, n), dtype=np.bool_)

        if donor_atoms is not None and len(donor_atoms) > 0:
            d_atoms = [int(z) for z in donor_atoms]
            m = len(d_atoms)
            if m > n:
                raise ValueError(f"Donor subgraph has {m} heavy atoms > target formula {n}")
            # Verify donor element inventory <= target formula inventory
            rem_counts = list(f_vec)
            for z in d_atoms:
                eidx = _ATOMIC_TO_ELEM_IDX.get(z)
                if eidx is None or rem_counts[eidx] <= 0:
                    raise ValueError(f"Donor atom Z={z} exceeds target formula inventory")
                rem_counts[eidx] -= 1
            residual_atoms = tuple(
                z
                for z, cnt in sorted(zip(_ATOMIC, rem_counts, strict=True))
                if z != 1
                for _ in range(cnt)
            )
            atoms_arr = np.asarray(d_atoms + list(residual_atoms), dtype=np.int16)
            donor_mask[:m] = True
            if donor_bonds is not None:
                db = np.asarray(donor_bonds, dtype=np.int8)
                if db.shape != (m, m):
                    raise ValueError(f"donor_bonds shape {db.shape} != {(m, m)}")
                if np.any(db == 4):
                    raise ValueError("donor_bonds must be Kekulized (0/1/2/3); call kekulize_drawn_bonds first")
                init_bonds[:m, :m] = np.maximum(db, db.T)
                np.fill_diagonal(init_bonds, 0)
            if donor_charges is not None:
                dc = np.asarray(donor_charges, dtype=np.int8)
                if dc.shape != (m,):
                    raise ValueError(f"donor_charges shape {dc.shape} != {(m,)}")
                init_donor_charges = np.zeros(n, dtype=np.int8)
                init_donor_charges[:m] = dc
            if lock_donor_nonbonds:
                for i in range(m):
                    for j in range(i + 1, m):
                        if init_bonds[i, j] == 0:
                            forbidden[i, j] = forbidden[j, i] = True
        else:
            atoms_arr = np.asarray(full_atoms, dtype=np.int16)

        solved = _solve_feasible_charges_and_valences(
            atoms_arr,
            h_target,
            int(q_target),
            init_bonds,
            init_donor_charges,
            donor_mask,
            charge_logits,
            valence_logits,
        )
        if solved is None:
            raise ValueError(f"Infeasible formula/donor combination for {formula!r} (H={h_target}, Q={q_target})")

        charges, valences = solved
        rem = (valences - init_bonds.sum(axis=1)).astype(np.int16)
        b0 = int(np.triu(init_bonds, 1).sum())
        e_rem = (int(valences.sum()) - h_target) // 2 - b0
        roots, comp_rem, n_comp = _init_components(init_bonds, rem)

        return cls(
            atoms=atoms_arr,
            formula=f_vec,
            h_target=h_target,
            q_target=int(q_target),
            charges=charges,
            valences=valences,
            bonds=init_bonds,
            rem=rem,
            roots=roots,
            comp_rem=comp_rem,
            n_components=int(n_comp),
            e_rem=int(e_rem),
            donor_mask=donor_mask,
            forbidden_pairs=forbidden,
        )

    @classmethod
    def can_seed(
        cls,
        formula: str | tuple[int, ...],
        donor_atoms: np.ndarray | tuple[int, ...],
        donor_bonds: np.ndarray,
        donor_charges: np.ndarray | None = None,
        *,
        q_target: int = 0,
    ) -> bool:
        """Fast feasibility check whether `donor` can be completed to exact `formula`."""
        try:
            cls.from_formula(
                formula,
                q_target=q_target,
                donor_atoms=donor_atoms,
                donor_bonds=donor_bonds,
                donor_charges=donor_charges,
            )
            return True
        except ValueError:
            return False

    def legal_mask(self) -> np.ndarray:
        """Return `(n, n, 4)` bool mask of legal `(u, v, delta)` bond-order additions (`delta in 1..3`)."""
        return _compute_legal_mask(
            self.bonds,
            self.rem,
            self.roots,
            self.comp_rem,
            self.n_components,
            self.e_rem,
            self.h_target,
            self.forbidden_pairs,
        )

    def step(self, u: int, v: int, delta: int) -> None:
        """Apply one legal bond-order addition `(u, v, delta)` and verify all invariants."""
        if not (0 <= u < self.n_atoms and 0 <= v < self.n_atoms and u != v and 1 <= delta <= 3):
            raise ValueError(f"Invalid bond step ({u}, {v}, {delta})")
        mask = self.legal_mask()
        if not mask[u, v, delta]:
            raise ValueError(f"Illegal frontier move ({u}, {v}, +{delta}) violates valence/H/connectivity invariant")
        self.bonds[u, v] += delta
        self.bonds[v, u] += delta
        self.rem[u] -= delta
        self.rem[v] -= delta
        ru = int(_uf_find(self.roots, u))
        rv = int(_uf_find(self.roots, v))
        if ru != rv:
            self.roots[rv] = ru
            self.comp_rem[ru] = self.comp_rem[ru] + self.comp_rem[rv] - 2 * delta
            self.comp_rem[rv] = 0
            self.n_components -= 1
        else:
            self.comp_rem[ru] -= 2 * delta
        self.e_rem -= delta

    def break_bond(self, u: int, v: int, delta: int = 1, *, allow_bridge: bool = True) -> None:
        """Break `delta` bond-order units (`1..bonds[u, v]`) on `(u, v)` (ring OR bridge, donor OR non-donor),
        mathematically preserving ALL exact-formula, valence, H-reachability, connectivity, and capacity invariants.
        """
        if not (0 <= u < self.n_atoms and 0 <= v < self.n_atoms and u != v):
            raise ValueError(f"Invalid atom indices ({u}, {v})")
        old = int(self.bonds[u, v])
        if not (1 <= delta <= old):
            raise ValueError(f"Cannot break {delta} units from bond order {old} on ({u}, {v})")
        if self.forbidden_pairs[u, v]:
            raise ValueError(f"Cannot break bond on forbidden pair ({u}, {v})")
        if not allow_bridge and old - delta == 0 and not _is_non_bridge_decrement(self.bonds, u, v, delta):
            raise ValueError(f"Breaking ({u}, {v}, -{delta}) disconnects a bridge with allow_bridge=False")
        new_e = self.e_rem + delta
        if int(self.rem[u]) + delta > self.h_target + new_e or int(self.rem[v]) + delta > self.h_target + new_e:
            raise ValueError(f"Breaking ({u}, {v}, -{delta}) violates non-stranding invariant")
        self.bonds[u, v] = old - delta
        self.bonds[v, u] = old - delta
        self.rem[u] += delta
        self.rem[v] += delta
        self.e_rem = new_e
        if old - delta == 0:
            new_roots, new_crem, new_nc = _init_components(self.bonds, self.rem)
            self.roots[:] = new_roots
            self.comp_rem[:] = new_crem
            self.n_components = int(new_nc)
            for end_a in (u, v):
                if self.donor_mask[end_a] and int(self.charges[end_a]) == 0 and int(self.bonds[end_a].sum()) == 0:
                    self.donor_mask[end_a] = False
        else:
            ru = int(_uf_find(self.roots, u))
            self.comp_rem[ru] += 2 * delta

    def try_adjust_hypervalent(self, atom_idx: int, delta_v: int) -> bool:
        """Dynamically expand (+2) or contract (-2) hypervalent `S(2<->4<->6)` / `P(3<->5)` preserving ALL invariants."""
        if not (0 <= atom_idx < self.n_atoms) or delta_v not in (2, -2):
            return False
        z = int(self.atoms[atom_idx])
        q = int(self.charges[atom_idx])
        if z not in (15, 16) or q != 0:
            return False
        v_new = int(self.valences[atom_idx]) + delta_v
        if v_new not in CERTIFIED_VALENCE_DICT.get((z, q), ()):
            return False
        ri = int(_uf_find(self.roots, atom_idx))
        if delta_v > 0:
            new_e = self.e_rem + 1
            self.rem[atom_idx] += 2
            ok = (
                int(self.rem.max()) <= self.h_target + new_e
                and _pair_capacity(self.bonds, self.rem, self.forbidden_pairs) >= new_e
            )
            if not ok:
                self.rem[atom_idx] -= 2
                return False
            self.valences[atom_idx] = v_new
            self.comp_rem[ri] += 2
            self.e_rem = new_e
            return True
        if int(self.rem[atom_idx]) < 2:
            return False
        new_e = self.e_rem - 1
        if new_e < self.n_components - 1:
            return False
        if self.n_components > 1 and int(self.comp_rem[ri]) - 2 < 1:
            return False
        self.rem[atom_idx] -= 2
        ok = (
            int(self.rem.max()) <= self.h_target + new_e
            and _pair_capacity(self.bonds, self.rem, self.forbidden_pairs) >= new_e
        )
        if not ok:
            self.rem[atom_idx] += 2
            return False
        self.valences[atom_idx] = v_new
        self.comp_rem[ri] -= 2
        self.e_rem = new_e
        return True

    def advance_k(
        self,
        bond_scores: np.ndarray,
        attach_scores: np.ndarray | None = None,
        k_steps: int = 1,
        *,
        attach_weight: float = 0.15,
        prefer_frontier: bool = True,
    ) -> int:
        """Commit up to `k_steps` bond-order units using compiled frontier stepper."""
        n = self.n_atoms
        sc = np.ascontiguousarray(bond_scores, dtype=np.float32)
        if sc.shape != (n, n, 4):
            raise ValueError(f"bond_scores shape {sc.shape} != {(n, n, 4)}")
        att = (
            np.zeros(n, dtype=np.float32)
            if attach_scores is None
            else np.ascontiguousarray(attach_scores, dtype=np.float32)
        )
        nc, er, added, _, _ = _advance_frontier_single(
            self.atoms,
            self.donor_mask,
            self.bonds,
            self.rem,
            self.roots,
            self.comp_rem,
            self.n_components,
            self.e_rem,
            self.h_target,
            sc,
            att,
            self.forbidden_pairs,
            int(k_steps),
            float(attach_weight),
            bool(prefer_frontier),
        )
        self.n_components = int(nc)
        self.e_rem = int(er)
        return int(added)

    def complete(
        self,
        bond_scores: np.ndarray,
        attach_scores: np.ndarray | None = None,
        *,
        attach_weight: float = 0.15,
        prefer_frontier: bool = True,
    ) -> int:
        """Commit all remaining `e_rem` bond-order units to reach a complete connected graph."""
        if self.e_rem <= 0:
            return 0
        return self.advance_k(
            bond_scores,
            attach_scores,
            k_steps=self.e_rem,
            attach_weight=attach_weight,
            prefer_frontier=prefer_frontier,
        )

    def component_masses(self) -> np.ndarray:
        """Return `(n,)` exact monoisotopic mass of each atom's current connected component."""
        n = self.n_atoms
        comp_m = np.zeros(n, dtype=np.float32)
        for i in range(n):
            r = int(_uf_find(self.roots, i))
            comp_m[r] += float(_MASS_BY_Z[int(self.atoms[i])]) + float(self.rem[i]) * _H_MASS
        out = np.empty(n, dtype=np.float32)
        for i in range(n):
            out[i] = comp_m[int(_uf_find(self.roots, i))]
        return out

    def to_rdkit_mol(self) -> Chem.Mol | None:
        """Render the completed frontier state into a sanitized zero-radical RDKit Mol."""
        if not self.is_complete:
            return None
        rw = Chem.RWMol()
        for z, q, h in zip(self.atoms.tolist(), self.charges.tolist(), self.rem.tolist(), strict=True):
            a = Chem.Atom(int(z))
            a.SetFormalCharge(int(q))
            a.SetNumExplicitHs(int(h))
            a.SetNoImplicit(True)
            rw.AddAtom(a)
        us, vs = np.nonzero(np.triu(self.bonds, 1))
        for u, v in zip(us.tolist(), vs.tolist(), strict=True):
            rw.AddBond(u, v, _BONDS_RDKIT[int(self.bonds[u, v])])
        mol = rw.GetMol()
        with rdBase.BlockLogs():
            if len(Chem.GetMolFrags(mol)) != 1:
                return None
            if Chem.SanitizeMol(mol, catchErrors=True) != 0:
                return None
            if any(atom.GetNumRadicalElectrons() != 0 for atom in mol.GetAtoms()):
                return None
        return mol

    def render(self, *, compute_metric_key: bool = True) -> tuple[str, str, str]:
        """Certify exact formula, connectedness, and sanitization -> `(smiles, ik14, metric_key)`."""
        mol = self.to_rdkit_mol()
        if mol is None:
            return "", "", ""
        counts = parse_formula(rdMolDescriptors.CalcMolFormula(mol))
        if set(counts).difference(ELEMENTS) or tuple(counts.get(e, 0) for e in ELEMENTS) != self.formula:
            return "", "", ""
        smiles = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
        ik14 = Chem.MolToInchiKey(mol)[:14]
        if not ik14:
            return "", "", ""
        key = metric_key_mol(mol) if compute_metric_key else ik14
        return (smiles, ik14, key) if key else ("", "", "")
