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
from numba import njit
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


def _build_certified_valence_table() -> tuple[dict[tuple[int, int], tuple[int, ...]], np.ndarray]:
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
    for (z, q), vals in table.items():
        arr[z, q + 2, : len(vals)] = vals
    return table, arr


CERTIFIED_VALENCE_DICT, CERTIFIED_VALENCE_TABLE = _build_certified_valence_table()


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
def _advance_frontier_single(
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
) -> tuple[int, int, int]:
    """Commit up to `k_steps` bond-order units into `(bonds, rem, roots, comp_rem)` in-place.

    When `temperature <= 0.0`, picks the exact argmax legal frontier move.
    When `temperature > 0.0`, samples strictly from the Top-K highest-scoring legal moves
    via `softmax(gain / temperature)` (eliminating O(N^2) extreme-value noise on heavy graphs!).

    Returns `(new_n_comp, new_e_rem, units_added)`.
    """
    n = len(rem)
    added = 0
    # Fast deterministic LCG PRNG inside njit for zero-overhead Top-K categorical sampling
    state_rng = np.uint64(rng_seed) * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)
    k_cap = top_k if top_k > 1 else 1
    top_sc = np.empty(k_cap, dtype=np.float64)
    top_u = np.empty(k_cap, dtype=np.int32)
    top_v = np.empty(k_cap, dtype=np.int32)
    top_d = np.empty(k_cap, dtype=np.int32)

    while added < k_steps and e_rem > 0:
        m1, i1, m2, i2, m3, _ = _top3_rem(rem)
        has_active = False
        if prefer_frontier and n_comp > 1:
            for i in range(n):
                if rem[i] > 0:
                    deg_i = 0
                    for j in range(n):
                        deg_i += int(bonds[i, j])
                    if deg_i > 0:
                        has_active = True
                        break

        n_top = 0
        min_pos = 0
        min_sc = -1e30
        best_score = -1e30
        best_u = -1
        best_v = -1
        best_d = 0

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
                    # Exact log-likelihood ratio of the bond transition (no 1/delta penalty on C=O / C=C / C#C!)
                    gain = float(scores[u, v, old + delta]) - float(scores[u, v, old])
                    if attach_weight != 0.0:
                        gain += attach_weight * (float(attach[u]) + float(attach[v]))
                    if has_active and cross:
                        gain += 0.05
                    if gain > best_score:
                        best_score = gain
                        best_u = u
                        best_v = v
                        best_d = delta
                    if temperature > 0.0:
                        if n_top < k_cap:
                            top_sc[n_top] = gain
                            top_u[n_top] = u
                            top_v[n_top] = v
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
                            top_u[min_pos] = u
                            top_v[min_pos] = v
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

            bonds[chosen_u, chosen_v] += chosen_d
            bonds[chosen_v, chosen_u] += chosen_d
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
        else:
            ok, n_comp = _frontier_reroute(
                scores, bonds, rem, roots, comp_rem, n_comp, e_rem, h_target, forbidden_pairs
            )
            if not ok:
                break
            e_rem -= 1
            added += 1
    return n_comp, e_rem, added


@njit(cache=True, nogil=True)
def advance_frontier_batch(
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
    attach_weight: float = 0.15,
    prefer_frontier: bool = True,
    temperatures: np.ndarray | None = None,
    top_k: int = 8,
    base_seed: int = 0,
) -> None:
    """Advance a batch of `B` frontier states in-place via compiled Numba Top-K legal-frontier loop."""
    b = len(n_atoms)
    for idx in range(b):
        n = int(n_atoms[idx])
        if n <= 1 or e_rem[idx] <= 0 or k_steps[idx] <= 0:
            continue
        temp = 0.0 if temperatures is None else float(temperatures[idx])
        nc, er, _ = _advance_frontier_single(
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
            base_seed + idx * 1009,
        )
        n_comp[idx] = nc
        e_rem[idx] = er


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
        nc, er, added = _advance_frontier_single(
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
