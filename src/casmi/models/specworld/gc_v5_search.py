"""SpecWorld GC v5: Explicit Formula- & Valence-Preserving Local Regioisomer / FG-Shift Moves
+ Candidate-Local Physics-Guided Search (`Forward-v6b` LCE, `0.0 ULP` slate-independent).

Architectural rationale (`docs/experiments/2026-12-05_audit_stack-knockout-s2-dissection.md`):
  1. `GC v4` (`gc_serve_v4_unified`, `split 0.5|0.0`) already owns `33/48` (`19/20` heavy) unique
     masked `z_np` hits via wrong-core rewriting (`100%` FP16 valid, `0` leaks).
  2. `38/50` (`76–78%`) of `W1 C3/np` truths hit by `IsoRefine v2` and missed by `GC v4` are
     1-step formula- & valence-preserving regioisomer / functional-group shifts (`same formula,
     same ring count, MCS >= 80%`) from top same-formula DB isomer seeds.
  3. This module adds pure-Numba (ZERO RDKit in inner loops!) 1-step & 2-step local move kernels:
       - Move Family 1 (`substituent_migration`): detach a pendant subtree (`1..6` heavy atoms,
         e.g. `-OH`, `-OMe`, `-CH3`, `-F/-Cl/-Br`, `-NH2`, `-Ac`, `-COOH`, `-Et`, `-iPr`) across
         an acyclic bridge bond and reattach to another core/ring/chain site (`hs[w] >= 1`).
       - Move Family 2 (`carbonyl_shift` + `keto_hydroxyl_swap`): migrate a terminal `=O`/`=S`/`=CH2`
         group to any valid `hs[w] >= 2` site, OR swap a `u=O` carbonyl with a `w-OH` hydroxyl.
       - Move Family 3 (`pendant_swap` + `ring_preserving_2switch`): swap two distinct pendant
         substituents on the core, plus connected 1-step valence-preserving 2-switches covering
         ester/amide/ether linker inversions and `C=C`/`C=N` bond-order migrations.
     All moves are deduplicated in integer array space via 64-bit `wl_hash` BEFORE RDKit
     sanitization and canonical `metric_key` embargo filtering (`canonical_key_map` strictly
     separate from `raw_key_map`).
  4. Unified `gc_serve_v5_unified` merges `GC v4` draws + local moves under ONE canonical cap
     (`gc_serve.resolve_gc_query_cap`: `24` DB-present / `32` empty-DB), prioritized strictly by
     candidate-local `Forward-v6b` LCE with frozen/deterministic CE posteriors (`0.0 ULP`
     slate-independent: adding or removing any proposal NEVER changes existing scores!).

ZERO sealed H2, ZERO NIST, ZERO `pc_sids`.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch
from numba import njit
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

from casmi import compile_cache
from casmi.chem import ELEMENT_INDEX, ELEMENTS
from casmi.generate.switch import (
    MAX_ORDER,
    Graph,
    H,
    from_smiles,
    to_smiles,
    units,
    wl_hash,
)
from casmi.spectra import SpectrumStore
from casmi.specworld.data import check_unsealed
from casmi.specworld.gc_serve import (
    GraphCompletionServeConfig,
    _smiles_exclusion_keys,
    filter_gc_excluded_smiles,
    resolve_gc_query_cap,
)

RDLogger.DisableLog("rdApp.*")

UNIFIED_GC_V5_POLICY_TAG: str = "gc_serve_v5_unified"
DEFAULT_FWD6B_CKPT: Path = Path("runs/forward/v6b_9p6m_libopen2_zeroce/ema_best.pt")

_ELEM_C = ELEMENT_INDEX["C"]
_ELEM_N = ELEMENT_INDEX["N"]
_ELEM_O = ELEMENT_INDEX["O"]
_ELEM_S = ELEMENT_INDEX["S"]
_ELEM_P = ELEMENT_INDEX["P"]
_ELEM_F = ELEMENT_INDEX["F"]
_ELEM_CL = ELEMENT_INDEX["Cl"]
_ELEM_BR = ELEMENT_INDEX["Br"]
_ELEM_I = ELEMENT_INDEX["I"]


@dataclass(frozen=True)
class GCV5SearchConfig:
    """Configuration for `SpecWorld GC v5` local regioisomer/FG moves + candidate-local search."""

    k_per_query: int = 24
    k_empty_db: int = 32
    max_seeds_per_query: int = 4
    max_pendant_atoms: int = 6
    max_raw_moves_per_seed: int = 128
    max_raw_moves_per_query: int = 256
    include_general_2switches: bool = True
    max_general_2switches_per_seed: int = 64
    enable_step2_beam: bool = False
    step2_beam_width: int = 4
    step2_max_moves_per_parent: int = 32
    step2_max_total_per_query: int = 64
    min_gc_v4_reserve_slots: int = 0
    fwd6b_pair_budget: int = 256_000
    seed: int = 20261205

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class LocalMoveProposal:
    """One exact-formula, valence-preserving local move candidate."""

    smiles: str
    metric_key: str
    ik14: str
    formula: str
    move_family: str
    step: int
    seed_smiles: str
    seed_rank: int
    priority: int


# ---------------------------------------------------------------------------
# Pure-Numba Exact Formula- & Valence-Preserving Local Move Kernels
# ---------------------------------------------------------------------------


@njit(cache=True)
def _is_halogen(e: int) -> bool:
    return e in (_ELEM_F, _ELEM_CL, _ELEM_BR, _ELEM_I)


@njit(cache=True)
def _bond_hygiene_ok(e1: int, e2: int) -> bool:
    """Reject chemically implausible single/double heteroatom bonds (O-O peroxides, halogen-heteroatom)."""
    if e1 == _ELEM_O and e2 == _ELEM_O:
        return False
    if _is_halogen(e1) and e2 != _ELEM_C:
        return False
    return not (_is_halogen(e2) and e1 != _ELEM_C)


@njit(cache=True)
def _is_connected_nb(bonds: np.ndarray) -> bool:
    n = bonds.shape[0]
    if n <= 1:
        return True
    seen = np.zeros(n, np.bool_)
    stack = np.empty(n, np.int32)
    stack[0] = 0
    seen[0] = True
    top = 1
    count = 1
    while top > 0:
        top -= 1
        u = stack[top]
        for v in range(n):
            if bonds[u, v] > 0 and not seen[v]:
                seen[v] = True
                stack[top] = v
                top += 1
                count += 1
    return count == n


@njit(cache=True)
def _ring_count_nb(bonds: np.ndarray) -> int:
    """Cyclomatic number (E - V + 1) for a connected simple graph."""
    n = bonds.shape[0]
    edges = 0
    for i in range(n):
        for j in range(i + 1, n):
            if bonds[i, j] > 0:
                edges += 1
    return edges - n + 1


@njit(cache=True)
def _component_excluding_edge(bonds: np.ndarray, start: int, ban_u: int, ban_v: int) -> np.ndarray:
    """Return boolean mask of vertices reachable from `start` without crossing `(ban_u, ban_v)`."""
    n = bonds.shape[0]
    seen = np.zeros(n, np.bool_)
    stack = np.empty(n, np.int32)
    seen[start] = True
    stack[0] = start
    top = 1
    while top > 0:
        top -= 1
        u = stack[top]
        for v in range(n):
            if bonds[u, v] > 0 and not seen[v]:
                if (u == ban_u and v == ban_v) or (u == ban_v and v == ban_u):
                    continue
                seen[v] = True
                stack[top] = v
                top += 1
    return seen


@njit(cache=True)
def _generate_local_moves_numba(
    element: np.ndarray,
    hs: np.ndarray,
    bonds: np.ndarray,
    max_pendant_atoms: int,
    max_out: int,
    include_general_2switches: bool,
    max_general_2switches: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Generate formula-, valence-, and connectivity-preserving 1-step local moves in pure Numba.

    Move family codes:
      0 = substituent_migration (pendant subtree detached from bridge & reattached to core site)
      1 = carbonyl_shift (terminal =O/=S/=CH2 migrated to hs[w]>=2 site)
      2 = keto_hydroxyl_swap (u=O + w-OH -> u-OH + w=O)
      3 = pendant_swap (swap two disjoint pendant subtrees on core)
      4 = fg_2switch_same_ring (ring-count-preserving connected 2-switch)
      5 = fg_2switch_general (connected 2-switch changing ring count by <= 1)

    Returns `(out_bonds (K, N, N), out_hs (K, N), out_family (K,), out_hashes (K,), count)`.
    """
    n = len(element)
    out_bonds = np.empty((max_out, n, n), np.int8)
    out_hs = np.empty((max_out, n), np.int8)
    out_family = np.empty(max_out, np.int8)
    out_hashes = np.empty(max_out, np.uint64)

    seed_hash = wl_hash(element, hs, bonds)
    base_rings = _ring_count_nb(bonds)
    count = 0

    cand_b = np.empty((n, n), np.int8)
    cand_h = np.empty(n, np.int8)

    # Precompute heavy-atom degrees
    deg = np.zeros(n, np.int32)
    for i in range(n):
        d = 0
        for j in range(n):
            if bonds[i, j] > 0:
                d += 1
        deg[i] = d

    # Track acyclic pendant bridges for Move Families 0 and 3: (anchor, root, pendant_size)
    max_pendants = n * 2
    pend_anchor = np.empty(max_pendants, np.int32)
    pend_root = np.empty(max_pendants, np.int32)
    pend_mask = np.zeros((max_pendants, n), np.bool_)
    n_pend = 0

    for u in range(n):
        for v in range(u + 1, n):
            if bonds[u, v] != 1:
                continue
            comp_u = _component_excluding_edge(bonds, u, u, v)
            if comp_u[v]:
                continue  # Ring bond, not a bridge
            sz_u = 0
            for k in range(n):
                if comp_u[k]:
                    sz_u += 1
            sz_v = n - sz_u
            # Attach the smaller side as pendant (if <= max_pendant_atoms)
            if 1 <= sz_v <= max_pendant_atoms and sz_v <= sz_u and n_pend < max_pendants:
                pend_anchor[n_pend] = u
                pend_root[n_pend] = v
                for k in range(n):
                    pend_mask[n_pend, k] = not comp_u[k]
                n_pend += 1
            if 1 <= sz_u <= max_pendant_atoms and sz_u < sz_v and n_pend < max_pendants:
                pend_anchor[n_pend] = v
                pend_root[n_pend] = u
                for k in range(n):
                    pend_mask[n_pend, k] = comp_u[k]
                n_pend += 1

    # --- Move Family 0: Pendant Substituent Migration ---
    for p in range(n_pend):
        if count >= max_out:
            break
        u = pend_anchor[p]
        v = pend_root[p]
        ev = element[v]
        for w in range(n):
            if count >= max_out:
                break
            if w == u or pend_mask[p, w] or hs[w] < 1:
                continue
            if not _bond_hygiene_ok(element[w], ev):
                continue
            cand_b[:] = bonds
            cand_h[:] = hs
            cand_b[u, v] = 0
            cand_b[v, u] = 0
            cand_b[w, v] = 1
            cand_b[v, w] = 1
            cand_h[u] += 1
            cand_h[w] -= 1
            h = wl_hash(element, cand_h, cand_b)
            if h == seed_hash:
                continue
            dup = False
            for t in range(count):
                if out_hashes[t] == h:
                    dup = True
                    break
            if not dup:
                out_bonds[count] = cand_b
                out_hs[count] = cand_h
                out_family[count] = 0
                out_hashes[count] = h
                count += 1

    # --- Move Family 1: Terminal Double-Bond (=O / =S / =NH / =CH2) Migration ---
    term_dbl_u = np.empty(n, np.int32)
    term_dbl_v = np.empty(n, np.int32)
    n_tdbl = 0
    for v in range(n):
        if deg[v] == 1:
            for u in range(n):
                if bonds[u, v] == 2:
                    term_dbl_u[n_tdbl] = u
                    term_dbl_v[n_tdbl] = v
                    n_tdbl += 1
                    break

    for ti in range(n_tdbl):
        if count >= max_out:
            break
        u = term_dbl_u[ti]
        v = term_dbl_v[ti]
        ev = element[v]
        for w in range(n):
            if count >= max_out:
                break
            if w in (u, v) or hs[w] < 2:
                continue
            if not _bond_hygiene_ok(element[w], ev):
                continue
            cand_b[:] = bonds
            cand_h[:] = hs
            cand_b[u, v] = 0
            cand_b[v, u] = 0
            cand_b[w, v] = 2
            cand_b[v, w] = 2
            cand_h[u] += 2
            cand_h[w] -= 2
            h = wl_hash(element, cand_h, cand_b)
            if h == seed_hash:
                continue
            dup = False
            for t in range(count):
                if out_hashes[t] == h:
                    dup = True
                    break
            if not dup:
                out_bonds[count] = cand_b
                out_hs[count] = cand_h
                out_family[count] = 1
                out_hashes[count] = h
                count += 1

    # --- Move Family 2: Carbonyl (=O) <-> Hydroxyl (-OH) Swap ---
    term_oh_w = np.empty(n, np.int32)
    term_oh_o = np.empty(n, np.int32)
    n_oh = 0
    for o_idx in range(n):
        if element[o_idx] == _ELEM_O and deg[o_idx] == 1 and hs[o_idx] == 1:
            for w in range(n):
                if bonds[w, o_idx] == 1 and hs[w] >= 1:
                    term_oh_w[n_oh] = w
                    term_oh_o[n_oh] = o_idx
                    n_oh += 1
                    break

    for ti in range(n_tdbl):
        if count >= max_out:
            break
        u = term_dbl_u[ti]
        o1 = term_dbl_v[ti]
        if element[o1] != _ELEM_O or hs[o1] != 0:
            continue
        for oi in range(n_oh):
            if count >= max_out:
                break
            w = term_oh_w[oi]
            o2 = term_oh_o[oi]
            if w == u or o2 == o1:
                continue
            cand_b[:] = bonds
            cand_h[:] = hs
            cand_b[u, o1] = 1
            cand_b[o1, u] = 1
            cand_h[o1] = 1
            cand_h[u] += 1
            cand_b[w, o2] = 2
            cand_b[o2, w] = 2
            cand_h[o2] = 0
            cand_h[w] -= 1
            h = wl_hash(element, cand_h, cand_b)
            if h == seed_hash:
                continue
            dup = False
            for t in range(count):
                if out_hashes[t] == h:
                    dup = True
                    break
            if not dup:
                out_bonds[count] = cand_b
                out_hs[count] = cand_h
                out_family[count] = 2
                out_hashes[count] = h
                count += 1

    # --- Move Family 3: Disjoint Pendant Swap (e.g. swap -OH and -OMe on ring) ---
    for p1 in range(n_pend):
        if count >= max_out:
            break
        u1 = pend_anchor[p1]
        v1 = pend_root[p1]
        for p2 in range(p1 + 1, n_pend):
            if count >= max_out:
                break
            u2 = pend_anchor[p2]
            v2 = pend_root[p2]
            if u1 == u2:
                continue
            if pend_mask[p1, u2] or pend_mask[p2, u1]:
                continue
            # Ensure subtrees are strictly disjoint
            disjoint = True
            for k in range(n):
                if pend_mask[p1, k] and pend_mask[p2, k]:
                    disjoint = False
                    break
            if not disjoint:
                continue
            if not _bond_hygiene_ok(element[u1], element[v2]):
                continue
            if not _bond_hygiene_ok(element[u2], element[v1]):
                continue
            cand_b[:] = bonds
            cand_h[:] = hs
            cand_b[u1, v1] = 0
            cand_b[v1, u1] = 0
            cand_b[u2, v2] = 0
            cand_b[v2, u2] = 0
            cand_b[u1, v2] = 1
            cand_b[v2, u1] = 1
            cand_b[u2, v1] = 1
            cand_b[v1, u2] = 1
            h = wl_hash(element, cand_h, cand_b)
            if h == seed_hash:
                continue
            dup = False
            for t in range(count):
                if out_hashes[t] == h:
                    dup = True
                    break
            if not dup:
                out_bonds[count] = cand_b
                out_hs[count] = cand_h
                out_family[count] = 3
                out_hashes[count] = h
                count += 1

    # --- Move Families 4 & 5: Connected Formula- & Valence-Preserving 2-Switches ---
    if include_general_2switches and count < max_out and max_general_2switches > 0:
        u_arr = units(bonds, hs)
        m = len(u_arr)
        sw_added = 0
        # Two passes: pass 0 strictly preserves ring count (ester/ether/C=C/FG shifts),
        # pass 1 allows <= 1 ring open/close if budget remains.
        for pass_id in range(2):
            if count >= max_out or sw_added >= max_general_2switches:
                break
            for i in range(m):
                if count >= max_out or sw_added >= max_general_2switches:
                    break
                a = u_arr[i, 0]
                b = u_arr[i, 1]
                for j in range(i + 1, m):
                    if count >= max_out or sw_added >= max_general_2switches:
                        break
                    c = u_arr[j, 0]
                    d = u_arr[j, 1]
                    if b == H and d == H:
                        continue
                    if a in (c, d) or (b != H and b in (c, d)):
                        continue
                    for orient in range(2):
                        if count >= max_out or sw_added >= max_general_2switches:
                            break
                        if orient == 0:
                            x1, y1, x2, y2 = a, c, b, d
                        else:
                            x1, y1, x2, y2 = a, d, b, c
                        # Avoid H-H
                        if (x1 == H or y1 == H) and (x2 == H or y2 == H):
                            continue
                        if x1 == y1 or x2 == y2:
                            continue
                        cand_b[:] = bonds
                        cand_h[:] = hs
                        # Remove old units
                        if b == H:
                            cand_h[a] -= 1
                        else:
                            cand_b[a, b] -= 1
                            cand_b[b, a] -= 1
                        if d == H:
                            cand_h[c] -= 1
                        else:
                            cand_b[c, d] -= 1
                            cand_b[d, c] -= 1
                        # Add new unit 1
                        valid = True
                        if x1 == H:
                            cand_h[y1] += 1
                        elif y1 == H:
                            cand_h[x1] += 1
                        else:
                            if not _bond_hygiene_ok(element[x1], element[y1]):
                                valid = False
                            else:
                                cand_b[x1, y1] += 1
                                cand_b[y1, x1] += 1
                                if cand_b[x1, y1] > MAX_ORDER:
                                    valid = False
                        if not valid:
                            continue
                        # Add new unit 2
                        if x2 == H:
                            cand_h[y2] += 1
                        elif y2 == H:
                            cand_h[x2] += 1
                        else:
                            if not _bond_hygiene_ok(element[x2], element[y2]):
                                valid = False
                            else:
                                cand_b[x2, y2] += 1
                                cand_b[y2, x2] += 1
                                if cand_b[x2, y2] > MAX_ORDER:
                                    valid = False
                        if not valid:
                            continue
                        if not _is_connected_nb(cand_b):
                            continue
                        rc = _ring_count_nb(cand_b)
                        if pass_id == 0 and rc != base_rings:
                            continue
                        if pass_id == 1 and (rc == base_rings or abs(rc - base_rings) > 1):
                            continue
                        h = wl_hash(element, cand_h, cand_b)
                        if h == seed_hash:
                            continue
                        dup = False
                        for t in range(count):
                            if out_hashes[t] == h:
                                dup = True
                                break
                        if not dup:
                            out_bonds[count] = cand_b
                            out_hs[count] = cand_h
                            out_family[count] = 4 if pass_id == 0 else 5
                            out_hashes[count] = h
                            count += 1
                            sw_added += 1

    return out_bonds, out_hs, out_family, out_hashes, count


_FAMILY_NAMES: tuple[str, ...] = (
    "substituent_migration",
    "carbonyl_shift",
    "keto_hydroxyl_swap",
    "pendant_swap",
    "fg_2switch_same_ring",
    "fg_2switch_ring_change",
)


def _graph_formula(g: Graph) -> str:
    """Exact Hill-order molecular formula directly from integer graph arrays (zero RDKit)."""
    counts: dict[str, int] = {}
    for e_idx in g.element.tolist():
        sym = ELEMENTS[int(e_idx)]
        counts[sym] = counts.get(sym, 0) + 1
    total_h = int(g.hs.sum())
    if total_h > 0:
        counts["H"] = total_h
    parts: list[str] = []
    if "C" in counts:
        c = counts.pop("C")
        parts.append("C" if c == 1 else f"C{c}")
        if "H" in counts:
            h = counts.pop("H")
            parts.append("H" if h == 1 else f"H{h}")
    for sym in sorted(counts):
        c = counts[sym]
        parts.append(sym if c == 1 else f"{sym}{c}")
    return "".join(parts)


def generate_local_moves_from_seed(
    seed_smiles: str,
    *,
    target_formula: str | None = None,
    max_pendant_atoms: int = 6,
    max_raw_moves: int = 128,
    include_general_2switches: bool = True,
    max_general_2switches: int = 64,
    step: int = 1,
    seed_rank: int = 0,
    exclude_keys: set[str] | frozenset[str] | None = None,
    canonical_key_map: Mapping[str, str] | None = None,
    raw_key_map: Mapping[str, str] | None = None,
    _local_cache: dict[str, tuple[str, str, str]] | None = None,
) -> list[LocalMoveProposal]:
    """Generate exact-formula, valence-preserving local regioisomer/FG-shift proposals from one seed.

    - Inner enumeration runs 100% in Numba integer arrays (ZERO RDKit calls in inner loop).
    - Deduplicates by 64-bit `wl_hash` before RDKit `to_smiles`.
    - Strictly enforces canonical `metric_key` embargo (`canonical_key_map` separate from `raw_key_map`).
    """
    g = from_smiles(seed_smiles)
    if g is None or len(g) < 3:
        return []
    seed_formula = _graph_formula(g)
    if target_formula and seed_formula != target_formula:
        return []

    ob, oh, ofam, _ohash, cnt = _generate_local_moves_numba(
        g.element,
        g.hs,
        g.bonds,
        int(max_pendant_atoms),
        int(max_raw_moves),
        bool(include_general_2switches),
        int(max_general_2switches),
    )

    ex_cache = _local_cache if _local_cache is not None else {}
    ex_set = {str(k)[:14] for k in exclude_keys if k} if exclude_keys else set()
    # Always exclude the seed itself (canonically); _smiles_exclusion_keys returns (mk14, ik14, hint14)
    seed_mk, seed_ik14, _ = _smiles_exclusion_keys(
        seed_smiles,
        canonical_key_map=canonical_key_map,
        raw_key_map=raw_key_map,
        _local_cache=ex_cache,
    )
    if seed_mk:
        ex_set.add(seed_mk)
    if seed_ik14:
        ex_set.add(seed_ik14)

    out: list[LocalMoveProposal] = []
    seen_mk: set[str] = set()
    for i in range(int(cnt)):
        cand_g = Graph(g.element, oh[i], ob[i])
        smi = to_smiles(cand_g)
        if not smi:
            continue
        mk, ik14, raw_k = _smiles_exclusion_keys(
            smi,
            canonical_key_map=canonical_key_map,
            raw_key_map=raw_key_map,
            _local_cache=ex_cache,
        )
        if not mk:
            continue
        if mk in seen_mk:
            continue
        if ex_set and (mk in ex_set or (ik14 and ik14 in ex_set) or (raw_k and raw_k in ex_set)):
            continue
        seen_mk.add(mk)
        fam_idx = int(ofam[i])
        fam_name = _FAMILY_NAMES[fam_idx] if 0 <= fam_idx < len(_FAMILY_NAMES) else "fg_2switch_general"
        out.append(
            LocalMoveProposal(
                smiles=smi,
                metric_key=mk,
                ik14=ik14,
                formula=seed_formula,
                move_family=fam_name,
                step=int(step),
                seed_smiles=seed_smiles,
                seed_rank=int(seed_rank),
                priority=fam_idx,
            )
        )
    return out


def generate_local_moves_for_query(
    seed_smiles: Sequence[str],
    *,
    target_formulas: Sequence[str] | None = None,
    cfg: GCV5SearchConfig | None = None,
    exclude_keys: set[str] | frozenset[str] | None = None,
    output_exclude_keys: set[str] | frozenset[str] | None = None,
    canonical_key_map: Mapping[str, str] | None = None,
    raw_key_map: Mapping[str, str] | None = None,
    _local_cache: dict[str, tuple[str, str, str]] | None = None,
) -> list[LocalMoveProposal]:
    """Generate canonical-embargoed 1-step local regioisomer/FG moves across a query's top DB seeds.

    - `exclude_keys`: strict embargo applied to BOTH input seeds and output proposals (e.g. `v4_forbid`).
    - `output_exclude_keys`: existing DB incumbent keys excluded ONLY from output proposals (so DB
      incumbents CAN still serve as seeds while never being re-emitted as novel proposals!).
    """
    use_cfg = cfg if cfg is not None else GCV5SearchConfig()
    ex_cache = _local_cache if _local_cache is not None else {}

    # Strict embargo filter on input seeds BEFORE generating any moves!
    clean_seeds = filter_gc_excluded_smiles(
        list(seed_smiles),
        exclude_keys,
        canonical_key_map=canonical_key_map,
        raw_key_map=raw_key_map,
        _local_cache=ex_cache,
    )
    out_ex: set[str] = set()
    if exclude_keys:
        out_ex.update(exclude_keys)
    if output_exclude_keys:
        out_ex.update(output_exclude_keys)
    allowed_forms = set(target_formulas) if target_formulas else None

    all_props: list[LocalMoveProposal] = []
    seen_mk: set[str] = set()
    used_seeds = 0
    for s_rank, smi in enumerate(clean_seeds):
        if used_seeds >= use_cfg.max_seeds_per_query or len(all_props) >= use_cfg.max_raw_moves_per_query:
            break
        g = from_smiles(smi)
        if g is None or len(g) < 3:
            continue
        s_form = _graph_formula(g)
        if allowed_forms is not None and s_form not in allowed_forms:
            continue
        used_seeds += 1
        rem_budget = use_cfg.max_raw_moves_per_query - len(all_props)
        props = generate_local_moves_from_seed(
            smi,
            target_formula=s_form,
            max_pendant_atoms=use_cfg.max_pendant_atoms,
            max_raw_moves=min(use_cfg.max_raw_moves_per_seed, rem_budget * 2),
            include_general_2switches=use_cfg.include_general_2switches,
            max_general_2switches=use_cfg.max_general_2switches_per_seed,
            step=1,
            seed_rank=s_rank,
            exclude_keys=out_ex if out_ex else None,
            canonical_key_map=canonical_key_map,
            raw_key_map=raw_key_map,
            _local_cache=ex_cache,
        )
        for p in props:
            if p.metric_key in seen_mk:
                continue
            seen_mk.add(p.metric_key)
            all_props.append(p)
            if len(all_props) >= use_cfg.max_raw_moves_per_query:
                break
    return all_props


def expand_step2_local_moves_for_query(
    parent_proposals: Sequence[tuple[str, float]],
    *,
    cfg: GCV5SearchConfig | None = None,
    exclude_keys: set[str] | frozenset[str] | None = None,
    existing_keys: set[str] | frozenset[str] | None = None,
    canonical_key_map: Mapping[str, str] | None = None,
    raw_key_map: Mapping[str, str] | None = None,
    _local_cache: dict[str, tuple[str, str, str]] | None = None,
) -> list[LocalMoveProposal]:
    """Expand top `Forward-v6b`-scored 1-step proposals by 1 focused local regioisomer/FG step."""
    use_cfg = cfg if cfg is not None else GCV5SearchConfig()
    if not use_cfg.enable_step2_beam or not parent_proposals:
        return []
    ex_cache = _local_cache if _local_cache is not None else {}
    comb_ex = set(exclude_keys or ()) | set(existing_keys or ())

    ranked_parents = sorted(parent_proposals, key=lambda x: (-float(x[1]), str(x[0])))
    out: list[LocalMoveProposal] = []
    seen_mk: set[str] = set()
    for p_rank, (p_smi, _p_score) in enumerate(ranked_parents[: use_cfg.step2_beam_width]):
        if len(out) >= use_cfg.step2_max_total_per_query:
            break
        props = generate_local_moves_from_seed(
            p_smi,
            max_pendant_atoms=use_cfg.max_pendant_atoms,
            max_raw_moves=use_cfg.step2_max_moves_per_parent,
            include_general_2switches=False,  # Step-2 focuses on high-precision regio/carbonyl/swap moves
            max_general_2switches=0,
            step=2,
            seed_rank=p_rank,
            exclude_keys=comb_ex,
            canonical_key_map=canonical_key_map,
            raw_key_map=raw_key_map,
            _local_cache=ex_cache,
        )
        for p in props:
            if p.metric_key in seen_mk:
                continue
            seen_mk.add(p.metric_key)
            out.append(p)
            if len(out) >= use_cfg.step2_max_total_per_query:
                break
    return out


def _worker_local_moves_batch(
    tasks: list[tuple[int, list[str], list[str] | None, set[str] | None, set[str] | None, dict[str, Any]]],
) -> list[tuple[int, list[dict[str, Any]]]]:
    RDLogger.DisableLog("rdApp.*")
    ex_cache: dict[str, tuple[str, str, str]] = {}
    results: list[tuple[int, list[dict[str, Any]]]] = []
    for qid, seeds, forms, ex_keys, out_ex_keys, cfg_dict in tasks:
        cfg = GCV5SearchConfig(**cfg_dict)
        props = generate_local_moves_for_query(
            seeds,
            target_formulas=forms,
            cfg=cfg,
            exclude_keys=ex_keys,
            output_exclude_keys=out_ex_keys,
            _local_cache=ex_cache,
        )
        results.append((int(qid), [asdict(p) for p in props]))
    return results


def generate_local_moves_parallel(
    query_seeds: Mapping[int, Sequence[str]],
    *,
    query_formulas: Mapping[int, Sequence[str]] | None = None,
    exclude_keys_global: set[str] | frozenset[str] | None = None,
    exclude_keys_by_qid: Mapping[int, set[str] | frozenset[str]] | None = None,
    output_exclude_keys_by_qid: Mapping[int, set[str] | frozenset[str]] | None = None,
    cfg: GCV5SearchConfig | None = None,
    workers: int = 4,
) -> dict[int, list[LocalMoveProposal]]:
    """Parallel CPU generation of 1-step local moves across queries (respecting `compile_cache.grant()`)."""
    use_cfg = cfg if cfg is not None else GCV5SearchConfig()
    cfg_dict = use_cfg.to_dict()
    eff_workers = max(1, compile_cache.pool_size(workers))
    qids = sorted(int(q) for q in query_seeds)
    if not qids:
        return {}

    g_ex = set(exclude_keys_global) if exclude_keys_global else set()
    tasks: list[tuple[int, list[str], list[str] | None, set[str] | None, set[str] | None, dict[str, Any]]] = []
    for q in qids:
        q_ex = set(g_ex)
        if exclude_keys_by_qid and q in exclude_keys_by_qid:
            q_ex.update(exclude_keys_by_qid[q])
        q_out_ex = set(output_exclude_keys_by_qid[q]) if (output_exclude_keys_by_qid and q in output_exclude_keys_by_qid) else None
        forms = list(query_formulas[q]) if (query_formulas and q in query_formulas) else None
        tasks.append((q, list(query_seeds[q]), forms, q_ex if q_ex else None, q_out_ex, cfg_dict))

    if eff_workers <= 1 or len(tasks) <= 8:
        raw_out = _worker_local_moves_batch(tasks)
    else:
        chunks: list[list[Any]] = [[] for _ in range(eff_workers)]
        for idx, t in enumerate(tasks):
            chunks[idx % eff_workers].append(t)
        chunks = [c for c in chunks if c]
        raw_out = []
        with ProcessPoolExecutor(max_workers=len(chunks)) as ex:
            for part in ex.map(_worker_local_moves_batch, chunks):
                raw_out.extend(part)

    out: dict[int, list[LocalMoveProposal]] = {}
    for q, rows in raw_out:
        out[int(q)] = [LocalMoveProposal(**r) for r in rows]
    return out


# ---------------------------------------------------------------------------
# Candidate-Local Pure Physics (`Forward-v6b` LCE, 0.0 ULP Slate-Independent)
# ---------------------------------------------------------------------------


def build_candidate_local_ce_posteriors(
    q_to_spectra: Mapping[int, Sequence[int]],
    spectra_store: SpectrumStore,
    *,
    ce_grid_len: int = 8,
    stagea_ce_posteriors: Mapping[int, np.ndarray] | None = None,
) -> dict[int, np.ndarray]:
    """Build strictly candidate-independent CE posteriors `{qid: (S_q, 1+G)}` for `Forward-v6b` LCE.

    - If `stagea_ce_posteriors` has `qid`, uses that frozen Stage-A posterior directly.
    - Otherwise (empty-DB or standalone search), assigns exact `[1, 0, ..., 0]` to scans with
      reported `CE > 0` and uniform `[0, 1/G, ..., 1/G]` to zero-CE scans.
    - Guarantees `0.0 ULP` slate-independence: adding/removing proposals NEVER changes any score!
    """
    from casmi.v8_unify.serve_engines import _filter_valid_forward_scans

    q_scans_clean = _filter_valid_forward_scans(q_to_spectra, spectra_store)
    out: dict[int, np.ndarray] = {}
    n_cols = 1 + int(ce_grid_len)
    for q, scans in q_scans_clean.items():
        if not scans:
            continue
        if stagea_ce_posteriors is not None and int(q) in stagea_ce_posteriors:
            arr = np.asarray(stagea_ce_posteriors[int(q)], dtype=np.float64)
            if arr.shape == (len(scans), n_cols) and np.isfinite(arr).all():
                out[int(q)] = arr
                continue
        ce_q = np.asarray(spectra_store.ce[scans], dtype=np.float32)
        has_ce = (np.isfinite(ce_q) & (ce_q > 0.0)).any(axis=-1)
        q_se = np.zeros((len(scans), n_cols), dtype=np.float64)
        for s_i, hc in enumerate(has_ce.tolist()):
            if hc:
                q_se[s_i, 0] = 1.0
            else:
                q_se[s_i, 1:] = 1.0 / float(max(1, ce_grid_len))
        out[int(q)] = q_se
    return out


def score_candidates_fwd6b_local(
    cands_df: pl.DataFrame,
    q_to_spectra: Mapping[int, Sequence[int]],
    spectra_store: SpectrumStore,
    *,
    fwd6b_ckpt: Path = DEFAULT_FWD6B_CKPT,
    device: torch.device | None = None,
    amp_dtype: torch.dtype | None = torch.float16,
    workers: int = 4,
    pair_budget: int = 256_000,
    stagea_ce_posteriors: Mapping[int, np.ndarray] | None = None,
    preloaded_state: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Score candidate rows strictly candidate-locally with `Forward-v6b` LCE (`0.0 ULP` slate-independent).

    Returns `(fwd6_lce_bilat, fwd6_stock_bilat, fwd6_explained, report)`.
    """
    from casmi.forward.latent_ce import AnchoredLatentCEConfig
    from casmi.v8_unify.serve_engines import score_forward_v5_tta_live

    if cands_df.is_empty():
        empty = np.empty(0, dtype=np.float64)
        return empty, empty, empty, {"rows_scored": 0, "wall_s": 0.0, "peak_vram_gib": 0.0}

    dev = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lce_cfg = AnchoredLatentCEConfig()
    frozen_ce = build_candidate_local_ce_posteriors(
        q_to_spectra,
        spectra_store,
        ce_grid_len=len(lce_cfg.ce_grid),
        stagea_ce_posteriors=stagea_ce_posteriors,
    )
    lce_scores, stock_scores, unm_scores, report = score_forward_v5_tta_live(
        check_unsealed(fwd6b_ckpt),
        cands_df,
        q_to_spectra,
        spectra_store,
        dev,
        amp_dtype if dev.type == "cuda" else None,
        workers,
        with_ppm_tta=False,
        with_latent_ce=True,
        latent_ce_cfg=lce_cfg,
        ce_posteriors_in=frozen_ce,
        pair_budget=int(pair_budget),
        preloaded_state=preloaded_state,
    )
    explained = np.where(np.isfinite(unm_scores), 1.0 - np.clip(unm_scores, 0.0, 1.0), np.nan)
    return lce_scores, stock_scores, explained, report


# ---------------------------------------------------------------------------
# Unified `gc_serve_v5_unified` Canonical Merge & Cap
# ---------------------------------------------------------------------------


def merge_and_cap_gc_v5_candidates(
    gc_v4_rows: Sequence[Mapping[str, Any]],
    local_move_rows: Sequence[Mapping[str, Any]],
    *,
    has_db_incumbents: bool,
    cfg: GCV5SearchConfig | None = None,
    serve_cfg: GraphCompletionServeConfig | None = None,
    exclude_keys: set[str] | frozenset[str] | None = None,
    canonical_key_map: Mapping[str, str] | None = None,
    raw_key_map: Mapping[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Unify `GC v4` wrong-core draws + `GC v5` local regio/FG moves under ONE canonical budget.

    - Reuses `gc_serve.resolve_gc_query_cap` (`24` DB-present / `32` empty-DB).
    - Deduplicates strictly by canonical `metric_key` BEFORE capping.
    - Enforces canonical embargo (`canonical_key_map` strictly separate from `raw_key_map`).
    - Prioritizes strictly by candidate-local `fwd6_lce_bilat` (falling back to `score` when absent).
    """
    use_cfg = cfg if cfg is not None else GCV5SearchConfig()
    s_cfg = (
        serve_cfg
        if serve_cfg is not None
        else GraphCompletionServeConfig(k_per_query=use_cfg.k_per_query, k_empty_db=use_cfg.k_empty_db)
    )
    k_cap = resolve_gc_query_cap(has_db_incumbents=bool(has_db_incumbents), cfg=s_cfg)
    ex_set = {str(k)[:14] for k in exclude_keys if k} if exclude_keys else set()
    ex_cache: dict[str, tuple[str, str, str]] = {}

    merged_by_mk: dict[str, dict[str, Any]] = {}

    def _ingest(rows: Sequence[Mapping[str, Any]], default_source: str) -> None:
        for r in rows:
            smi = str(r.get("smiles") or "").strip()
            if not smi:
                continue
            mk, ik14, raw_k = _smiles_exclusion_keys(
                smi,
                canonical_key_map=canonical_key_map,
                raw_key_map=raw_key_map,
                _local_cache=ex_cache,
            )
            if not mk:
                continue
            if ex_set and (mk in ex_set or (ik14 and ik14 in ex_set) or (raw_k and raw_k in ex_set)):
                continue
            raw_sc = r.get("fwd6_lce_bilat", r.get("score", float("-inf")))
            sc = float(raw_sc) if raw_sc is not None and math.isfinite(float(raw_sc)) else float("-inf")
            src = str(r.get("gc_v5_source") or default_source)
            item = dict(r)
            item["smiles"] = smi
            item["metric_key"] = mk
            item["ik14"] = ik14
            item["gc_v5_rank_score"] = sc
            item["gc_v5_source"] = src
            item["in_gc_v4"] = bool(r.get("in_gc_v4", default_source == "gc_v4"))
            item["in_local_move"] = bool(r.get("in_local_move", default_source != "gc_v4"))

            prev = merged_by_mk.get(mk)
            if prev is None:
                merged_by_mk[mk] = item
            else:
                prev_sc = float(prev["gc_v5_rank_score"])
                if sc > prev_sc:
                    item["in_gc_v4"] = bool(prev["in_gc_v4"] or item["in_gc_v4"])
                    item["in_local_move"] = bool(prev["in_local_move"] or item["in_local_move"])
                    merged_by_mk[mk] = item
                else:
                    prev["in_gc_v4"] = bool(prev["in_gc_v4"] or item["in_gc_v4"])
                    prev["in_local_move"] = bool(prev["in_local_move"] or item["in_local_move"])

    _ingest(gc_v4_rows, "gc_v4")
    _ingest(local_move_rows, "gc_v5_local")

    ranked = sorted(
        merged_by_mk.values(),
        key=lambda x: (-float(x["gc_v5_rank_score"]), str(x["metric_key"])),
    )
    if len(ranked) <= k_cap:
        return ranked

    # Optional GC v4 diversity reserve (disabled by default: 0 -> pure Forward-v6b order)
    reserve = min(int(use_cfg.min_gc_v4_reserve_slots), k_cap)
    if reserve <= 0:
        return ranked[:k_cap]

    top = ranked[:k_cap]
    n_gcv4_in_top = sum(1 for x in top if x.get("in_gc_v4"))
    if n_gcv4_in_top >= reserve:
        return top
    need = reserve - n_gcv4_in_top
    extra_gcv4 = [x for x in ranked[k_cap:] if x.get("in_gc_v4")][:need]
    if not extra_gcv4:
        return top
    # Replace lowest-ranked non-GC-v4 tail slots
    keep = list(top)
    replaced = 0
    for idx in range(len(keep) - 1, -1, -1):
        if replaced >= len(extra_gcv4):
            break
        if not keep[idx].get("in_gc_v4"):
            keep[idx] = extra_gcv4[replaced]
            replaced += 1
    keep.sort(key=lambda x: (-float(x["gc_v5_rank_score"]), str(x["metric_key"])))
    return keep[:k_cap]


def verify_exact_formula_and_valence(smiles: str, expected_formula: str) -> bool:
    """Independent RDKit verification that `smiles` is connected, neutral, sanitizable, and matches `expected_formula`."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or len(Chem.GetMolFrags(mol)) != 1:
        return False
    if any(a.GetFormalCharge() != 0 or a.GetNumRadicalElectrons() != 0 for a in mol.GetAtoms()):
        return False
    return str(rdMolDescriptors.CalcMolFormula(mol)) == str(expected_formula)


def config_sha256(cfg: GCV5SearchConfig) -> str:
    payload = str(sorted(cfg.to_dict().items())).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()
