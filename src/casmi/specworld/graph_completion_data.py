"""Zero-RDKit, mmap-backed heavy-atom-bucketed data loader & multi-scale curriculum corrupter
for `GraphCompletionDecoder`.

Reads the prepared V4+H2-clean CSR graph store + memory-mapped `library_open_v2/spectra_store`
and `DistillStore` (`COCONUT+LOTUS` timsTOF NPs), builds permutation-aligned multi-scale
corrupted partial graphs (local substituent deletion, missing ring / half-core removal,
intermediate frontier states, and 100% empty-start de-novo assembly), and packs static-shape
heavy-atom buckets (`<=20`, `21-35`, `36-50`, `51-72`, `73-96`) for zero-recompile `torch.compile`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from casmi.chem import ELEMENTS
from casmi.distill.store import CHANNEL_ADDUCT, CHANNEL_CE, PROTON_MASS, DistillStore
from casmi.spectra import SpectrumStore
from casmi.specworld.bond_frontier import (
    _H_MASS,
    _MASS_BY_Z,
    CERTIFIED_VALENCE_TABLE,
    ORGANIC_MAX_VALENCE_TABLE,
    compute_observed_partial_features,
)
from casmi.specworld.discrete_generator import MASK_CHARGE, encode_adduct_id

# Heavy-atom buckets: (min_atoms, max_atoms, pad_N, default_batch_size)
ATOM_BUCKETS: tuple[tuple[int, int, int, int], ...] = (
    (2, 20, 20, 64),
    (21, 35, 36, 48),
    (36, 50, 52, 32),
    (51, 72, 72, 16),
    (73, 96, 96, 8),
)

_ADDUCT_STR_CACHE: dict[int, int] = {}


def _build_store_adduct_lut(sp_store: SpectrumStore) -> np.ndarray:
    """Precompute `store.adduct_id -> compact bucket 0..11` lookup table (zero string work in hot path!)."""
    adducts = list(sp_store.adducts.names)
    lut = np.full(max(len(adducts), 1) + 1, 10, dtype=np.int64)
    for i, name in enumerate(adducts):
        pol = -1 if str(name).endswith("-") else 1
        lut[i] = encode_adduct_id(str(name), pol)
    return lut


def _build_store_pol_lut(sp_store: SpectrumStore) -> np.ndarray:
    """Precompute `store.adduct_id -> polarity (1=pos, 2=neg)` lookup table."""
    adducts = list(sp_store.adducts.names)
    lut = np.ones(max(len(adducts), 1) + 1, dtype=np.int64)
    for i, name in enumerate(adducts):
        lut[i] = 2 if str(name).endswith("-") else 1
    return lut


def pack_scans_for_completion(
    scans: list[tuple[np.ndarray, np.ndarray, float, int, float, float, int]],
    *,
    max_peaks: int = 128,
) -> dict[str, np.ndarray]:
    """Pack a query's multi-scan MS/MS bag into fixed `(max_peaks,)` arrays.

    Each element of `scans` is `(mz, inten, precursor_mz, adduct_id, ce_norm, has_ce, pol_12)`
    where `pol_12` is `1` for positive and `2` for negative.
    Allocates peak slots fairly across scans (preserving scan-level adduct/CE/polarity metadata!).
    """
    p_mz = np.zeros(max_peaks, dtype=np.float32)
    p_nl = np.zeros(max_peaks, dtype=np.float32)
    p_int = np.zeros(max_peaks, dtype=np.float32)
    p_add = np.zeros(max_peaks, dtype=np.int64)
    p_ce = np.zeros(max_peaks, dtype=np.float32)
    p_hce = np.zeros(max_peaks, dtype=np.float32)
    p_pol = np.zeros(max_peaks, dtype=np.int64)
    p_mask = np.zeros(max_peaks, dtype=np.bool_)

    valid_scans: list[tuple[np.ndarray, np.ndarray, float, int, float, float, int]] = []
    for mz, inten, pmz, aid, ce_n, hce, pol in scans:
        if len(mz) == 0 or len(inten) == 0 or pmz <= 0.0:
            continue
        mx = float(np.max(inten))
        if mx <= 0.0:
            continue
        rel = (inten.astype(np.float32, copy=False) / mx)
        keep = (mz >= 30.0) & (rel >= 0.002)
        if not np.any(keep):
            continue
        valid_scans.append((mz[keep].astype(np.float32, copy=False), rel[keep], pmz, aid, ce_n, hce, pol))

    if not valid_scans:
        return {
            "peak_mz": p_mz,
            "peak_nl": p_nl,
            "peak_int": p_int,
            "peak_adduct": p_add,
            "peak_ce": p_ce,
            "peak_has_ce": p_hce,
            "peak_pol": p_pol,
            "peak_mask": p_mask,
        }

    n_sc = len(valid_scans)
    per_sc = max(1, max_peaks // n_sc)
    pos = 0
    for si, (mz, rel, pmz, aid, ce_n, hce, pol) in enumerate(valid_scans):
        cap = (max_peaks - pos) if si == n_sc - 1 else min(per_sc, max_peaks - pos)
        if cap <= 0:
            break
        if len(mz) > cap:
            top = np.argpartition(rel, -cap)[-cap:]
            top = top[np.argsort(-rel[top])]
            mz_k = mz[top]
            rel_k = rel[top]
        else:
            order = np.argsort(-rel)
            mz_k = mz[order]
            rel_k = rel[order]
        k = len(mz_k)
        p_mz[pos : pos + k] = mz_k
        p_nl[pos : pos + k] = np.clip(pmz - mz_k, -2.0, 2500.0)
        p_int[pos : pos + k] = np.clip(rel_k, 0.0, 1.0)
        p_add[pos : pos + k] = aid
        p_ce[pos : pos + k] = ce_n
        p_hce[pos : pos + k] = hce
        p_pol[pos : pos + k] = pol
        p_mask[pos : pos + k] = True
        pos += k

    return {
        "peak_mz": p_mz,
        "peak_nl": p_nl,
        "peak_int": p_int,
        "peak_adduct": p_add,
        "peak_ce": p_ce,
        "peak_has_ce": p_hce,
        "peak_pol": p_pol,
        "peak_mask": p_mask,
    }


def _bfs_connected_subset(n: int, adj: list[list[int]], target_m: int, start: int, rng: np.random.Generator) -> list[int]:
    """Sample a connected BFS subgraph of size `target_m` starting at `start`."""
    visited = [start]
    seen = {start}
    idx = 0
    while idx < len(visited) and len(visited) < target_m:
        u = visited[idx]
        idx += 1
        nbs = adj[u]
        if len(nbs) > 1:
            order = rng.permutation(len(nbs))
            for oi in order:
                v = nbs[int(oi)]
                if v not in seen:
                    seen.add(v)
                    visited.append(v)
                    if len(visited) >= target_m:
                        break
        elif len(nbs) == 1:
            v = nbs[0]
            if v not in seen:
                seen.add(v)
                visited.append(v)
    return visited


def _largest_connected_subset(adj: list[list[int]], keep_set: set[int]) -> list[int]:
    """Return sorted atom indices of the largest connected component induced by `keep_set`."""
    visited_all: set[int] = set()
    best: list[int] = []
    for s in keep_set:
        if s in visited_all:
            continue
        comp = [s]
        visited_all.add(s)
        head = 0
        while head < len(comp):
            u = comp[head]
            head += 1
            for v in adj[u]:
                if v in keep_set and v not in visited_all:
                    visited_all.add(v)
                    comp.append(v)
        if len(comp) > len(best):
            best = comp
    best.sort()
    return best


def _delete_one_ring_core(
    n: int,
    adj: list[list[int]],
    atom_ring: np.ndarray,
    rng: np.random.Generator,
) -> list[int] | None:
    """Delete one whole ring (preferring peripheral rings) + any disconnected pendant branches."""
    ring_atoms = np.flatnonzero(atom_ring > 0)
    if len(ring_atoms) < 3 or n < 6:
        return None
    # Prefer starting on a peripheral ring atom (ring degree == 2) so we delete an outer ring cleanly
    periph = [int(i) for i in ring_atoms.tolist() if sum(1 for nb in adj[int(i)] if atom_ring[nb] > 0) <= 2]
    start = int(periph[int(rng.integers(len(periph)))]) if periph else int(ring_atoms[int(rng.integers(len(ring_atoms)))])
    # Collect 4..6 contiguous ring atoms around `start`
    max_del = int(rng.integers(4, 7))
    del_ring = [start]
    del_set = {start}
    head = 0
    while head < len(del_ring) and len(del_ring) < max_del:
        u = del_ring[head]
        head += 1
        nbs = [nb for nb in adj[u] if atom_ring[nb] > 0 and nb not in del_set]
        # Prefer non-fusion ring neighbors first so we don't chew into an adjacent fused ring
        nbs.sort(key=lambda nb: sum(1 for k in adj[nb] if atom_ring[k] > 0))
        for nb in nbs:
            if nb not in del_set:
                del_set.add(nb)
                del_ring.append(nb)
                if len(del_ring) >= max_del:
                    break
    keep_set = {i for i in range(n) if i not in del_set}
    if len(keep_set) < 2:
        return None
    kept = _largest_connected_subset(adj, keep_set)
    if len(kept) < 2 or len(kept) >= n:
        return None
    return kept


def _bfs_distances_from_set(n: int, adj: list[list[int]], seeds: list[int]) -> np.ndarray:
    """Shortest-path distance in the target graph from `seeds` (for canonical frontier-first ordering)."""
    dist = np.full(n, n + 1, dtype=np.int32)
    q: list[int] = []
    for s in seeds:
        dist[s] = 0
        q.append(s)
    head = 0
    while head < len(q):
        u = q[head]
        head += 1
        du = int(dist[u]) + 1
        for v in adj[u]:
            if du < int(dist[v]):
                dist[v] = du
                q.append(v)
    return dist


def corrupt_and_align_graph(
    atom_z: np.ndarray,
    atom_q: np.ndarray,
    atom_h: np.ndarray,
    atom_v: np.ndarray,
    atom_ring: np.ndarray,
    uv: np.ndarray,
    b_order: np.ndarray,
    b_flags: np.ndarray,
    rng: np.random.Generator,
    *,
    force_mode: str | None = None,
    allow_perturb: bool = True,
) -> dict[str, np.ndarray]:
    """Multi-scale serving-matched curriculum corruption with ZERO target-valence leak.

    Modes:
      - `local` (20%): 1-2 substituent deletions (preserve 75-95% connected core as donor `0..m-1`),
      - `ring_del` (20%): whole outer-ring + pendant-branch deletion (matches serving ring-pruned cores!),
      - `ring_half` (20%): missing half-core removal (preserve 30-70% connected core as donor `0..m-1`),
      - `frontier` (20%): connected BFS frontier (10-85% bonds revealed on element-sorted slots),
      - `empty` (20%): 100% masked de-novo assembly on element-sorted slots (`0..n-1` sorted by Z).

    All observed inputs (`cur_rem`, `cur_max_rem`, `cur_charges`, `comp_mass`, `progress`) are
    computed STRICTLY via `compute_observed_partial_features` from `(elements_z, cur_bonds,
    donor_atom_mask, donor_charges, h_target)` with ZERO dependence on target valence/charges/bonds!
    """
    n = len(atom_z)
    if force_mode is None:
        u_mode = float(rng.random())
        if u_mode < 0.20:
            mode = "local"
        elif u_mode < 0.40:
            mode = "ring_del"
        elif u_mode < 0.60:
            mode = "ring_half"
        elif u_mode < 0.80:
            mode = "frontier"
        else:
            mode = "empty"
    else:
        mode = force_mode

    adj: list[list[int]] = [[] for _ in range(n)]
    for u, v in uv.tolist():
        adj[u].append(v)
        adj[v].append(u)

    donor_atom_mask = np.zeros(n, dtype=np.bool_)
    donor_pair_state = np.zeros((n, n), dtype=np.int8)
    cur_bonds = np.zeros((n, n), dtype=np.int8)

    if mode in ("local", "ring_del", "ring_half") and n >= 4:
        kept: list[int] | None = None
        if mode == "ring_del":
            kept = _delete_one_ring_core(n, adj, atom_ring, rng)
        if kept is None:
            frac = float(rng.uniform(0.75, 0.95)) if mode == "local" else float(rng.uniform(0.30, 0.70))
            target_m = max(2, min(n - 1, int(round(n * frac))))
            ring_atoms = np.flatnonzero(atom_ring > 0)
            if len(ring_atoms) > 0 and rng.random() < 0.75:
                start = int(ring_atoms[int(rng.integers(len(ring_atoms)))])
            else:
                start = int(rng.integers(n))
            kept = _bfs_connected_subset(n, adj, target_m, start, rng)
            kept.sort()
        kept_set = set(kept)
        # Canonical frontier-first ordering within each residual element block
        bfs_d = _bfs_distances_from_set(n, adj, kept)
        rest = [i for i in range(n) if i not in kept_set]
        rest.sort(key=lambda i: (int(atom_z[i]), int(bfs_d[i]), i))
        perm = np.asarray(kept + rest, dtype=np.int64)
        m = len(kept)
        donor_atom_mask[:m] = True
    else:
        perm = np.argsort(atom_z.astype(np.int32) * 1024 + np.arange(n, dtype=np.int32), kind="stable")
        m = 0

    inv_perm = np.empty(n, dtype=np.int64)
    inv_perm[perm] = np.arange(n, dtype=np.int64)

    ez = atom_z[perm].astype(np.int64)
    aq_signed = atom_q[perm].astype(np.int8)
    tq = (aq_signed.astype(np.int64) + 2).clip(0, 4)
    th = atom_h[perm].astype(np.int64).clip(0, 4)
    tv = atom_v[perm].astype(np.int64).clip(0, 6)

    tb = np.zeros((n, n), dtype=np.int8)
    ta = np.zeros((n, n), dtype=np.bool_)
    if len(uv) > 0:
        pu = inv_perm[uv[:, 0]]
        pv = inv_perm[uv[:, 1]]
        tb[pu, pv] = b_order
        tb[pv, pu] = b_order
        is_ar = (b_flags & 1) != 0
        ta[pu, pv] = is_ar
        ta[pv, pu] = is_ar

    if m > 0:
        cur_bonds[:m, :m] = tb[:m, :m]
        for i in range(m):
            for j in range(i + 1, m):
                code = 1 if cur_bonds[i, j] > 0 else 2
                donor_pair_state[i, j] = donor_pair_state[j, i] = code
        # With 30% chance, also reveal a connected frontier step beyond the donor (mid-decoding alignment!)
        if rng.random() < 0.30 and len(uv) > 0:
            # Grow connected edges outward from the donor core
            frontier_nodes = set(range(m))
            cand_edges = [(int(u), int(v)) for u, v in zip(pu.tolist(), pv.tolist(), strict=True) if u >= m or v >= m]
            if cand_edges:
                k_extra = int(rng.integers(1, max(2, int(len(cand_edges) * 0.7) + 1)))
                added_e = 0
                rng.shuffle(cand_edges)
                for _pass in range(3):
                    for u, v in cand_edges:
                        if cur_bonds[u, v] > 0:
                            continue
                        if u in frontier_nodes or v in frontier_nodes:
                            cur_bonds[u, v] = cur_bonds[v, u] = tb[u, v]
                            frontier_nodes.add(u)
                            frontier_nodes.add(v)
                            added_e += 1
                            if added_e >= k_extra:
                                break
                    if added_e >= k_extra:
                        break
    elif mode == "frontier" and len(uv) > 0:
        # Grow a CONNECTED BFS frontier of 10-85% of edges on element-sorted slots (matches serving!)
        keep_frac = float(rng.uniform(0.10, 0.85))
        n_edges = len(uv)
        k_keep = max(1, min(n_edges - 1, int(round(n_edges * keep_frac))))
        p_adj: list[list[int]] = [[] for _ in range(n)]
        for u, v in zip(pu.tolist(), pv.tolist(), strict=True):
            p_adj[u].append(v)
            p_adj[v].append(u)
        start = int(rng.integers(n))
        vis = [start]
        seen_v = {start}
        head = 0
        revealed = 0
        while head < len(vis) and revealed < k_keep:
            u = vis[head]
            head += 1
            nbs = p_adj[u]
            if len(nbs) > 1:
                order = rng.permutation(len(nbs))
                iter_nbs = [nbs[int(oi)] for oi in order]
            else:
                iter_nbs = nbs
            for v in iter_nbs:
                if cur_bonds[u, v] == 0:
                    cur_bonds[u, v] = cur_bonds[v, u] = tb[u, v]
                    revealed += 1
                if v not in seen_v:
                    seen_v.add(v)
                    vis.append(v)
                if revealed >= k_keep:
                    break

    # Optional imperfect-prefix perturbation (15% of non-empty training samples) to match serving errors
    if allow_perturb and mode != "empty" and n >= 5 and rng.random() < 0.15:
        cur_deg_tmp = cur_bonds.sum(axis=1).astype(np.int16)
        active_nodes = [i for i in range(n) if cur_deg_tmp[i] > 0]
        if len(active_nodes) >= 2:
            # Try adding 1 spurious single bond or bumping 1 bond order without exceeding standard valence
            for _attempt in range(6):
                u = int(active_nodes[int(rng.integers(len(active_nodes)))])
                v = int(active_nodes[int(rng.integers(len(active_nodes)))])
                if u == v or cur_bonds[u, v] >= 3 or (donor_atom_mask[u] and donor_atom_mask[v]):
                    continue
                qu = int(aq_signed[u]) if donor_atom_mask[u] else 0
                qv = int(aq_signed[v]) if donor_atom_mask[v] else 0
                vu = int(ORGANIC_MAX_VALENCE_TABLE[int(ez[u]), qu + 2])
                vv = int(ORGANIC_MAX_VALENCE_TABLE[int(ez[v]), qv + 2])
                if cur_deg_tmp[u] + 1 <= vu and cur_deg_tmp[v] + 1 <= vv:
                    cur_bonds[u, v] += 1
                    cur_bonds[v, u] += 1
                    break

    # STRICT ZERO-LEAK OBSERVED FEATURES: identical kernel used at training AND serving!
    donor_charges_obs = np.where(donor_atom_mask, aq_signed, 0).astype(np.int8)
    h_tot_int = int(atom_h.sum())
    obs_rem, max_rem, comp_mass, progress, obs_q_enc, _ = compute_observed_partial_features(
        ez.astype(np.int16),
        cur_bonds,
        donor_atom_mask,
        donor_charges_obs,
        h_tot_int,
        CERTIFIED_VALENCE_TABLE,
        ORGANIC_MAX_VALENCE_TABLE,
        _MASS_BY_Z,
        _H_MASS,
    )

    return {
        "elements_z": ez,
        "cur_bonds": cur_bonds.astype(np.int64),
        "cur_charges": obs_q_enc.astype(np.int64),
        "cur_rem": obs_rem.astype(np.int64),
        "cur_max_rem": max_rem.astype(np.int64),
        "donor_atom_mask": donor_atom_mask,
        "donor_pair_state": donor_pair_state.astype(np.int64),
        "comp_mass": comp_mass,
        "progress": progress,
        "target_bonds": tb.astype(np.int64),
        "target_arom": ta,
        "target_charges": tq,
        "target_h": th,
        "target_valence": tv,
    }


@dataclass
class PreparedGraphStore:
    """Memory-mapped reader for `prep_graph_completion_data.py` output + spectra & Morgan2 stores."""

    prep_dir: Path
    lib_spectra_dir: Path
    distill_dir: Path | None = None
    fp_path: Path | None = None

    def __post_init__(self) -> None:
        d = Path(self.prep_dir)
        self.atom_off = np.load(d / "mol_atom_off.npy", mmap_mode="r")
        self.atom_z = np.load(d / "mol_atom_z.npy", mmap_mode="r")
        self.atom_q = np.load(d / "mol_atom_q.npy", mmap_mode="r")
        self.atom_h = np.load(d / "mol_atom_h.npy", mmap_mode="r")
        self.atom_v = np.load(d / "mol_atom_v.npy", mmap_mode="r")
        self.atom_ring = np.load(d / "mol_atom_ring.npy", mmap_mode="r")
        self.bond_off = np.load(d / "mol_bond_off.npy", mmap_mode="r")
        self.bond_uv = np.load(d / "mol_bond_uv.npy", mmap_mode="r")
        self.bond_order = np.load(d / "mol_bond_order.npy", mmap_mode="r")
        self.bond_flags = np.load(d / "mol_bond_flags.npy", mmap_mode="r")
        self.formula = np.load(d / "mol_formula.npy", mmap_mode="r")
        self.mass = np.load(d / "mol_mass.npy", mmap_mode="r")
        self.n_heavy = np.load(d / "mol_n_heavy.npy", mmap_mode="r")
        self.source = np.load(d / "mol_source.npy", mmap_mode="r")
        self.is_np = np.load(d / "mol_is_np.npy", mmap_mode="r")
        self.split = np.load(d / "mol_split.npy", mmap_mode="r")
        self.real_idx = np.load(d / "mol_real_idx.npy", mmap_mode="r")
        self.dist_idx = np.load(d / "mol_dist_idx.npy", mmap_mode="r")
        self.real_scan_off = np.load(d / "real_scan_off.npy", mmap_mode="r")
        self.real_scan_lib_row = np.load(d / "real_scan_lib_row.npy", mmap_mode="r")
        self.morgan_fp = (
            np.load(self.fp_path, mmap_mode="r")
            if (self.fp_path is not None and Path(self.fp_path).is_file())
            else None
        )
        if self.morgan_fp is not None and len(self.morgan_fp) != len(self.n_heavy):
            raise ValueError(
                f"Morgan2 sidecar rows ({len(self.morgan_fp)}) != prep molecules ({len(self.n_heavy)})"
            )

        self.sp_store = SpectrumStore(self.lib_spectra_dir)
        self.adduct_lut = _build_store_adduct_lut(self.sp_store)
        self.pol_lut = _build_store_pol_lut(self.sp_store)
        self.distill = DistillStore(self.distill_dir, load_meta=False) if self.distill_dir is not None else None

    def sample_spectrum_for_mol(
        self,
        mol_idx: int,
        rng: np.random.Generator,
        *,
        max_peaks: int = 128,
        deterministic: bool = False,
    ) -> dict[str, np.ndarray]:
        src = int(self.source[mol_idx])
        scans: list[tuple[np.ndarray, np.ndarray, float, int, float, float, int]] = []
        if src == 0:
            ridx = int(self.real_idx[mol_idx])
            s0, s1 = int(self.real_scan_off[ridx]), int(self.real_scan_off[ridx + 1])
            avail = np.asarray(self.real_scan_lib_row[s0:s1], dtype=np.int64)
            if len(avail) > 0:
                if deterministic:
                    picked = avail[: min(3, len(avail))]
                else:
                    k = int(rng.integers(1, min(4, len(avail) + 1)))
                    picked = rng.choice(avail, size=k, replace=False) if len(avail) > k else avail
                for lr in picked.tolist():
                    mz, inten = self.sp_store.peaks(lr)
                    pmz = float(self.sp_store.precursor_mz[lr])
                    aid_raw = int(self.sp_store.adduct_id[lr])
                    aid = int(self.adduct_lut[aid_raw]) if 0 <= aid_raw < len(self.adduct_lut) else 10
                    pol = int(self.pol_lut[aid_raw]) if 0 <= aid_raw < len(self.pol_lut) else 1
                    ce_row = self.sp_store.ce[lr]
                    ce_pos = ce_row[np.isfinite(ce_row) & (ce_row > 0)]
                    if len(ce_pos) > 0 and (deterministic or rng.random() > 0.15):
                        ce_n = float(np.mean(ce_pos)) / 100.0
                        hce = 1.0
                    else:
                        ce_n = 0.0
                        hce = 0.0
                    scans.append((mz, inten, pmz, aid, ce_n, hce, pol))
        elif self.distill is not None:
            didx = int(self.dist_idx[mol_idx])
            mass = float(self.mass[mol_idx])
            # Pick 1..3 channels (matching multi-CE timsTOF query bags!)
            if deterministic:
                chs = [0, 1, 2]
            else:
                mode_p = float(rng.random())
                if mode_p < 0.55:
                    # Positive-only 1..3 CEs
                    k = int(rng.integers(1, 4))
                    chs = rng.choice([0, 1, 2], size=k, replace=False).tolist()
                elif mode_p < 0.80:
                    # Dual polarity
                    chs = [int(rng.integers(0, 3)), int(rng.integers(3, 6))]
                    if rng.random() < 0.5:
                        chs.append(int(rng.integers(0, 3)))
                else:
                    # Negative-only 1..2 CEs
                    k = int(rng.integers(1, 3))
                    chs = rng.choice([3, 4, 5], size=k, replace=False).tolist()
            for ch in chs:
                mz, pr = self.distill.spectrum(didx, ch)
                if len(mz) == 0:
                    continue
                if not deterministic:
                    # Realistic timsTOF mass jitter (+-2 mDa) & intensity jitter (+-15%)
                    mz = mz + rng.normal(0.0, 0.002, size=len(mz)).astype(np.float32)
                    pr = pr * np.exp(rng.normal(0.0, 0.15, size=len(pr))).astype(np.float32)
                adduct = CHANNEL_ADDUCT[ch]
                pol = 1 if adduct == "[M+H]+" else 2
                pmz = mass + (PROTON_MASS if pol == 1 else -PROTON_MASS)
                aid = 0 if pol == 1 else 1
                if deterministic or rng.random() > 0.20:
                    ce_n = float(CHANNEL_CE[ch]) / 100.0
                    hce = 1.0
                else:
                    ce_n = 0.0
                    hce = 0.0
                scans.append((mz, pr, pmz, aid, ce_n, hce, pol))
        return pack_scans_for_completion(scans, max_peaks=max_peaks)

    def build_bucket_batch(
        self,
        mol_indices: np.ndarray,
        pad_n: int,
        rng: np.random.Generator,
        *,
        max_peaks: int = 128,
        deterministic: bool = False,
        force_mode: str | None = None,
    ) -> dict[str, torch.Tensor]:
        """Materialize one static-shape `(B, pad_n, max_peaks)` batch dict (zero RDKit!)."""
        b = len(mol_indices)
        el = np.zeros((b, pad_n), dtype=np.int64)
        cb = np.zeros((b, pad_n, pad_n), dtype=np.int64)
        cq = np.full((b, pad_n), MASK_CHARGE, dtype=np.int64)
        cr = np.full((b, pad_n), 7, dtype=np.int64)
        cmr = np.full((b, pad_n), 7, dtype=np.int64)
        dm = np.zeros((b, pad_n), dtype=np.bool_)
        dp = np.zeros((b, pad_n, pad_n), dtype=np.int64)
        cm = np.zeros((b, pad_n), dtype=np.float32)
        prog = np.zeros((b, 4), dtype=np.float32)

        tb = np.zeros((b, pad_n, pad_n), dtype=np.int64)
        ta = np.zeros((b, pad_n, pad_n), dtype=np.bool_)
        tq = np.full((b, pad_n), 2, dtype=np.int64)
        th = np.zeros((b, pad_n), dtype=np.int64)
        tv = np.zeros((b, pad_n), dtype=np.int64)

        pmz = np.zeros((b, max_peaks), dtype=np.float32)
        pnl = np.zeros((b, max_peaks), dtype=np.float32)
        pint = np.zeros((b, max_peaks), dtype=np.float32)
        padd = np.zeros((b, max_peaks), dtype=np.int64)
        pce = np.zeros((b, max_peaks), dtype=np.float32)
        phce = np.zeros((b, max_peaks), dtype=np.float32)
        ppol = np.zeros((b, max_peaks), dtype=np.int64)
        pmask = np.zeros((b, max_peaks), dtype=np.bool_)
        pmass = np.zeros((b,), dtype=np.float32)
        fvec = np.zeros((b, len(ELEMENTS)), dtype=np.float32)

        for i, m in enumerate(mol_indices.tolist()):
            a0, a1 = int(self.atom_off[m]), int(self.atom_off[m + 1])
            b0, b1 = int(self.bond_off[m]), int(self.bond_off[m + 1])
            na = a1 - a0
            g = corrupt_and_align_graph(
                np.asarray(self.atom_z[a0:a1]),
                np.asarray(self.atom_q[a0:a1]),
                np.asarray(self.atom_h[a0:a1]),
                np.asarray(self.atom_v[a0:a1]),
                np.asarray(self.atom_ring[a0:a1]),
                np.asarray(self.bond_uv[b0:b1]),
                np.asarray(self.bond_order[b0:b1]),
                np.asarray(self.bond_flags[b0:b1]),
                rng,
                force_mode=force_mode,
                allow_perturb=not deterministic,
            )
            el[i, :na] = g["elements_z"]
            cb[i, :na, :na] = g["cur_bonds"]
            cq[i, :na] = g["cur_charges"]
            cr[i, :na] = g["cur_rem"]
            cmr[i, :na] = g["cur_max_rem"]
            dm[i, :na] = g["donor_atom_mask"]
            dp[i, :na, :na] = g["donor_pair_state"]
            cm[i, :na] = g["comp_mass"]
            prog[i] = g["progress"]
            tb[i, :na, :na] = g["target_bonds"]
            ta[i, :na, :na] = g["target_arom"]
            tq[i, :na] = g["target_charges"]
            th[i, :na] = g["target_h"]
            tv[i, :na] = g["target_valence"]

            sp = self.sample_spectrum_for_mol(m, rng, max_peaks=max_peaks, deterministic=deterministic)
            pmz[i] = sp["peak_mz"]
            pnl[i] = sp["peak_nl"]
            pint[i] = sp["peak_int"]
            padd[i] = sp["peak_adduct"]
            pce[i] = sp["peak_ce"]
            phce[i] = sp["peak_has_ce"]
            ppol[i] = sp["peak_pol"]
            pmask[i] = sp["peak_mask"]
            pmass[i] = float(self.mass[m])
            fvec[i] = np.asarray(self.formula[m], dtype=np.float32)

        if self.morgan_fp is not None:
            packed = np.asarray(self.morgan_fp[mol_indices], dtype=np.uint8)
            tfp = np.unpackbits(packed, axis=-1).astype(np.float32)
            has_fp = np.ones((b,), dtype=np.bool_)
        else:
            tfp = np.zeros((b, 2048), dtype=np.float32)
            has_fp = np.zeros((b,), dtype=np.bool_)

        return {
            "elements_z": torch.from_numpy(el),
            "cur_bonds": torch.from_numpy(cb),
            "cur_charges": torch.from_numpy(cq),
            "cur_rem": torch.from_numpy(cr),
            "cur_max_rem": torch.from_numpy(cmr),
            "donor_atom_mask": torch.from_numpy(dm),
            "donor_pair_state": torch.from_numpy(dp),
            "comp_mass": torch.from_numpy(cm),
            "progress": torch.from_numpy(prog),
            "peak_mz": torch.from_numpy(pmz),
            "peak_nl": torch.from_numpy(pnl),
            "peak_int": torch.from_numpy(pint),
            "peak_adduct": torch.from_numpy(padd),
            "peak_ce": torch.from_numpy(pce),
            "peak_has_ce": torch.from_numpy(phce),
            "peak_pol": torch.from_numpy(ppol),
            "peak_mask": torch.from_numpy(pmask),
            "precursor_mass": torch.from_numpy(pmass),
            "formula_vec": torch.from_numpy(fvec),
            "target_bonds": torch.from_numpy(tb),
            "target_arom": torch.from_numpy(ta),
            "target_charges": torch.from_numpy(tq),
            "target_h": torch.from_numpy(th),
            "target_valence": torch.from_numpy(tv),
            "target_fp": torch.from_numpy(tfp),
            "has_fp": torch.from_numpy(has_fp),
        }


class BucketedCompletionStream:
    """Weighted heavy-atom-bucketed batch sampler (supports `real_only` and `real_distill` arms).

    Upweights natural products (`is_np`) and medium/heavy NPs so the decoder never floods on
    small synthetic `e180` compounds (learned from `IsoRefine v2`!).
    """

    def __init__(
        self,
        store: PreparedGraphStore,
        *,
        include_distill: bool = False,
        real_np_boost: float = 4.0,
        distill_share: float = 0.55,
        batch_sizes: tuple[int, ...] | None = None,
        seed: int = 20261204,
    ) -> None:
        self.store = store
        self.include_distill = include_distill
        self.rng = np.random.default_rng(seed)

        sp = np.asarray(store.split)
        src = np.asarray(store.source)
        nh = np.asarray(store.n_heavy)
        is_np = np.asarray(store.is_np)

        self.buckets: list[dict[str, Any]] = []
        bucket_weights: list[float] = []
        # Target bucket sampling probabilities emphasizing medium & heavy NPs (`b1..b3`) while covering `b0` and `b4`!
        target_b_probs = (0.18, 0.34, 0.28, 0.16, 0.04)

        for bi, (lo, hi, pad_n, def_bs) in enumerate(ATOM_BUCKETS):
            bs = batch_sizes[bi] if batch_sizes is not None else def_bs
            mask_real = (sp == 0) & (src == 0) & (nh >= lo) & (nh <= hi)
            idx_real = np.flatnonzero(mask_real)
            w_real = np.where(is_np[idx_real], real_np_boost, 1.0).astype(np.float64)
            if w_real.sum() > 0:
                w_real /= w_real.sum()

            idx_dist = np.empty(0, dtype=np.int64)
            if include_distill and store.distill is not None:
                mask_dist = (sp == 0) & (src == 1) & (nh >= lo) & (nh <= hi)
                idx_dist = np.flatnonzero(mask_dist)

            if len(idx_real) == 0 and len(idx_dist) == 0:
                continue
            self.buckets.append(
                {
                    "id": bi,
                    "pad_n": pad_n,
                    "batch_size": bs,
                    "idx_real": idx_real,
                    "p_real": w_real,
                    "idx_dist": idx_dist,
                    "dist_share": distill_share if len(idx_dist) > 0 and len(idx_real) > 0 else (1.0 if len(idx_real) == 0 else 0.0),
                }
            )
            bucket_weights.append(target_b_probs[bi])

        bw = np.asarray(bucket_weights, dtype=np.float64)
        self.bucket_probs = bw / bw.sum()

    def sample_batch(self, bucket_idx: int | None = None, *, max_peaks: int = 128) -> tuple[int, dict[str, torch.Tensor]]:
        bi = int(self.rng.choice(len(self.buckets), p=self.bucket_probs)) if bucket_idx is None else bucket_idx
        binfo = self.buckets[bi]
        bs = int(binfo["batch_size"])
        n_dist = int(round(bs * float(binfo["dist_share"])))
        n_real = bs - n_dist

        picks: list[np.ndarray] = []
        if n_real > 0 and len(binfo["idx_real"]) > 0:
            picks.append(self.rng.choice(binfo["idx_real"], size=n_real, replace=True, p=binfo["p_real"]))
        if n_dist > 0 and len(binfo["idx_dist"]) > 0:
            picks.append(self.rng.choice(binfo["idx_dist"], size=n_dist, replace=True))
        mols = np.concatenate(picks) if len(picks) > 1 else picks[0]
        if len(mols) < bs:
            # Pad to exact static batch size if needed
            extra = self.rng.choice(mols, size=bs - len(mols), replace=True)
            mols = np.concatenate((mols, extra))
        self.rng.shuffle(mols)
        return binfo["id"], self.store.build_bucket_batch(mols, binfo["pad_n"], self.rng, max_peaks=max_peaks)
