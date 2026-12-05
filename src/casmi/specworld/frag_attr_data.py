"""Data packing, WL-2 bond-diff contrast masks, training losses, GC-v4 bond-matrix bridge, and fast FP16 panel
scoring for `FragAttrScorer v1`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from numba import njit

from casmi.chem import ELEMENTS
from casmi.e2s.kpack import PackedSpectra, PackedStore, RaggedShape, first_fit
from casmi.molstore import MAX_K, N_ATOM_FEAT, N_BOND_FEAT
from casmi.spectra import MAX_CE_VALUES
from casmi.specworld.frag_attr_scorer import (
    FragAttrScorer,
    aggregate_bag_scores_and_attribution,
    compute_ce_soft_targets,
)


@njit(cache=True, nogil=True)
def _wl2_bond_hashes(
    atom_feat: np.ndarray,  # (A, 9) int8/uint8
    bonds: np.ndarray,      # (B, 2) int16/int32
    bond_feat: np.ndarray,  # (B, 3) int8/uint8
) -> np.ndarray:
    """Compute 2-hop Weisfeiler-Lehman (WL-2) chemical environment hash for every bond in a molecule.

    Uses strictly `PackedStore` arrays (`atom_feat`, `bonds`, `bond_feat`, ZERO RDKit).
    """
    n_a = len(atom_feat)
    n_b = len(bonds)
    if n_b == 0:
        return np.empty(0, dtype=np.uint64)

    # 1) Initial atom hashes h0
    h0 = np.empty(n_a, dtype=np.uint64)
    for i in range(n_a):
        v = np.uint64(14695981039346656037)
        for c in range(atom_feat.shape[1]):
            v ^= np.uint64(int(atom_feat[i, c]) + 17)
            v *= np.uint64(1099511628211)
        h0[i] = v

    # 2) 1-hop WL update -> h1 (order-invariant neighbor sum+xor)
    nbr_sum = np.zeros(n_a, dtype=np.uint64)
    nbr_xor = np.zeros(n_a, dtype=np.uint64)
    for e in range(n_b):
        u = int(bonds[e, 0])
        v = int(bonds[e, 1])
        bf = np.uint64(int(bond_feat[e, 0]) * 16 + int(bond_feat[e, 1]) * 4 + int(bond_feat[e, 2]) + 1)
        mu = (h0[v] ^ (bf * np.uint64(0x9E3779B97F4A7C15))) * np.uint64(0xBF58476D1CE4E5B9)
        mv = (h0[u] ^ (bf * np.uint64(0x9E3779B97F4A7C15))) * np.uint64(0xBF58476D1CE4E5B9)
        nbr_sum[u] += mu
        nbr_xor[u] ^= mu
        nbr_sum[v] += mv
        nbr_xor[v] ^= mv
    h1 = (h0 * np.uint64(0x94D049BB133111EB)) ^ nbr_sum ^ (nbr_xor >> np.uint64(17))

    # 3) 2-hop WL update -> h2
    nbr_sum2 = np.zeros(n_a, dtype=np.uint64)
    nbr_xor2 = np.zeros(n_a, dtype=np.uint64)
    for e in range(n_b):
        u = int(bonds[e, 0])
        v = int(bonds[e, 1])
        bf = np.uint64(int(bond_feat[e, 0]) * 16 + int(bond_feat[e, 1]) * 4 + int(bond_feat[e, 2]) + 1)
        mu = (h1[v] ^ (bf * np.uint64(0x9E3779B97F4A7C15))) * np.uint64(0xBF58476D1CE4E5B9)
        mv = (h1[u] ^ (bf * np.uint64(0x9E3779B97F4A7C15))) * np.uint64(0xBF58476D1CE4E5B9)
        nbr_sum2[u] += mu
        nbr_xor2[u] ^= mu
        nbr_sum2[v] += mv
        nbr_xor2[v] ^= mv
    h2 = (h1 * np.uint64(0x94D049BB133111EB)) ^ nbr_sum2 ^ (nbr_xor2 >> np.uint64(17))

    # 4) Symmetric edge hash from (min(h2[u], h2[v]), max(h2[u], h2[v]), bond_feat)
    out = np.empty(n_b, dtype=np.uint64)
    for e in range(n_b):
        u = int(bonds[e, 0])
        v = int(bonds[e, 1])
        hu = h2[u]
        hv = h2[v]
        lo = hu if hu < hv else hv
        hi = hv if hu < hv else hu
        bf = np.uint64(int(bond_feat[e, 0]) * 16 + int(bond_feat[e, 1]) * 4 + int(bond_feat[e, 2]) + 1)
        out[e] = (lo * np.uint64(0x9E3779B97F4A7C15)) ^ (hi * np.uint64(0xBF58476D1CE4E5B9)) ^ (bf * np.uint64(0x94D049BB133111EB))
    return out


@njit(cache=True, nogil=True)
def compute_wl2_bond_diff_masks(
    af_a: np.ndarray,
    bnd_a: np.ndarray,
    bf_a: np.ndarray,
    af_b: np.ndarray,
    bnd_b: np.ndarray,
    bf_b: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Fast zero-RDKit multiset WL-2 bond difference between isomers `A` and `B`.

    Returns `(diff_a (B_a,) bool, diff_b (B_b,) bool)` where `True` marks bonds whose WL-2
    environment is unique to that isomer (`A \\ B` and `B \\ A`), and `False` marks shared bonds.
    """
    ha = _wl2_bond_hashes(af_a, bnd_a, bf_a)
    hb = _wl2_bond_hashes(af_b, bnd_b, bf_b)
    na, nb = len(ha), len(hb)
    diff_a = np.ones(na, dtype=np.bool_)
    diff_b = np.ones(nb, dtype=np.bool_)
    used_b = np.zeros(nb, dtype=np.bool_)
    for i in range(na):
        h = ha[i]
        for j in range(nb):
            if (not used_b[j]) and hb[j] == h:
                diff_a[i] = False
                diff_b[j] = False
                used_b[j] = True
                break
    return diff_a, diff_b


def compute_bond_ev_matrix(
    bond_ev: torch.Tensor | np.ndarray,
    bonds_uv: torch.Tensor | np.ndarray,
    n_atoms: int,
) -> np.ndarray:
    """Convert per-bond signed attribution `bond_ev (B,)` into a symmetric `(n_atoms, n_atoms)` float32 matrix
    directly compatible with `GC v4 BondFrontierState.break_bond(u, v)` (`< 0` = contradicted wrong bond).
    """
    ev = bond_ev.detach().cpu().numpy() if isinstance(bond_ev, torch.Tensor) else np.asarray(bond_ev, dtype=np.float32)
    uv = bonds_uv.detach().cpu().numpy() if isinstance(bonds_uv, torch.Tensor) else np.asarray(bonds_uv, dtype=np.int64)
    mat = np.zeros((n_atoms, n_atoms), dtype=np.float32)
    for b in range(min(len(ev), len(uv))):
        u, v = int(uv[b, 0]), int(uv[b, 1])
        if 0 <= u < n_atoms and 0 <= v < n_atoms and u != v:
            val = float(ev[b])
            mat[u, v] = val
            mat[v, u] = val
    return mat


def pack_ragged_multisource(
    mol_refs: list[tuple[PackedStore, int]],
    spec_refs: list[tuple[PackedSpectra, int] | None],
    i_mol: np.ndarray,
    i_spec: np.ndarray,
    *,
    row_len: int = 256,
    chunk_len: int = 256,
    hits: int = 8,
    edges_per_peak: int = 8,
    pin: bool = False,
    ce_override: dict[int, np.ndarray] | None = None,
    bucket_shapes: bool = False,
    fixed_shape: RaggedShape | None = None,
    fixed_max_atoms: int | None = None,
    fixed_max_bonds: int | None = None,
) -> tuple[dict[str, torch.Tensor], RaggedShape, int, int, int]:
    """Pack unique molecules (from 1+ `PackedStore`s) and unique spectra (from 1+ `PackedSpectra`s,
    or `None` for an exact empty/null spectrum!) into a `RaggedShape` tensor dict ready for `FragAttrScorer`.

    Returns `(raw_tensors, shape, hits, max_atoms, max_bonds)`.
    Passing `(max_atoms, max_bonds)` directly into `FragAttrScorer.forward(...)` eliminates all `.item()` GPU syncs.
    """
    nm = len(mol_refs)
    ns = len(spec_refs)
    n_inst = len(i_mol)
    assert len(i_spec) == n_inst

    # 1. Read molecule sizes
    na = np.zeros(nm, dtype=np.int64)
    nb = np.zeros(nm, dtype=np.int64)
    nu = np.zeros(nm, dtype=np.int64)
    nf = np.zeros(nm, dtype=np.int64)
    for i, (st, r) in enumerate(mol_refs):
        na[i] = int(st.atom_off[r + 1] - st.atom_off[r])
        nb[i] = int(st.bond_off[r + 1] - st.bond_off[r])
        nu[i] = int(st.formula_off[r + 1] - st.formula_off[r])
        nf[i] = int(st.frag_off[r + 1] - st.frag_off[r])

    max_atoms = int(na.max()) if nm > 0 else 0
    max_bonds = int(nb.max()) if nm > 0 else 0
    row_len_eff = max(row_len, max_atoms + 2)

    # First-fit place molecules into token rows
    max_rows = max(1, nm)
    row, off = first_fit(na + 1, row_len_eff, max_rows)
    if (row < 0).any():
        raise RuntimeError(f"Failed to place molecules into row_len={row_len_eff} (max_atoms={max_atoms})")
    nr = int(row.max()) + 1 if nm > 0 else 1

    # Fragment slots per token row, padded to chunk_len
    order = np.lexsort((off, row))
    row_tot = np.bincount(row, weights=nf, minlength=nr).astype(np.int64)
    row_pad = np.maximum(chunk_len, -(-row_tot // chunk_len) * chunk_len)
    row_base = np.cumsum(row_pad) - row_pad
    cum = np.cumsum(nf[order]) - nf[order]
    first_of_row = np.cumsum(row_tot) - row_tot
    slot0 = np.empty(nm, dtype=np.int64)
    if nm > 0:
        slot0[order] = row_base[row[order]] + cum - first_of_row[row[order]]
    chunks_per_row = row_pad // chunk_len
    n_chunks = int(chunks_per_row.sum())

    # 2. Read spectrum sizes
    npk = np.zeros(ns, dtype=np.int64)
    for j, ref in enumerate(spec_refs):
        if ref is not None:
            sp, sid = ref
            npk[j] = int(sp.off[sid + 1] - sp.off[sid])

    im = np.asarray(i_mol, dtype=np.int64)
    isp = np.asarray(i_spec, dtype=np.int64)

    # Geometric bucketing (<= 25% padding overhead at any scale; bounds CUDA allocator fragmentation!)
    def _bkt(x: int, min_val: int = 16) -> int:
        v = max(1, int(x))
        if not bucket_shapes:
            return v
        if v <= min_val:
            return min_val
        p = 1 << ((v - 1).bit_length() - 1)  # largest power of 2 < v
        step = max(1, p >> 2)                 # 4 buckets per octave (<= 25% padding!)
        return -(-v // step) * step

    req_atoms = max(1, int(na.sum()))
    req_bonds = max(1, int(nb.sum()))
    req_forms = max(1, int(nu.sum()))
    req_frags = max(1, int(nf.sum()))
    req_codes = max(1, int((na * na).sum()))
    req_upeaks = max(1, int(npk.sum()))
    tot_irows = int(nu[im].sum()) if n_inst > 0 else 0
    tot_pairs = int(nf[im].sum()) if n_inst > 0 else 0
    tot_ipeaks = int(npk[isp].sum()) if n_inst > 0 else 0
    req_edges = max(256, int(tot_ipeaks * edges_per_peak))

    use_fixed = (
        fixed_shape is not None
        and nr <= fixed_shape.rows
        and row_len_eff == fixed_shape.row_len
        and n_chunks <= fixed_shape.chunks
        and chunk_len == fixed_shape.chunk_len
        and max(1, nm) <= fixed_shape.mols
        and req_atoms <= fixed_shape.atoms
        and req_bonds <= fixed_shape.bonds
        and req_forms <= fixed_shape.formulas
        and req_frags <= fixed_shape.frags
        and req_codes <= fixed_shape.codes
        and max(1, ns) <= fixed_shape.uspectra
        and req_upeaks <= fixed_shape.upeaks
        and (n_inst + 1) <= fixed_shape.spectra
        and (tot_irows + 1) <= fixed_shape.item_rows
        and (tot_pairs + 1) <= fixed_shape.pairs
        and (tot_ipeaks + 1) <= fixed_shape.peaks
        and req_edges <= fixed_shape.edges
    )

    if use_fixed and fixed_shape is not None:
        shape = fixed_shape
        if fixed_max_atoms is not None and max_atoms <= fixed_max_atoms:
            max_atoms = int(fixed_max_atoms)
        if fixed_max_bonds is not None and max_bonds <= fixed_max_bonds:
            max_bonds = int(fixed_max_bonds)
    else:
        tot_atoms = _bkt(req_atoms, 64)
        tot_bonds = _bkt(req_bonds, 64)
        tot_forms = _bkt(req_forms, 64)
        tot_frags = _bkt(req_frags, 64)
        tot_codes = _bkt(req_codes, 64)
        tot_upeaks = _bkt(req_upeaks, 64)
        edge_cap = _bkt(req_edges, 256)
        if bucket_shapes:
            max_atoms = max(16, -(-max(1, max_atoms) // 16) * 16) if max_atoms > 0 else 0
            max_bonds = max(16, -(-max(1, max_bonds) // 16) * 16) if max_bonds > 0 else 0

        shape = RaggedShape(
            rows=nr,
            row_len=row_len_eff,
            chunks=n_chunks,
            chunk_len=chunk_len,
            mols=_bkt(max(1, nm), 16),
            atoms=tot_atoms,
            bonds=tot_bonds,
            formulas=tot_forms,
            frags=tot_frags,
            codes=tot_codes,
            uspectra=_bkt(max(1, ns), 16),
            upeaks=tot_upeaks,
            spectra=_bkt(n_inst + 1, 16),
            item_rows=_bkt(tot_irows + 1, 64),
            pairs=_bkt(tot_pairs + 1, 64),
            peaks=_bkt(tot_ipeaks + 1, 64),
            edges=edge_cap,
            peak_feats=0,
        )

    chunk_row_arr = np.zeros(shape.chunks, dtype=np.int32)
    chunk_row_arr[:n_chunks] = np.repeat(np.arange(nr, dtype=np.int32), chunks_per_row)

    # Allocate contiguous numpy arrays matching RaggedShape.fields()
    raw_np: dict[str, np.ndarray] = {
        "n": np.array([nm, n_inst], dtype=np.int64),
        "m_tok0": np.zeros(shape.mols, dtype=np.int32),
        "m_atoms": np.zeros(shape.mols, dtype=np.int32),
        "m_bonds": np.zeros(shape.mols, dtype=np.int32),
        "m_formulas": np.zeros(shape.mols, dtype=np.int32),
        "m_frags": np.zeros(shape.mols, dtype=np.int32),
        "m_slot0": np.zeros(shape.mols, dtype=np.int32),
        "chunk_row": chunk_row_arr,
        "atom_feat": np.zeros((shape.atoms, N_ATOM_FEAT), dtype=np.int8),
        "bonds": np.zeros((shape.bonds, 2), dtype=np.int16),
        "bond_feat": np.zeros((shape.bonds, N_BOND_FEAT), dtype=np.int8),
        "formulas": np.zeros((shape.formulas, len(ELEMENTS)), dtype=np.int16),
        "formula_mass": np.zeros(shape.formulas, dtype=np.float64),
        "frag_lo": np.zeros(shape.frags, dtype=np.int64),
        "frag_hi": np.zeros(shape.frags, dtype=np.int64),
        "frag_cuts": np.zeros(shape.frags, dtype=np.int8),
        "frag_cut_bonds": np.full((shape.frags, MAX_K), -1, dtype=np.int16),
        "frag_formula": np.zeros(shape.frags, dtype=np.int32),
        "code": np.zeros(shape.codes, dtype=np.uint8),
        "s_adduct": np.zeros(shape.uspectra, dtype=np.int32),
        "s_lib": np.zeros(shape.uspectra, dtype=np.int32),
        "s_domain": np.zeros(shape.uspectra, dtype=np.int32),
        "s_charge": np.ones(shape.uspectra, dtype=np.int8),
        "s_ce": np.full((shape.uspectra, MAX_CE_VALUES), np.nan, dtype=np.float32),
        "s_pmz": np.full(shape.uspectra, 300.0, dtype=np.float64),
        "s_carrier_mass": np.full(shape.uspectra, np.nan, dtype=np.float64),
        "s_carrier_h": np.zeros(shape.uspectra, dtype=np.int8),
        "s_peaks": np.zeros(shape.uspectra, dtype=np.int32),
        "p_mz": np.zeros(shape.upeaks, dtype=np.float64),
        "p_w": np.zeros(shape.upeaks, dtype=np.float32),
        "i_mol": np.zeros(shape.spectra, dtype=np.int32),
        "i_spec": np.zeros(shape.spectra, dtype=np.int32),
    }

    if nm > 0:
        raw_np["m_tok0"][:nm] = (row * row_len_eff + off).astype(np.int32)
        raw_np["m_atoms"][:nm] = na.astype(np.int32)
        raw_np["m_bonds"][:nm] = nb.astype(np.int32)
        raw_np["m_formulas"][:nm] = nu.astype(np.int32)
        raw_np["m_frags"][:nm] = nf.astype(np.int32)
        raw_np["m_slot0"][:nm] = slot0.astype(np.int32)

    # Copy molecule slices
    pa = pb = pu = pf = pc = 0
    for st, r in mol_refs:
        a0, a1 = int(st.atom_off[r]), int(st.atom_off[r + 1])
        b0, b1 = int(st.bond_off[r]), int(st.bond_off[r + 1])
        u0, u1 = int(st.formula_off[r]), int(st.formula_off[r + 1])
        f0, f1 = int(st.frag_off[r]), int(st.frag_off[r + 1])
        c0, c1 = int(st.code_off[r]), int(st.code_off[r + 1])
        if a1 > a0:
            raw_np["atom_feat"][pa : pa + a1 - a0] = st.atom_feat[a0:a1]
            pa += a1 - a0
        if b1 > b0:
            raw_np["bonds"][pb : pb + b1 - b0] = st.bonds[b0:b1]
            raw_np["bond_feat"][pb : pb + b1 - b0] = st.bond_feat[b0:b1]
            pb += b1 - b0
        if u1 > u0:
            raw_np["formulas"][pu : pu + u1 - u0] = st.formulas[u0:u1]
            raw_np["formula_mass"][pu : pu + u1 - u0] = st.formula_mass[u0:u1]
            pu += u1 - u0
        if f1 > f0:
            raw_np["frag_lo"][pf : pf + f1 - f0] = st.frag_lo[f0:f1]
            raw_np["frag_hi"][pf : pf + f1 - f0] = st.frag_hi[f0:f1]
            raw_np["frag_cuts"][pf : pf + f1 - f0] = st.frag_cuts[f0:f1]
            raw_np["frag_cut_bonds"][pf : pf + f1 - f0] = st.frag_cut_bonds[f0:f1]
            raw_np["frag_formula"][pf : pf + f1 - f0] = st.frag_formula[f0:f1]
            pf += f1 - f0
        if c1 > c0:
            raw_np["code"][pc : pc + c1 - c0] = st.code[c0:c1]
            pc += c1 - c0

    # Copy spectrum slices
    pp = 0
    for j, ref in enumerate(spec_refs):
        if ref is None:
            raw_np["s_peaks"][j] = 0
            continue
        sp, sid = ref
        raw_np["s_adduct"][j] = int(sp.adduct_id[sid])
        raw_np["s_lib"][j] = int(sp.lib_id[sid])
        raw_np["s_domain"][j] = int(sp.domain_id[sid])
        raw_np["s_charge"][j] = int(sp.charge[sid])
        raw_np["s_ce"][j] = ce_override[j] if (ce_override is not None and j in ce_override) else sp.ce[sid]
        pmz_val = float(sp.precursor_mz[sid])
        raw_np["s_pmz"][j] = pmz_val if (np.isfinite(pmz_val) and pmz_val > 0.0) else 300.0
        raw_np["s_carrier_mass"][j] = float(sp.carrier_mass[sid])
        raw_np["s_carrier_h"][j] = int(sp.carrier_h[sid])
        s0, s1 = int(sp.off[sid]), int(sp.off[sid + 1])
        n_j = s1 - s0
        raw_np["s_peaks"][j] = n_j
        if n_j > 0:
            mz_sl = sp.mz[s0:s1]
            w_sl = sp.w[s0:s1]
            ok_pk = np.isfinite(mz_sl) & np.isfinite(w_sl) & (w_sl > 0.0)
            raw_np["p_mz"][pp : pp + n_j] = np.where(ok_pk, mz_sl, 0.0)
            raw_np["p_w"][pp : pp + n_j] = np.where(ok_pk, w_sl, 0.0)
            pp += n_j

    if n_inst > 0:
        raw_np["i_mol"][:n_inst] = im.astype(np.int32)
        raw_np["i_spec"][:n_inst] = isp.astype(np.int32)

    raw_t = {}
    for k, arr in raw_np.items():
        t = torch.from_numpy(arr)
        if pin:
            t = t.pin_memory()
        raw_t[k] = t
    return raw_t, shape, hits, max_atoms, max_bonds


@dataclass(frozen=True)
class FragAttrLossWeights:
    w_list: float = 1.0
    w_recip: float = 0.60
    w_ce: float = 0.25
    w_bond_recip: float = 0.35
    w_swap: float = 0.40
    w_gen: float = 0.25
    w_l2sp: float = 1.0
    bond_margin: float = 0.35


DEFAULT_LOSS_WEIGHTS = FragAttrLossWeights()


def compute_frag_attr_loss(
    model: FragAttrScorer,
    out: dict[str, torch.Tensor],
    meta: dict[str, torch.Tensor],
    *,
    weights: FragAttrLossWeights = DEFAULT_LOSS_WEIGHTS,
    l2sp_ref: dict[str, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute decoupled temperature-scaled multi-objective loss (ZERO `.item()` syncs!).

    `meta` tensors (on GPU):
      - `inst_cand_idx`: (S,) int64 candidate index in [0, N_cand), -1 for pad
      - `n_cands`: int scalar (passed via `meta["bag_cand_idx"].shape` or `cand_bag.shape[0]`)
      - `bag_cand_idx`: (B_pos, K_max) int64 indices into `bag_score`, -1 for pad; truth is ALWAYS col 0!
      - `bag_cand_valid`: (B_pos, K_max) bool
      - `recip_quad`: (N_rec, 4) int64 indices `(c_AA, c_AB, c_BB, c_BA)` into `bag_score` / `bag_bond`
      - `recip_diff_a`: (N_rec, B_max) bool WL-2 wrong-bond mask for `m_A \\ m_B`
      - `recip_diff_b`: (N_rec, B_max) bool WL-2 wrong-bond mask for `m_B \\ m_A`
      - `recip_bmask_a`: (N_rec, B_max) bool valid bond mask for `m_A`
      - `recip_bmask_b`: (N_rec, B_max) bool valid bond mask for `m_B`
      - `swap_cand_idx`: (B_sw, K_sw) int64 indices into `bag_score` for mass-matched foreign SwapGuard bags
      - `swap_cand_valid`: (B_sw, K_sw) bool
      - `u_ce_raw`: (Su, MAX_CE) float32 un-dropped raw CE for `ScanCEEncoder` supervision
      - `u_valid`: (Su,) bool
      - `truth_inst_mask`: (S,) bool instances belonging to truth molecule on its true spectrum (for `L_gen`)
    """
    dev = out["score_inst"].device
    n_cands = int(meta["n_cands"])
    bag_score, _bag_atom, bag_bond = aggregate_bag_scores_and_attribution(
        out["score_inst"],
        out["scan_rel_inst"],
        out["has_peaks_inst"],
        meta["inst_cand_idx"],
        n_cands,
        atom_ev_inst=None,
        bond_ev_inst=out["bond_ev_inst"],
    )
    temp = model.temperature()

    # 1. Temperature-scaled listwise cross-entropy over positive bags (truth at column 0)
    b_idx = meta["bag_cand_idx"]          # (B_pos, K)
    b_val = meta["bag_cand_valid"]        # (B_pos, K)
    B_pos = b_idx.shape[0]
    if B_pos > 0:
        b_sc = bag_score[b_idx.clamp_min(0)] / temp
        b_sc = torch.where(b_val, b_sc, torch.full_like(b_sc, -1e9))
        bag_ok = b_val[:, 0] & (b_val.sum(dim=-1) >= 2)
        tgt = torch.zeros(B_pos, dtype=torch.long, device=dev)
        ce_per_bag = F.cross_entropy(b_sc, tgt, reduction="none")
        l_list = torch.where(bag_ok, ce_per_bag, torch.zeros_like(ce_per_bag)).sum() / bag_ok.float().sum().clamp_min(1.0)
    else:
        l_list = bag_score.new_zeros(())

    # 2. Explicit Bidirectional Reciprocal Isomer Flip Loss
    rq = meta["recip_quad"]  # (N_rec, 4): [c_AA, c_AB, c_BB, c_BA]
    N_rec = rq.shape[0]
    if N_rec > 0:
        s_aa = bag_score[rq[:, 0]]
        s_ab = bag_score[rq[:, 1]]
        s_bb = bag_score[rq[:, 2]]
        s_ba = bag_score[rq[:, 3]]
        m_a = (s_aa - s_ab) / temp
        m_b = (s_bb - s_ba) / temp
        l_rec_pair = 0.5 * (F.softplus(-m_a) + F.softplus(-m_b))
        # Also penalize the weaker of the two directions so BOTH sides must flip!
        l_rec_both = F.softplus(-torch.minimum(m_a, m_b))
        l_recip = (0.5 * l_rec_pair + 0.5 * l_rec_both).mean()
        both_correct = ((s_aa > s_ab) & (s_bb > s_ba)).float().mean().detach()
    else:
        l_recip = bag_score.new_zeros(())
        both_correct = bag_score.new_zeros(())

    # 3. Candidate-Independent ScanCEEncoder CE Supervision (against UN-DROPPED raw CE!)
    y_ce, has_ce = compute_ce_soft_targets(meta["u_ce_raw"], ce_grid=model.cfg.ce_grid)
    ce_ok = has_ce & meta["u_valid"].bool()
    log_q = F.log_softmax(out["q_ce_logits"], dim=-1)
    ce_kl = -(y_ce * log_q).sum(dim=-1)
    l_ce = torch.where(ce_ok, ce_kl, torch.zeros_like(ce_kl)).sum() / ce_ok.float().sum().clamp_min(1.0)

    # 4. Shortcut-Free Reciprocal Wrong-Bond Attribution Contrast (`L_bond_recip`)
    if N_rec > 0 and bag_bond is not None and bag_bond.shape[1] > 0:
        bm_max = bag_bond.shape[1]
        ev_aa = bag_bond[rq[:, 0]]  # (N_rec, B_max) m_A under right spec S_A
        ev_ba = bag_bond[rq[:, 3]]  # (N_rec, B_max) m_A under wrong spec S_B
        ev_bb = bag_bond[rq[:, 2]]  # (N_rec, B_max) m_B under right spec S_B
        ev_ab = bag_bond[rq[:, 1]]  # (N_rec, B_max) m_B under wrong spec S_A

        da = meta["recip_diff_a"][:, :bm_max] & meta["recip_bmask_a"][:, :bm_max]
        sa = (~meta["recip_diff_a"][:, :bm_max]) & meta["recip_bmask_a"][:, :bm_max]
        db = meta["recip_diff_b"][:, :bm_max] & meta["recip_bmask_b"][:, :bm_max]
        sb = (~meta["recip_diff_b"][:, :bm_max]) & meta["recip_bmask_b"][:, :bm_max]
        mrg = float(weights.bond_margin)

        # (a) CAUSAL SAME-GRAPH SPECTRUM-SWAP DIFFERENTIAL CONTRAST (100% immune to any static bond-lability shortcut!):
        #     On exact same graph m_A, let d_a = ev_ba - ev_aa (< 0 means bond lost support when swapping S_A -> S_B).
        #     Any static bond-type prior cancels identically (prior(m_A) - prior(m_A) == 0.0)!
        #     Require:
        #       1. Wrong bonds lose MORE support than shared bonds: mean(d[shared]) - mean(d[wrong]) > margin
        #       2. Worst wrong bond drops sharply relative to shared mean: mean(d[shared]) - min(d[wrong]) > margin
        #       3. Wrong bonds genuinely drop on swap: mean(-d[wrong]) > 0.5 * margin
        def _causal_swap_diff_loss(
            ev_right: torch.Tensor, ev_wrong: torch.Tensor, shared_m: torch.Tensor, wrong_m: torch.Tensor
        ) -> torch.Tensor:
            d_swap = ev_wrong - ev_right  # (N_rec, B_max), exact same graph!
            ok_pair = shared_m.any(dim=-1) & wrong_m.any(dim=-1)
            sh_cnt = shared_m.float().sum(dim=-1).clamp_min(1.0)
            wr_cnt = wrong_m.float().sum(dim=-1).clamp_min(1.0)
            d_sh = torch.where(shared_m, d_swap, torch.zeros_like(d_swap)).sum(dim=-1) / sh_cnt
            d_wr = torch.where(wrong_m, d_swap, torch.zeros_like(d_swap)).sum(dim=-1) / wr_cnt
            d_wr_min_raw = torch.where(wrong_m, d_swap, torch.full_like(d_swap, 1e9)).amin(dim=-1)
            d_wr_min = torch.where(wrong_m.any(dim=-1), d_wr_min_raw, torch.zeros_like(d_wr_min_raw))
            loss_diff = (
                0.55 * F.softplus(mrg - (d_sh - d_wr))
                + 0.25 * F.softplus(mrg - (d_sh - d_wr_min))
                + 0.20 * F.softplus(0.5 * mrg - (-d_wr))
            )
            # Gentle right-spectrum balance regularizer: keep right-spectrum bond_ev flat across conserved vs changed
            # bonds of the TRUE molecule so single-spectrum inference bond_ev(S_wrong, m) inherits the causal signal!
            bmask = shared_m | wrong_m
            bm_cnt = bmask.float().sum(dim=-1).clamp_min(1.0)
            r_mean = torch.where(bmask, ev_right, torch.zeros_like(ev_right)).sum(dim=-1, keepdim=True) / bm_cnt[:, None]
            r_var = torch.where(bmask, (ev_right - r_mean).square(), torch.zeros_like(ev_right)).sum(dim=-1) / bm_cnt
            loss_i = loss_diff + 0.15 * r_var
            return torch.where(ok_pair, loss_i, torch.zeros_like(loss_i)).sum() / ok_pair.float().sum().clamp_min(1.0)

        l_bond_recip = 0.5 * (
            _causal_swap_diff_loss(ev_aa, ev_ba, sa, da)
            + _causal_swap_diff_loss(ev_bb, ev_ab, sb, db)
        )
    else:
        l_bond_recip = bag_score.new_zeros(())

    # 5. Mass-Matched Foreign-Spectrum SwapGuard Invariance Loss (`L_swap`)
    sw_idx = meta["swap_cand_idx"]
    sw_val = meta["swap_cand_valid"]
    if sw_idx.shape[0] > 0:
        sw_sc = bag_score[sw_idx.clamp_min(0)]
        sw_cnt = sw_val.float().sum(dim=-1).clamp_min(1.0)
        sw_ok = sw_val.sum(dim=-1) >= 2
        sw_mean = torch.where(sw_val, sw_sc, torch.zeros_like(sw_sc)).sum(dim=-1, keepdim=True) / sw_cnt[:, None]
        sw_var = torch.where(sw_val, (sw_sc - sw_mean).square(), torch.zeros_like(sw_sc)).sum(dim=-1) / sw_cnt
        l_sw_var = torch.where(sw_ok, sw_var, torch.zeros_like(sw_var)).sum() / sw_ok.float().sum().clamp_min(1.0)
        # Also keep foreign bond_ev quiet
        if bag_bond is not None and bag_bond.shape[1] > 0:
            sw_b = bag_bond[sw_idx.clamp_min(0)]  # (B_sw, K_sw, B_max)
            l_sw_bond = torch.where(sw_val[:, :, None], sw_b.square(), torch.zeros_like(sw_b)).mean()
        else:
            l_sw_bond = bag_score.new_zeros(())
        l_swap = l_sw_var + 0.2 * l_sw_bond
    else:
        l_swap = bag_score.new_zeros(())

    # 6. Anchored Generative Bilateral NLL + Strong L2-SP (Arm 2 unfrozen backbone only!)
    # Anchors directly on v5's true-spectrum bilateral LL (`ll_q_v5`, or `native_bilat_v5` if computed)
    # -> avoids a duplicate 16 GiB forward+backward pass while preventing generative LL collapse!
    l_gen = bag_score.new_zeros(())
    gen_src = out.get("native_bilat_v5") if out.get("native_bilat_v5") is not None else out.get("ll_q_v5")
    if model.cfg.unfreeze_v5_backbone and gen_src is not None and "truth_inst_mask" in meta:
        tm = meta["truth_inst_mask"].bool() & out["has_peaks_inst"]
        l_gen = -torch.where(tm, gen_src, torch.zeros_like(gen_src)).sum() / tm.float().sum().clamp_min(1.0)

    l_l2sp = bag_score.new_zeros(())
    if l2sp_ref:
        sq_sum = bag_score.new_zeros(())
        n_el = 0
        for name, p in model.forward_v5.named_parameters():
            if p.requires_grad and name in l2sp_ref:
                sq_sum = sq_sum + (p.float() - l2sp_ref[name]).square().sum()
                n_el += p.numel()
        if n_el > 0:
            l_l2sp = sq_sum / float(n_el) * 1e3  # scaled so 1e-3 RMS drift -> ~1.0e-3 loss

    total = (
        weights.w_list * l_list
        + weights.w_recip * l_recip
        + weights.w_ce * l_ce
        + weights.w_bond_recip * l_bond_recip
        + weights.w_swap * l_swap
        + (weights.w_gen * l_gen if model.cfg.unfreeze_v5_backbone else 0.0)
        + (weights.w_l2sp * l_l2sp if l2sp_ref else 0.0)
    )
    metrics = {
        "loss": total.detach(),
        "l_list": l_list.detach(),
        "l_recip": l_recip.detach(),
        "l_ce": l_ce.detach(),
        "l_bond_recip": l_bond_recip.detach(),
        "l_swap": l_swap.detach(),
        "l_gen": l_gen.detach(),
        "l_l2sp": l_l2sp.detach(),
        "recip_both_acc": both_correct,
        "temp": temp.detach(),
    }
    return total, metrics


STATIC_EVAL_SHAPE = RaggedShape(
    rows=14,
    row_len=256,
    chunks=256,
    chunk_len=256,
    mols=96,
    atoms=3072,
    bonds=3072,
    formulas=32768,
    frags=57344,
    codes=131072,
    uspectra=96,
    upeaks=12288,
    spectra=768,
    item_rows=98304,
    pairs=196608,
    peaks=32768,
    edges=262144,
    peak_feats=0,
)


@torch.no_grad()
def score_bags_frag_attr(
    model: FragAttrScorer,
    mol_store: PackedStore,
    spectra: PackedSpectra,
    bag_mol_rows: list[np.ndarray],
    bag_scan_ids: list[np.ndarray],
    device: torch.device,
    *,
    amp_dtype: torch.dtype | None = torch.float16,
    pair_budget: int = 240_000,
    hits: int = 8,
    mask_zero_ce: bool = False,
    return_attribution: bool = True,
    store_attribution: bool = True,
) -> list[dict[str, np.ndarray]]:
    """Score arbitrary candidate bags strictly independently (0.0 ULP slate-addition invariant!).

    Chunks `(mol, scan)` instances by `pair_budget` so peak FP16 VRAM stays `<= 4.0 GiB` (Kaggle T4 safe!),
    while keeping GPU saturation high via multi-bag batching.
    """
    model.eval()
    n_bags = len(bag_mol_rows)
    out_list: list[dict[str, np.ndarray]] = []
    # Flatten all (bag_i, local_k, mol_row, scan_ids) into candidate items
    cand_meta: list[tuple[int, int, int, np.ndarray]] = []
    bag_sizes = [len(mr) for mr in bag_mol_rows]
    bag_scores = [np.full(k, np.nan, dtype=np.float64) for k in bag_sizes]
    bag_phys = [np.full(k, np.nan, dtype=np.float64) for k in bag_sizes]
    bag_attr = [np.full(k, np.nan, dtype=np.float64) for k in bag_sizes]
    bag_v5 = [np.full(k, np.nan, dtype=np.float64) for k in bag_sizes]
    bag_v6 = [np.full(k, np.nan, dtype=np.float64) for k in bag_sizes]
    bag_atom_ev: list[list[np.ndarray | None]] = [[None] * k for k in bag_sizes]
    bag_bond_ev: list[list[np.ndarray | None]] = [[None] * k for k in bag_sizes]

    # Precompute pair cost per candidate to pack balanced GPU chunks
    for b_i, (mrs, scs) in enumerate(zip(bag_mol_rows, bag_scan_ids, strict=True)):
        if len(scs) == 0 or len(mrs) == 0:
            continue
        for k_i, mr in enumerate(mrs.tolist()):
            if mr < 0:
                continue
            cand_meta.append((b_i, k_i, int(mr), scs))

    # Group candidates into STATIC_EVAL_SHAPE-bounded chunks so Triton compiles ONCE across all panels!
    f_off = mol_store.frag_off
    a_off = mol_store.atom_off
    b_off = mol_store.bond_off
    u_off = mol_store.formula_off
    sp_off = spectra.off
    max_pairs_b = min(pair_budget, STATIC_EVAL_SHAPE.pairs - 1)
    idx = 0
    while idx < len(cand_meta):
        chunk_cands = []
        acc_pairs = 0
        acc_irows = 0
        acc_inst = 0
        acc_peaks = 0
        acc_atoms = 0
        acc_bonds = 0
        acc_frags = 0
        acc_forms = 0
        acc_codes = 0
        acc_upeaks = 0
        seen_mols: set[int] = set()
        seen_specs: set[int] = set()
        while idx < len(cand_meta):
            b_i, k_i, mr, scs = cand_meta[idx]
            nf = int(f_off[mr + 1] - f_off[mr])
            nu = int(u_off[mr + 1] - u_off[mr])
            na = int(a_off[mr + 1] - a_off[mr])
            nb = int(b_off[mr + 1] - b_off[mr])
            n_sc = len(scs)
            p_cost = nf * n_sc
            ir_cost = nu * n_sc
            pk_cost = sum(int(sp_off[s + 1] - sp_off[s]) for s in scs.tolist())

            dm = 0 if mr in seen_mols else 1
            da = na if dm else 0
            db = nb if dm else 0
            df = nf if dm else 0
            du = nu if dm else 0
            dc = (na * na) if dm else 0
            new_s_ids = [s for s in scs.tolist() if s not in seen_specs]
            ds = len(new_s_ids)
            dup = sum(int(sp_off[s + 1] - sp_off[s]) for s in new_s_ids)

            if chunk_cands and (
                acc_pairs + p_cost > max_pairs_b
                or acc_irows + ir_cost > STATIC_EVAL_SHAPE.item_rows - 1
                or acc_inst + n_sc > STATIC_EVAL_SHAPE.spectra - 1
                or acc_peaks + pk_cost > STATIC_EVAL_SHAPE.peaks - 1
                or (acc_peaks + pk_cost) * hits > STATIC_EVAL_SHAPE.edges
                or len(seen_mols) + dm > STATIC_EVAL_SHAPE.mols
                or acc_atoms + da > STATIC_EVAL_SHAPE.atoms - 128
                or acc_bonds + db > STATIC_EVAL_SHAPE.bonds - 128
                or acc_frags + df > STATIC_EVAL_SHAPE.frags - 8192
                or acc_forms + du > STATIC_EVAL_SHAPE.formulas - 4096
                or acc_codes + dc > STATIC_EVAL_SHAPE.codes - 4096
                or len(seen_specs) + ds > STATIC_EVAL_SHAPE.uspectra
                or acc_upeaks + dup > STATIC_EVAL_SHAPE.upeaks
                or (acc_atoms + da + len(seen_mols) + dm) > (STATIC_EVAL_SHAPE.rows - 2) * 180
                or ((acc_frags + df) // 256 + STATIC_EVAL_SHAPE.rows) > STATIC_EVAL_SHAPE.chunks
            ):
                break
            chunk_cands.append((b_i, k_i, mr, scs))
            acc_pairs += p_cost
            acc_irows += ir_cost
            acc_inst += n_sc
            acc_peaks += pk_cost
            if dm:
                seen_mols.add(mr)
                acc_atoms += da
                acc_bonds += db
                acc_frags += df
                acc_forms += du
                acc_codes += dc
            if ds:
                seen_specs.update(new_s_ids)
                acc_upeaks += dup
            idx += 1

        # Deduplicate molecules and spectra in this chunk
        mol_map: dict[int, int] = {}
        mol_refs: list[tuple[PackedStore, int]] = []
        spec_map: dict[int, int] = {}
        spec_refs: list[tuple[PackedSpectra, int] | None] = []
        i_mol_l: list[int] = []
        i_spec_l: list[int] = []
        inst_cand_l: list[int] = []
        for c_i, (_b_i, _k_i, mr, scs) in enumerate(chunk_cands):
            if mr not in mol_map:
                mol_map[mr] = len(mol_refs)
                mol_refs.append((mol_store, mr))
            m_loc = mol_map[mr]
            for sid in scs.tolist():
                if sid not in spec_map:
                    spec_map[sid] = len(spec_refs)
                    spec_refs.append((spectra, sid))
                i_mol_l.append(m_loc)
                i_spec_l.append(spec_map[sid])
                inst_cand_l.append(c_i)

        ce_ov = None
        if mask_zero_ce:
            ce_ov = {j: np.full(MAX_CE_VALUES, np.nan, dtype=np.float32) for j in range(len(spec_refs))}

        raw_cpu, shape, eff_hits, max_a, max_b = pack_ragged_multisource(
            mol_refs,
            spec_refs,
            np.asarray(i_mol_l, dtype=np.int64),
            np.asarray(i_spec_l, dtype=np.int64),
            hits=hits,
            pin=False,
            ce_override=ce_ov,
            bucket_shapes=True,
            fixed_shape=STATIC_EVAL_SHAPE if device.type == "cuda" else None,
            fixed_max_atoms=112 if device.type == "cuda" else None,
            fixed_max_bonds=128 if device.type == "cuda" else None,
        )
        raw_dev = {k: v.to(device) for k, v in raw_cpu.items()}
        inst_c_t = torch.full((shape.spectra,), -1, dtype=torch.long, device=device)
        inst_c_t[: len(inst_cand_l)] = torch.tensor(inst_cand_l, dtype=torch.long, device=device)

        use_amp = (device.type == "cuda") and (amp_dtype is not None)
        with torch.autocast(device.type, dtype=amp_dtype or torch.float32, enabled=use_amp):
            res = model(
                raw_dev,
                shape,
                eff_hits,
                return_attribution=return_attribution,
                max_atoms=max_a,
                max_bonds=max_b,
            )

        n_c = len(chunk_cands)
        sc_c, atom_c, bond_c = aggregate_bag_scores_and_attribution(
            res["score_inst"],
            res["scan_rel_inst"],
            res["has_peaks_inst"],
            inst_c_t,
            n_c,
            atom_ev_inst=res["atom_ev_inst"] if (return_attribution and store_attribution) else None,
            bond_ev_inst=res["bond_ev_inst"] if (return_attribution and store_attribution) else None,
        )
        phys_c, _, _ = aggregate_bag_scores_and_attribution(
            res["score_phys"], res["scan_rel_inst"], res["has_peaks_inst"], inst_c_t, n_c
        )
        attr_c, _, _ = aggregate_bag_scores_and_attribution(
            res["score_attr"], res["scan_rel_inst"], res["has_peaks_inst"], inst_c_t, n_c
        )
        v5_c, _, _ = aggregate_bag_scores_and_attribution(
            res["ll_q_v5"], res["scan_rel_inst"], res["has_peaks_inst"], inst_c_t, n_c
        )
        v6_c, _, _ = aggregate_bag_scores_and_attribution(
            res["ll_q_v6b"], res["scan_rel_inst"], res["has_peaks_inst"], inst_c_t, n_c
        )

        sc_np = sc_c.float().cpu().numpy()
        ph_np = phys_c.float().cpu().numpy()
        at_np = attr_c.float().cpu().numpy()
        v5_np = v5_c.float().cpu().numpy()
        v6_np = v6_c.float().cpu().numpy()
        a_np = atom_c.float().cpu().numpy() if atom_c is not None else None
        b_np = bond_c.float().cpu().numpy() if bond_c is not None else None

        for c_i, (b_i, k_i, mr, _scs) in enumerate(chunk_cands):
            bag_scores[b_i][k_i] = float(sc_np[c_i])
            bag_phys[b_i][k_i] = float(ph_np[c_i])
            bag_attr[b_i][k_i] = float(at_np[c_i])
            bag_v5[b_i][k_i] = float(v5_np[c_i])
            bag_v6[b_i][k_i] = float(v6_np[c_i])
            if a_np is not None:
                na_m = int(mol_store.atom_off[mr + 1] - mol_store.atom_off[mr])
                bag_atom_ev[b_i][k_i] = a_np[c_i, :na_m].copy()
            if b_np is not None:
                nb_m = int(mol_store.bond_off[mr + 1] - mol_store.bond_off[mr])
                bag_bond_ev[b_i][k_i] = b_np[c_i, :nb_m].copy()

    for b_i in range(n_bags):
        out_list.append(
            {
                "score": bag_scores[b_i],
                "score_phys": bag_phys[b_i],
                "score_attr": bag_attr[b_i],
                "ll_q_v5": bag_v5[b_i],
                "ll_q_v6b": bag_v6[b_i],
                "atom_ev": bag_atom_ev[b_i],
                "bond_ev": bag_bond_ev[b_i],
            }
        )
    return out_list
