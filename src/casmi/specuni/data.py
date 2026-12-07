"""Zero-RDKit V4 data adapters for SpecUni v1 (Stage 1 Ionize, Stage 2a Unified S3, Stage 2b Flash v3 RAG).

Reuses sealed V4 packs with ZERO data rebuilds:
  - Stage 1: `data/tmp/ionize_bayes_20261129/sidecar/` + `data/molstore/corpus/`
  - Stage 2a: `data/tmp/iso_unified_20261124/lists-s3-strict/` + `data/e2s/kmine2/{packed,spectra}`
  - Stage 2b: `data/tmp/iso_rag_20261125/v4-flash-sidecars/fit-r25`
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from casmi.data.domains import DOMAINS
from casmi.e2s.gpumatch import expand, segments
from casmi.e2s.kpack import PackedSpectra, PackedStore
from casmi.inverse.annotate import A_MATCHED, N_ANN
from casmi.inverse.data import pack_first_fit
from casmi.ionize.features import N_PHYSCHEM, PackedGraphs, _extract_single_physchem
from casmi.molstore import N_ATOM_FEAT
from casmi.specduel.model import _seg_sum
from casmi.specduel.wl import (
    compute_wl_hashes,
    project_fragment_uniqueness,
    within_set_uniqueness,
)
from casmi.spectra import MAX_CE_VALUES
from casmi.specuni.ionize_head import N_BAG_ION_FEATURES

_HERE = Path(__file__).resolve().parents[3]
ROOT = (
    _HERE
    if (_HERE / "data/library").exists()
    else (_HERE.parents[1] if len(_HERE.parents) > 1 and (_HERE.parents[1] / "data/library").exists() else Path.cwd())
)

# Stage-2a domain-rebalanced sampling weights (matching Forward-v5-Physics-v3's winning domain balance).
# Applied ONLY to training bag sampling order; SpecUni itself stays 100% domain-free (zero domain_id inputs).
DOMAIN_REBALANCE_WEIGHTS: dict[str, float] = {
    "timstof": 0.85,
    "qtof": 1.40,
    "orbitrap": 1.15,
    "itft": 1.25,
}


def compute_domain_bag_weights(
    bags: list[dict],
    spectra: PackedSpectra,
    domain_weights: dict[str, float] | None = None,
) -> tuple[np.ndarray, dict[str, dict[str, float]]]:
    """Compute per-bag sampling weights normalized to mean 1.0, plus domain summary stats."""
    w_map = dict(DOMAIN_REBALANCE_WEIGHTS if domain_weights is None else domain_weights)
    dom_ids = np.asarray(spectra.domain_id, dtype=np.int64)
    n_sp = len(dom_ids)
    weights = np.ones(len(bags), dtype=np.float64)
    raw_counts: dict[str, int] = {}
    eff_sums: dict[str, float] = {}
    for i, bag in enumerate(bags):
        scans = bag.get("spectra", ())
        dom_name = "unknown"
        for s in scans:
            si = int(s)
            if 0 <= si < n_sp:
                did = int(dom_ids[si])
                dom_name = DOMAINS[did] if 0 <= did < len(DOMAINS) else "other"
                break
        wi = float(w_map.get(dom_name, 1.0))
        weights[i] = wi
        raw_counts[dom_name] = raw_counts.get(dom_name, 0) + 1
        eff_sums[dom_name] = eff_sums.get(dom_name, 0.0) + wi
    mean_w = float(weights.mean()) if len(weights) > 0 else 1.0
    if mean_w > 0:
        weights /= mean_w
    tot_n = max(1, len(bags))
    tot_w = max(1e-12, sum(eff_sums.values()))
    summary = {
        dom: {
            "count": int(cnt),
            "raw_share": round(cnt / tot_n, 4),
            "eff_share": round(eff_sums[dom] / tot_w, 4),
            "weight": round(float(w_map.get(dom, 1.0)), 4),
        }
        for dom, cnt in sorted(raw_counts.items())
    }
    return weights, summary


MAJOR_ADDUCTS: frozenset[str] = frozenset({"[M+H]+", "[M-H]-"})


def compute_adduct_bag_weights(
    bags: list[dict],
    spectra: PackedSpectra | None = None,
    adducts: list[str] | None = None,
    minor_weight: float = 2.0,
) -> tuple[np.ndarray, dict[str, dict[str, float]]]:
    """Compute per-bag sampling weights upweighting non-[M+H]+/non-[M-H]- minor adducts, normalized to mean 1.0."""
    add_ids = np.asarray(spectra.adduct_id, dtype=np.int64) if (spectra is not None and spectra.adduct_id is not None) else None
    n_sp = len(add_ids) if add_ids is not None else 0
    add_names = list(adducts) if adducts else []
    weights = np.ones(len(bags), dtype=np.float64)
    raw_counts: dict[str, int] = {}
    eff_sums: dict[str, float] = {}
    mw = float(minor_weight)
    for i, bag in enumerate(bags):
        add_name = bag.get("adduct")
        if not add_name and add_ids is not None and add_names:
            for s in bag.get("spectra", ()):
                si = int(s)
                if 0 <= si < n_sp:
                    aid = int(add_ids[si])
                    if 0 <= aid < len(add_names):
                        add_name = add_names[aid]
                        break
        if not add_name:
            add_name = "unknown"
        is_minor = (add_name != "unknown") and (add_name not in MAJOR_ADDUCTS)
        wi = mw if is_minor else 1.0
        weights[i] = wi
        bucket = add_name if (add_name in MAJOR_ADDUCTS or add_name in {"[M+Na]+", "[M+NH4]+", "[M-H2O+H]+", "[M+CH2O2-H]-"}) else ("other_minor" if is_minor else "unknown")
        raw_counts[bucket] = raw_counts.get(bucket, 0) + 1
        eff_sums[bucket] = eff_sums.get(bucket, 0.0) + wi
    mean_w = float(weights.mean()) if len(weights) > 0 else 1.0
    if mean_w > 0:
        weights /= mean_w
    tot_n = max(1, len(bags))
    tot_w = max(1e-12, sum(eff_sums.values()))
    summary = {
        k: {
            "count": int(cnt),
            "raw_share": round(cnt / tot_n, 4),
            "eff_share": round(eff_sums[k] / tot_w, 4),
        }
        for k, cnt in sorted(raw_counts.items())
    }
    return weights, summary


def sample_weighted_epoch_order(weights: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Low-variance residual resampling of bag indices for one epoch given mean-1.0 weights."""
    w = np.asarray(weights, dtype=np.float64)
    n = len(w)
    if n == 0:
        return np.empty(0, dtype=np.int64)
    base = np.floor(w).astype(np.int64)
    frac = w - base
    extra = (rng.random(n) < frac).astype(np.int64)
    counts = base + extra
    if counts.sum() == 0:
        return rng.permutation(n)
    order = np.repeat(np.arange(n, dtype=np.int64), counts)
    rng.shuffle(order)
    return order


def extract_physchem_batch_from_raw(raw_cpu: dict[str, torch.Tensor], n_mols: int) -> torch.Tensor:
    """Zero-RDKit Numba extraction of 54 physchem descriptors for all unique molecules in `raw`."""
    out = np.zeros((n_mols, N_PHYSCHEM), dtype=np.float32)
    na = raw_cpu["m_atoms"].numpy().astype(np.int64)[:n_mols]
    nb = raw_cpu["m_bonds"].numpy().astype(np.int64)[:n_mols]
    af = raw_cpu["atom_feat"].numpy()
    bnd = raw_cpu["bonds"].numpy()
    bf = raw_cpu["bond_feat"].numpy()
    a0 = 0
    b0 = 0
    for i in range(n_mols):
        ni = int(na[i])
        mi = int(nb[i])
        if ni > 0:
            _extract_single_physchem(af[a0 : a0 + ni], bnd[b0 : b0 + mi], bf[b0 : b0 + mi], out[i])
        a0 += ni
        b0 += mi
    return torch.from_numpy(out)


def pack_corpus_mols_for_graphormer(
    graphs: PackedGraphs,
    mol_ids: np.ndarray,
    row_len: int = 136,
    a_max: int = 80,
) -> dict[str, torch.Tensor]:
    """Pack `N` molecules from `data/molstore/corpus` into `MoleculeEncoder` tensors (for Stage 1)."""
    mol_ids = np.asarray(mol_ids, dtype=np.int64)
    N = len(mol_ids)
    atoms = (graphs.atom_off[mol_ids + 1] - graphs.atom_off[mol_ids]).astype(np.int64)
    sizes = 1 + np.minimum(atoms, row_len - 1)
    row_p, start_p = pack_first_fit(sizes, row_len, max(1, N))
    n_rows = int(row_p.max()) + 1 if N > 0 and (row_p >= 0).any() else 1

    tok_feat = np.zeros((n_rows * row_len, N_ATOM_FEAT), dtype=np.uint8)
    tok_kind = np.zeros((n_rows * row_len,), dtype=np.uint8)
    pair_code = np.zeros((n_rows, row_len, row_len), dtype=np.uint8)
    mol_tok = np.zeros((N,), dtype=np.int64)
    mol_atoms = np.zeros((N,), dtype=np.int64)

    for i, mr in enumerate(mol_ids.tolist()):
        r_idx = int(row_p[i])
        if r_idx < 0:
            continue
        o = int(start_p[i])
        a0, a1 = int(graphs.atom_off[mr]), int(graphs.atom_off[mr + 1])
        n = min(a1 - a0, row_len - 1)
        base = r_idx * row_len + o
        tok_kind[base] = 1
        mol_tok[i] = base
        mol_atoms[i] = min(n, a_max)
        if n > 0:
            tok_feat[base + 1 : base + 1 + n] = np.asarray(graphs.atom_feat[a0 : a0 + n], dtype=np.uint8)
            tok_kind[base + 1 : base + 1 + n] = 2
            # Self-loop code 5 on global + atoms within molecule
            sl = slice(o, o + 1 + n)
            # Mark same-molecule reachability with code 6 (non-bonded same-mol), then overwrite bonds 1..4 and diag 5
            pair_code[r_idx, sl, sl] = 6
            idx_local = np.arange(o, o + 1 + n)
            pair_code[r_idx, idx_local, idx_local] = 5
            b0, b1 = int(graphs.bond_off[mr]), int(graphs.bond_off[mr + 1])
            if b1 > b0:
                uv = np.asarray(graphs.bonds[b0:b1], dtype=np.int64)
                bt = np.clip(np.asarray(graphs.bond_feat[b0:b1, 0], dtype=np.uint8), 1, 4)
                ok = (uv[:, 0] < n) & (uv[:, 1] < n)
                uu = o + 1 + uv[ok, 0]
                vv = o + 1 + uv[ok, 1]
                pair_code[r_idx, uu, vv] = bt[ok]
                pair_code[r_idx, vv, uu] = bt[ok]

    return {
        "tok_feat": torch.from_numpy(tok_feat),
        "tok_kind": torch.from_numpy(tok_kind),
        "pair_code": torch.from_numpy(pair_code),
        "mol_tok": torch.from_numpy(mol_tok),
        "mol_atoms": torch.from_numpy(mol_atoms),
    }


@torch.no_grad()
def build_gpu_mol_graph_aux(
    raw: dict[str, torch.Tensor],
    shape,
    a_max: int = 80,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build `(mol_bond_adj (M, A, A), mol_is_hetero (M, A), mol_n_frags (M,))` on GPU from packed `raw`."""
    dev = raw["n"].device
    M = int(shape.mols)
    na = raw["m_atoms"].long()[:M]
    nb = raw["m_bonds"].long()[:M]
    am, al, av, astart = segments(na, shape.atoms)
    bm, _, bv, _ = segments(nb, shape.bonds)

    # Heavy-atom heteroatom mask (element 0 = Carbon in casmi.chem.ELEMENTS) — zero GPU->CPU sync!
    mol_is_hetero_pad = torch.zeros((M + 1, a_max), dtype=torch.bool, device=dev)
    in_a = av & (al < a_max) & (am < M)
    elem = raw["atom_feat"][:, 0].long()
    am_s = torch.where(in_a, am, M)
    al_s = torch.where(in_a, al, 0)
    mol_is_hetero_pad[am_s, al_s] = (elem != 0) & in_a
    mol_is_hetero = mol_is_hetero_pad[:M]

    # Bond adjacency (1..4 = bond types, 5 = self diagonal) — zero GPU->CPU sync!
    mol_bond_adj_pad = torch.zeros((M + 1, a_max, a_max), dtype=torch.long, device=dev)
    ar = torch.arange(a_max, device=dev)
    diag_ok = ar[None, :] < na[:, None].clamp(max=a_max)
    mol_bond_adj_pad[:M, ar, ar] = torch.where(diag_ok, torch.tensor(5, device=dev), torch.tensor(0, device=dev))

    u = raw["bonds"][:, 0].long()
    v = raw["bonds"][:, 1].long()
    bt = raw["bond_feat"][:, 0].long().clamp(1, 4)
    in_b = bv & (u < a_max) & (v < a_max) & (bm < M)
    bm_s = torch.where(in_b, bm, M)
    u_s = torch.where(in_b, u, 0)
    v_s = torch.where(in_b, v, 0)
    bt_s = torch.where(in_b, bt, 0)
    mol_bond_adj_pad[bm_s, u_s, v_s] = bt_s
    mol_bond_adj_pad[bm_s, v_s, u_s] = bt_s
    mol_bond_adj = mol_bond_adj_pad[:M]

    mol_n_frags = raw["m_frags"][:M].float()
    return mol_bond_adj, mol_is_hetero, mol_n_frags


@torch.no_grad()
def compute_wl_for_unified_batch(
    raw: dict[str, torch.Tensor],
    shape,
    cand_mol: torch.Tensor,  # (B_q, C) int64
    cand_valid: torch.Tensor,  # (B_q, C) bool
    inst_to_bag: torch.Tensor,  # (S,) int64
    inst_to_cand: torch.Tensor,  # (S,) int64
    inst_valid: torch.Tensor,  # (S,) bool
    a_max: int = 80,
    f_cap: int | None = None,
    u_cap: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute `(u_atom_cand (B_q, C, A_max, 4), row_wl_u (R, 16))` directly from packed `raw` on GPU."""
    dev = raw["n"].device
    M = int(shape.mols)
    R = int(shape.item_rows)
    int(shape.formulas)
    B_q, C = cand_mol.shape

    na = raw["m_atoms"].long()
    nb = raw["m_bonds"].long()
    am, _, av, astart = segments(na, shape.atoms)
    bm, _, bv, bstart = segments(nb, shape.bonds)
    atom_hashes = compute_wl_hashes(
        raw["atom_feat"].view(torch.uint8),
        av,
        raw["bonds"].long(),
        raw["bond_feat"].view(torch.uint8),
        bv,
        astart,
        bm,
    )

    safe_m = cand_mol.clamp(0, M - 1)
    slot_na = torch.where(cand_valid, na[safe_m], torch.zeros_like(safe_m))
    a_ar = torch.arange(a_max, device=dev)[None, None, :]
    slot_a_valid = cand_valid[:, :, None] & (a_ar < slot_na[:, :, None])
    slot_a_idx = (astart[safe_m][:, :, None] + a_ar).clamp(max=shape.atoms - 1)
    slot_hashes = atom_hashes[slot_a_idx]

    u_atom = within_set_uniqueness(slot_hashes, slot_a_valid, cand_valid)  # (B_q, C, a_max, 4)
    u_atom_flat = u_atom.view(B_q * C, a_max, -1)
    n_atoms_flat = slot_na.reshape(B_q * C)

    nf = raw["m_frags"].long()
    nu = raw["m_formulas"].long()
    _, _, _, fstart = segments(nf, shape.frags)

    slot_m = safe_m.reshape(B_q * C)
    slot_v = cand_valid.reshape(B_q * C)
    slot_nf = torch.where(slot_v, nf[slot_m], torch.zeros_like(slot_m))
    slot_nu = torch.where(slot_v, nu[slot_m], torch.zeros_like(slot_m))

    base_f_cap = int(shape.frags) + max(1024, int(shape.frags) // 2)
    F_cap = max(base_f_cap, int(f_cap) if f_cap is not None else int(slot_nf.sum().item()) + 1)
    fs_slot, fs_local, fs_valid, _ = segments(slot_nf, F_cap)
    src_f = (fstart[slot_m[fs_slot]] + fs_local).clamp(max=shape.frags - 1)

    cb = raw["frag_cut_bonds"][src_f].long()
    cb_valid = (cb >= 0) & fs_valid[:, None]
    src_b = (bstart[slot_m[fs_slot]][:, None] + cb.clamp(min=0)).clamp(max=shape.bonds - 1)
    b_ends = raw["bonds"][src_b].long()

    frag_u = project_fragment_uniqueness(
        u_atom_flat,
        n_atoms_flat,
        raw["frag_lo"][src_f],
        raw["frag_hi"][src_f],
        fs_slot,
        b_ends[..., 0],
        b_ends[..., 1],
        cb_valid,
    )

    base_u_cap = int(shape.formulas) + max(512, int(shape.formulas) // 2)
    U_cap = max(base_u_cap, int(u_cap) if u_cap is not None else int(slot_nu.sum().item()) + 1)
    slot_ustart = torch.cumsum(slot_nu, dim=0) - slot_nu
    f_u_idx = (slot_ustart[fs_slot] + raw["frag_formula"][src_f].long()).clamp(max=U_cap - 1)
    f_u_idx = torch.where(fs_valid, f_u_idx, U_cap - 1)
    su_sum = _seg_sum(frag_u.masked_fill(~fs_valid[:, None], 0.0), f_u_idx, U_cap)
    su_cnt = _seg_sum(fs_valid.float(), f_u_idx, U_cap).clamp_min(1.0)
    slot_form_u = su_sum / su_cnt[:, None]

    im = torch.where(inst_valid, raw["i_mol"].long(), 0)
    rs, rl, rv, _ = segments(torch.where(inst_valid, nu[im], 0), R)
    inst_slot = (inst_to_bag * C + inst_to_cand).clamp(0, B_q * C - 1)
    r_idx = (slot_ustart[inst_slot[rs]] + rl).clamp(max=U_cap - 1)
    row_wl_u = slot_form_u[r_idx].masked_fill(~(rv & inst_valid[rs])[:, None], 0.0)
    return u_atom, row_wl_u


@torch.no_grad()
def precompute_form_atoms_gpu(
    raw: dict[str, torch.Tensor],
    physical: dict[str, torch.Tensor],
    *,
    a_max: int = 80,
) -> torch.Tensor:
    """Unpack model-independent per-formula fragment atom bitmasks `(U, a_max)` ONCE on GPU."""
    dev = raw["frag_lo"].device
    if "formula_mol" in physical:
        U = int(physical["formula_mol"].shape[0])
    elif "n_formulas" in physical:
        U = int(physical["n_formulas"])
    else:
        U = max(1, int(physical["row_formula"].max().item()) + 1)

    f_lo = raw["frag_lo"]
    f_hi = raw["frag_hi"]
    F_tot = f_lo.shape[0]
    fm, _, fv, _ = segments(raw["m_frags"].long(), F_tot)
    nu = raw["m_formulas"].long()
    ustart = torch.cumsum(nu, dim=0) - nu
    f_u = (ustart[fm] + raw["frag_formula"].long()).clamp(0, U - 1)

    form_cnt = torch.zeros((U, a_max), dtype=torch.float32, device=dev)
    n_lo = min(a_max, 64)
    bits_lo = torch.arange(n_lo, device=dev, dtype=torch.int64)
    bits_hi = torch.arange(max(0, a_max - 64), device=dev, dtype=torch.int64)
    chunk = 65536
    for f0 in range(0, F_tot, chunk):
        f1 = min(f0 + chunk, F_tot)
        fv_c = fv[f0:f1]
        fu_c = f_u[f0:f1]
        lo_m = ((f_lo[f0:f1, None] >> bits_lo[None, :]) & 1).float()
        if a_max > 64:
            hi_m = ((f_hi[f0:f1, None] >> bits_hi[None, :]) & 1).float()
            bits_c = torch.cat((lo_m, hi_m), dim=-1)
        else:
            bits_c = lo_m
        form_cnt.index_add_(0, fu_c, bits_c * fv_c[:, None].float())
    return (form_cnt > 0.5).float()


@torch.no_grad()
def build_head2_frags_from_head1(
    fwd_ev: dict[str, torch.Tensor],
    raw: dict[str, torch.Tensor],
    physical: dict[str, torch.Tensor],
    grid_peak_idx: torch.Tensor,  # (B_q, C, P) int64 (-1 where invalid)
    cand_mol: torch.Tensor,  # (B_q, C) int64
    cand_valid: torch.Tensor,  # (B_q, C) bool
    a_max: int = 80,
    *,
    use_real_frag_atoms: bool = False,
    precomputed_form_atoms: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Derive `(frag_code (B_q, C, P), frag_stat (B_q, C, P, 3), frag_atoms (B_q, C, P, A_max))`
    directly on GPU from Head 1's matched `supported`, `dmz_ppm`, `log_p_det_peak` & molecule bitmasks.

    Zero duplicate fragment matching pass!
    When `use_real_frag_atoms=True` (SpecUni v7-arch Upgrade 0), projects the actual Head-1 matched
    fragment atom bitmasks (`raw["frag_lo"]` / `raw["frag_hi"]`, probability-weighted by `ew`) onto
    `(B_q, C, P, A_max)` instead of marking all heavy atoms of the molecule.
    """
    B_q, C, P = grid_peak_idx.shape
    dev = grid_peak_idx.device
    Q = fwd_ev["supported"].shape[0]
    gp_ok = (grid_peak_idx >= 0) & cand_valid[:, :, None]
    gp_safe = grid_peak_idx.clamp(0, Q - 1)

    supp = (fwd_ev["supported"][gp_safe] > 0.5) & gp_ok
    dmz = fwd_ev["dmz_ppm"][gp_safe] * supp.float()
    lpd = fwd_ev["log_p_det_peak"][gp_safe].clamp(-15.0, 0.0) * supp.float()
    gain = fwd_ev["gain"][gp_safe].asinh() * supp.float()

    # Encode matched peaks with clean fragment code 1 (hit) and 0 (unmatched), plus continuous stats
    frag_code = supp.long()
    frag_stat = torch.stack([(-lpd / 5.0).clamp(0.0, 3.0), gain.clamp(0.0, 4.0), dmz.clamp(-2.0, 2.0)], dim=-1)

    na = raw["m_atoms"].long()
    cm_safe = cand_mol.clamp(0, na.shape[0] - 1)
    a_ar = torch.arange(a_max, device=dev)[None, None, None, :]
    mol_a_ok = a_ar < na[cm_safe][:, :, None, None].clamp(max=a_max)

    if (
        not use_real_frag_atoms
        or "e_peak" not in fwd_ev
        or "e_row" not in fwd_ev
        or "ew" not in fwd_ev
        or "real_e" not in fwd_ev
        or "frag_lo" not in raw
        or "row_formula" not in physical
    ):
        frag_atoms = supp[:, :, :, None] & mol_a_ok
        return frag_code, frag_stat, frag_atoms

    # Upgrade 0: exact Head-1 matched fragment atom bitmask projection (zero GPU->CPU sync!)
    if precomputed_form_atoms is not None:
        form_atoms = precomputed_form_atoms
        U = int(form_atoms.shape[0])
    else:
        form_atoms = precompute_form_atoms_gpu(raw, physical, a_max=a_max)
        U = int(form_atoms.shape[0])

    # Probability-weighted projection of matched edges onto each observed peak q in [0, Q)
    e_peak = fwd_ev["e_peak"].long()
    e_row = fwd_ev["e_row"].long()
    ew = fwd_ev["ew"].float()
    real_e = fwd_ev["real_e"].bool()
    row_form = physical["row_formula"].long().clamp(0, U - 1)
    e_form = row_form[e_row.clamp(0, row_form.shape[0] - 1)]
    e_w = torch.where(real_e, ew, torch.zeros_like(ew))
    ep_safe = torch.where(real_e, e_peak.clamp(0, Q - 1), torch.zeros_like(e_peak))

    chunk = 65536
    peak_atom_prob = torch.zeros((Q, a_max), dtype=torch.float32, device=dev)
    E_tot = e_peak.shape[0]
    for e0 in range(0, E_tot, chunk):
        e1 = min(e0 + chunk, E_tot)
        peak_atom_prob.index_add_(0, ep_safe[e0:e1], e_w[e0:e1, None] * form_atoms[e_form[e0:e1]])

    gp_prob = peak_atom_prob[gp_safe]  # (B_q, C, P, a_max)
    p_max_prob = gp_prob.amax(dim=-1, keepdim=True)
    thresh = (0.5 * p_max_prob).clamp(min=1e-6, max=0.25)
    real_mask = (gp_prob >= thresh) & (p_max_prob > 1e-6)
    has_bits = real_mask.any(dim=-1, keepdim=True)
    frag_atoms = torch.where(has_bits, real_mask, mol_a_ok) & supp[:, :, :, None] & mol_a_ok
    return frag_code, frag_stat, frag_atoms


def water_fill_peak_budgets(
    n_pk_bs: torch.Tensor,
    bag_s_valid: torch.Tensor,
    p_max: int,
) -> torch.Tensor:
    """Exact discrete water-filling of `p_max` peak slots across valid scans in each bag.

    Guarantees `0 <= take[b, s] <= n_pk_bs[b, s]` and `take[b].sum() == min(n_pk_bs[b].sum(), p_max)`
    with zero wasted padding slots whenever total peaks >= `p_max`.
    """
    n_pk_masked = torch.where(bag_s_valid, n_pk_bs.clamp(min=0), torch.zeros_like(n_pk_bs))
    B_q, s_max = n_pk_masked.shape
    if p_max <= 0 or B_q == 0 or s_max == 0:
        return torch.zeros_like(n_pk_masked)
    n_pk_cpu = n_pk_masked.detach().cpu().tolist()
    val_cpu = bag_s_valid.detach().cpu().tolist()
    out_rows: list[list[int]] = []
    for b in range(B_q):
        lens = n_pk_cpu[b]
        vrow = val_cpu[b]
        valid_pos = [s for s in range(s_max) if vrow[s] and lens[s] > 0]
        tot = sum(lens[s] for s in valid_pos)
        if tot <= p_max:
            out_rows.append([lens[s] if vrow[s] else 0 for s in range(s_max)])
            continue
        take = [0] * s_max
        order = sorted(valid_pos, key=lambda s: (lens[s], s))
        rem_budget = int(p_max)
        m = len(order)
        for k, s_pos in enumerate(order):
            rem_scans = m - k
            share = rem_budget // rem_scans
            if lens[s_pos] <= share:
                take[s_pos] = lens[s_pos]
                rem_budget -= lens[s_pos]
            else:
                extra = rem_budget - share * rem_scans
                cutoff = m - extra
                for j in range(k, m):
                    sj = order[j]
                    take[sj] = share + (1 if j >= cutoff else 0)
                rem_budget = 0
                break
        out_rows.append(take)
    return torch.tensor(out_rows, dtype=n_pk_bs.dtype, device=n_pk_bs.device)


def build_spec_bag_tensors_gpu(
    raw: dict[str, torch.Tensor],
    shape,
    bag_scans: torch.Tensor,  # (B_q, S_max) int64 unique spectrum index in raw (-1 where pad)
    bag_s_valid: torch.Tensor,  # (B_q, S_max) bool
    p_max: int = 160,
    s_max: int = 12,
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """Assemble dense `(B_q, P)` spectrum bag tensors on GPU directly from `raw`'s unique spectra.

    Returns `(spec_batch, bag_peak_to_uspec_local (B_q, P, 2))` where the second tensor gives
    `(scan_pos_in_bag, local_peak_idx)` so `grid_peak_idx (B_q, C, P)` maps cleanly into Head 1's `(Q,)`!
    """
    dev = raw["n"].device
    B_q = bag_scans.shape[0]
    s_max = int(bag_s_valid.shape[1])
    Su = int(shape.uspectra)
    s_peaks = raw["s_peaks"].long()
    s_pstart = torch.cumsum(s_peaks, dim=0) - s_peaks  # (Su,)

    mz = torch.zeros((B_q, p_max), dtype=torch.float64, device=dev)
    pmz = torch.zeros((B_q, p_max), dtype=torch.float32, device=dev)
    w = torch.zeros((B_q, p_max), dtype=torch.float32, device=dev)
    peak_valid = torch.zeros((B_q, p_max), dtype=torch.bool, device=dev)
    scan_idx = torch.zeros((B_q, p_max), dtype=torch.long, device=dev)
    adduct = torch.zeros((B_q, p_max), dtype=torch.long, device=dev)
    polarity = torch.zeros((B_q, p_max), dtype=torch.long, device=dev)
    ce = torch.full((B_q, p_max, MAX_CE_VALUES), float("nan"), dtype=torch.float32, device=dev)
    ann = torch.zeros((B_q, p_max, N_ANN), dtype=torch.int16, device=dev)
    # Mark all real peaks as subformula-eligible when exact ann isn't precomputed (overridden when ann is supplied)
    peak_scan_local = torch.full((B_q, p_max, 2), -1, dtype=torch.long, device=dev)

    s_add = torch.zeros((B_q, s_max), dtype=torch.long, device=dev)
    s_pol = torch.zeros((B_q, s_max), dtype=torch.long, device=dev)
    s_ce = torch.full((B_q, s_max, MAX_CE_VALUES), float("nan"), dtype=torch.float32, device=dev)
    s_energy = torch.zeros((B_q, s_max, 4), dtype=torch.float32, device=dev)

    # Vectorized per-bag filling (B_q <= 16, S_max <= 12 -> < 0.2 ms total)
    sp_safe = bag_scans.clamp(0, Su - 1)
    s_add = torch.where(bag_s_valid, raw["s_adduct"][sp_safe].long(), 0)
    s_pol = torch.where(bag_s_valid, (raw["s_charge"][sp_safe] > 0).long() + 1, 0)
    s_ce = torch.where(bag_s_valid[:, :, None], raw["s_ce"][sp_safe].float(), float("nan"))

    # Full untruncated per-scan Precursor & M+1/M+2 Isotope + BPI summary (100% candidate-independent & domain-free)
    from casmi.specuni.model import compute_scan_obs_stats

    up_spec, _, up_valid, _ = segments(s_peaks, int(shape.upeaks))
    u_bpi_rel = None
    if "s_bpi" in raw:
        bpi_u = torch.log1p(raw["s_bpi"].float().clamp(min=0.0))
        bpi_bs = torch.where(bag_s_valid, bpi_u[sp_safe], torch.zeros((B_q, s_max), dtype=torch.float32, device=dev))
        bpi_cnt = bag_s_valid.float().sum(dim=1, keepdim=True).clamp(min=1.0)
        bpi_mean = bpi_bs.sum(dim=1, keepdim=True) / bpi_cnt
        rel_bpi_bs = torch.where(bag_s_valid, ((bpi_bs - bpi_mean) / 5.0).clamp(-1.0, 1.0), torch.zeros_like(bpi_bs))
    else:
        rel_bpi_bs = None
    _, u_prec_iso = compute_scan_obs_stats(
        raw["p_mz"],
        raw["p_w"],
        up_valid & (raw["p_w"] > 0),
        up_spec,
        raw["s_pmz"],
        raw["s_charge"],
        Su,
        rel_log_bpi=u_bpi_rel,
        presorted=True,
    )
    s_prec_iso = torch.where(bag_s_valid[:, :, None], u_prec_iso[sp_safe], torch.zeros((B_q, s_max, 6), dtype=torch.float32, device=dev))
    if rel_bpi_bs is not None:
        s_prec_iso = s_prec_iso.clone()
        s_prec_iso[..., 5] = rel_bpi_bs

    n_pk_bs = torch.where(bag_s_valid, s_peaks[sp_safe], 0)  # (B_q, s_max)
    # Exact water-filling so sum(take) == min(sum(lens), p_max) with zero wasted padding slots
    take_bs = water_fill_peak_budgets(n_pk_bs, bag_s_valid, p_max)

    p_mz_all = raw["p_mz"]
    p_w_all = raw["p_w"].float()
    s_pmz_all = raw["s_pmz"].float()

    for b in range(B_q):
        cur = 0
        for s_pos in range(s_max):
            if not bool(bag_s_valid[b, s_pos]):
                continue
            nk = int(take_bs[b, s_pos].item())
            if nk <= 0 or cur >= p_max:
                continue
            nk = min(nk, p_max - cur)
            usp = int(sp_safe[b, s_pos].item())
            p0 = int(s_pstart[usp].item())
            # Take top-nk peaks by weight if truncated
            full_nk = int(s_peaks[usp].item())
            if nk < full_nk:
                sub_w = p_w_all[p0 : p0 + full_nk]
                loc_idx = torch.topk(sub_w, k=nk, largest=True).indices.sort().values
            else:
                loc_idx = torch.arange(nk, device=dev)
            g_idx = p0 + loc_idx
            sl = slice(cur, cur + nk)
            mz[b, sl] = p_mz_all[g_idx].double()
            w[b, sl] = p_w_all[g_idx]
            pmz[b, sl] = s_pmz_all[usp]
            peak_valid[b, sl] = True
            scan_idx[b, sl] = s_pos
            adduct[b, sl] = s_add[b, s_pos]
            polarity[b, sl] = s_pol[b, s_pos]
            ce[b, sl] = s_ce[b, s_pos]
            ann[b, sl, A_MATCHED] = 1
            peak_scan_local[b, sl, 0] = s_pos
            peak_scan_local[b, sl, 1] = loc_idx
            cur += nk

    spec_batch = {
        "mz": mz,
        "pmz": pmz,
        "w": w,
        "peak_valid": peak_valid,
        "scan_idx": scan_idx,
        "adduct": adduct,
        "polarity": polarity,
        "ce": ce,
        "s_valid": bag_s_valid,
        "s_add": s_add,
        "s_pol": s_pol,
        "s_ce": s_ce,
        "s_energy": s_energy,
        "s_prec_iso": s_prec_iso,
        "ann": ann,
    }
    return spec_batch, peak_scan_local


class FastBagPacker:
    """Zero-overhead bag packer that caches `store.column_copies` ONCE and packs `right + perm` into ONE RaggedShape."""

    def __init__(
        self,
        store: PackedStore,
        spectra: PackedSpectra,
        *,
        adduct_map: np.ndarray | None = None,
        p_max: int = 160,
        library_sidecar=None,
        orig_local_idx: np.ndarray | None = None,
        denoise_cfg=None,
    ):
        from functools import partial

        from casmi.cache import random_access
        from casmi.e2s.kpack import GatheredStore, _copy_same
        from casmi.molstore import GROUPS

        self.store = store
        self.spectra = spectra
        self.adduct_map = adduct_map
        self.p_max = int(p_max)
        self.library_sidecar = library_sidecar
        self.orig_local_idx = orig_local_idx
        self.denoise_cfg = denoise_cfg if (denoise_cfg is not None and denoise_cfg.enabled) else None
        self._pack_count = 0

        # Advise MADV_RANDOM on all read-only memmaps so random molecule/scan reads do not trigger
        # 128 KB kernel readahead across 94 GB stores, and register them with `casmi.cache.release_random()`.
        mapped_bytes = 0
        for arr in getattr(store, "_mapped", {}).values():
            if isinstance(arr, np.memmap):
                random_access(arr)
                mapped_bytes += int(arr.nbytes)
        part = getattr(store, "part", None)
        if part is not None:
            for arr in getattr(part, "mapped", {}).values():
                if isinstance(arr, np.memmap):
                    random_access(arr)
                    mapped_bytes += int(arr.nbytes)
        for attr in ("mz", "w", "feat"):
            arr = getattr(spectra, attr, None)
            if isinstance(arr, np.memmap):
                random_access(arr)
                mapped_bytes += int(arr.nbytes)
        self._large_store = mapped_bytes > (512 * 1024 * 1024)

        if isinstance(store, GatheredStore):
            self._copies = None
        else:
            self._copies = store.column_copies(
                [name for group, names in GROUPS.items() if group is not None for name in names]
            )
            self._copies.append(
                ("code", partial(_copy_same, np.asarray(store.code).reshape(-1), np.asarray(store.code_off), 1))
            )
        # When denoising on the fly, drop precomputed peak feats so Head 1 recomputes exact features on denoised peaks
        self._pf = 0 if self.denoise_cfg is not None else (14 if spectra.feat is not None else 0)

    def _denoise_batch_spectra(self, specs_u: np.ndarray) -> tuple[PackedSpectra, np.ndarray]:
        """Denoise ONLY the unique scans in this batch (zero extra global RAM, bit-identical to denoise_packed_spectra)."""
        from casmi.specuni.denoise import denoise_scan

        sp = self.spectra
        off = sp.off
        mz_all = sp.mz
        w_all = sp.w
        pmz_all = sp.precursor_mz
        chg_all = sp.charge
        cfg = self.denoise_cfg

        n_u = len(specs_u)
        new_lens = np.zeros(n_u, dtype=np.int64)
        mz_chunks: list[np.ndarray] = []
        w_chunks: list[np.ndarray] = []
        idx_chunks: list[np.ndarray] = []
        for idx_u, s_g in enumerate(specs_u.tolist()):
            p0, p1 = int(off[s_g]), int(off[s_g + 1])
            if p1 <= p0:
                continue
            mz_o, w_o, loc_o = denoise_scan(
                mz_all[p0:p1],
                w_all[p0:p1],
                float(pmz_all[s_g]),
                cfg,
                charge=int(chg_all[s_g]),
            )
            new_lens[idx_u] = len(loc_o)
            mz_chunks.append(mz_o)
            w_chunks.append(w_o)
            idx_chunks.append(loc_o)

        new_off = np.r_[0, np.cumsum(new_lens)].astype(np.int64)
        new_mz = np.concatenate(mz_chunks).astype(np.float64) if mz_chunks else np.zeros(0, dtype=np.float64)
        new_w = np.concatenate(w_chunks).astype(np.float32) if w_chunks else np.zeros(0, dtype=np.float32)
        orig_loc = np.concatenate(idx_chunks).astype(np.int64) if idx_chunks else np.zeros(0, dtype=np.int64)

        def _sl(arr):
            return None if arr is None else np.asarray(arr)[specs_u]

        mini_sp = PackedSpectra(
            mz=new_mz,
            w=new_w,
            off=new_off,
            feat=None,
            adduct_id=_sl(sp.adduct_id),
            lib_id=_sl(sp.lib_id),
            domain_id=_sl(sp.domain_id),
            ce=_sl(sp.ce),
            precursor_mz=_sl(sp.precursor_mz),
            charge=_sl(sp.charge),
            carrier_mass=_sl(sp.carrier_mass),
            carrier_h=_sl(sp.carrier_h),
            kept=_sl(sp.kept),
        )
        return mini_sp, orig_loc

    def pack(
        self,
        bags: list[dict],
        *,
        c_max: int,
        s_max: int = 12,
        hits: int = 8,
        perm_b: int = 0,
        pin: bool = False,
    ) -> tuple[dict[str, torch.Tensor], object, dict[str, torch.Tensor]]:
        """Pack `bags` (plus optional `perm_b` real circularly-shifted perm bags) into ONE single RaggedShape."""
        from dataclasses import replace

        from casmi.e2s.kpack import COSTS, Costs, RaggedCollator, RaggedShape, first_unique

        B_r = len(bags)
        perm_bags = make_perm_bags(bags, b_p=perm_b) if (perm_b > 0 and B_r >= 2) else []
        B_p = len(perm_bags)
        all_bags = bags + perm_bags
        B_tot = B_r + B_p

        cand_row_global = np.full((B_tot, c_max), -1, dtype=np.int64)
        cand_valid = np.zeros((B_tot, c_max), dtype=np.bool_)
        cand_formula_id = np.full((B_tot, c_max), -1, dtype=np.int64)
        truth_idx = np.full((B_tot,), -1, dtype=np.int64)
        bag_has_truth = np.zeros((B_tot,), dtype=np.bool_)
        recip_partner_idx = np.full((B_r,), -1, dtype=np.int64)
        recip_mate_bag = np.full((B_r,), -1, dtype=np.int64)
        recip_group_to_bags: dict[int, list[int]] = {}
        for b_idx, bag_r in enumerate(bags):
            rp = int(bag_r.get("recip_partner_idx", -1))
            rg = bag_r.get("recip_group", None)
            if rp >= 0 and rg is not None:
                recip_partner_idx[b_idx] = rp
                recip_group_to_bags.setdefault(int(rg), []).append(b_idx)
        for _rg, b_list in recip_group_to_bags.items():
            if len(b_list) == 2:
                b0, b1 = b_list
                recip_mate_bag[b0] = b1
                recip_mate_bag[b1] = b0
        bag_spec_global = np.full((B_tot, s_max), -1, dtype=np.int64)
        bag_s_valid = np.zeros((B_tot, s_max), dtype=np.bool_)

        i_mol_g: list[int] = []
        i_spec_g: list[int] = []
        inst_bag_l: list[int] = []
        inst_cand_l: list[int] = []
        inst_group_l: list[int] = []
        inst_is_truth_l: list[bool] = []
        group_bag_l: list[int] = []
        group_spec_g_l: list[int] = []
        group_spos_l: list[int] = []
        bs_to_g = np.full((B_tot, s_max), -1, dtype=np.int64)

        kept = self.spectra.kept
        n_kept = len(kept)
        for b, bag in enumerate(all_bags):
            rows = [int(r) for r in bag["rows"][:c_max]]
            fids = [int(f) for f in bag["formula_ids"][:c_max]]
            scans = [int(s) for s in bag["spectra"][:s_max] if 0 <= int(s) < n_kept and kept[int(s)]]
            is_right = b < B_r
            t_idx = int(bag.get("truth_idx", -1)) if is_right else -1
            has_t = bool(bag.get("bag_has_truth", False)) and is_right and (0 <= t_idx < len(rows))
            truth_idx[b] = t_idx if has_t else -1
            bag_has_truth[b] = has_t

            for c, (r_g, fid) in enumerate(zip(rows, fids, strict=True)):
                cand_row_global[b, c] = r_g
                cand_valid[b, c] = True
                cand_formula_id[b, c] = fid

            for s_pos, s_g in enumerate(scans):
                bag_spec_global[b, s_pos] = s_g
                bag_s_valid[b, s_pos] = True
                g_id = len(group_bag_l)
                bs_to_g[b, s_pos] = g_id
                group_bag_l.append(b)
                group_spec_g_l.append(s_g)
                group_spos_l.append(s_pos)
                for c, r_g in enumerate(rows):
                    i_mol_g.append(r_g)
                    i_spec_g.append(s_g)
                    inst_bag_l.append(b)
                    inst_cand_l.append(c)
                    inst_group_l.append(g_id)
                    inst_is_truth_l.append(has_t and (c == t_idx))

        if not i_mol_g:
            s0 = int(np.flatnonzero(kept)[0])
            i_mol_g, i_spec_g = [0], [s0]
            inst_bag_l, inst_cand_l, inst_group_l, inst_is_truth_l = [0], [0], [0], [False]
            group_bag_l, group_spec_g_l, group_spos_l = [0], [s0], [0]
            bs_to_g[0, 0] = 0

        im_arr = np.asarray(i_mol_g, dtype=np.int64)
        is_arr = np.asarray(i_spec_g, dtype=np.int64)
        n_inst = len(im_arr)
        n_groups = len(group_bag_l)

        mols_u, _ = first_unique(im_arr)
        specs_u = np.unique(is_arr)
        m_map = {int(m): idx for idx, m in enumerate(mols_u.tolist())}
        s_map = {int(s): idx for idx, s in enumerate(specs_u.tolist())}

        batch_orig_local: np.ndarray | None = None
        if self.denoise_cfg is not None:
            pack_spectra, batch_orig_local = self._denoise_batch_spectra(specs_u)
            is_arr_pack = np.fromiter((s_map[int(s)] for s in is_arr.tolist()), dtype=np.int64, count=n_inst)
        else:
            pack_spectra = self.spectra
            is_arr_pack = is_arr

        costs = Costs.of(self.store, pack_spectra, im_arr, is_arr_pack)
        totals = np.r_[costs.mol.sum(0), costs.spec.sum(0), costs.inst.sum(0)]
        caps = dict(zip(COSTS, totals.tolist(), strict=True))
        # Power-of-2 bucket ALL Triton `tl.constexpr` dimensions (spectra, item_rows, peaks, edges)
        # so `match_likelihood` compiles ONCE per bucket (1.6ms vs 883ms recompile on every step!)
        def _p2(x: int, lo: int) -> int:
            v = max(int(x), lo)
            return 1 << (v - 1).bit_length()

        real_spectra = max(1, int(caps["spectra"]))
        real_item_rows = int(caps["item_rows"])
        real_peaks = int(caps["peaks"])
        caps["spectra"] = _p2(real_spectra + 1, 128) - 1
        caps["item_rows"] = _p2(real_item_rows + 1, 16384) - 1
        caps["peaks"] = _p2(real_peaks + 1, 4096) - 1
        # Expected matches/peak scales linearly with subformula density (`real_item_rows / real_spectra`).
        # Using unrounded `real_peaks` and `real_item_rows` avoids double power-of-2 inflation (+1 GiB VRAM on
        # high-peak light bags) while sizing heavy natural products (~20.5 edges/peak) for zero drops on pass 1.
        mean_formulas = real_item_rows / real_spectra
        epp_lo = max(10.0, float(hits) * 1.25)
        epp_hi = max(28.0, float(hits) * 3.5)
        epp_est = max(epp_lo, min(epp_hi, mean_formulas * 0.025))
        caps["edges"] = _p2(
            max(8192, int(real_peaks * epp_est) + 1, min(real_item_rows * 2, int(real_peaks * epp_hi) + 1)),
            16384,
        )
        shape = RaggedShape.from_caps(caps, row_len=256, chunk_len=256, peak_feats=self._pf)
        shape = replace(
            shape,
            rows=shape.rows + max(16, int(caps["mols"]) // 4),
            chunks=shape.chunks + max(32, int(caps["mols"]) // 2),
            spectra=caps["spectra"] + 1,
            item_rows=caps["item_rows"] + 1,
            peaks=caps["peaks"] + 1,
            edges=caps["edges"],
        )

        col = RaggedCollator.__new__(RaggedCollator)
        col.store, col.spectra, col.shape = self.store, pack_spectra, shape
        col.native_placement = False
        col.layout, col.nbytes = shape.layout()
        col._fields = [(k, d, s, o, o + int(np.prod(s)) * d.itemsize) for k, (d, s, o) in col.layout.items()]
        col._copies = self._copies
        col._peaks = [("p_mz", np.asarray(pack_spectra.mz), 1), ("p_w", np.asarray(pack_spectra.w), 1)]
        if self._pf:
            col._peaks.append(("p_feat", np.asarray(pack_spectra.feat).reshape(-1), self._pf))

        buf = col(im_arr, is_arr_pack)["buf"]
        self._pack_count += 1
        if self._large_store and (self._pack_count % 32 == 0):
            from casmi.cache import release_random

            release_random()
        raw_cpu = shape.views(buf)
        if self.adduct_map is not None:
            raw_cpu["s_adduct"][:] = torch.from_numpy(
                self.adduct_map[raw_cpu["s_adduct"].numpy().clip(0, len(self.adduct_map) - 1)]
            )

        cand_mol = np.zeros((B_tot, c_max), dtype=np.int64)
        for b in range(B_tot):
            for c in range(c_max):
                if cand_valid[b, c]:
                    cand_mol[b, c] = m_map.get(int(cand_row_global[b, c]), 0)
        bag_scans = np.full((B_tot, s_max), -1, dtype=np.int64)
        for b in range(B_tot):
            for s_pos in range(s_max):
                if bag_s_valid[b, s_pos]:
                    bag_scans[b, s_pos] = s_map.get(int(bag_spec_global[b, s_pos]), -1)

        physchem = extract_physchem_batch_from_raw(raw_cpu, int(shape.mols))

        S_cap = int(shape.spectra)
        inst_bag = torch.zeros(S_cap, dtype=torch.long)
        inst_cand = torch.zeros(S_cap, dtype=torch.long)
        inst_group = torch.full((S_cap,), n_groups, dtype=torch.long)
        inst_valid = torch.zeros(S_cap, dtype=torch.bool)
        inst_is_truth = torch.zeros(S_cap, dtype=torch.bool)
        inst_bag[:n_inst] = torch.tensor(inst_bag_l, dtype=torch.long)
        inst_cand[:n_inst] = torch.tensor(inst_cand_l, dtype=torch.long)
        inst_group[:n_inst] = torch.tensor(inst_group_l, dtype=torch.long)
        inst_valid[:n_inst] = True
        inst_is_truth[:n_inst] = torch.tensor(inst_is_truth_l, dtype=torch.bool)

        group_bag = torch.tensor(group_bag_l, dtype=torch.long)
        group_spec = torch.tensor([s_map[s] for s in group_spec_g_l], dtype=torch.long)
        group_spos = torch.tensor(group_spos_l, dtype=torch.long)
        group_real = torch.ones(n_groups, dtype=torch.bool)

        bag_scans_t = torch.from_numpy(bag_scans)
        bag_s_valid_t = torch.from_numpy(bag_s_valid)
        spec_batch_cpu, peak_scan_local_cpu = build_spec_bag_tensors_gpu(
            raw_cpu, shape, bag_scans_t, bag_s_valid_t, p_max=self.p_max, s_max=s_max
        )
        # Global physical scan ID for every peak in (B_tot, P) for Flash v3 LibrarySidecar lookup
        psl_np = peak_scan_local_cpu.numpy()
        p_spos_np = psl_np[..., 0]
        peak_sid_np = np.where(
            p_spos_np >= 0,
            bag_spec_global[np.arange(B_tot)[:, None], np.clip(p_spos_np, 0, s_max - 1)],
            -1,
        )
        p_loc_new = psl_np[..., 1]
        if batch_orig_local is not None:
            valid_p = (p_spos_np >= 0) & (p_loc_new >= 0)
            peak_orig_local_np = np.full_like(p_loc_new, -1)
            if valid_p.any():
                s_loc_np = bag_scans[np.arange(B_tot)[:, None], np.clip(p_spos_np, 0, s_max - 1)]
                peak_orig_local_np[valid_p] = batch_orig_local[
                    pack_spectra.off[s_loc_np[valid_p]] + p_loc_new[valid_p]
                ]
        elif self.orig_local_idx is not None:
            valid_p = (peak_sid_np >= 0) & (p_loc_new >= 0)
            peak_orig_local_np = np.full_like(p_loc_new, -1)
            if valid_p.any():
                peak_orig_local_np[valid_p] = self.orig_local_idx[
                    self.spectra.off[peak_sid_np[valid_p]] + p_loc_new[valid_p]
                ]
        else:
            peak_orig_local_np = p_loc_new
        gpeaks_cap = max(1, int(raw_cpu["s_peaks"].long()[group_spec].sum().item()))
        cm_flat = np.clip(cand_mol.reshape(-1), 0, max(0, int(shape.mols) - 1))
        cv_flat = cand_valid.reshape(-1)
        wl_f_cap = int(raw_cpu["m_frags"].numpy()[cm_flat][cv_flat].sum()) + 1
        wl_u_cap = int(raw_cpu["m_formulas"].numpy()[cm_flat][cv_flat].sum()) + 1

        perm_target_idx = np.asarray(
            [int(pb.get("perm_src_bag_idx", idx)) for idx, pb in enumerate(perm_bags)],
            dtype=np.int64,
        )
        meta_cpu: dict = {
            "b_right": B_r,
            "b_perm": B_p,
            "perm_target_idx": torch.from_numpy(perm_target_idx),
            "cand_row_global": cand_row_global,
            "peak_sid": peak_sid_np,
            "peak_orig_local": peak_orig_local_np,
            "physchem": physchem,
            "cand_mol": torch.from_numpy(cand_mol),
            "cand_valid": torch.from_numpy(cand_valid),
            "cand_formula_id": torch.from_numpy(cand_formula_id),
            "truth_idx": torch.from_numpy(truth_idx),
            "bag_has_truth": torch.from_numpy(bag_has_truth),
            "recip_partner_idx": torch.from_numpy(recip_partner_idx),
            "recip_mate_bag": torch.from_numpy(recip_mate_bag),
            "bag_scans": bag_scans_t,
            "bag_s_valid": bag_s_valid_t,
            "bs_to_g": torch.from_numpy(bs_to_g),
            "inst_to_bag": inst_bag,
            "inst_to_cand": inst_cand,
            "inst_group": inst_group,
            "inst_valid": inst_valid,
            "inst_is_truth": inst_is_truth,
            "group_bag": group_bag,
            "group_spec": group_spec,
            "group_spos": group_spos,
            "group_real": group_real,
            "bag_ion_feat": torch.zeros((B_tot, N_BAG_ION_FEATURES), dtype=torch.float32),
            "peak_scan_local": peak_scan_local_cpu,
            "gpeaks_cap": gpeaks_cap,
            "wl_f_cap": wl_f_cap,
            "wl_u_cap": wl_u_cap,
            **{f"sb_{k}": v for k, v in spec_batch_cpu.items()},
        }
        if self.library_sidecar is not None:
            from casmi.treecross.rag import assemble_sidecar_for_treecross

            bag_ids_r = np.asarray([int(b.get("bag_id", -1)) for b in bags], dtype=np.int64)
            lib_r = assemble_sidecar_for_treecross(
                self.library_sidecar,
                bag_ids_r,
                cand_row_global[:B_r],
                peak_sid_np[:B_r],
                peak_orig_local_np[:B_r],
                spec_batch_cpu["peak_valid"][:B_r].numpy(),
            )
            lib_all = assemble_perm_library_evidence(lib_r, B_p) if B_p > 0 else lib_r
            meta_cpu["lib_peak"] = lib_all.peak
            meta_cpu["lib_peak_valid"] = lib_all.peak_valid
            meta_cpu["lib_direct"] = lib_all.direct
            meta_cpu["lib_donor"] = lib_all.donor
            meta_cpu["lib_pair"] = lib_all.pair
            meta_cpu["lib_same_key"] = lib_all.same_key
            if lib_all.donor_valid is not None:
                meta_cpu["lib_donor_valid"] = lib_all.donor_valid
            if lib_all.flash_entropy is not None:
                meta_cpu["lib_flash_entropy"] = lib_all.flash_entropy
            if lib_all.same_metric_key is not None:
                meta_cpu["lib_same_metric_key"] = lib_all.same_metric_key
        if pin:
            raw_cpu = {k: v.pin_memory() if isinstance(v, torch.Tensor) else v for k, v in raw_cpu.items()}
            meta_cpu = {k: v.pin_memory() if isinstance(v, torch.Tensor) else v for k, v in meta_cpu.items()}
        return raw_cpu, shape, meta_cpu


def assemble_perm_library_evidence(lib_r, b_p: int):
    """Concatenate `B_r` right `LibraryEvidence` with `b_p` SwapGuard perm bags.

    On 50% of perm bags (`i % 2 == 0`), pairs shifted bag `j = (i + 1) % B_r`'s `peak`/`donor`
    with bag `i`'s candidates (`pair[i]`, `same_key=False`, `same_metric_key=False`) so
    `r_cross_swapguard_loss` actively crushes any candidate-popularity leak from `pair` Tanimoto.
    On the other 50% (`i % 2 == 1`), zeroes `peak_valid` and `donor_valid` (exact `library=None` parity).
    """
    from casmi.isoformer.library import LibraryEvidence

    b_r = int(lib_r.peak.shape[0])
    if b_p <= 0 or b_r < 2:
        return lib_r
    shift_j = [(i + 1) % b_r for i in range(b_p)]
    use_lib = torch.tensor([(i % 2 == 0) for i in range(b_p)], dtype=torch.bool, device=lib_r.peak.device)

    p_peak = lib_r.peak[shift_j].clone()
    p_pv = lib_r.peak_valid[shift_j] & use_lib[:, None, None]
    p_dir = lib_r.direct[shift_j] & use_lib[:, None, None]
    p_don = lib_r.donor[shift_j].clone()
    p_pair = lib_r.pair[:b_p].clone()
    p_sk = torch.zeros_like(lib_r.same_key[:b_p])

    p_peak = p_peak.masked_fill(~use_lib[:, None, None, None], 0)
    p_don = p_don.masked_fill(~use_lib[:, None, None], 0)
    p_pair = p_pair.masked_fill(~use_lib[:, None, None, None], 0)

    r_dv = (
        lib_r.donor_valid
        if lib_r.donor_valid is not None
        else torch.ones((b_r, lib_r.donor.shape[1]), dtype=torch.bool, device=lib_r.peak.device)
    )
    p_dv = r_dv[shift_j] & use_lib[:, None]
    p_fl = (
        lib_r.flash_entropy[shift_j].masked_fill(~use_lib[:, None], 0)
        if lib_r.flash_entropy is not None
        else None
    )
    p_smk = (
        torch.zeros_like(lib_r.same_metric_key[:b_p])
        if lib_r.same_metric_key is not None
        else None
    )

    return LibraryEvidence(
        peak=torch.cat([lib_r.peak, p_peak], dim=0),
        peak_valid=torch.cat([lib_r.peak_valid, p_pv], dim=0),
        direct=torch.cat([lib_r.direct, p_dir], dim=0),
        donor=torch.cat([lib_r.donor, p_don], dim=0),
        pair=torch.cat([lib_r.pair, p_pair], dim=0),
        same_key=torch.cat([lib_r.same_key, p_sk], dim=0),
        donor_valid=torch.cat([r_dv, p_dv], dim=0),
        flash_entropy=torch.cat([lib_r.flash_entropy, p_fl], dim=0) if p_fl is not None else None,
        same_metric_key=torch.cat([lib_r.same_metric_key, p_smk], dim=0) if p_smk is not None else None,
    )


def pack_bags_to_raw(
    bags: list[dict],
    store: PackedStore,
    spectra: PackedSpectra,
    *,
    c_max: int,
    s_max: int = 12,
    hits: int = 8,
    adduct_map: np.ndarray | None = None,
    perm_b: int = 0,
) -> tuple[dict[str, torch.Tensor], object, dict[str, torch.Tensor]]:
    """Convenience wrapper around `FastBagPacker`."""
    return FastBagPacker(store, spectra, adduct_map=adduct_map).pack(
        bags, c_max=c_max, s_max=s_max, hits=hits, perm_b=perm_b
    )


def make_perm_bags(bags: list[dict], b_p: int = 2) -> list[dict]:
    """Create strictly foreign wrong-spectrum bags by pairing each bag's candidates with a non-matching bag's scans.

    Prefers acquisition-matched foreign spectra (matching single-scan vs multi-scan and adduct/polarity when
    available), falling back to any non-colliding foreign bag. Excludes any donor bag whose:
      1. `recip_group` matches the target bag (same reciprocal isomer pair),
      2. truth `row` appears anywhere in the target bag's candidate `rows`, OR
      3. true owner `truth_kh` / `truth_key` appears anywhere in the target bag's `cand_khs` / `cand_keys`
         (including absent bags and stereoisomer/tautomer alternate drawings).
    """
    B = len(bags)
    if B < 2:
        return []
    k = min(B, max(2, b_p))
    out = []
    for i in range(k):
        rg_i = bags[i].get("recip_group", None)
        rows_i = set(int(r) for r in bags[i]["rows"])
        khs_i = set(bags[i]["cand_khs"]) if "cand_khs" in bags[i] else None
        keys_i = set(bags[i]["cand_keys"]) if "cand_keys" in bags[i] else None
        is_1scan_i = len(bags[i].get("spectra") or ()) <= 1
        adduct_i = bags[i].get("adduct", None)
        pol_i = adduct_i[-1] if isinstance(adduct_i, str) and adduct_i else None

        best_bag = None
        best_score = -1
        for off in range(1, B):
            j = (i + off) % B
            rg_j = bags[j].get("recip_group", None)
            if rg_i is not None and rg_j is not None and int(rg_i) == int(rg_j):
                continue
            tj = int(bags[j].get("truth_idx", -1))
            if 0 <= tj < len(bags[j]["rows"]) and int(bags[j]["rows"][tj]) in rows_i:
                continue
            tkh_j = bags[j].get("truth_kh", None)
            if khs_i is not None and tkh_j is not None and tkh_j in khs_i:
                continue
            tkey_j = bags[j].get("truth_key", None)
            if keys_i is not None and tkey_j is not None and tkey_j in keys_i:
                continue
            # Prefer acquisition-matched foreign spectra (polarity/adduct + 1-scan vs multi-scan)
            sc = 0
            if (len(bags[j].get("spectra") or ()) <= 1) == is_1scan_i:
                sc += 1
            adduct_j = bags[j].get("adduct", None)
            if adduct_i is not None and adduct_j is not None:
                if adduct_i == adduct_j:
                    sc += 2
                elif pol_i is not None and isinstance(adduct_j, str) and adduct_j and adduct_j[-1] == pol_i:
                    sc += 1
            if sc > best_score:
                best_score = sc
                best_bag = bags[j]
                if sc >= 3:
                    break
        if best_bag is None:
            continue
        out.append(
            {
                "bag_id": bags[i].get("bag_id", i),
                "qid": bags[i].get("qid", i),
                "rows": bags[i]["rows"],
                "formula_ids": bags[i]["formula_ids"],
                "spectra": best_bag["spectra"],
                "truth_idx": bags[i].get("truth_idx", -1),
                "bag_has_truth": bags[i].get("bag_has_truth", False),
                "perm_src_bag_idx": int(i),
            }
        )
    return out


def apply_single_scan_bag_dropout(
    bags: list[dict],
    prob: float,
    rng: np.random.Generator,
) -> list[dict]:
    """Training-only single-scan bag-dropout: with probability `prob`, reduce multi-scan bags to 1 random scan."""
    p = float(prob)
    if p <= 0.0 or not bags:
        return bags
    out: list[dict] = []
    for bag in bags:
        scans = bag.get("spectra")
        if scans is not None and len(scans) > 1 and float(rng.random()) < p:
            pick = int(rng.integers(0, len(scans)))
            out.append({**bag, "spectra": [scans[pick]]})
        else:
            out.append(bag)
    return out


def _apply_intensity_warp_gpu(
    raw: dict[str, torch.Tensor],
    shape,
    spec_batch: dict[str, torch.Tensor] | None,
    bag_scans: torch.Tensor,
    bag_s_valid: torch.Tensor,
    peak_scan_local: torch.Tensor | None,
    *,
    prob: float,
    gamma_lo: float = 0.6,
    gamma_hi: float = 1.6,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor] | None]:
    """Training-only per-unique-scan power-law intensity warp `w -> normalize(w^gamma)` (zero host syncs).

    Applied consistently to `raw['p_w']` (feeding Head-1 `peak_w` & `gpu_peak_features`) AND
    `spec_batch['w']` / `spec_batch['s_prec_iso']` (feeding Head-2 & Head-3 `PeakResidualDuelBlock`).
    """
    if prob <= 0.0 or int(shape.uspectra) <= 0:
        return raw, spec_batch
    dev = raw["p_w"].device
    Su = int(shape.uspectra)
    s_peaks = raw["s_peaks"].long()
    up_spec, _, up_valid, _ = segments(s_peaks, int(shape.upeaks))

    do_warp = torch.rand(Su, device=dev) < float(prob)
    gamma_rand = float(gamma_lo) + (float(gamma_hi) - float(gamma_lo)) * torch.rand(Su, device=dev)
    gamma_u = torch.where(do_warp, gamma_rand, torch.ones_like(gamma_rand))

    p_w_orig = raw["p_w"].float()
    up_pos = up_valid & (p_w_orig > 0.0)
    up_spec_safe = up_spec.clamp(0, max(0, Su - 1))
    g_p = gamma_u[up_spec_safe]
    w_pow = torch.where(up_pos, p_w_orig.clamp(min=1e-7).pow(g_p), torch.zeros_like(p_w_orig))

    scan_sum = torch.zeros(Su, dtype=torch.float32, device=dev)
    scan_sum.scatter_add_(0, up_spec_safe, w_pow)
    denom = scan_sum[up_spec_safe].clamp(min=1e-12)
    w_norm = torch.where(up_pos, w_pow / denom, torch.zeros_like(w_pow))

    raw_out = dict(raw)
    raw_out["p_w"] = w_norm.to(raw["p_w"].dtype)

    if spec_batch is None or peak_scan_local is None:
        return raw_out, spec_batch

    sb_out = dict(spec_batch)
    s_pstart = torch.cumsum(s_peaks, dim=0) - s_peaks
    p_spos = peak_scan_local[..., 0]
    p_loc = peak_scan_local[..., 1]
    p_ok = (p_spos >= 0) & (p_loc >= 0)
    s_cap = int(bag_scans.shape[1])
    u_s = bag_scans.gather(1, p_spos.clamp(0, max(0, s_cap - 1))).clamp(0, max(0, Su - 1))
    g_idx = (s_pstart[u_s] + p_loc.clamp(min=0)).clamp(0, max(0, w_norm.shape[0] - 1))
    sb_out["w"] = torch.where(p_ok, w_norm[g_idx], torch.zeros_like(sb_out["w"]))

    if "s_prec_iso" in sb_out:
        from casmi.specuni.model import compute_scan_obs_stats

        _, u_prec_iso = compute_scan_obs_stats(
            raw_out["p_mz"],
            raw_out["p_w"],
            up_pos,
            up_spec,
            raw_out["s_pmz"],
            raw_out["s_charge"],
            Su,
            rel_log_bpi=None,
            presorted=True,
        )
        sp_safe = bag_scans.clamp(0, max(0, Su - 1))
        s_prec_new = torch.where(
            bag_s_valid[:, :, None],
            u_prec_iso[sp_safe],
            torch.zeros_like(sb_out["s_prec_iso"]),
        )
        # Preserve relative log-BPI channel (index 5) which is independent of within-scan intensity warp
        s_prec_new = s_prec_new.clone()
        s_prec_new[..., 5] = sb_out["s_prec_iso"][..., 5]
        sb_out["s_prec_iso"] = s_prec_new

    return raw_out, sb_out


def _sample_ce_drop_mask(
    Su_n: int,
    bag_scans: torch.Tensor,
    bag_s_valid: torch.Tensor,
    B_r: int,
    *,
    ce_drop_p: float,
    bag_ce_drop_p: float,
    device: torch.device,
) -> torch.Tensor:
    """Sample consistent per-unique-scan CE=NaN dropout mask without double-OR inflation.

    When `bag_ce_drop_p > 0`, draws ONE mutually-exclusive regime per right bag `u ~ U(0, 1)`:
      - `u < bag_ce_drop_p`: full-bag `0%-CE` dropout (all scans in bag dropped)
      - `bag_ce_drop_p <= u < min(1.0, bag_ce_drop_p + ce_drop_p)`: partial-scan CE dropout
        (each scan in bag independently dropped with prob 0.50)
      - `u >= bag_ce_drop_p + ce_drop_p`: native CE preserved (0 scans dropped)
    Example: `bag_ce_drop_p=0.35, ce_drop_p=0.15` -> 35% full-bag 0%-CE, 15% partial-scan,
    50% native CE preserved => exact 42.5% expected per-scan CE drop (never 75%!).
    When `bag_ce_drop_p == 0`, falls back to legacy per-scan `rand < ce_drop_p`.
    """
    if Su_n <= 0:
        return torch.zeros(0, dtype=torch.bool, device=device)
    if bag_ce_drop_p <= 0.0 or B_r <= 0:
        if ce_drop_p > 0.0:
            return torch.rand(Su_n, device=device) < float(ce_drop_p)
        return torch.zeros(Su_n, dtype=torch.bool, device=device)

    u_bag = torch.rand(B_r, device=device)
    full_bag = u_bag < float(bag_ce_drop_p)
    partial_bag = (u_bag >= float(bag_ce_drop_p)) & (u_bag < min(1.0, float(bag_ce_drop_p) + float(ce_drop_p)))

    bs_r = bag_scans[:B_r].long().clamp(0, max(0, Su_n - 1))
    sv_r = bag_s_valid[:B_r].bool()
    B_s = int(bs_r.shape[1])
    # Deduplicate shared unique scans by first-owning right bag (fixes v34 P2 shared-scan OR inflation!)
    flat_u = bs_r.reshape(-1)
    flat_v = sv_r.reshape(-1)
    flat_b = torch.arange(B_r, device=device, dtype=torch.long)[:, None].expand(B_r, B_s).reshape(-1)
    first_owner = torch.full((Su_n,), B_r, dtype=torch.long, device=device)
    first_owner.scatter_reduce_(
        0,
        flat_u,
        torch.where(flat_v, flat_b, torch.full_like(flat_b, B_r)),
        reduce="amin",
        include_self=True,
    )
    has_owner = first_owner < B_r
    owner_safe = first_owner.clamp(0, max(0, B_r - 1))
    scan_coin_u = torch.rand(Su_n, device=device) < 0.50
    return has_owner & (full_bag[owner_safe] | (partial_bag[owner_safe] & scan_coin_u))


def _apply_spec_bag_ce_dropout(
    spec_batch: dict[str, torch.Tensor],
    drop_u: torch.Tensor | None,
    bag_scans: torch.Tensor,
    bag_s_valid: torch.Tensor,
    n_uspectra: int,
    *,
    head1_only: bool = False,
) -> dict[str, torch.Tensor]:
    """Apply per-unique-scan CE=NaN dropout to dense spec_batch unless head1_only=True."""
    if drop_u is None or head1_only:
        return spec_batch
    out = dict(spec_batch)
    bs_u = bag_scans.clamp(0, max(0, int(n_uspectra) - 1))
    drop_bs = drop_u[bs_u] & bag_s_valid  # (B_tot, s_max)
    out["s_ce"] = torch.where(
        drop_bs[:, :, None], torch.full_like(out["s_ce"], float("nan")), out["s_ce"]
    )
    p_si = out["scan_idx"].clamp(0, max(0, drop_bs.shape[1] - 1))
    drop_bp = drop_bs.gather(1, p_si) & out["peak_valid"]
    out["ce"] = torch.where(
        drop_bp[:, :, None], torch.full_like(out["ce"], float("nan")), out["ce"]
    )
    return out


@dataclass
class SharedChunkContext:
    """100% model-independent GPU tensors for one chunk, computed ONCE and shared across all `M` ensemble models."""

    batch: dict[str, torch.Tensor]
    physical: dict[str, torch.Tensor]
    mol_bond_adj: torch.Tensor
    mol_is_hetero: torch.Tensor
    mol_n_frags: torch.Tensor
    u_atom_cand: torch.Tensor
    row_wl_u: torch.Tensor
    spec_batch: dict[str, torch.Tensor]
    group_inst: torch.Tensor
    group_valid: torch.Tensor
    gpeak_group: torch.Tensor
    gpeak_valid: torch.Tensor
    gp_idx: torch.Tensor
    rep_inst: torch.Tensor
    rep_gp: torch.Tensor
    grid_peak_idx: torch.Tensor
    precomputed_match: object = None
    match_edges: int = 0
    match_hits: int = 8
    overflow_stats: dict[str, int] | None = None
    form_atoms: torch.Tensor | None = None
    mol_spd_arom: tuple[torch.Tensor, torch.Tensor] | None = None
    nl_static_feat: torch.Tensor | None = None


@torch.no_grad()
def prepare_shared_chunk_gpu(
    raw: dict[str, torch.Tensor],
    shape,
    meta: dict[str, torch.Tensor],
    *,
    a_max: int = 80,
    p_max: int = 160,
    s_max: int = 12,
    hits: int = 8,
    need_form_atoms: bool = True,
    need_mol_spd_arom: bool = False,
    need_nl_static: bool = True,
    overflow_stats: dict[str, int] | None = None,
) -> SharedChunkContext:
    """Compute all model-independent GPU tensors for one chunk ONCE (`expand`, `peak_feat`, `mol_graph_aux`,
    `WL`, exact fp64 `compact_match`, bag/group alignment, `form_atoms`, and optional `MolGraphormer` SPD/arom).
    """
    from casmi.forward.kinetics import peak_features as gpu_peak_features
    from casmi.kernels.match_lik import compact_match_exact

    dev = raw["n"].device
    batch, physical = expand(raw, shape)
    if "peak_feat" not in batch:
        s_peaks = raw["s_peaks"].long()
        up_spec, _, up_valid, _ = segments(s_peaks, int(shape.upeaks))
        up_spec_pad = torch.where(up_valid, up_spec, int(s_peaks.shape[0]))
        up_feat = gpu_peak_features(
            raw["p_mz"].double(),
            raw["p_w"].float(),
            up_spec_pad,
            raw["s_pmz"].double(),
            s_peaks,
        )
        up_feat = torch.where(up_valid[:, None], up_feat, torch.zeros_like(up_feat))
        batch["peak_feat"] = up_feat[physical["peak_u"].long()]

    cand_mol = meta["cand_mol"]
    cand_valid = meta["cand_valid"]
    B_tot, C = cand_mol.shape
    S = int(shape.spectra)
    Q = int(shape.peaks)
    G = int(meta["group_bag"].shape[0])

    mol_bond_adj, mol_is_hetero, mol_n_frags = build_gpu_mol_graph_aux(raw, shape, a_max=a_max)
    u_atom_cand, row_wl_u = compute_wl_for_unified_batch(
        raw,
        shape,
        cand_mol,
        cand_valid,
        meta["inst_to_bag"],
        meta["inst_to_cand"],
        meta["inst_valid"],
        a_max=a_max,
        f_cap=meta.get("wl_f_cap"),
        u_cap=meta.get("wl_u_cap"),
    )

    precomputed_match, eff_edges, eff_hits, m_stats = compact_match_exact(
        batch | physical, edges=int(shape.edges), hits=hits
    )
    if overflow_stats is not None:
        for _k, _v in m_stats.items():
            overflow_stats[_k] = int(overflow_stats.get(_k, 0)) + int(_v)
    if m_stats["edge_overflow_remaining"] > 0:
        raise RuntimeError(
            f"SpecUni compact_match edge overflow persisted after retries: {m_stats} (edges={eff_edges}, hits={eff_hits})"
        )

    if "sb_mz" in meta and "peak_scan_local" in meta:
        spec_batch = {k[3:]: v for k, v in meta.items() if k.startswith("sb_")}
        peak_scan_local = meta["peak_scan_local"]
    else:
        spec_batch, peak_scan_local = build_spec_bag_tensors_gpu(
            raw, shape, meta["bag_scans"], meta["bag_s_valid"], p_max=p_max, s_max=s_max
        )

    inst_valid = meta["inst_valid"]
    inst_group = meta["inst_group"]
    inst_cand = meta["inst_to_cand"]

    gi_flat = torch.full(((G + 1) * C,), S - 1, dtype=torch.long, device=dev)
    gv_flat = torch.zeros(((G + 1) * C,), dtype=torch.bool, device=dev)
    slot_id = torch.where(inst_valid, inst_group.clamp(0, G) * C + inst_cand.clamp(0, C - 1), G * C)
    gi_flat.scatter_(0, slot_id, torch.where(inst_valid, torch.arange(S, device=dev), S - 1))
    gv_flat.scatter_(0, slot_id, inst_valid & (inst_group < G))
    group_inst = gi_flat[: G * C].view(G, C)
    group_valid = gv_flat[: G * C].view(G, C) & meta["group_real"][:, None]

    s_peaks = raw["s_peaks"].long()
    g_npk = torch.where(meta["group_real"], s_peaks[meta["group_spec"].clamp(0, shape.uspectra - 1)], 0)
    gpeaks_cap = int(meta["gpeaks_cap"]) if "gpeaks_cap" in meta else max(int(g_npk.sum().item()), 1)
    gpeak_group, gpeak_local, gpeak_valid, _ = segments(g_npk, gpeaks_cap)

    inst_isp = torch.where(inst_valid, raw["i_spec"].long(), 0)
    inst_npk = torch.where(inst_valid, s_peaks[inst_isp], 0)
    inst_pstart = torch.cumsum(inst_npk, dim=0) - inst_npk

    inst_rk = group_inst[gpeak_group, :]
    gp_idx = (inst_pstart[inst_rk] + gpeak_local[:, None]).clamp(max=Q - 1)
    first_v = group_valid.float().argmax(dim=-1)
    rep_inst = group_inst[torch.arange(G, device=dev), first_v]
    rep_gp = gp_idx[torch.arange(gpeaks_cap, device=dev), first_v[gpeak_group]]

    s_cap = int(meta["bag_s_valid"].shape[1])
    bs_to_g = meta["bs_to_g"]
    p_spos = peak_scan_local[..., 0]
    p_loc = peak_scan_local[..., 1]
    p_has = p_spos >= 0
    b_ar = torch.arange(B_tot, device=dev)[:, None]
    p_gid = torch.where(p_has, bs_to_g[b_ar, p_spos.clamp(0, s_cap - 1)], -1)
    p_gid_ok = p_gid >= 0
    p_inst = group_inst[p_gid.clamp(0, G - 1)]
    p_flat = (inst_pstart[p_inst] + p_loc[:, :, None].clamp(min=0)).clamp(0, Q - 1)
    P_cur = spec_batch["mz"].shape[1]
    grid_peak_idx = torch.where(
        p_gid_ok[:, None, :] & cand_valid[:, :, None],
        p_flat.transpose(1, 2),
        torch.full((B_tot, C, P_cur), -1, dtype=torch.long, device=dev),
    )

    form_atoms = (
        precompute_form_atoms_gpu(raw, physical, a_max=a_max)
        if (need_form_atoms and "frag_lo" in raw and "row_formula" in physical)
        else None
    )

    mol_spd_arom = None
    if need_mol_spd_arom:
        from casmi.specuni.model import compute_mol_spd_and_arom

        n_mols = int(shape.mols)
        a_ar = torch.arange(a_max, device=dev)[None, :]
        atom_valid = a_ar < batch["mol_atoms"].long()[:, None].clamp(max=a_max)
        mol_spd_arom = compute_mol_spd_and_arom(mol_bond_adj[:n_mols], atom_valid[:n_mols])

    nl_static_feat = None
    if need_nl_static:
        from casmi.treecross.model import NeutralLossPairBias

        nl_static_feat = NeutralLossPairBias.compute_static_features(
            spec_batch["mz"], spec_batch["pmz"], spec_batch["peak_valid"]
        )

    return SharedChunkContext(
        batch=batch,
        physical=physical,
        mol_bond_adj=mol_bond_adj,
        mol_is_hetero=mol_is_hetero,
        mol_n_frags=mol_n_frags,
        u_atom_cand=u_atom_cand,
        row_wl_u=row_wl_u,
        spec_batch=spec_batch,
        group_inst=group_inst,
        group_valid=group_valid,
        gpeak_group=gpeak_group,
        gpeak_valid=gpeak_valid,
        gp_idx=gp_idx,
        rep_inst=rep_inst,
        rep_gp=rep_gp,
        grid_peak_idx=grid_peak_idx,
        precomputed_match=precomputed_match,
        match_edges=eff_edges,
        match_hits=eff_hits,
        overflow_stats=m_stats,
        form_atoms=form_atoms,
        mol_spd_arom=mol_spd_arom,
        nl_static_feat=nl_static_feat,
    )


def run_unified_step_from_raw(
    model,
    raw: dict[str, torch.Tensor],
    shape,
    meta: dict[str, torch.Tensor],
    *,
    hits: int = 8,
    library=None,
    rag_library=None,
    chunk_k: int = 32,
    compute_perm: bool = False,
    shared_ctx: SharedChunkContext | None = None,
    overflow_stats: dict[str, int] | None = None,
):
    """Single-pass GPU forward over `B_tot = B_r + B_p` bags (ZERO GPU syncs, ZERO duplicate trunks/heads!).

    When `FastBagPacker.pack(..., perm_b=B_p)` packs `B_r` right bags + `B_p` real shifted-spectrum perm bags
    into ONE `RaggedShape`, this function runs MoleculeEncoder, FragmentCascade, IonizeSubHead, Head 1,
    MultiScanBagEncoder, Head 2, Head 3, and Head 4 ONCE and slices `[:B_r]` (right) and `[B_r:]` (perm).
    When `shared_ctx` is provided (from `prepare_shared_chunk_gpu`), reuses all model-independent GPU tensors
    across multiple ensemble models with 0.0 ULP exact parity.
    """
    from casmi.forward.kinetics import peak_features as gpu_peak_features
    from casmi.specuni.model import SpecUniOut

    dev = raw["n"].device
    cand_mol = meta["cand_mol"]
    cand_valid = meta["cand_valid"]
    B_tot, C = cand_mol.shape
    B_r = int(meta.get("b_right", B_tot))
    B_p = int(meta.get("b_perm", 0))
    inst_valid = meta["inst_valid"]
    inst_cand = meta["inst_to_cand"]

    if shared_ctx is not None:
        batch = shared_ctx.batch
        physical = shared_ctx.physical
        mol_bond_adj = shared_ctx.mol_bond_adj
        mol_is_hetero = shared_ctx.mol_is_hetero
        mol_n_frags = shared_ctx.mol_n_frags
        u_atom_cand = shared_ctx.u_atom_cand
        row_wl_u = shared_ctx.row_wl_u
        spec_batch = shared_ctx.spec_batch
        group_inst = shared_ctx.group_inst
        group_valid = shared_ctx.group_valid
        gpeak_group = shared_ctx.gpeak_group
        gpeak_valid = shared_ctx.gpeak_valid
        gp_idx = shared_ctx.gp_idx
        rep_inst = shared_ctx.rep_inst
        rep_gp = shared_ctx.rep_gp
        grid_peak_idx = shared_ctx.grid_peak_idx
        precomputed_match = shared_ctx.precomputed_match
        precomputed_form_atoms = shared_ctx.form_atoms
        precomputed_spd_arom = shared_ctx.mol_spd_arom
        nl_static_feat = shared_ctx.nl_static_feat
    else:
        iw_prob = float(getattr(model.cfg, "intensity_warp_prob", 0.0))
        if "sb_mz" in meta and "peak_scan_local" in meta:
            spec_batch = {k[3:]: v for k, v in meta.items() if k.startswith("sb_")}
            peak_scan_local = meta["peak_scan_local"]
        else:
            spec_batch = None
            peak_scan_local = None

        if model.training and iw_prob > 0.0:
            raw, spec_batch = _apply_intensity_warp_gpu(
                raw,
                shape,
                spec_batch,
                meta["bag_scans"],
                meta["bag_s_valid"],
                peak_scan_local,
                prob=iw_prob,
                gamma_lo=float(getattr(model.cfg, "intensity_warp_gamma_lo", 0.6)),
                gamma_hi=float(getattr(model.cfg, "intensity_warp_gamma_hi", 1.6)),
            )

        batch, physical = expand(raw, shape)
        if "peak_feat" not in batch:
            s_peaks = raw["s_peaks"].long()
            up_spec, _, up_valid, _ = segments(s_peaks, int(shape.upeaks))
            up_spec_pad = torch.where(up_valid, up_spec, int(s_peaks.shape[0]))
            up_feat = gpu_peak_features(
                raw["p_mz"].double(),
                raw["p_w"].float(),
                up_spec_pad,
                raw["s_pmz"].double(),
                s_peaks,
            )
            up_feat = torch.where(up_valid[:, None], up_feat, torch.zeros_like(up_feat))
            batch["peak_feat"] = up_feat[physical["peak_u"].long()]

        S = int(shape.spectra)
        Q = int(shape.peaks)
        G = int(meta["group_bag"].shape[0])

        mol_bond_adj, mol_is_hetero, mol_n_frags = build_gpu_mol_graph_aux(raw, shape, a_max=model.cfg.a_max)
        u_atom_cand, row_wl_u = compute_wl_for_unified_batch(
            raw,
            shape,
            cand_mol,
            cand_valid,
            meta["inst_to_bag"],
            inst_cand,
            inst_valid,
            a_max=model.cfg.a_max,
            f_cap=meta.get("wl_f_cap"),
            u_cap=meta.get("wl_u_cap"),
        )
        if spec_batch is None or peak_scan_local is None:
            spec_batch, peak_scan_local = build_spec_bag_tensors_gpu(
                raw, shape, meta["bag_scans"], meta["bag_s_valid"], p_max=model.cfg.p_max, s_max=model.cfg.s_max
            )

        inst_group = meta["inst_group"]
        gi_flat = torch.full(((G + 1) * C,), S - 1, dtype=torch.long, device=dev)
        gv_flat = torch.zeros(((G + 1) * C,), dtype=torch.bool, device=dev)
        slot_id = torch.where(inst_valid, inst_group.clamp(0, G) * C + inst_cand.clamp(0, C - 1), G * C)
        gi_flat.scatter_(0, slot_id, torch.where(inst_valid, torch.arange(S, device=dev), S - 1))
        gv_flat.scatter_(0, slot_id, inst_valid & (inst_group < G))
        group_inst = gi_flat[: G * C].view(G, C)
        group_valid = gv_flat[: G * C].view(G, C) & meta["group_real"][:, None]

        s_peaks = raw["s_peaks"].long()
        g_npk = torch.where(meta["group_real"], s_peaks[meta["group_spec"].clamp(0, shape.uspectra - 1)], 0)
        gpeaks_cap = int(meta["gpeaks_cap"]) if "gpeaks_cap" in meta else max(int(g_npk.sum().item()), 1)
        gpeak_group, gpeak_local, gpeak_valid, _ = segments(g_npk, gpeaks_cap)

        inst_isp = torch.where(inst_valid, raw["i_spec"].long(), 0)
        inst_npk = torch.where(inst_valid, s_peaks[inst_isp], 0)
        inst_pstart = torch.cumsum(inst_npk, dim=0) - inst_npk

        inst_rk = group_inst[gpeak_group, :]
        gp_idx = (inst_pstart[inst_rk] + gpeak_local[:, None]).clamp(max=Q - 1)
        first_v = group_valid.float().argmax(dim=-1)
        rep_inst = group_inst[torch.arange(G, device=dev), first_v]
        rep_gp = gp_idx[torch.arange(gpeaks_cap, device=dev), first_v[gpeak_group]]

        s_cap = int(meta["bag_s_valid"].shape[1])
        bs_to_g = meta["bs_to_g"]
        p_spos = peak_scan_local[..., 0]
        p_loc = peak_scan_local[..., 1]
        p_has = p_spos >= 0
        b_ar = torch.arange(B_tot, device=dev)[:, None]
        p_gid = torch.where(p_has, bs_to_g[b_ar, p_spos.clamp(0, s_cap - 1)], -1)
        p_gid_ok = p_gid >= 0
        p_inst = group_inst[p_gid.clamp(0, G - 1)]
        p_flat = (inst_pstart[p_inst] + p_loc[:, :, None].clamp(min=0)).clamp(0, Q - 1)
        P_cur = spec_batch["mz"].shape[1]
        grid_peak_idx = torch.where(
            p_gid_ok[:, None, :] & cand_valid[:, :, None],
            p_flat.transpose(1, 2),
            torch.full((B_tot, C, P_cur), -1, dtype=torch.long, device=dev),
        )
        precomputed_match = None
        precomputed_form_atoms = None
        precomputed_spd_arom = None
        nl_static_feat = None

    # 1. Shared Molecule Trunk ONCE (O(N_mol))
    mol_out = model.encode_molecules_once(
        batch,
        meta["physchem"],
        mol_bond_adj=mol_bond_adj,
        mol_is_hetero=mol_is_hetero,
        precomputed_spd_arom=precomputed_spd_arom,
    )

    # 2. Head 1: Forward-v5-v3 + top-32 absent ions ONCE (covers BOTH right and real perm instances!)
    # Training-only consistent per-unique-scan and/or whole-bag CE=NaN dropout for amortized latent CE_eff & 0%-CE robustness
    ce_orig: torch.Tensor | None = None
    drop_u: torch.Tensor | None = None
    ce_drop_p = float(getattr(model.cfg, "ce_drop_prob", 0.0))
    bag_ce_drop_p = float(getattr(model.cfg, "bag_ce_drop_prob", 0.0))
    if model.training and (ce_drop_p > 0.0 or bag_ce_drop_p > 0.0):
        Su_n = int(shape.uspectra)
        drop_u = _sample_ce_drop_mask(
            Su_n,
            meta["bag_scans"],
            meta["bag_s_valid"],
            B_r,
            ce_drop_p=ce_drop_p,
            bag_ce_drop_p=bag_ce_drop_p,
            device=dev,
        )
        ce_orig = batch["ce"]
        i_spec_s = raw["i_spec"].long().clamp(0, max(0, Su_n - 1))
        drop_inst = drop_u[i_spec_s]
        batch = dict(batch)
        batch["ce"] = torch.where(drop_inst[:, None], torch.full_like(ce_orig, float("nan")), ce_orig)

    eff_edges = (
        int(shared_ctx.match_edges)
        if (shared_ctx is not None and int(getattr(shared_ctx, "match_edges", 0)) > 0)
        else int(shape.edges)
    )
    eff_hits = int(getattr(shared_ctx, "match_hits", hits)) if shared_ctx is not None else int(hits)
    fwd_ev = model.run_head1_forward(
        mol_out,
        batch,
        physical,
        edges=eff_edges,
        hits=eff_hits,
        row_wl_u=row_wl_u,
        ce_orig=ce_orig,
        precomputed_match=precomputed_match,
        overflow_stats=overflow_stats,
    )

    spec_batch = _apply_spec_bag_ce_dropout(
        spec_batch,
        drop_u,
        meta["bag_scans"],
        meta["bag_s_valid"],
        int(shape.uspectra),
        head1_only=bool(getattr(model.cfg, "ce_drop_head1_only", False)),
    )

    frag_code, frag_stat, frag_atoms = build_head2_frags_from_head1(
        fwd_ev,
        raw,
        physical,
        grid_peak_idx,
        cand_mol,
        cand_valid,
        a_max=model.cfg.a_max,
        use_real_frag_atoms=model.cfg.use_real_frag_atoms,
        precomputed_form_atoms=precomputed_form_atoms,
    )

    # 5. Encode spectra ONCE on B_r right bags, and index shifted qp for B_p perm bags (ZERO duplicate spec trunk!)
    if B_p > 0 and B_r >= 2:
        spec_r = {k: v[:B_r] for k, v in spec_batch.items()}
        bif = meta.get("bag_ion_feat")
        bif_r = bif[:B_r] if bif is not None else None
        qp_r, zs_r, w_r, pv_r, sv_r, se_r = model.encode_spectrum_once(spec_r, bag_ion_feat=bif_r)
        shift_p = (torch.arange(B_p, device=dev) + 1) % B_r
        qp_tuple = (
            torch.cat([qp_r, qp_r[shift_p]], dim=0),
            torch.cat([zs_r, zs_r[shift_p]], dim=0),
            torch.cat([w_r, w_r[shift_p]], dim=0),
            torch.cat([pv_r, pv_r[shift_p]], dim=0),
            torch.cat([sv_r, sv_r[shift_p]], dim=0),
            torch.cat([se_r, se_r[shift_p]], dim=0),
        )
    else:
        qp_tuple = model.encode_spectrum_once(
            spec_batch, bag_ion_feat=meta.get("bag_ion_feat"), nl_static_feat=nl_static_feat
        )

    # 6. Single fused forward through Heads 2, 3, 4 over B_tot = B_r + B_p bags!
    if library is None and "lib_peak" in meta:
        from casmi.isoformer.library import LibraryEvidence

        library = LibraryEvidence(
            peak=meta["lib_peak"],
            peak_valid=meta["lib_peak_valid"],
            direct=meta["lib_direct"],
            donor=meta["lib_donor"],
            pair=meta["lib_pair"],
            same_key=meta["lib_same_key"],
            donor_valid=meta.get("lib_donor_valid"),
            flash_entropy=meta.get("lib_flash_entropy"),
            same_metric_key=meta.get("lib_same_metric_key"),
        )
    out_all = model.forward_unified(
        mol_out=mol_out,
        spec_batch=spec_batch,
        fwd_ev=fwd_ev,
        cand_mol=cand_mol,
        cand_valid=cand_valid,
        cand_formula_id=meta["cand_formula_id"],
        mol_bond_adj=mol_bond_adj,
        mol_is_hetero=mol_is_hetero,
        mol_n_frags=mol_n_frags,
        frag_code=frag_code,
        frag_stat=frag_stat,
        frag_atoms=frag_atoms,
        u_atom_cand=u_atom_cand,
        inst_to_bag=meta["inst_to_bag"],
        inst_to_cand=inst_cand,
        inst_valid=inst_valid,
        grid_peak_idx=grid_peak_idx,
        group_bag=meta["group_bag"],
        group_inst=group_inst,
        group_valid=group_valid,
        group_real=meta["group_real"],
        gpeak_group=gpeak_group,
        gpeak_valid=gpeak_valid,
        gp_idx=gp_idx,
        rep_inst=rep_inst,
        rep_gp=rep_gp,
        bag_ion_feat=meta.get("bag_ion_feat"),
        ion_obs=meta.get("ion_obs"),
        library=library,
        chunk_k=chunk_k,
        qp_precomputed=qp_tuple,
        presorted=True,
        nl_static_feat=nl_static_feat,
    )

    if B_p > 0:
        out_r = SpecUniOut(
            score=out_all.score[:B_r],
            ll_fwd=out_all.ll_fwd[:B_r],
            ll_ion=out_all.ll_ion[:B_r],
            r_cross=out_all.r_cross[:B_r],
            s_duel=out_all.s_duel[:B_r],
            A_neural=out_all.A_neural[:B_r],
            bag_spec_gate=out_all.bag_spec_gate[:B_r],
            z_absent=out_all.z_absent[:B_r] if out_all.z_absent is not None else None,
            p_absent=out_all.p_absent[:B_r] if out_all.p_absent is not None else None,
            h_cand=out_all.h_cand[:B_r],
            explained_bag=out_all.explained_bag[:B_r],
            unmatched_bag=out_all.unmatched_bag[:B_r],
            rel_logit=out_all.rel_logit,
            lib_out=out_all.lib_out,
            bilateral_ll_inst=out_all.bilateral_ll_inst,
            theta_ion=out_all.theta_ion,
            z_spec=out_all.z_spec[:B_r] if out_all.z_spec is not None else None,
            r_cross_0=out_all.r_cross_0[:B_r] if out_all.r_cross_0 is not None else None,
            r_rec=out_all.r_rec[:B_r] if out_all.r_rec is not None else None,
            r_gf=out_all.r_gf[:B_r] if out_all.r_gf is not None else None,
            ce_hat=out_all.ce_hat,
            ce_true_eff=out_all.ce_true_eff,
            ce_has_true=out_all.ce_has_true,
            s_bilat=out_all.s_bilat[:B_r] if out_all.s_bilat is not None else None,
            score_fwd_detached=(
                out_all.score_fwd_detached[:B_r] if out_all.score_fwd_detached is not None else None
            ),
        )
        perm_out = {
            "score_perm": out_all.score[B_r : B_r + B_p],
            "ll_fwd_perm": out_all.ll_fwd[B_r : B_r + B_p],
            "r_cross_perm": out_all.r_cross[B_r : B_r + B_p],
            "s_duel_perm": out_all.s_duel[B_r : B_r + B_p],
            "A_neural_perm": out_all.A_neural[B_r : B_r + B_p],
            "bag_spec_gate_perm": out_all.bag_spec_gate[B_r : B_r + B_p],
            "cand_valid_perm": cand_valid[B_r : B_r + B_p],
            "perm_target_idx": (
                meta["perm_target_idx"]
                if "perm_target_idx" in meta
                else torch.arange(B_p, dtype=torch.long, device=dev)
            ),
        }
        return out_r, perm_out

    if rag_library is not None:
        if getattr(model.cfg, "use_in_context_library", False):
            out_rag = model.forward_unified(
                mol_out=mol_out,
                spec_batch=spec_batch,
                fwd_ev=fwd_ev,
                cand_mol=cand_mol,
                cand_valid=cand_valid,
                cand_formula_id=meta["cand_formula_id"],
                mol_bond_adj=mol_bond_adj,
                mol_is_hetero=mol_is_hetero,
                mol_n_frags=mol_n_frags,
                frag_code=frag_code,
                frag_stat=frag_stat,
                frag_atoms=frag_atoms,
                u_atom_cand=u_atom_cand,
                inst_to_bag=meta["inst_to_bag"],
                inst_to_cand=inst_cand,
                inst_valid=inst_valid,
                grid_peak_idx=grid_peak_idx,
                group_bag=meta["group_bag"],
                group_inst=group_inst,
                group_valid=group_valid,
                group_real=meta["group_real"],
                gpeak_group=gpeak_group,
                gpeak_valid=gpeak_valid,
                gp_idx=gp_idx,
                rep_inst=rep_inst,
                rep_gp=rep_gp,
                bag_ion_feat=meta.get("bag_ion_feat"),
                ion_obs=meta.get("ion_obs"),
                library=rag_library,
                chunk_k=chunk_k,
                qp_precomputed=qp_tuple,
                presorted=True,
            )
        else:
            out_rag = model.forward_rag_from_base(
                h_base=out_all.h_base,
                qp=out_all.qp,
                w=meta["sb_w"],
                peak_valid=meta["sb_peak_valid"],
                cand_valid=meta["cand_valid"],
                cand_formula_id=meta["cand_formula_id"],
                ll_fwd=out_all.ll_fwd,
                ll_ion=out_all.ll_ion,
                s_duel=out_all.s_duel,
                explained_bag=out_all.explained_bag,
                unmatched_bag=out_all.unmatched_bag,
                bag_spec_gate=out_all.bag_spec_gate,
                library=rag_library,
                r_rec=out_all.r_rec,
                r_gf=out_all.r_gf,
                s_bilat=out_all.s_bilat,
                score_0=out_all.score,
            )
        return out_all, out_rag

    return out_all, None
