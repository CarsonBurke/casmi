"""SpecUni Error-Map Guided 1-Edit Search (`error-map-search`, `edit-not-write`).

Zero-training physics-guided discrete molecular editing:
1. Extract per-atom error map `e(a) = e_abs(a) - lam * e_supp(a)` directly from frozen
   `SpecUni v7-arch` (`use_real_frag_atoms=True`) Head-1 forward evidence:
   - `e_abs(a)`: predicted-but-absent bright ions (`top_p`, `top_valid`, `top_row`)
     projected onto real fragment atom bitmasks (`frag_lo`, `frag_hi`).
   - `e_supp(a)`: observed peaks (`peak_w`, `supported`) projected onto matched
     fragment atom bitmasks (`e_peak`, `e_row`, `ew`, `real_e`).
2. Propose formula-neutral 1-edit 2-switches (`casmi.generate.switch`) restricted to
   touch the top-K highest-error atoms `argmax_K e(a)` and ranked by site error score,
   capped at `<= 64` unique candidates per query.
3. Rescore proposed edits with frozen `SpecUni v7-arch` Head-1 `ll_fwd`.

Strict compliance: ZERO NIST, ZERO third-party weights, ZERO `pc_sids`, NEVER touches
sealed H2 (`data/splits/h2_frozen_20261127/`).
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import polars as pl
import torch
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from casmi import usage
from casmi.chem import metric_key
from casmi.compile_cache import grant
from casmi.e2s.kpack import PackedSpectra, PackedStore, pack_store
from casmi.forward.kinetics import peak_features as gpu_peak_features
from casmi.e2s.gpumatch import expand, segments
from casmi.generate.switch import Graph, H, apply_switch, from_smiles, switches, to_smiles, units, wl_hash
from casmi.molstore import MolStore, mol_cache
from casmi.specuni.config import SpecUniConfig
from casmi.specuni.data import FastBagPacker, build_gpu_mol_graph_aux, compute_wl_for_unified_batch
from casmi.specuni.eval import mrr25_per_query, paired_family_bootstrap
from casmi.specuni.model import SpecUni
from casmi.specuni.train import _build_adduct_map, _move_to_dev
from casmi.spectra import SpectrumStore
from casmi.specworld.data import check_unsealed

DEFAULT_CKPT = Path("runs/specuni/v7_arch_rag6ep/ema_stage2b.pt")
DEFAULT_SPECTRA_STORE = Path("data/corpus/spectra_store")
C3_SEARCH_ROOT = Path("data/tmp/c3_search_20261124")
V5_OFFERS_PATH = Path("data/tmp/np_denovo_20261128/issue-clean-grouped/z_np/offers-512.parquet")
ROUTE_PATH = Path("data/tmp/c3_formula_rank_20261125/loss/read/per-query.parquet")
MSG_AUDIT_PATH = Path("data/tmp/foundations_20261125/msg-structure-audit/read.parquet")


@dataclass(frozen=True)
class EditProposal:
    """One formula-neutral 1-edit candidate proposed from a seed molecule."""

    smiles: str
    mkey: str
    seed_smiles: str
    seed_mkey: str
    seed_rank: int
    site_score: float
    action: tuple[int, int, int, int]


def compute_formula_atom_masks(
    raw: dict[str, torch.Tensor],
    physical: dict[str, torch.Tensor],
    a_max: int = 80,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build per-formula real atom membership fraction `form_atoms (U, a_max)` and
    per-formula molecule atom count `form_mol_atoms (U,)` directly on GPU from
    `raw["frag_lo"]` / `raw["frag_hi"]`.
    """
    dev = raw["frag_lo"].device
    if "formula_mol" in physical:
        U = int(physical["formula_mol"].shape[0])
    elif "n_formulas" in physical:
        U = int(physical["n_formulas"])
    else:
        U = max(1, int(physical["row_formula"].max().item()) + 1)

    f_lo = raw["frag_lo"]
    f_hi = raw["frag_hi"]
    F_tot = int(f_lo.shape[0])
    fm, _, fv, _ = segments(raw["m_frags"].long(), F_tot)
    nu = raw["m_formulas"].long()
    ustart = torch.cumsum(nu, dim=0) - nu
    f_u = (ustart[fm] + raw["frag_formula"].long()).clamp(0, U - 1)

    form_sum = torch.zeros((U, a_max), dtype=torch.float32, device=dev)
    form_cnt = torch.zeros((U,), dtype=torch.float32, device=dev)
    n_lo = min(a_max, 64)
    bits_lo = torch.arange(n_lo, device=dev, dtype=torch.int64)
    bits_hi = torch.arange(max(0, a_max - 64), device=dev, dtype=torch.int64)
    chunk = 65536
    for f0 in range(0, F_tot, chunk):
        f1 = min(f0 + chunk, F_tot)
        fv_c = fv[f0:f1].float()
        fu_c = f_u[f0:f1]
        lo_m = ((f_lo[f0:f1, None] >> bits_lo[None, :]) & 1).float()
        if a_max > 64:
            hi_m = ((f_hi[f0:f1, None] >> bits_hi[None, :]) & 1).float()
            bits_c = torch.cat((lo_m, hi_m), dim=-1)
        else:
            bits_c = lo_m
        form_sum.index_add_(0, fu_c, bits_c * fv_c[:, None])
        form_cnt.index_add_(0, fu_c, fv_c)

    form_atoms = form_sum / form_cnt.clamp_min(1.0)[:, None]

    # Map each formula u to its parent molecule's heavy-atom count
    if "formula_mol" in physical:
        f_mol = physical["formula_mol"].long().clamp(0, raw["m_atoms"].shape[0] - 1)
        form_mol_atoms = raw["m_atoms"].long()[f_mol]
    else:
        form_mol_atoms = torch.zeros((U,), dtype=torch.long, device=dev)
        na = raw["m_atoms"].long()
        for f0 in range(0, F_tot, chunk):
            f1 = min(f0 + chunk, F_tot)
            fu_c = f_u[f0:f1]
            form_mol_atoms[fu_c] = na[fm[f0:f1]]

    return form_atoms, form_mol_atoms


def compute_per_atom_error_maps(
    fwd_ev: dict[str, torch.Tensor],
    raw: dict[str, torch.Tensor],
    physical: dict[str, torch.Tensor],
    meta: dict[str, torch.Tensor],
    *,
    a_max: int = 80,
    lam: float = 1.0,
    exclude_intact: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Project Head-1 absent bright ions and supported observed peaks onto heavy atoms.

    Returns `(e_comb, e_abs, e_supp, ll_fwd)`:
    - `e_comb`: `(B_q, C, a_max)` float32 = `e_abs - lam * e_supp` (0 on padded atoms)
    - `e_abs`: `(B_q, C, a_max)` float32 projected absent-ion probability mass per atom
    - `e_supp`: `(B_q, C, a_max)` float32 projected supported-peak intensity mass per atom
    - `ll_fwd`: `(B_q, C)` float32 Head-1 bilateral forward log-likelihood averaged per bag
    """
    dev = raw["n"].device
    cand_mol = meta["cand_mol"]
    cand_valid = meta["cand_valid"]
    inst_to_bag = meta["inst_to_bag"]
    inst_to_cand = meta["inst_to_cand"]
    inst_valid = meta["inst_valid"]
    B_q, C = cand_mol.shape
    S = int(fwd_ev["top_p"].shape[0])

    form_atoms, form_mol_atoms = compute_formula_atom_masks(raw, physical, a_max=a_max)
    U = int(form_atoms.shape[0])
    row_form = physical["row_formula"].long().clamp(0, U - 1)
    R = int(row_form.shape[0])

    # 1. Predicted-but-absent bright ions -> per-instance (S, a_max)
    top_p = fwd_ev["top_p"].float()  # (S, T)
    top_valid = fwd_ev["top_valid"].bool()  # (S, T)
    top_row = fwd_ev["top_row"].long().clamp(0, max(0, R - 1))  # (S, T)
    top_u = row_form[top_row]  # (S, T)
    top_mask = form_atoms[top_u]  # (S, T, a_max)
    if exclude_intact:
        frag_size = top_mask.sum(dim=-1)  # (S, T)
        mol_size = form_mol_atoms[top_u].float().clamp_min(1.0)
        not_intact = frag_size < (mol_size - 0.5)
        w_abs = torch.where(top_valid & not_intact, top_p, torch.zeros_like(top_p))
    else:
        w_abs = torch.where(top_valid, top_p, torch.zeros_like(top_p))
    inst_abs = (w_abs[:, :, None] * top_mask).sum(dim=1)  # (S, a_max)

    # 2. Supported observed peaks -> per-instance (S, a_max)
    e_peak = fwd_ev["e_peak"].long()
    e_row = fwd_ev["e_row"].long().clamp(0, max(0, R - 1))
    ew = fwd_ev["ew"].float()
    real_e = fwd_ev["real_e"].bool()
    peak_w = fwd_ev["peak_w"].float()
    peak_spec = fwd_ev["peak_spec"].long()
    supported = fwd_ev["supported"].float()

    Q = int(peak_w.shape[0])
    ep_safe = e_peak.clamp(0, max(0, Q - 1))
    e_spec = peak_spec[ep_safe].clamp(0, max(0, S - 1))
    e_u = row_form[e_row]
    e_w = torch.where(real_e, ew * peak_w[ep_safe] * supported[ep_safe], torch.zeros_like(ew))

    inst_supp = torch.zeros((S, a_max), dtype=torch.float32, device=dev)
    chunk = 65536
    E_tot = int(e_peak.shape[0])
    for e0 in range(0, E_tot, chunk):
        e1 = min(e0 + chunk, E_tot)
        inst_supp.index_add_(0, e_spec[e0:e1], e_w[e0:e1, None] * form_atoms[e_u[e0:e1]])

    # 3. Aggregate across valid scans per (bag, cand)
    bc_idx = (inst_to_bag.clamp(0, B_q - 1) * C + inst_to_cand.clamp(0, C - 1)).long()
    iv_f = inst_valid.float()
    cnt_bc = torch.zeros((B_q * C,), dtype=torch.float32, device=dev).scatter_add_(0, bc_idx, iv_f).clamp_min(1.0)

    e_abs_flat = torch.zeros((B_q * C, a_max), dtype=torch.float32, device=dev)
    e_abs_flat.index_add_(0, bc_idx, inst_abs * iv_f[:, None])
    e_abs = (e_abs_flat / cnt_bc[:, None]).view(B_q, C, a_max)

    e_supp_flat = torch.zeros((B_q * C, a_max), dtype=torch.float32, device=dev)
    e_supp_flat.index_add_(0, bc_idx, inst_supp * iv_f[:, None])
    e_supp = (e_supp_flat / cnt_bc[:, None]).view(B_q, C, a_max)

    # Head-1 bilateral_ll averaged per (bag, cand)
    bll = fwd_ev["bilateral_ll"].float()
    ll_flat = torch.zeros((B_q * C,), dtype=torch.float32, device=dev).scatter_add_(0, bc_idx, bll * iv_f)
    ll_fwd = (ll_flat / cnt_bc).view(B_q, C)
    ll_fwd = torch.where(cand_valid, ll_fwd, torch.zeros_like(ll_fwd))

    # Zero out padded atoms beyond each molecule's heavy-atom count
    na = raw["m_atoms"].long()
    cm_safe = cand_mol.clamp(0, max(0, int(na.shape[0]) - 1))
    a_ar = torch.arange(a_max, device=dev)[None, None, :]
    mol_a_ok = (a_ar < na[cm_safe][:, :, None].clamp(max=a_max)) & cand_valid[:, :, None]

    e_abs = torch.where(mol_a_ok, e_abs, torch.zeros_like(e_abs))
    e_supp = torch.where(mol_a_ok, e_supp, torch.zeros_like(e_supp))
    e_comb = torch.where(mol_a_ok, e_abs - float(lam) * e_supp, torch.zeros_like(e_abs))
    return e_comb, e_abs, e_supp, ll_fwd


def score_switch_sites(
    sw: np.ndarray,
    atom_error: np.ndarray,
    *,
    top_k_atoms: int = 4,
    mode: str = "guided",
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Filter and score valid 2-switches `(K, 7)` using per-atom error `atom_error (A,)`.

    Returns `(order_idx, scores)` sorted descending by priority.
    - `mode == "guided"`: keep only switches touching at least one of the `top_k_atoms`
      highest-error atoms, scored by mean `atom_error` over touched heavy endpoints.
    - `mode == "uniform"`: keep all valid switches in uniform random order (apples-to-apples control).
    """
    K = int(sw.shape[0])
    if K == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)

    if mode == "uniform":
        if rng is None:
            rng = np.random.default_rng(0)
        perm = rng.permutation(K).astype(np.int64)
        return perm, np.zeros(K, dtype=np.float32)

    n_atoms = int(atom_error.shape[0])
    k_eff = min(max(1, int(top_k_atoms)), n_atoms)
    hot_atoms = np.argsort(-atom_error, kind="stable")[:k_eff]
    hot_mask = np.zeros(n_atoms, dtype=np.bool_)
    hot_mask[hot_atoms] = True

    ends = sw[:, 3:7]  # (K, 4), values in [-1, n_atoms - 1]
    valid = ends >= 0
    safe = np.where(valid, ends, 0)
    touches_hot = (hot_mask[safe] & valid).any(axis=1)
    kept = np.flatnonzero(touches_hot)
    if kept.size == 0:
        kept = np.arange(K, dtype=np.int64)

    k_ends = ends[kept]
    k_valid = valid[kept]
    k_safe = safe[kept]
    vals = np.where(k_valid, atom_error[k_safe], 0.0)
    cnt = k_valid.sum(axis=1).clip(min=1)
    scores = (vals.sum(axis=1) / cnt).astype(np.float32)
    order = np.argsort(-scores, kind="stable")
    return kept[order], scores[order]


def _fast_ik14(mol: Chem.Mol | None) -> str | None:
    """Fast 14-char connectivity InChIKey without RDKit TautomerEnumerator stalls."""
    if mol is None:
        return None
    try:
        ik = Chem.MolToInchiKey(mol)
    except (ValueError, RuntimeError):
        return None
    return ik[:14] if ik and len(ik) >= 14 else None


def propose_edits_for_seed(
    seed_smiles: str,
    atom_error: np.ndarray,
    *,
    seed_rank: int = 0,
    top_k_atoms: int = 4,
    max_candidates: int = 16,
    mode: str = "guided",
    rng: np.random.Generator | None = None,
    exclude_mkeys: set[str] | None = None,
) -> list[EditProposal]:
    """Generate up to `max_candidates` formula-neutral 1-edit 2-switches from one seed."""
    g = from_smiles(seed_smiles)
    if g is None or len(g) == 0:
        return []
    n_atoms = len(g)
    if atom_error.shape[0] < n_atoms:
        err = np.zeros(n_atoms, dtype=np.float32)
        err[: atom_error.shape[0]] = atom_error
    else:
        err = np.asarray(atom_error[:n_atoms], dtype=np.float32)

    seed_mol = Chem.MolFromSmiles(seed_smiles)
    if seed_mol is None:
        return []
    target_formula = CalcMolFormula(seed_mol)
    seed_mkey = _fast_ik14(seed_mol)
    if seed_mkey is None:
        return []

    us = units(g.bonds, g.hs)
    sw = switches(g.bonds, g.hs, us)
    if sw.shape[0] == 0:
        return []

    order, scores = score_switch_sites(sw, err, top_k_atoms=top_k_atoms, mode=mode, rng=rng)
    seen_wl: set[int] = {int(wl_hash(g.element, g.hs, g.bonds))}
    seen_mkeys: set[str] = {seed_mkey}
    if exclude_mkeys:
        seen_mkeys.update(exclude_mkeys)

    proposals: list[EditProposal] = []
    max_attempts = max(max_candidates * 8, 64)
    attempts = 0
    for pos, idx in enumerate(order):
        if len(proposals) >= max_candidates or attempts >= max_attempts:
            break
        a, b, c, d = int(sw[idx, 3]), int(sw[idx, 4]), int(sw[idx, 5]), int(sw[idx, 6])
        ok, nb, nh = apply_switch(g.bonds, g.hs, a, b, c, d)
        if not ok:
            continue
        h = int(wl_hash(g.element, nh, nb))
        if h in seen_wl:
            continue
        seen_wl.add(h)
        attempts += 1
        smi = to_smiles(Graph(g.element, nh, nb))
        if smi is None:
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is None or CalcMolFormula(mol) != target_formula:
            continue
        mk = _fast_ik14(mol)
        if mk is None or mk in seen_mkeys:
            continue
        seen_mkeys.add(mk)
        proposals.append(
            EditProposal(
                smiles=smi,
                mkey=mk,
                seed_smiles=seed_smiles,
                seed_mkey=seed_mkey,
                seed_rank=seed_rank,
                site_score=float(scores[pos]),
                action=(a, b, c, d),
            )
        )
    return proposals


def propose_edits_for_query(
    seeds: Sequence[tuple[str, np.ndarray]],
    *,
    budget: int = 64,
    top_k_atoms: int = 4,
    mode: str = "guided",
    seed_rng: int = 20261201,
) -> list[EditProposal]:
    """Propose up to `budget` unique formula-neutral 1-edit candidates across a query's seeds."""
    if not seeds or budget <= 0:
        return []
    rng = np.random.default_rng(seed_rng)
    seed_mkeys = {mk for smi, _ in seeds if (mk := _fast_ik14(Chem.MolFromSmiles(smi))) is not None}
    n_seeds = len(seeds)
    per_seed_cap = min(budget, max(10, (budget + n_seeds - 1) // n_seeds + 4))

    per_seed: list[list[EditProposal]] = []
    for s_idx, (smi, err) in enumerate(seeds):
        props = propose_edits_for_seed(
            smi,
            err,
            seed_rank=s_idx,
            top_k_atoms=top_k_atoms,
            max_candidates=min(budget, per_seed_cap),
            mode=mode,
            rng=rng,
            exclude_mkeys=seed_mkeys,
        )
        per_seed.append(props)

    # Round-robin across seeds (preserving per-seed site-error ordering) up to `budget`, deduped by mkey
    out: list[EditProposal] = []
    seen_mkeys = set(seed_mkeys)
    cursors = [0] * n_seeds
    while len(out) < budget:
        progressed = False
        for s_idx in range(n_seeds):
            if len(out) >= budget:
                break
            lst = per_seed[s_idx]
            while cursors[s_idx] < len(lst):
                cand = lst[cursors[s_idx]]
                cursors[s_idx] += 1
                if cand.mkey not in seen_mkeys:
                    seen_mkeys.add(cand.mkey)
                    out.append(cand)
                    progressed = True
                    break
        if not progressed:
            break
    return out


@torch.no_grad()
def run_head1_batch(
    model: SpecUni,
    raw: dict[str, torch.Tensor],
    shape,
    meta: dict[str, torch.Tensor],
    *,
    hits: int = 4,
    lam: float = 1.0,
    need_error_maps: bool = True,
) -> dict[str, torch.Tensor]:
    """Run ONLY SpecUni MoleculeEncoder + Head 1 Forward-v5-v3 on one packed batch (no Head 2/3/4)."""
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

    mol_bond_adj, mol_is_hetero, _ = build_gpu_mol_graph_aux(raw, shape, a_max=model.cfg.a_max)
    mol_out = model.encode_molecules_once(
        batch,
        meta["physchem"],
        mol_bond_adj=mol_bond_adj,
        mol_is_hetero=mol_is_hetero,
    )
    _, row_wl_u = compute_wl_for_unified_batch(
        raw,
        shape,
        meta["cand_mol"],
        meta["cand_valid"],
        meta["inst_to_bag"],
        meta["inst_to_cand"],
        meta["inst_valid"],
        a_max=model.cfg.a_max,
    )
    fwd_ev = model.run_head1_forward(
        mol_out,
        batch,
        physical,
        edges=shape.edges,
        hits=hits,
        row_wl_u=row_wl_u,
    )

    if need_error_maps:
        e_comb, e_abs, e_supp, ll_fwd = compute_per_atom_error_maps(
            fwd_ev, raw, physical, meta, a_max=model.cfg.a_max, lam=lam
        )
        return {"e_comb": e_comb, "e_abs": e_abs, "e_supp": e_supp, "ll_fwd": ll_fwd}

    dev = raw["n"].device
    cand_mol = meta["cand_mol"]
    cand_valid = meta["cand_valid"]
    B_q, C = cand_mol.shape
    bc_idx = (meta["inst_to_bag"].clamp(0, B_q - 1) * C + meta["inst_to_cand"].clamp(0, C - 1)).long()
    iv_f = meta["inst_valid"].float()
    cnt_bc = torch.zeros((B_q * C,), dtype=torch.float32, device=dev).scatter_add_(0, bc_idx, iv_f).clamp_min(1.0)
    ll_flat = torch.zeros((B_q * C,), dtype=torch.float32, device=dev).scatter_add_(
        0, bc_idx, fwd_ev["bilateral_ll"].float() * iv_f
    )
    ll_fwd = torch.where(cand_valid, (ll_flat / cnt_bc).view(B_q, C), torch.zeros((B_q, C), device=dev))
    return {"ll_fwd": ll_fwd}


def _pack_smiles_to_store(smiles_list: Sequence[str], out_dir: Path) -> tuple[PackedStore, dict[str, int]]:
    """Resolve unique SMILES via persistent `mol_cache()` and pack into `out_dir`."""
    uniq = list(dict.fromkeys(s for s in smiles_list if s))
    mc = mol_cache()
    n_workers = max(1, min(4, grant()))
    rows = mc.rows(pl.Series(uniq, dtype=pl.String), workers=n_workers, chunk=256)
    ok_mask = rows >= 0
    ok_smiles = [s for s, ok in zip(uniq, ok_mask.tolist(), strict=True) if ok]
    ok_rows = rows[ok_mask]
    store = MolStore(mc)
    pack_store([(store, int(r)) for r in ok_rows.tolist()], out_dir, threads=n_workers)
    return PackedStore(out_dir), {s: i for i, s in enumerate(ok_smiles)}


@torch.no_grad()
def score_smiles_bags_head1(
    model: SpecUni,
    bags_smiles: list[dict],
    spectra: PackedSpectra,
    work_dir: Path,
    device: torch.device,
    *,
    batch_queries: int = 8,
    chunk_k: int = 32,
    s_max: int = 12,
    lam: float = 1.0,
    need_error_maps: bool = False,
) -> dict[int, dict[str, dict]]:
    """Score arbitrary SMILES per query with frozen SpecUni Head-1 `ll_fwd` (and optional error maps).

    Each item in `bags_smiles` has `{"qid": int, "spectra": list[int], "smiles": list[str]}`.
    Returns `{qid: {smiles: {"ll_fwd": float, "e_abs": np.ndarray, "e_supp": np.ndarray}}}`.
    """
    all_smiles: list[str] = []
    for b in bags_smiles:
        all_smiles.extend(b["smiles"])
    if not all_smiles:
        return {}

    store, smi_to_row = _pack_smiles_to_store(all_smiles, work_dir)
    adduct_map = _build_adduct_map(spectra, model.cfg.adducts)
    packer = FastBagPacker(store, spectra, adduct_map=adduct_map, p_max=model.cfg.p_max)

    # Expand bags into <= chunk_k chunks per query
    chunks: list[dict] = []
    for b in bags_smiles:
        scans = [int(s) for s in b["spectra"] if 0 <= int(s) < len(spectra.kept) and spectra.kept[int(s)]][:s_max]
        if not scans:
            continue
        smis = [s for s in b["smiles"] if s in smi_to_row]
        if not smis:
            continue
        for c0 in range(0, len(smis), chunk_k):
            sub = smis[c0 : c0 + chunk_k]
            rows = [smi_to_row[s] for s in sub]
            chunks.append(
                {
                    "qid": int(b["qid"]),
                    "smiles": sub,
                    "rows": rows,
                    "formula_ids": [0] * len(rows),
                    "spectra": scans,
                    "is_true": [False] * len(rows),
                }
            )

    results: dict[int, dict[str, dict]] = defaultdict(dict)
    model.eval()
    for i0 in range(0, len(chunks), batch_queries):
        ch = chunks[i0 : i0 + batch_queries]
        c_max = max(len(x["rows"]) for x in ch)
        raw_cpu, shape, meta_cpu = packer.pack(ch, c_max=c_max, s_max=s_max, hits=4, perm_b=0, pin=False)
        raw = _move_to_dev(raw_cpu, device)
        meta = _move_to_dev(meta_cpu, device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = run_head1_batch(model, raw, shape, meta, hits=4, lam=lam, need_error_maps=need_error_maps)
        ll_np = out["ll_fwd"].float().cpu().numpy()
        ea_np = out["e_abs"].float().cpu().numpy() if need_error_maps else None
        es_np = out["e_supp"].float().cpu().numpy() if need_error_maps else None
        for b_i, item in enumerate(ch):
            qid = item["qid"]
            for c_i, smi in enumerate(item["smiles"]):
                entry: dict = {"ll_fwd": float(ll_np[b_i, c_i])}
                if need_error_maps and ea_np is not None and es_np is not None:
                    entry["e_abs"] = ea_np[b_i, c_i].copy()
                    entry["e_supp"] = es_np[b_i, c_i].copy()
                results[qid][smi] = entry
    return dict(results)


def load_znp_panel() -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame, set[int]]:
    """Load `z_np` 204q panel, `131` routed V5/MSG misses, DB seeds, Writer V5 offers, and `28` 1-edit witness qids."""
    truth = (
        pl.read_parquet(check_unsealed(C3_SEARCH_ROOT / "inputs/truths.parquet"))
        .filter(pl.col("pool") == "z_np")
        .select("qid", "formula", truth_smiles="smiles", truth_key="mkey")
    )
    queries = (
        pl.read_parquet(check_unsealed(C3_SEARCH_ROOT / "inputs/queries.parquet"))
        .filter(pl.col("pool") == "z_np")
        .select("qid", "spectra")
    )
    route = (
        pl.read_parquet(check_unsealed(ROUTE_PATH), columns=["qid", "pool", "truth_formula", "reserved", "family"])
        .filter((pl.col("pool") == "z_np") & (pl.col("reserved") <= 5))
        .select("qid", formula="truth_formula", family="family")
    )
    msg = pl.read_parquet(check_unsealed(MSG_AUDIT_PATH), columns=["qid", "truth_key", "msg_hit"])
    offers = (
        pl.read_parquet(
            check_unsealed(V5_OFFERS_PATH),
            columns=["qid", "metric_key", "smiles", "formula", "gen_score", "source_rank"],
        )
        .filter(pl.col("source_rank") <= 48)
        .sort("qid", "source_rank")
    )
    seen_v5 = (
        offers.join(truth, left_on=["qid", "metric_key"], right_on=["qid", "truth_key"], how="semi")
        .select("qid")
        .unique()
    )
    q131 = (
        truth.join(route, on=["qid", "formula"], validate="1:1")
        .join(msg, on=["qid", "truth_key"], validate="1:1")
        .filter(~pl.col("msg_hit"))
        .join(seen_v5, on="qid", how="anti")
        .join(queries, on="qid", validate="1:1")
        .sort("qid")
    )
    db = (
        pl.read_parquet(check_unsealed(C3_SEARCH_ROOT / "inputs/db.parquet"))
        .filter((pl.col("panel") == "clean_z") & pl.col("seed_ok"))
        .select("qid", "rank", "smiles", "mkey", "formula")
    )
    audit = pl.concat(
        [
            pl.read_parquet(check_unsealed(C3_SEARCH_ROOT / f"{arm}/audit.parquet"))
            for arm in ("audit_db_analog", "audit_z_writer")
        ]
    )
    w1_qids = set(
        audit.filter((pl.col("panel") == "clean_z") & (pl.col("distance") == 1))
        .join(q131.select("qid"), on="qid", how="semi")["qid"]
        .unique()
        .to_list()
    )
    return truth.join(queries, on="qid", validate="1:1"), q131, db, offers, w1_qids


def evaluate_znp(
    ckpt: Path,
    out_dir: Path,
    *,
    top_db: int = 4,
    top_v5: int = 4,
    budget: int = 64,
    top_k_atoms: int = 4,
    lam: float = 1.0,
    batch_queries: int = 2,
    chunk_k: int = 32,
) -> dict:
    """Run Error-Map Guided vs Uniform Random 1-edit search on `z_np` (`131` routed misses)."""
    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = SpecUniConfig(**ck["config"])
    model = SpecUni(cfg).to(device)
    model.load_state_dict(ck["model"], strict=True)
    model.eval()

    truth_204, q131, db, offers, w1_qids = load_znp_panel()
    q131_ids = set(q131["qid"].to_list())
    q131_formula = dict(zip(q131["qid"].to_list(), q131["formula"].to_list(), strict=True))
    q131_truth = dict(zip(q131["qid"].to_list(), q131["truth_key"].to_list(), strict=True))
    q131_truth_ik14 = {
        int(q): _fast_ik14(Chem.MolFromSmiles(s)) or ""
        for q, s in zip(q131["qid"].to_list(), q131["truth_smiles"].to_list(), strict=True)
    }
    q131_family = dict(zip(q131["qid"].to_list(), q131["family"].to_list(), strict=True))
    q131_spectra = dict(zip(q131["qid"].to_list(), q131["spectra"].to_list(), strict=True))

    # Build in-memory PackedSpectra ONLY for z_np q131 scans
    scan_ids = sorted({int(s) for sc in q131["spectra"].to_list() for s in sc})
    spec_store = SpectrumStore(DEFAULT_SPECTRA_STORE)
    spectra = PackedSpectra.build(spec_store, ids=np.asarray(scan_ids, dtype=np.int64), max_peaks=128)

    # Gather same-formula DB candidates & V5 offers for q131
    db_q = db.filter(pl.col("qid").is_in(list(q131_ids)))
    v5_q = offers.join(q131.select("qid", "formula"), on=["qid", "formula"], how="semi")

    db_by_q: dict[int, list[str]] = defaultdict(list)
    for r in db_q.sort("qid", "rank").iter_rows(named=True):
        if r["formula"] == q131_formula[r["qid"]]:
            db_by_q[int(r["qid"])].append(r["smiles"])

    v5_by_q: dict[int, list[str]] = defaultdict(list)
    for r in v5_q.sort("qid", "source_rank").iter_rows(named=True):
        v5_by_q[int(r["qid"])].append(r["smiles"])

    # Step 1: Score all DB seeds + Top-8 V5 offers with frozen SpecUni Head-1 to get BOTH
    # SpecUni-ranked seeds AND their per-atom error maps (e_abs, e_supp) in ONE GPU pass!
    seed_bags: list[dict] = []
    for qid in sorted(q131_ids):
        pool = list(dict.fromkeys(db_by_q[qid] + v5_by_q[qid][: max(top_v5 * 2, 8)]))
        if pool:
            seed_bags.append({"qid": qid, "spectra": q131_spectra[qid], "smiles": pool})

    t_seed0 = time.monotonic()
    seed_scores = score_smiles_bags_head1(
        model,
        seed_bags,
        spectra,
        out_dir / "packed_seeds",
        device,
        batch_queries=batch_queries,
        chunk_k=chunk_k,
        lam=lam,
        need_error_maps=True,
    )
    t_seed1 = time.monotonic()
    print(f"[1/3] seeds scored + error maps extracted in {t_seed1 - t_seed0:.1f}s", flush=True)
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Select Top-4 SpecUni-ranked DB seeds + Top-4 Writer V5 offers per query
    selected_seeds: dict[int, list[tuple[str, np.ndarray, np.ndarray, float]]] = {}
    for qid in sorted(q131_ids):
        sc_map = seed_scores.get(qid, {})
        db_ranked = sorted(
            [s for s in dict.fromkeys(db_by_q[qid]) if s in sc_map],
            key=lambda s: -sc_map[s]["ll_fwd"],
        )[:top_db]
        v5_ranked = [s for s in dict.fromkeys(v5_by_q[qid]) if s in sc_map][:top_v5]
        seen_mk: set[str] = set()
        chosen: list[tuple[str, np.ndarray, np.ndarray, float]] = []
        for s in db_ranked + v5_ranked:
            mk = _fast_ik14(Chem.MolFromSmiles(s))
            if mk is None or mk in seen_mk:
                continue
            seen_mk.add(mk)
            ent = sc_map[s]
            chosen.append((s, ent["e_abs"], ent["e_supp"], ent["ll_fwd"]))
        selected_seeds[qid] = chosen

    # Step 2: Propose <= 64 edits/query under Error-Map Guided vs Uniform Random Control
    t_prop0 = time.monotonic()
    guided_props: dict[int, list[EditProposal]] = {}
    control_props: dict[int, list[EditProposal]] = {}
    for qid in sorted(q131_ids):
        seeds_err = [(s, ea - lam * es) for (s, ea, es, _) in selected_seeds[qid]]
        guided_props[qid] = propose_edits_for_query(
            seeds_err, budget=budget, top_k_atoms=top_k_atoms, mode="guided", seed_rng=20261201 + qid
        )
        control_props[qid] = propose_edits_for_query(
            seeds_err, budget=budget, top_k_atoms=top_k_atoms, mode="uniform", seed_rng=20261201 + qid
        )
    t_prop1 = time.monotonic()
    print(f"[2/3] guided + uniform edits proposed in {t_prop1 - t_prop0:.1f}s", flush=True)

    # Also check lambda sensitivity (lam=0.0 absent-only, lam=0.5, lam=2.0) on proposal recovery
    lam_sweep = {}
    for lam_try in (0.0, 0.5, 1.0, 2.0):
        hits_w1 = 0
        hits_131 = 0
        for qid in sorted(q131_ids):
            if lam_try == lam:
                props = guided_props[qid]
            else:
                seeds_e = [(s, ea - lam_try * es) for (s, ea, es, _) in selected_seeds[qid]]
                props = propose_edits_for_query(
                    seeds_e, budget=budget, top_k_atoms=top_k_atoms, mode="guided", seed_rng=20261201 + qid
                )
            hit = any(
                (p.mkey == q131_truth[qid] or p.mkey == q131_truth_ik14[qid])
                and metric_key(p.smiles) == q131_truth[qid]
                for p in props
            )
            if hit:
                hits_131 += 1
                if qid in w1_qids:
                    hits_w1 += 1
        lam_sweep[str(lam_try)] = {"w1_hits": hits_w1, "q131_hits": hits_131}

    # Step 3: Rescore ALL proposed edits (union of Guided + Control) with frozen SpecUni Head-1 ll_fwd
    t_res0 = time.monotonic()
    rescore_bags: list[dict] = []
    for qid in sorted(q131_ids):
        union_smis = list(dict.fromkeys([p.smiles for p in guided_props[qid]] + [p.smiles for p in control_props[qid]]))
        if union_smis:
            rescore_bags.append({"qid": qid, "spectra": q131_spectra[qid], "smiles": union_smis})

    edit_scores = score_smiles_bags_head1(
        model,
        rescore_bags,
        spectra,
        out_dir / "packed_edits",
        device,
        batch_queries=batch_queries,
        chunk_k=chunk_k,
        lam=lam,
        need_error_maps=False,
    )
    t_res1 = time.monotonic()
    print(f"[3/3] union edits rescored in {t_res1 - t_res0:.1f}s", flush=True)

    # Step 4: Compute exact metrics (witness recovery, Hits@K, Head-1 ll_fwd MRR@25, paired family CI)
    def _summarize_arm(props_map: dict[int, list[EditProposal]]) -> tuple[dict, np.ndarray, np.ndarray]:
        w1_rec = {k: 0 for k in (8, 16, 32, 64)}
        q131_rec = {k: 0 for k in (8, 16, 32, 64)}
        n_cands = []
        edit_rows = []
        union_rows = []
        for qid in sorted(q131_ids):
            tk = q131_truth[qid]
            tik = q131_truth_ik14[qid]
            props = props_map[qid]
            n_cands.append(len(props))
            sc_e = edit_scores.get(qid, {})
            is_hit_flags = [
                (p.mkey == tk or p.mkey == tik) and metric_key(p.smiles) == tk for p in props
            ]
            for k in (8, 16, 32, 64):
                if any(is_hit_flags[:k]):
                    q131_rec[k] += 1
                    if qid in w1_qids:
                        w1_rec[k] += 1
            for p, is_t in zip(props, is_hit_flags, strict=True):
                sc = sc_e.get(p.smiles, {}).get("ll_fwd", -1e9)
                row = {"qid": qid, "mkey": p.mkey, "is_true": is_t, "ll_fwd": sc}
                edit_rows.append(row)
                union_rows.append(row)
            for s, _, _, s_ll in selected_seeds[qid]:
                mk = _fast_ik14(Chem.MolFromSmiles(s)) or ""
                is_st = (mk == tk or mk == tik) and metric_key(s) == tk
                union_rows.append({"qid": qid, "mkey": mk, "is_true": is_st, "ll_fwd": s_ll})

        edf = pl.DataFrame(edit_rows) if edit_rows else pl.DataFrame({"qid": [], "mkey": [], "is_true": [], "ll_fwd": []})
        udf = pl.DataFrame(union_rows) if union_rows else pl.DataFrame({"qid": [], "mkey": [], "is_true": [], "ll_fwd": []})
        # Deduplicate union by (qid, mkey) taking max ll_fwd
        if udf.height > 0:
            udf = udf.group_by(["qid", "mkey"]).agg(
                pl.col("is_true").any().alias("is_true"),
                pl.col("ll_fwd").max().alias("ll_fwd"),
            )

        q_sorted = sorted(q131_ids)
        base_q = pl.DataFrame({"qid": q_sorted})
        mrr_edit_df = base_q.join(mrr25_per_query(edf, "qid", "is_true", "ll_fwd"), on="qid", how="left").fill_null(0.0)
        mrr_union_df = base_q.join(mrr25_per_query(udf, "qid", "is_true", "ll_fwd"), on="qid", how="left").fill_null(0.0)
        mrr_edit_arr = mrr_edit_df["mrr25"].to_numpy()
        mrr_union_arr = mrr_union_df["mrr25"].to_numpy()

        # Also check Head-1 top-1/top-25 hits on union
        summary = {
            "mean_cands": round(float(np.mean(n_cands)), 2),
            "max_cands": int(np.max(n_cands)) if n_cands else 0,
            "w1_hits": w1_rec,
            "w1_rate_64": round(w1_rec[64] / max(1, len(w1_qids)), 4),
            "q131_hits": q131_rec,
            "q131_rate_64": round(q131_rec[64] / max(1, len(q131_ids)), 4),
            "q131_head1_mrr25_edits_only": round(float(mrr_edit_arr.mean()), 5),
            "q131_head1_mrr25_seeds_plus_edits": round(float(mrr_union_arr.mean()), 5),
            "znp204_head1_mrr25_lift": round(float(mrr_union_arr.sum()) / float(truth_204.height), 5),
        }
        return summary, mrr_edit_arr, mrr_union_arr

    guided_sum, g_edit_arr, g_union_arr = _summarize_arm(guided_props)
    control_sum, c_edit_arr, c_union_arr = _summarize_arm(control_props)

    q_sorted = sorted(q131_ids)
    fams = np.asarray([q131_family[q] for q in q_sorted])
    ci_edits = paired_family_bootstrap(g_edit_arr, c_edit_arr, fams)
    ci_union = paired_family_bootstrap(g_union_arr, c_union_arr, fams)

    peak_vram_gib = (
        round(float(torch.cuda.max_memory_allocated(device)) / (1024**3), 3) if device.type == "cuda" else 0.0
    )
    wall_s = round(time.monotonic() - t0, 2)
    report = {
        "ckpt": str(ckpt),
        "config": {
            "top_db": top_db,
            "top_v5": top_v5,
            "budget": budget,
            "top_k_atoms": top_k_atoms,
            "lam": lam,
        },
        "panel": {
            "z_np_total": int(truth_204.height),
            "q131_routed_misses": len(q131_ids),
            "w1_1edit_witnesses": len(w1_qids),
        },
        "kill_gate": {
            "target_w1_hits_64": 12,
            "measured_w1_hits_64": guided_sum["w1_hits"][64],
            "passed": bool(guided_sum["w1_hits"][64] >= 12),
        },
        "guided": guided_sum,
        "uniform_control": control_sum,
        "paired_ci_edits_only": ci_edits,
        "paired_ci_seeds_plus_edits": ci_union,
        "lam_sweep": lam_sweep,
        "timing_s": {
            "total": wall_s,
            "seed_head1_and_errormap": round(t_seed1 - t_seed0, 2),
            "proposal_cpu": round(t_prop1 - t_prop0, 2),
            "rescore_head1": round(t_res1 - t_res0, 2),
        },
        "peak_vram_gib": peak_vram_gib,
    }
    (out_dir / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="SpecUni Error-Map Guided 1-Edit Search on z_np")
    p.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    p.add_argument("--out-dir", type=Path, default=Path("data/tmp/error_map_edit_20261201"))
    p.add_argument("--top-db", type=int, default=4)
    p.add_argument("--top-v5", type=int, default=4)
    p.add_argument("--budget", type=int, default=64)
    p.add_argument("--top-k-atoms", type=int, default=4)
    p.add_argument("--lam", type=float, default=1.0)
    p.add_argument("--batch-queries", type=int, default=2)
    p.add_argument("--chunk-k", type=int, default=32)
    args = p.parse_args(argv)

    with usage.Scope(whole=True) as scope:
        report = evaluate_znp(
            args.ckpt,
            args.out_dir,
            top_db=args.top_db,
            top_v5=args.top_v5,
            budget=args.budget,
            top_k_atoms=args.top_k_atoms,
            lam=args.lam,
            batch_queries=args.batch_queries,
            chunk_k=args.chunk_k,
        )
    report["scope"] = scope.report()
    (args.out_dir / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
