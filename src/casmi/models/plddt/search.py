"""Trained Atom-pLDDT Error-Map 1-Edit 2-Switch Search & Scoring Helpers.

Supports BOTH:
  1. `mode="plddt_dropin"`: Exact drop-in replacement of `error-map-v1`'s `e(a)` with
     trained `1 - p_atom(a)` inside the identical `propose_edits_for_query` protocol
     (`top_k_atoms=4`, `budget=64`, identical Top-4 DB + Top-4 Writer V5 seeds).
  2. `mode="plddt_refined"`: pLDDT-aware multi-endpoint 2-switch ranking combining
     mean + max `p_wrong` across all touched endpoints AND a fast graph-only small-ring
     strain penalty (penalizing switches that introduce strained 3- or 4-membered rings
     not present in the seed), still strictly under `<= 64` cands/q on identical seeds.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from casmi.absent.error_map_edit import (
    EditProposal,
    _fast_ik14,
    _pack_smiles_to_store,
    propose_edits_for_query,
)
from casmi.e2s.kpack import PackedSpectra
from casmi.generate.switch import Graph, apply_switch, from_smiles, switches, to_smiles, units, wl_hash
from casmi.plddt.model import AtomPLDDTConfig, AtomPLDDTHead, extract_frozen_specuni_features
from casmi.specuni.data import FastBagPacker
from casmi.specuni.model import SpecUni
from casmi.specuni.train import _build_adduct_map, _move_to_dev


def load_plddt_head(ckpt_path: Path, device: torch.device) -> tuple[AtomPLDDTHead, dict]:
    """Load a trained `AtomPLDDTHead` EMA checkpoint."""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    hcfg = AtomPLDDTConfig(**ck["head_config"])
    head = AtomPLDDTHead(hcfg).to(device)
    head.load_state_dict(ck["head_state"], strict=True)
    head.eval()
    return head, ck


def _creates_small_ring(adj: np.ndarray, u: int, v: int) -> bool:
    """Return True if adding bond `(u, v)` closes a 3- or 4-membered ring (graph distance 2 or 3)."""
    if u < 0 or v < 0 or u == v:
        return False
    # Check 2-hop (closes 3-ring) or 3-hop (closes 4-ring)
    nu = np.flatnonzero(adj[u] > 0)
    nv = np.flatnonzero(adj[v] > 0)
    if nu.size == 0 or nv.size == 0:
        return False
    # 2-hop: common neighbor -> 3-ring
    if np.intersect1d(nu, nv).size > 0:
        return True
    # 3-hop: edge between a neighbor of u and a neighbor of v -> 4-ring
    return bool((adj[np.ix_(nu, nv)] > 0).any())


def score_switches_plddt_refined(
    sw: np.ndarray,
    bonds: np.ndarray,
    p_wrong: np.ndarray,
    *,
    top_k_atoms: int = 8,
    strain_penalty: float = 0.25,
) -> tuple[np.ndarray, np.ndarray]:
    """Rank formula-neutral 2-switches `(K, 7)` using trained `p_wrong = 1 - p_atom` over endpoints
    plus a gentle 3/4-ring strain penalty (no chemical labels, pure graph geometry).
    """
    K = int(sw.shape[0])
    if K == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)

    n_atoms = int(p_wrong.shape[0])
    k_eff = min(max(1, int(top_k_atoms)), n_atoms)
    hot_atoms = np.argsort(-p_wrong, kind="stable")[:k_eff]
    hot_mask = np.zeros(n_atoms, dtype=np.bool_)
    hot_mask[hot_atoms] = True

    ends = sw[:, 3:7]  # (K, 4)
    valid = ends >= 0
    safe = np.where(valid, ends, 0)
    touches_hot = (hot_mask[safe] & valid).any(axis=1)
    kept = np.flatnonzero(touches_hot)
    if kept.size == 0:
        kept = np.arange(K, dtype=np.int64)

    k_ends = ends[kept]
    k_valid = valid[kept]
    k_safe = safe[kept]
    vals = np.where(k_valid, p_wrong[k_safe], 0.0)
    cnt = k_valid.sum(axis=1).clip(min=1)
    mean_err = vals.sum(axis=1) / cnt
    max_err = np.where(k_valid, p_wrong[k_safe], -1.0).max(axis=1)
    # Prefer switches where ALL touched endpoints have elevated p_wrong (penalizes breaking high-pLDDT core)
    min_err = np.where(k_valid, p_wrong[k_safe], 2.0).min(axis=1)
    scores = (0.50 * mean_err + 0.30 * max_err + 0.20 * min_err).astype(np.float32)

    # Demote switches that create strained 3/4-membered rings (apply only to top-512 candidates for speed)
    pre_ord = np.argsort(-scores, kind="stable")
    if strain_penalty > 0.0:
        n_check = min(len(pre_ord), 512)
        for pos in range(n_check):
            idx = int(pre_ord[pos])
            a, b, c, d = int(k_ends[idx, 0]), int(k_ends[idx, 1]), int(k_ends[idx, 2]), int(k_ends[idx, 3])
            # In a 2-switch (a,b,c,d), bonds (a,b) and (c,d) are decremented and (a,c)/(b,d) incremented
            if _creates_small_ring(bonds, a, c) or _creates_small_ring(bonds, b, d):
                scores[idx] -= float(strain_penalty)

    order = np.argsort(-scores, kind="stable")
    return kept[order], scores[order]


def propose_edits_plddt_refined_for_seed(
    seed_smiles: str,
    p_wrong: np.ndarray,
    *,
    seed_rank: int = 0,
    top_k_atoms: int = 8,
    max_candidates: int = 16,
    strain_penalty: float = 0.25,
    exclude_mkeys: set[str] | None = None,
) -> list[EditProposal]:
    """Generate up to `max_candidates` formula-neutral 1-edit 2-switches from one seed using refined pLDDT ranking."""
    g = from_smiles(seed_smiles)
    if g is None or len(g) == 0:
        return []
    n_atoms = len(g)
    if p_wrong.shape[0] < n_atoms:
        err = np.zeros(n_atoms, dtype=np.float32)
        err[: p_wrong.shape[0]] = p_wrong
    else:
        err = np.asarray(p_wrong[:n_atoms], dtype=np.float32)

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

    order, scores = score_switches_plddt_refined(
        sw, g.bonds, err, top_k_atoms=top_k_atoms, strain_penalty=strain_penalty
    )
    seen_wl: set[int] = {int(wl_hash(g.element, g.hs, g.bonds))}
    seen_mkeys: set[str] = {seed_mkey}
    if exclude_mkeys:
        seen_mkeys.update(exclude_mkeys)

    proposals: list[EditProposal] = []
    max_attempts = max(max_candidates * 10, 80)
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


def propose_edits_plddt_refined_for_query(
    seeds: Sequence[tuple[str, np.ndarray]],
    *,
    budget: int = 64,
    top_k_atoms: int = 8,
    strain_penalty: float = 0.25,
) -> list[EditProposal]:
    """Propose up to `budget` unique formula-neutral 1-edit candidates across a query's seeds."""
    if not seeds or budget <= 0:
        return []
    seed_mkeys = {mk for smi, _ in seeds if (mk := _fast_ik14(Chem.MolFromSmiles(smi))) is not None}
    n_seeds = len(seeds)
    per_seed_cap = min(budget, max(10, (budget + n_seeds - 1) // n_seeds + 4))

    per_seed: list[list[EditProposal]] = []
    for s_idx, (smi, err) in enumerate(seeds):
        props = propose_edits_plddt_refined_for_seed(
            smi,
            err,
            seed_rank=s_idx,
            top_k_atoms=top_k_atoms,
            max_candidates=min(budget, per_seed_cap),
            strain_penalty=strain_penalty,
            exclude_mkeys=seed_mkeys,
        )
        per_seed.append(props)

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
def score_smiles_bags_plddt(
    specuni: SpecUni,
    head: AtomPLDDTHead,
    bags_smiles: list[dict],
    spectra: PackedSpectra,
    work_dir: Path,
    device: torch.device,
    *,
    batch_queries: int = 4,
    chunk_k: int = 32,
    s_max: int = 12,
    need_atom_maps: bool = True,
) -> dict[int, dict[str, dict]]:
    """Score arbitrary SMILES bags with frozen `SpecUni v29` Head-1 + trained `AtomPLDDTHead`."""
    all_smiles: list[str] = []
    for b in bags_smiles:
        all_smiles.extend(b["smiles"])
    if not all_smiles:
        return {}

    store, smi_to_row = _pack_smiles_to_store(all_smiles, work_dir)
    adduct_map = _build_adduct_map(spectra, specuni.cfg.adducts)
    packer = FastBagPacker(store, spectra, adduct_map=adduct_map, p_max=specuni.cfg.p_max)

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
    specuni.eval()
    head.eval()
    use_bf16 = device.type == "cuda"
    for i0 in range(0, len(chunks), batch_queries):
        ch = chunks[i0 : i0 + batch_queries]
        c_max = max(len(x["rows"]) for x in ch)
        raw_cpu, shape, meta_cpu = packer.pack(ch, c_max=c_max, s_max=s_max, hits=4, perm_b=0, pin=False)
        raw = _move_to_dev(raw_cpu, device)
        meta = _move_to_dev(meta_cpu, device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            feats = extract_frozen_specuni_features(specuni, raw, shape, meta, hits=4, s_max=s_max)
            out = head(
                feats["atom_states"],
                feats["atom_valid"],
                feats["atom_ev"],
                feats["qp"],
                feats["peak_valid"],
                feats["peak_cand_feat"],
                feats["atom_peak_bias"],
                feats["bond_adj"],
            )
        ll_np = feats["ll_fwd"].float().cpu().numpy()
        ms_np = out["mol_score"].float().cpu().numpy()
        ml_np = out["mol_mean_logp"].float().cpu().numpy()
        sm_np = out["mol_softmin_logp"].float().cpu().numpy()
        pa_np = out["p_atom"].float().cpu().numpy() if need_atom_maps else None
        ea_np = feats["e_abs_v1"].float().cpu().numpy() if need_atom_maps else None
        es_np = feats["e_supp_v1"].float().cpu().numpy() if need_atom_maps else None

        for b_i, item in enumerate(ch):
            qid = item["qid"]
            for c_i, smi in enumerate(item["smiles"]):
                ent: dict = {
                    "ll_fwd": float(ll_np[b_i, c_i]),
                    "mol_score": float(ms_np[b_i, c_i]),
                    "mol_mean_logp": float(ml_np[b_i, c_i]),
                    "mol_softmin_logp": float(sm_np[b_i, c_i]),
                }
                if need_atom_maps and pa_np is not None and ea_np is not None and es_np is not None:
                    ent["p_atom"] = pa_np[b_i, c_i].copy()
                    ent["p_wrong"] = (1.0 - pa_np[b_i, c_i]).copy()
                    ent["e_abs_v1"] = ea_np[b_i, c_i].copy()
                    ent["e_supp_v1"] = es_np[b_i, c_i].copy()
                results[qid][smi] = ent
    return dict(results)


__all__ = [
    "load_plddt_head",
    "propose_edits_for_query",
    "propose_edits_plddt_refined_for_query",
    "propose_edits_plddt_refined_for_seed",
    "score_smiles_bags_plddt",
    "score_switches_plddt_refined",
]
