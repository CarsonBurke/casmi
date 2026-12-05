"""Production T4-FP16-safe live serving adapter for `SpecWorld GraphCompletionDecoder v2/v3`
with `library_open_v2 + 404.6k V4+H2-clean DistillStore COCONUT+LOTUS` polarity-matched donors.

Cleanly wires `runs/specworld/gc_real_distill_v3/best.pt` (or `v2`) into `v14-specworld-clean-issuer` Pass-2 C3:
  - Strictly blind `FormulaHead ±20ppm` Top-2 formula planning (zero oracle formula peeking),
  - Same-formula DB seed partial-core extraction (single-ring deletion, acyclic linker/amide/ester/
    glycosidic cuts, peripheral leaf drops, Murcko scaffold) + cosine-gated (`>= 0.70`) proportional
    breadth-first round-robin cross-formula `SpecEmbed-ANN v3` homologous-analog pruning (`library_open_v2`
    + optional `404.6k DistillStore` polarity-matched with `-0.04` domain calibration),
  - Decoupled `sample_graph_completion_gpu_only` (ZERO RDKit on GPU lease; exact binary graph dedupe)
    + `finalize_graph_completion_cpu` (parallel `forkserver` RDKit render + Morgan2-2048 soft-Tanimoto
    + canonical `metric_key` dedupe BEFORE per-query capping, strictly excluding existing DB members).

ZERO sealed H2, ZERO NIST, ZERO `pc_sids`.
"""

from __future__ import annotations

import gc
import multiprocessing as mp
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

from casmi import compile_cache
from casmi.analogs_embed import encode_query_bags_specembed, load_specembed_checkpoint
from casmi.chem import ELEMENT_INDEX, ELEMENT_MASSES, ELEMENTS, parse_formula
from casmi.spectra import SpectrumStore
from casmi.specworld.bond_frontier import _ATOMIC_TO_ELEM_IDX, BondFrontierState, kekulize_drawn_bonds
from casmi.specworld.data import check_unsealed
from casmi.specworld.discrete_generator import GraphCompletionConfig, GraphCompletionDecoder
from casmi.specworld.graph_completion_data import (
    _build_store_adduct_lut,
    _build_store_pol_lut,
    pack_scans_for_completion,
)
from casmi.v8_unify.replay import resolve_metric_keys

RDLogger.DisableLog("rdApp.*")
_MASS_BY_EIDX = np.asarray(ELEMENT_MASSES, dtype=np.float64)


@dataclass(frozen=True)
class GraphCompletionServeConfig:
    """Runtime hyperparameters for live `GraphCompletionDecoder v2/v3` Pass-2 C3 generation."""

    k_per_query: int = 24
    k_empty_db: int = 32
    max_donors: int = 12
    draws_per_donor: int = 8
    draws_empty: int = 16
    rounds: int = 12
    temperatures: tuple[float, ...] = (0.25, 0.45, 0.70, 1.00)
    specembed_top_k: int = 8
    specembed_min_cos: float = 0.0
    cos_gate: float = 0.70
    distill_cos_penalty: float = 0.04
    max_scans: int = 6
    max_peaks: int = 128
    seed: int = 20261205


def _formula_vec_and_mass(formula: str) -> tuple[np.ndarray, float]:
    vec = np.zeros(len(ELEMENTS), dtype=np.float32)
    try:
        for e, c in parse_formula(formula).items():
            if e in ELEMENT_INDEX:
                vec[ELEMENT_INDEX[e]] = float(c)
    except Exception:
        pass
    mass = float(vec.astype(np.float64) @ _MASS_BY_EIDX)
    return vec, mass


def _load_query_scans(
    sp_store: SpectrumStore,
    adduct_lut: np.ndarray,
    pol_lut: np.ndarray,
    spec_rows: list[int],
    *,
    max_scans: int = 6,
    max_peaks: int = 128,
) -> dict[str, np.ndarray]:
    scans: list[tuple[np.ndarray, np.ndarray, float, int, float, float, int]] = []
    for lr in spec_rows[:max_scans]:
        if lr < 0 or lr >= len(sp_store):
            continue
        mz, inten = sp_store.peaks(int(lr))
        pmz = float(sp_store.precursor_mz[int(lr)])
        aid_raw = int(sp_store.adduct_id[int(lr)])
        aid = int(adduct_lut[aid_raw]) if 0 <= aid_raw < len(adduct_lut) else 10
        pol = int(pol_lut[aid_raw]) if 0 <= aid_raw < len(pol_lut) else 1
        ce_row = sp_store.ce[int(lr)]
        ce_pos = ce_row[np.isfinite(ce_row) & (ce_row > 0)]
        if len(ce_pos) > 0:
            ce_n = float(np.mean(ce_pos)) / 100.0
            hce = 1.0
        else:
            ce_n = 0.0
            hce = 0.0
        scans.append((mz, inten, pmz, aid, ce_n, hce, pol))
    return pack_scans_for_completion(scans, max_peaks=max_peaks)


def _mol_kekule_arrays(smi: str) -> tuple[Chem.Mol, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    mol = Chem.MolFromSmiles(smi)
    if mol is None or mol.GetNumAtoms() < 2:
        return None
    Chem.RemoveStereochemistry(mol)
    n = mol.GetNumAtoms()
    elems = np.array([a.GetAtomicNum() for a in mol.GetAtoms()], dtype=np.int16)
    charges = np.array([a.GetFormalCharge() for a in mol.GetAtoms()], dtype=np.int8)
    hs = np.array([a.GetTotalNumHs() for a in mol.GetAtoms()], dtype=np.int16)
    bmat = np.zeros((n, n), dtype=np.int8)
    for b in mol.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        code = 4 if b.GetIsAromatic() else int(round(b.GetBondTypeAsDouble()))
        bmat[u, v] = bmat[v, u] = code
    try:
        kek, _ = kekulize_drawn_bonds(elems, charges, hs, bmat)
    except Exception:
        return None
    return mol, elems, kek, charges, np.array([int(a.IsInRing()) for a in mol.GetAtoms()], dtype=np.int8)


def _extract_connected_subgraph(
    elems: np.ndarray,
    bonds: np.ndarray,
    charges: np.ndarray,
    keep_idx: list[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    if len(keep_idx) < 2:
        return None
    kset = set(keep_idx)
    visited_all: set[int] = set()
    best_comp: list[int] = []
    for s in keep_idx:
        if s in visited_all:
            continue
        comp = [s]
        visited_all.add(s)
        head = 0
        while head < len(comp):
            u = comp[head]
            head += 1
            for v in np.flatnonzero(bonds[u]).tolist():
                if v in kset and v not in visited_all:
                    visited_all.add(v)
                    comp.append(v)
        if len(comp) > len(best_comp):
            best_comp = comp
    if len(best_comp) < 2:
        return None
    best_comp.sort()
    idx = np.asarray(best_comp, dtype=np.int64)
    return (
        elems[idx].astype(np.int16, copy=True),
        bonds[np.ix_(idx, idx)].astype(np.int8, copy=True),
        charges[idx].astype(np.int8, copy=True),
    )


def _prune_cross_formula_donor(
    mol: Chem.Mol,
    elems: np.ndarray,
    kek: np.ndarray,
    charges: np.ndarray,
    in_ring: np.ndarray,
    target_formula: str,
    *,
    max_subs: int = 3,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Multi-scale formula-constrained pruning of a cross-formula `SpecEmbed-v3` analog into
    strictly proper feasible cores (`len(sub) < n_target_heavy`)."""
    counts = parse_formula(target_formula)
    if not counts or set(counts).difference(ELEMENTS):
        return []
    t_vec = [int(counts.get(e, 0)) for e in ELEMENTS]
    n_target_heavy = sum(c for e, c in counts.items() if e != "H")
    n = len(elems)
    deg = (kek > 0).sum(axis=1)

    keep_prio = np.zeros(n, dtype=np.float64)
    for i in range(n):
        keep_prio[i] = 1.0 + 0.35 * float(in_ring[i]) + 0.10 * float(deg[i])

    by_e: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        eidx = _ATOMIC_TO_ELEM_IDX.get(int(elems[i]), -1)
        by_e[eidx].append(i)
    keep_set = set(range(n))
    for eidx, idxs in by_e.items():
        cap = t_vec[eidx] if 0 <= eidx < len(t_vec) else 0
        if len(idxs) > cap:
            idxs_sorted = sorted(idxs, key=lambda i: keep_prio[i])
            for drop_i in idxs_sorted[: len(idxs) - cap]:
                keep_set.discard(drop_i)

    keep_ordered = sorted(keep_set, key=lambda i: -keep_prio[i])
    out: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    seen_s: set[bytes] = set()

    def _try_push(sub: tuple[np.ndarray, np.ndarray, np.ndarray] | None) -> bool:
        if sub is None or len(out) >= max_subs:
            return False
        if not (3 <= len(sub[0]) < n_target_heavy):
            return False
        sig = sub[0].tobytes() + sub[1].tobytes()
        if sig in seen_s:
            return False
        if BondFrontierState.can_seed(target_formula, sub[0], sub[1], sub[2]):
            seen_s.add(sig)
            out.append(sub)
            return True
        return False

    for frac in (1.0, 0.86, 0.72, 0.56):
        k = max(3, min(n_target_heavy - 1, int(round(len(keep_ordered) * frac))))
        if k < 3:
            continue
        _try_push(_extract_connected_subgraph(elems, kek, charges, keep_ordered[:k]))
        if len(out) >= max_subs:
            return out

    rings = [set(r) for r in mol.GetRingInfo().AtomRings() if 3 <= len(r) <= 8]
    for rset in rings[:3]:
        rem = [i for i in keep_ordered if i not in rset]
        if _try_push(_extract_connected_subgraph(elems, kek, charges, rem)) and len(out) >= max_subs:
            return out

    if len(out) < max_subs:
        scaf = MurckoScaffold.GetScaffoldForMol(mol)
        if scaf is not None and 3 <= scaf.GetNumAtoms() < n_target_heavy:
            m_idx = [i for i in mol.GetSubstructMatch(scaf) if i in keep_set]
            _try_push(_extract_connected_subgraph(elems, kek, charges, m_idx))

    return out


def build_partial_donors_v3_live(
    seed_smiles: list[str],
    target_formula: str,
    *,
    cross_formula_donors: list[tuple[str, float, str]] | list[str] | None = None,
    cos_gate: float = 0.70,
    max_donors: int = 12,
    base_draws: int = 8,
) -> list[tuple[tuple[np.ndarray, np.ndarray, np.ndarray], int]]:
    """Cosine-gated (`sim >= cos_gate`) proportional multi-donor builder with breadth-first round-robin allocation.

    Returns list of `(donor_subgraph, n_draws)` tuples:
      - Weak cross-formula analogs (`sim < cos_gate`) NEVER displace same-formula seed cores.
      - Strong homologous cross-formula analogs (`sim >= cos_gate`) get proportional `cross_frac` (`0.40–0.60`,
        floor `2` when `max_donors >= 3`), breadth-first round-robin across top-6 donors, and dynamic `n_draws`!
    """
    donors: list[tuple[tuple[np.ndarray, np.ndarray, np.ndarray], int]] = []
    seen_sig: set[bytes] = set()

    def _try_add(sub: tuple[np.ndarray, np.ndarray, np.ndarray] | None, n_dr: int, cap: int) -> bool:
        if sub is None or len(donors) >= cap:
            return False
        de, db, dq = sub
        sig = de.tobytes() + db.tobytes()
        if sig in seen_sig:
            return False
        if BondFrontierState.can_seed(target_formula, de, db, dq):
            seen_sig.add(sig)
            donors.append((sub, int(n_dr)))
            return True
        return False

    # Normalize cross_formula_donors to `(smi, sim_cal, src)` tuples
    norm_cross: list[tuple[str, float, str]] = []
    if cross_formula_donors:
        for item in cross_formula_donors:
            if isinstance(item, str):
                norm_cross.append((item, max(float(cos_gate), 0.75), "lib"))
            elif isinstance(item, (tuple, list)) and len(item) >= 2:
                norm_cross.append((str(item[0]), float(item[1]), str(item[2]) if len(item) > 2 else "lib"))

    eff_gate = float(cos_gate) if seed_smiles else min(float(cos_gate), 0.65)
    gated_cross = [x for x in norm_cross if float(x[1]) >= eff_gate]

    if not gated_cross:
        n_cross_reserve = 0
    elif not seed_smiles:
        n_cross_reserve = max_donors
    else:
        top_sim = float(gated_cross[0][1])
        n_strong = sum(1 for _, s, _ in gated_cross if s >= 0.75)
        if top_sim >= 0.80 or n_strong >= 3:
            cross_frac = 0.60
        elif top_sim >= 0.74:
            cross_frac = 0.50
        else:
            cross_frac = 0.40
        n_cross_reserve = max(2 if max_donors >= 3 else 1, min(max_donors - 1, int(round(max_donors * cross_frac))))
    same_cap = max(0, max_donors - n_cross_reserve) if seed_smiles else 0

    for smi in seed_smiles[:4]:
        if len(donors) >= same_cap:
            break
        arr = _mol_kekule_arrays(smi)
        if arr is None:
            continue
        mol, elems, kek, charges, in_ring = arr
        n = len(elems)
        if n < 4:
            continue

        rings = [list(r) for r in mol.GetRingInfo().AtomRings() if 3 <= len(r) <= 8]
        if rings:
            ring_membership = np.zeros(n, dtype=np.int32)
            for r_at in rings:
                for a in r_at:
                    ring_membership[a] += 1
            rings.sort(key=lambda r_at: float(sum(1 for a in r_at if ring_membership[a] > 1)))
            for r_at in rings[:2]:
                non_shared = {a for a in r_at if ring_membership[a] == 1}
                for drop_set in (non_shared, set(r_at)):
                    if not drop_set or len(drop_set) >= n - 2:
                        continue
                    keep = [i for i in range(n) if i not in drop_set]
                    if _try_add(_extract_connected_subgraph(elems, kek, charges, keep), base_draws, same_cap):
                        break

        cut_cands: list[tuple[float, list[int]]] = []
        for b in mol.GetBonds():
            if b.IsInRing() or int(round(b.GetBondTypeAsDouble())) != 1:
                continue
            u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            if not (in_ring[u] or in_ring[v] or elems[u] != 6 or elems[v] != 6):
                continue
            comp_u = {u}
            q_bfs = [u]
            h_bfs = 0
            while h_bfs < len(q_bfs):
                cur = q_bfs[h_bfs]
                h_bfs += 1
                for nb in np.flatnonzero(kek[cur]).tolist():
                    if (cur == u and nb == v) or (cur == v and nb == u):
                        continue
                    if nb not in comp_u:
                        comp_u.add(nb)
                        q_bfs.append(nb)
            if len(comp_u) == n:
                continue
            comp_v = [i for i in range(n) if i not in comp_u]
            for part in (list(comp_u), comp_v):
                if 4 <= len(part) <= n - 3:
                    cut_cands.append((float(len(part)) / n, part))
        cut_cands.sort(key=lambda x: -x[0])
        for _, part in cut_cands[:2]:
            _try_add(_extract_connected_subgraph(elems, kek, charges, part), base_draws, same_cap)

        deg = (kek > 0).sum(axis=1)
        leaves = [i for i in range(n) if deg[i] == 1 and in_ring[i] == 0]
        if leaves:
            leaves.sort(key=lambda i, _el=elems: (-(int(_el[i]) != 6), -i))
            for drop_k in (1, 2):
                if len(leaves) >= drop_k:
                    drop_set = set(leaves[:drop_k])
                    keep = [i for i in range(n) if i not in drop_set]
                    _try_add(_extract_connected_subgraph(elems, kek, charges, keep), base_draws, same_cap)

        scaf = MurckoScaffold.GetScaffoldForMol(mol)
        if scaf is not None and 3 <= scaf.GetNumAtoms() < n:
            m_idx = mol.GetSubstructMatch(scaf)
            if m_idx:
                _try_add(_extract_connected_subgraph(elems, kek, charges, list(m_idx)), base_draws, same_cap)

    # Breadth-first round-robin multi-donor allocation over cosine-gated cross-formula analogs!
    cross_pools: list[tuple[list[tuple[np.ndarray, np.ndarray, np.ndarray]], int]] = []
    for rank_i, (smi, sim_v, _src) in enumerate(gated_cross[:6]):
        arr = _mol_kekule_arrays(smi)
        if arr is None:
            continue
        mol, elems, kek, charges, in_ring = arr
        if len(elems) < 4:
            continue
        n_dr = base_draws + 4 if (sim_v >= 0.78 and rank_i < 2) else (base_draws + 2 if sim_v >= 0.74 else base_draws)
        subs = _prune_cross_formula_donor(mol, elems, kek, charges, in_ring, target_formula, max_subs=3)
        if subs:
            cross_pools.append((subs, n_dr))

    for sub_level in range(3):
        if len(donors) >= max_donors:
            break
        for subs, n_dr in cross_pools:
            if len(donors) >= max_donors:
                break
            if sub_level < len(subs):
                _try_add(subs[sub_level], n_dr, max_donors)

    return donors


def build_partial_donors_live(
    seed_smiles: list[str],
    target_formula: str,
    *,
    cross_formula_smiles: list[str] | list[tuple[str, float, str]] | None = None,
    max_donors: int = 10,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Backward-compatible wrapper returning donor subgraphs only."""
    return [
        sub
        for sub, _ in build_partial_donors_v3_live(
            seed_smiles, target_formula, cross_formula_donors=cross_formula_smiles, max_donors=max_donors
        )
    ]


def _fp_chunk(smis: list[str]) -> list[tuple[str, bytes]]:
    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    out: list[tuple[str, bytes]] = []
    for s in smis:
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            out.append((s, bytes(256)))
            continue
        fp = np.packbits(gen.GetFingerprintAsNumPy(mol).astype(np.uint8)).tobytes()
        out.append((s, fp))
    return out


def _render_payload_chunk(
    items: list[tuple[bytes, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int, str, float]]],
) -> list[tuple[bytes, str, str]]:
    RDLogger.DisableLog("rdApp.*")
    out: list[tuple[bytes, str, str]] = []
    for sig, payload in items:
        smi, ik14, _mk, _sc = GraphCompletionDecoder.render_graph_payload(payload, compute_metric_key=False)
        out.append((sig, smi, ik14))
    return out


def _soft_fp_tanimoto(pred_probs: np.ndarray, fp_packed: np.ndarray | None) -> float:
    if fp_packed is None or not fp_packed.any():
        return 0.0
    bits = np.unpackbits(fp_packed).astype(np.float32)
    inter = float(np.dot(pred_probs, bits))
    denom = float(pred_probs.sum() + bits.sum() - inter)
    return inter / max(denom, 1e-6)


@torch.inference_mode()
def retrieve_specembed_cross_donors_live(
    q_df: pl.DataFrame,
    sp_store: SpectrumStore,
    specembed_ckpt: Path,
    specembed_cache_dir: Path,
    library_structures_path: Path,
    device: torch.device,
    *,
    distill_cache_dir: Path | None = None,
    distill_cos_penalty: float = 0.04,
    exclude_keys_global: set[str] | None = None,
    exclude_keys_by_qid: dict[int, set[str]] | None = None,
    top_k: int = 8,
    min_cos: float = 0.0,
    use_fp16: bool = True,
    return_scores: bool = False,
) -> dict[int, list[Any]]:
    """Retrieve Top-K cross-formula homologous analogs from `library_open_v2` + optional
    `404.6k V4+H2-clean DistillStore COCONUT+LOTUS` (polarity-matched with `-0.04` domain calibration).

    When `return_scores=True`, returns `{qid: [(smiles, calibrated_cos, src), ...]}`.
    When `return_scores=False` (default), returns `{qid: [smiles, ...]}` for backward compatibility.
    """
    if q_df.is_empty():
        return {}
    se_model, _ = load_specembed_checkpoint(check_unsealed(specembed_ckpt), device)
    z_q, _, _ = encode_query_bags_specembed(
        se_model, q_df.select("qid", "spectra"), sp_store, device, batch_size=256, use_fp16=use_fp16
    )
    del se_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    qids_list = [int(q) for q in q_df["qid"].to_list()]
    q_specs = q_df["spectra"].to_list()
    n_q = len(qids_list)

    # Determine query polarity for polarity-matched DistillStore retrieval
    q_modes = sp_store.meta["mode"].to_list() if "mode" in sp_store.meta.columns else []
    pos_only = np.zeros(n_q, dtype=np.bool_)
    neg_only = np.zeros(n_q, dtype=np.bool_)
    if q_modes:
        for i, sps in enumerate(q_specs):
            ms = {str(q_modes[int(s)] or "") for s in (sps or []) if 0 <= int(s) < len(q_modes)}
            if "positive" in ms and "negative" not in ms:
                pos_only[i] = True
            elif "negative" in ms and "positive" not in ms:
                neg_only[i] = True

    zq_f_outer = z_q.float()
    top_n = 48

    def _chunked_topk(
        emb_np: np.ndarray, blk: np.ndarray | None, *, _zq_f: torch.Tensor = zq_f_outer
    ) -> tuple[np.ndarray, np.ndarray]:
        bv = torch.full((n_q, top_n), -1e9, device=device, dtype=torch.float32)
        bi = torch.zeros((n_q, top_n), device=device, dtype=torch.long)
        for c0 in range(0, len(emb_np), 65536):
            c1 = min(c0 + 65536, len(emb_np))
            eb = torch.from_numpy(np.array(emb_np[c0:c1], dtype=np.float16, copy=True)).to(device=device, dtype=torch.float32)
            sims = _zq_f @ eb.T
            if blk is not None:
                sims.masked_fill_(torch.from_numpy(blk[c0:c1]).to(device)[None, :], -1e9)
            kc = min(top_n, c1 - c0)
            vc, ic = torch.topk(sims, k=kc, dim=-1)
            ic = ic + c0
            cv = torch.cat((bv, vc), dim=-1)
            ci = torch.cat((bi, ic), dim=-1)
            tv, tp = torch.topk(cv, k=top_n, dim=-1)
            bv, bi = tv, torch.gather(ci, 1, tp)
            del eb, sims
        return bv.cpu().numpy(), bi.cpu().numpy()

    # 1. Real `library_open_v2` bank
    cache_p = check_unsealed(specembed_cache_dir)
    emb_lib = np.load(cache_p / "embeddings.npy", mmap_mode="r")
    keys_df = pl.read_parquet(cache_p / "keys.parquet", columns=["key", "mol_id"])
    lib_keys = [str(k)[:14] for k in keys_df["key"].to_list()]
    lib_mids = keys_df["mol_id"].to_numpy()
    st_path = check_unsealed(library_structures_path)
    st_cols = set(pl.read_parquet_schema(st_path).names())
    read_c = ["mol_id", "smiles"]
    if "n_heavy" in st_cols:
        read_c.append("n_heavy")
    if "train_ik14s" in st_cols:
        read_c.append("train_ik14s")
    st_df = pl.read_parquet(st_path, columns=read_c)
    mid_to_smi = dict(zip(st_df["mol_id"].to_list(), st_df["smiles"].to_list(), strict=True))
    mid_to_nh = dict(zip(st_df["mol_id"].to_list(), st_df["n_heavy"].to_list(), strict=True)) if "n_heavy" in st_df.columns else {}
    mid_to_tiks = dict(zip(st_df["mol_id"].to_list(), st_df["train_ik14s"].to_list(), strict=True)) if "train_ik14s" in st_df.columns else {}
    del keys_df, st_df

    lib_blk: np.ndarray | None = None
    if exclude_keys_global:
        lib_blk = np.zeros(len(lib_keys), dtype=np.bool_)
        for i, lk in enumerate(lib_keys):
            if lk in exclude_keys_global:
                lib_blk[i] = True
                continue
            tiks = mid_to_tiks.get(int(lib_mids[i])) or []
            if any(str(t)[:14] in exclude_keys_global for t in tiks if t):
                lib_blk[i] = True

    lv, li = _chunked_topk(emb_lib, lib_blk)

    # 2. Optional `404.6k V4+H2-clean DistillStore COCONUT+LOTUS` bank (polarity-matched!)
    dv_a = di_a = dv_p = di_p = dv_n = di_n = None
    dist_keys: list[str] = []
    dist_smis: list[str] = []
    dist_nh = np.empty(0, dtype=np.int16)
    dist_blk: np.ndarray | None = None
    if distill_cache_dir is not None and Path(distill_cache_dir).is_dir():
        d_cache = check_unsealed(distill_cache_dir)
        emb_d_all = np.load(d_cache / "embeddings.npy", mmap_mode="r")
        d_df = pl.read_parquet(d_cache / "keys.parquet", columns=["key", "smiles", "n_heavy"])
        dist_keys = [str(k)[:14] for k in d_df["key"].to_list()]
        dist_smis = d_df["smiles"].to_list()
        dist_nh = d_df["n_heavy"].to_numpy().astype(np.int16)
        del d_df
        if exclude_keys_global:
            dist_blk = np.array([k in exclude_keys_global for k in dist_keys], dtype=np.bool_)
        dv_a, di_a = _chunked_topk(emb_d_all, dist_blk)
        pos_p = d_cache / "embeddings_pos.npy"
        neg_p = d_cache / "embeddings_neg.npy"
        if pos_p.is_file() and neg_p.is_file():
            dv_p, di_p = _chunked_topk(np.load(pos_p, mmap_mode="r"), dist_blk)
            dv_n, di_n = _chunked_topk(np.load(neg_p, mmap_mode="r"), dist_blk)
        else:
            dv_p, di_p, dv_n, di_n = dv_a, di_a, dv_a, di_a

    del z_q, zq_f_outer
    if device.type == "cuda":
        torch.cuda.empty_cache()

    out: dict[int, list[Any]] = {}
    for qi, qid in enumerate(qids_list):
        forbid = exclude_keys_by_qid.get(qid, set()) if exclude_keys_by_qid else set()
        merged_cands: list[tuple[float, str, str, str]] = []  # (cal_sim, ik14, smi, src)

        for row_i, sc_i in zip(li[qi].tolist(), lv[qi].tolist(), strict=True):
            if (lib_blk is not None and lib_blk[row_i]) or float(sc_i) < float(min_cos):
                continue
            lk = lib_keys[row_i]
            mid = int(lib_mids[row_i])
            if lk in forbid:
                continue
            if forbid and mid_to_tiks:
                tiks = mid_to_tiks.get(mid) or []
                if any(str(t)[:14] in forbid for t in tiks if t):
                    continue
            if mid_to_nh and not (4 <= int(mid_to_nh.get(mid, 0)) <= 96):
                continue
            smi = mid_to_smi.get(mid, "")
            if smi:
                merged_cands.append((float(sc_i), lk, smi, "lib"))

        if dv_a is not None and di_a is not None:
            if pos_only[qi] and dv_p is not None and di_p is not None:
                d_vals, d_idxs = dv_p[qi].tolist(), di_p[qi].tolist()
            elif neg_only[qi] and dv_n is not None and di_n is not None:
                d_vals, d_idxs = dv_n[qi].tolist(), di_n[qi].tolist()
            else:
                d_vals, d_idxs = dv_a[qi].tolist(), di_a[qi].tolist()
            for row_i, sc_i in zip(d_idxs, d_vals, strict=True):
                cal_sc = float(sc_i) - float(distill_cos_penalty)
                if (dist_blk is not None and dist_blk[row_i]) or cal_sc < float(min_cos):
                    continue
                dk = dist_keys[row_i]
                if dk in forbid:
                    continue
                if not (4 <= int(dist_nh[row_i]) <= 96):
                    continue
                smi = dist_smis[row_i]
                if smi:
                    merged_cands.append((cal_sc, dk, smi, "distill"))

        merged_cands.sort(key=lambda t: -t[0])
        chosen: list[Any] = []
        seen_k: set[str] = set()
        seen_s: set[str] = set()
        for sc_i, k14, smi, src in merged_cands:
            if k14 in seen_k or smi in seen_s:
                continue
            seen_k.add(k14)
            seen_s.add(smi)
            chosen.append((smi, float(sc_i), src) if return_scores else smi)
            if len(chosen) >= top_k:
                break
        out[qid] = chosen
    return out


@torch.inference_mode()
def sample_graph_completion_gpu_only(
    *,
    gc_ckpt: Path,
    gated_qids: list[int],
    queries_df: pl.DataFrame,
    query_store: SpectrumStore,
    fh_top2_by_qid: dict[int, list[tuple[str, float]]],
    seed_smiles_by_qid: dict[int, list[str]],
    device: torch.device,
    empty_db_qids: set[int] | None = None,
    cross_donors_by_qid: dict[int, list[Any]] | None = None,
    cfg: GraphCompletionServeConfig | None = None,
    force_fp16: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """PURE-GPU GraphCompletion sampling phase (`sample_complete_graphs`, ZERO RDKit rendering on GPU!).

    Returns `(raw_bundle, telemetry)` where `raw_bundle` can be passed straight to `finalize_graph_completion_cpu`
    (either immediately in live Kaggle serving OR persisted across a `gpu_gen -> cpujob` boundary!).
    """
    if cfg is None:
        cfg = GraphCompletionServeConfig()
    t0 = time.monotonic()
    if not gated_qids:
        return {
            "unique_payloads": {},
            "q_refs": {},
            "pred_fp_by_q_fi": {},
            "total_draws": 0,
            "n_nan": 0,
        }, {"n_gated": 0, "total_draws": 0, "unique_graphs": 0, "n_nan": 0, "peak_vram_gib": 0.0, "wall_s": 0.0}

    ckpt_p = check_unsealed(gc_ckpt)
    ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    mcfg = GraphCompletionConfig(**(ck.get("config") or ck["cfg"]))
    model = GraphCompletionDecoder(mcfg).to(device)
    model.load_state_dict(ck["ema_model"] if "ema_model" in ck else ck["model"], strict=True)
    model.eval()
    del ck

    amp_dtype = torch.float16 if force_fp16 else torch.bfloat16
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    adduct_lut = _build_store_adduct_lut(query_store)
    pol_lut = _build_store_pol_lut(query_store)
    q_sp_map = {
        int(q): [int(s) for s in (sp or [])]
        for q, sp in queries_df.select(pl.col("qid").cast(pl.Int64), "spectra").iter_rows()
    }
    empty_set = empty_db_qids or set()

    unique_payloads: dict[bytes, tuple[Any, ...]] = {}
    q_refs: dict[int, list[tuple[int, int, str, bytes, float]]] = {}
    pred_fp_by_q_fi: dict[tuple[int, int], np.ndarray] = {}
    total_draws = 0
    n_nan = 0

    for qid in sorted(set(int(q) for q in gated_qids)):
        sp_rows = q_sp_map.get(qid, [])
        f_menu = fh_top2_by_qid.get(qid, [])
        if not sp_rows or not f_menu:
            continue
        sp = _load_query_scans(
            query_store, adduct_lut, pol_lut, sp_rows, max_scans=cfg.max_scans, max_peaks=cfg.max_peaks
        )
        k_cap = cfg.k_empty_db if qid in empty_set else cfg.k_per_query
        if len(f_menu) >= 2:
            p2 = float(f_menu[1][1])
            q1 = int(round(k_cap * (0.65 if p2 >= 0.05 else 0.78)))
            quotas = [max(1, q1), max(1, k_cap - q1)]
            f_menu_use = f_menu[:2]
        else:
            quotas = [k_cap]
            f_menu_use = f_menu[:1]

        refs_q: list[tuple[int, int, str, bytes, float]] = []
        seeds_q = seed_smiles_by_qid.get(qid, [])
        cross_q = cross_donors_by_qid.get(qid, []) if cross_donors_by_qid else []
        for fi, ((form, _fp), quota) in enumerate(zip(f_menu_use, quotas, strict=True)):
            fvec, pmass = _formula_vec_and_mass(form)
            if pmass <= 0.0:
                continue
            with torch.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda", cache_enabled=False):
                fp_pf = model.predict_fp_probs(
                    torch.from_numpy(sp["peak_mz"][None]).to(device),
                    torch.from_numpy(sp["peak_nl"][None]).to(device),
                    torch.from_numpy(sp["peak_int"][None]).to(device),
                    torch.from_numpy(sp["peak_adduct"][None]).to(device),
                    torch.from_numpy(sp["peak_ce"][None]).to(device),
                    torch.from_numpy(sp["peak_has_ce"][None]).to(device),
                    torch.from_numpy(sp["peak_pol"][None]).to(device),
                    torch.from_numpy(sp["peak_mask"][None]).to(device),
                    torch.tensor([pmass], dtype=torch.float32, device=device),
                    torch.from_numpy(fvec[None]).to(device),
                )
            fp_np = fp_pf[0].float().cpu().numpy()
            if not np.isfinite(fp_np).all():
                n_nan += int((~np.isfinite(fp_np)).sum())
                fp_np = np.nan_to_num(fp_np, nan=0.0, posinf=1.0, neginf=0.0)
            pred_fp_by_q_fi[(qid, fi)] = fp_np
            scale = quota / max(1.0, float(k_cap))
            n_d_max = max(3, int(round(cfg.max_donors * scale))) if len(f_menu_use) > 1 else cfg.max_donors
            n_emp_q = max(8, int(round(cfg.draws_empty * scale)))

            donors_with_draws = build_partial_donors_v3_live(
                seeds_q,
                form,
                cross_formula_donors=cross_q,
                cos_gate=cfg.cos_gate,
                max_donors=n_d_max,
                base_draws=cfg.draws_per_donor,
            )
            jobs: list[tuple[tuple[np.ndarray, np.ndarray, np.ndarray] | None, int]] = list(donors_with_draws)
            jobs.append((None, n_emp_q))

            for a in range(0, len(jobs), 6):
                sub_jobs = jobs[a : a + 6]
                bs = len(sub_jobs)
                draws_list = [int(d) for _, d in sub_jobs]
                pmz_t = torch.from_numpy(np.repeat(sp["peak_mz"][None], bs, axis=0)).to(device)
                pnl_t = torch.from_numpy(np.repeat(sp["peak_nl"][None], bs, axis=0)).to(device)
                pint_t = torch.from_numpy(np.repeat(sp["peak_int"][None], bs, axis=0)).to(device)
                padd_t = torch.from_numpy(np.repeat(sp["peak_adduct"][None], bs, axis=0)).to(device)
                pce_t = torch.from_numpy(np.repeat(sp["peak_ce"][None], bs, axis=0)).to(device)
                phce_t = torch.from_numpy(np.repeat(sp["peak_has_ce"][None], bs, axis=0)).to(device)
                ppol_t = torch.from_numpy(np.repeat(sp["peak_pol"][None], bs, axis=0)).to(device)
                pmask_t = torch.from_numpy(np.repeat(sp["peak_mask"][None], bs, axis=0)).to(device)
                pmass_t = torch.full((bs,), pmass, dtype=torch.float32, device=device)
                fvec_t = torch.from_numpy(np.repeat(fvec[None], bs, axis=0)).to(device)

                q_seed = int((cfg.seed + int(qid) * 1000003 + fi * 13 + a) & 0x7FFFFFFF)
                with torch.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda", cache_enabled=False):
                    g_rows = model.sample_complete_graphs(
                        [form] * bs,
                        pmz_t, pnl_t, pint_t, padd_t, pce_t, phce_t, ppol_t, pmask_t, pmass_t, fvec_t,
                        donor_subgraphs=[j[0] for j in sub_jobs],
                        draws=max(draws_list),
                        draws_per_job=draws_list,
                        rounds=cfg.rounds,
                        temperatures=cfg.temperatures,
                        seed=q_seed,
                    )
                for row in g_rows:
                    for payload in row:
                        total_draws += 1
                        if payload is None:
                            continue
                        az, bm, chg, _vals, _rem_h, _ht, _qt, _pf, sc = payload
                        sc_f = float(sc)
                        if not np.isfinite(sc_f):
                            n_nan += 1
                            sc_f = -100.0
                        sig = str(form).encode("ascii") + b"|" + az.tobytes() + bm.tobytes() + chg.tobytes()
                        if sig not in unique_payloads:
                            unique_payloads[sig] = payload
                        refs_q.append((fi, quota, str(form), sig, sc_f))
        if refs_q:
            q_refs[qid] = refs_q

    peak_vram = round(float(torch.cuda.max_memory_reserved(device)) / (1024**3), 3) if device.type == "cuda" else 0.0
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    raw_bundle = {
        "unique_payloads": unique_payloads,
        "q_refs": q_refs,
        "pred_fp_by_q_fi": pred_fp_by_q_fi,
        "total_draws": total_draws,
        "n_nan": n_nan,
    }
    tel = {
        "n_gated": len(gated_qids),
        "total_draws": total_draws,
        "unique_graphs": len(unique_payloads),
        "n_nan": n_nan,
        "peak_vram_gib": peak_vram,
        "wall_s": round(time.monotonic() - t0, 2),
    }
    return raw_bundle, tel


def finalize_graph_completion_cpu(
    raw_bundle: dict[str, Any],
    *,
    exclude_mks_by_qid: dict[int, set[str]],
    key_map: dict[str, str] | None = None,
    workers: int = 4,
) -> tuple[pl.DataFrame, dict[str, str], dict[str, Any]]:
    """PURE-CPU parallel RDKit rendering, Morgan2-2048 soft-Tanimoto scoring, and canonical `metric_key` dedupe."""
    t0 = time.monotonic()
    km = {} if key_map is None else dict(key_map)
    empty_df = pl.DataFrame(
        schema={
            "qid": pl.Int64,
            "ik14": pl.String,
            "metric_key": pl.String,
            "smiles": pl.String,
            "formula": pl.String,
            "gc_score": pl.Float64,
            "source": pl.String,
        }
    )
    unique_payloads: dict[bytes, tuple[Any, ...]] = raw_bundle.get("unique_payloads", {})
    q_refs: dict[int, list[tuple[int, int, str, bytes, float]]] = raw_bundle.get("q_refs", {})
    pred_fp_by_q_fi: dict[tuple[int, int], np.ndarray] = raw_bundle.get("pred_fp_by_q_fi", {})
    total_draws = int(raw_bundle.get("total_draws", 0))
    n_nan = int(raw_bundle.get("n_nan", 0))

    if not unique_payloads or not q_refs:
        return empty_df, km, {
            "n_emitted": 0,
            "total_draws": total_draws,
            "total_valid": 0,
            "n_nan": n_nan,
            "cpu_wall_s": round(time.monotonic() - t0, 2),
        }

    # 1. Parallel RDKit rendering on UNIQUE integer graphs only (20-45% dedupe!)
    eff_w = max(1, min(int(workers), compile_cache.pool_size(int(workers))))
    items = list(unique_payloads.items())
    sig_to_mol: dict[bytes, tuple[str, str]] = {}
    if eff_w > 1 and len(items) >= 128:
        chunks = [items[i : i + 64] for i in range(0, len(items), 64)]
        with ProcessPoolExecutor(max_workers=eff_w, mp_context=mp.get_context("forkserver")) as ex:
            for res in ex.map(_render_payload_chunk, chunks):
                for sig, smi, ik14 in res:
                    if smi and ik14:
                        sig_to_mol[sig] = (smi, ik14)
    else:
        for sig, smi, ik14 in _render_payload_chunk(items):
            if smi and ik14:
                sig_to_mol[sig] = (smi, ik14)

    uniq_smis = sorted({smi for smi, _ik in sig_to_mol.values()})
    if not uniq_smis:
        return empty_df, km, {
            "n_emitted": 0,
            "total_draws": total_draws,
            "total_valid": 0,
            "n_nan": n_nan,
            "cpu_wall_s": round(time.monotonic() - t0, 2),
        }

    # 2. Resolve canonical metric_keys + Morgan2-2048 packed bits ONCE per unique SMILES
    km = resolve_metric_keys(uniq_smis, km, workers=eff_w)
    fp_cache: dict[str, np.ndarray] = {}
    if eff_w > 1 and len(uniq_smis) >= 256:
        chunks_s = [uniq_smis[i : i + 64] for i in range(0, len(uniq_smis), 64)]
        with ProcessPoolExecutor(max_workers=eff_w, mp_context=mp.get_context("forkserver")) as ex:
            for res in ex.map(_fp_chunk, chunks_s):
                for s, fp_b in res:
                    fp_cache[s] = np.frombuffer(fp_b, dtype=np.uint8).copy()
    else:
        for s, fp_b in _fp_chunk(uniq_smis):
            fp_cache[s] = np.frombuffer(fp_b, dtype=np.uint8).copy()

    # 3. Deduplicate per query BEFORE capping
    out_q: list[int] = []
    out_ik: list[str] = []
    out_mk: list[str] = []
    out_sm: list[str] = []
    out_fm: list[str] = []
    out_sc: list[float] = []
    total_valid = 0

    for qid in sorted(q_refs.keys()):
        excl = exclude_mks_by_qid.get(qid, set())
        by_fi: dict[int, tuple[int, dict[str, tuple[str, str, str, float, int]]]] = {}
        for fi, quota, form, sig, sc in q_refs[qid]:
            pair = sig_to_mol.get(sig)
            if pair is None:
                continue
            total_valid += 1
            smi, ik14 = pair
            mk = km.get(smi, "")
            if not mk or mk in excl:
                continue
            if fi not in by_fi:
                by_fi[fi] = (quota, {})
            d_mk = by_fi[fi][1]
            fp_q = pred_fp_by_q_fi.get((qid, fi))
            sc_nat = float(sc) + (1.5 * _soft_fp_tanimoto(fp_q, fp_cache.get(smi)) if fp_q is not None else 0.0)
            prev = d_mk.get(mk)
            if prev is None:
                d_mk[mk] = (smi, ik14, form, sc_nat, 1)
            else:
                if sc_nat > prev[3]:
                    d_mk[mk] = (smi, ik14, form, sc_nat, prev[4] + 1)
                else:
                    d_mk[mk] = (prev[0], prev[1], prev[2], prev[3], prev[4] + 1)

        seen_mk: set[str] = set(excl)
        for fi in sorted(by_fi.keys()):
            quota, d_mk = by_fi[fi]
            ranked = sorted(d_mk.items(), key=lambda kv: -(kv[1][3] + 0.15 * np.log1p(kv[1][4])))
            added = 0
            for mk, (smi, ik14, form, sc_nat, cnt) in ranked:
                if mk in seen_mk:
                    continue
                seen_mk.add(mk)
                out_q.append(qid)
                out_ik.append(ik14)
                out_mk.append(mk)
                out_sm.append(smi)
                out_fm.append(form)
                out_sc.append(float(sc_nat + 0.15 * np.log1p(cnt)))
                added += 1
                if added >= quota:
                    break

    gc_df = pl.DataFrame(
        {
            "qid": pl.Series(out_q, dtype=pl.Int64),
            "ik14": pl.Series(out_ik, dtype=pl.String),
            "metric_key": pl.Series(out_mk, dtype=pl.String),
            "smiles": pl.Series(out_sm, dtype=pl.String),
            "formula": pl.Series(out_fm, dtype=pl.String),
            "gc_score": pl.Series(out_sc, dtype=pl.Float64),
            "source": pl.Series(["gc_v2"] * len(out_q), dtype=pl.String),
        }
    )
    tel = {
        "n_queries_emitted": int(gc_df["qid"].n_unique()) if not gc_df.is_empty() else 0,
        "n_emitted": gc_df.height,
        "total_draws": total_draws,
        "total_valid": total_valid,
        "valid_rate": round(total_valid / max(1, total_draws), 4),
        "n_nan": n_nan,
        "cpu_wall_s": round(time.monotonic() - t0, 2),
    }
    return gc_df, km, tel


@torch.inference_mode()
def generate_graph_completion_v2_live(
    *,
    gc_ckpt: Path,
    gated_qids: list[int],
    queries_df: pl.DataFrame,
    query_store: SpectrumStore,
    fh_top2_by_qid: dict[int, list[tuple[str, float]]],
    seed_smiles_by_qid: dict[int, list[str]],
    exclude_mks_by_qid: dict[int, set[str]],
    device: torch.device,
    empty_db_qids: set[int] | None = None,
    cross_donors_by_qid: dict[int, list[Any]] | None = None,
    key_map: dict[str, str] | None = None,
    cfg: GraphCompletionServeConfig | None = None,
    force_fp16: bool = True,
    workers: int = 4,
) -> tuple[pl.DataFrame, dict[str, str], dict[str, Any]]:
    """Run `GraphCompletionDecoder v2/v3` strictly blind on `gated_qids` and return canonical deduped candidates."""
    t0 = time.monotonic()
    raw_bundle, gpu_tel = sample_graph_completion_gpu_only(
        gc_ckpt=gc_ckpt,
        gated_qids=gated_qids,
        queries_df=queries_df,
        query_store=query_store,
        fh_top2_by_qid=fh_top2_by_qid,
        seed_smiles_by_qid=seed_smiles_by_qid,
        device=device,
        empty_db_qids=empty_db_qids,
        cross_donors_by_qid=cross_donors_by_qid,
        cfg=cfg,
        force_fp16=force_fp16,
    )
    gc_df, km, cpu_tel = finalize_graph_completion_cpu(
        raw_bundle,
        exclude_mks_by_qid=exclude_mks_by_qid,
        key_map=key_map,
        workers=workers,
    )
    tel = {
        **gpu_tel,
        **cpu_tel,
        "wall_s": round(time.monotonic() - t0, 2),
    }
    return gc_df, km, tel
