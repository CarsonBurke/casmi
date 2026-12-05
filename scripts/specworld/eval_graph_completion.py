"""Brutally Honest Blind + Oracle Benchmark for `GraphCompletionDecoder v2` (`BondFrontierState`).

Evaluates on the exact matched Track H / IsoRefine v2 panels:
  1. `z_np` (`204q`, including `96q` heavy `>= 500 Da` and `28q` 1-edit),
  2. `W1 C3/np` (`97q`, including `15q` heavy `>= 500 Da` and `96q` zero-tautomer).

v2 Serving Donor & Reranking Upgrades:
  - `Atom-pLDDT` per-atom confidence pruning (`SpecUni v29 + AtomPLDDTHead`, strictly spectrum-matched
    and shuffled identically on foreign-spectrum controls!),
  - Single-ring deletion (`RingInfo().AtomRings()`) + acyclic linker/amide/ester/glycosidic cuts,
  - Cross-formula `SpecEmbed-ANN v3` analog retrieval (`data/cache/specembed_ann_v3_library_open_v2/`,
    strictly truth-masked and spectrum-shuffled on foreign controls!) with formula-constrained pruning,
  - Native taken-frontier + bonded-edge + predicted Morgan2 soft-Tanimoto scoring AND frozen
    `SpecUni v29 + Atom-pLDDT` reranking BEFORE `@8/@16/@32` capping,
  - Strict canonical `metric_key` deduplication BEFORE capping, pre-cap hit logging, RNG-matched
    foreign-spectrum controls on BOTH hybrid AND empty-start, ONE shared canonical `@32` union
    vs the 3-way portfolio, `W1 C3/np` full-chain MRR, and pure FP16 `2xT4` 0-NaN safety.

ZERO NIST, ZERO third-party pretrained weights, ZERO `pc_sids`, ZERO sealed `H2` access.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import multiprocessing as mp
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = ROOT if (ROOT / "data/library_open_v2").exists() else ROOT.parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from casmi import usage  # noqa: E402
from casmi.absent.error_map_edit import DEFAULT_SPECTRA_STORE  # noqa: E402
from casmi.analogs_embed import encode_query_bags_specembed, load_specembed_checkpoint  # noqa: E402
from casmi.chem import (  # noqa: E402
    ELEMENT_INDEX,
    ELEMENT_MASSES,
    ELEMENTS,
    MetricKeys,
    metric_key,
    parse_formula,
)
from casmi.cuda_graph import use_expandable_segments  # noqa: E402
from casmi.e2s.kpack import PackedSpectra, PackedStore  # noqa: E402
from casmi.generate.modular_np import load_v4_embargo_keys  # noqa: E402
from casmi.metric import grouped_rr  # noqa: E402
from casmi.plddt.mcs_data import mol_from_packed  # noqa: E402
from casmi.plddt.search import load_plddt_head, score_smiles_bags_plddt  # noqa: E402
from casmi.plddt.train import DEFAULT_SPECUNI_CKPT, load_frozen_specuni  # noqa: E402
from casmi.spectra import SpectrumStore  # noqa: E402
from casmi.specuni.train import _enable_cuda_fast_math  # noqa: E402
from casmi.specworld.bond_frontier import (  # noqa: E402
    _ATOMIC_TO_ELEM_IDX,
    BondFrontierState,
    kekulize_drawn_bonds,
)
from casmi.specworld.data import check_unsealed  # noqa: E402
from casmi.specworld.discrete_generator import (  # noqa: E402
    GraphCompletionConfig,
    GraphCompletionDecoder,
)
from casmi.specworld.graph_completion_data import (  # noqa: E402
    _build_store_adduct_lut,
    _build_store_pol_lut,
    pack_scans_for_completion,
)

RDLogger.DisableLog("rdApp.*")

PREP_EVAL_DIR = Path("data/tmp/isorefine_v2_20261204/eval/prep")
FH_BLIND_PARQUET = Path("data/tmp/modular_np_v2_20261204/fh_blind_454q.parquet")
ISOREFINE_V2_REPORT = Path("data/tmp/isorefine_v2_20261204/eval_v22_st500/eval_v2_report.json")
TRACK_H_REPORT = Path("data/tmp/distill_20261203/stage3_eval/stage3_report.json")
MODULAR_V2_REPORT = Path("data/tmp/modular_np_v2_20261204/part2_retriever_eval.json")
DEFAULT_PLDDT_CKPT = Path("runs/plddt/atom_plddt_v1/best_ema.pt")
DEFAULT_SPECEMBED_V3_CKPT = Path("runs/analogs/specembed_ann_v3/best.pt")
DEFAULT_SPECEMBED_V3_CACHE = Path("data/cache/specembed_ann_v3_library_open_v2")
MASS_BY_EIDX = np.asarray(ELEMENT_MASSES, dtype=np.float64)


def _formula_vec_and_mass(formula: str) -> tuple[np.ndarray, float]:
    vec = np.zeros(len(ELEMENTS), dtype=np.float32)
    try:
        for e, c in parse_formula(formula).items():
            if e in ELEMENT_INDEX:
                vec[ELEMENT_INDEX[e]] = float(c)
    except Exception:
        pass
    mass = float(vec.astype(np.float64) @ MASS_BY_EIDX)
    return vec, mass


def _load_query_scans(
    sp_store: SpectrumStore,
    adduct_lut: np.ndarray,
    pol_lut: np.ndarray,
    spec_rows: list[int],
    *,
    max_peaks: int = 128,
) -> dict[str, np.ndarray]:
    scans: list[tuple[np.ndarray, np.ndarray, float, int, float, float, int]] = []
    for lr in spec_rows[:6]:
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
    """Take the largest connected component induced by `keep_idx`."""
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
    return elems[idx].copy(), bonds[np.ix_(idx, idx)].copy(), charges[idx].copy()


def _prune_cross_formula_donor(
    mol: Chem.Mol,
    elems: np.ndarray,
    kek: np.ndarray,
    charges: np.ndarray,
    in_ring: np.ndarray,
    target_formula: str,
    atom_score: np.ndarray | None,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Formula-constrained pruning of a cross-formula `SpecEmbed-v3` analog into feasible core(s)."""
    counts = parse_formula(target_formula)
    if not counts or set(counts).difference(ELEMENTS):
        return []
    t_vec = [int(counts.get(e, 0)) for e in ELEMENTS]
    n = len(elems)
    deg = (kek > 0).sum(axis=1)
    # Score each atom: higher = keep! Prefer high Atom-pLDDT, ring atoms, higher degree
    keep_prio = np.zeros(n, dtype=np.float64)
    for i in range(n):
        sc_i = float(atom_score[i]) if (atom_score is not None and i < len(atom_score)) else 0.5
        keep_prio[i] = 2.0 * sc_i + 0.35 * float(in_ring[i]) + 0.10 * float(deg[i])

    # 1. Remove any atom whose element exceeds target inventory (lowest priority first)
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

    n_target_heavy = sum(c for e, c in counts.items() if e != "H")
    out: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    # Never emit an unmodified same-size copy (`e_rem == 0`); require strictly fewer heavy atoms than target!
    keep_ordered = sorted(keep_set, key=lambda i: -keep_prio[i])
    for frac in (1.0, 0.88, 0.74, 0.58):
        k = max(3, min(n_target_heavy - 1, int(round(len(keep_ordered) * frac))))
        if k < 3:
            continue
        sub = _extract_connected_subgraph(elems, kek, charges, keep_ordered[:k])
        if sub is not None and len(sub[0]) < n_target_heavy and BondFrontierState.can_seed(target_formula, sub[0], sub[1], sub[2]):
            out.append(sub)
            if len(out) >= 2:
                break

    # If DBE was still too high on the full cross-formula analog, try deleting one ring!
    if not out:
        rings = [set(r) for r in mol.GetRingInfo().AtomRings() if len(r) >= 3]
        for rset in rings[:3]:
            rem = [i for i in keep_ordered if i not in rset]
            sub = _extract_connected_subgraph(elems, kek, charges, rem)
            if sub is not None and len(sub[0]) < n_target_heavy and BondFrontierState.can_seed(target_formula, sub[0], sub[1], sub[2]):
                out.append(sub)
                break
    return out


def build_partial_donors_for_query(
    seed_smiles: list[str],
    target_formula: str,
    atom_scores: dict[str, np.ndarray] | None = None,
    cross_formula_smiles: list[str] | None = None,
    *,
    max_donors: int = 10,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Extract diverse feasible partial donor subgraphs:
    1. `Atom-pLDDT`-pruned same-formula DB seeds (quantile keeps + low-pLDDT patch drop),
    2. Single-ring-deleted cores (`RingInfo().AtomRings()` ranked by lowest pLDDT / peripheral ring),
    3. Acyclic linker / amide / ester / glycosidic cut cores,
    4. Cross-formula `SpecEmbed-v3` analog formula-pruned cores (including for heavy >=500 Da & 0-seed queries!),
    5. Murcko scaffold + peripheral leaf/branch drops.
    """
    donors: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    seen_sig: set[bytes] = set()

    def _try_add(sub: tuple[np.ndarray, np.ndarray, np.ndarray] | None, cap: int = max_donors) -> bool:
        if sub is None or len(donors) >= cap:
            return False
        de, db, dq = sub
        sig = de.tobytes() + db.tobytes()
        if sig in seen_sig:
            return False
        if BondFrontierState.can_seed(target_formula, de, db, dq):
            seen_sig.add(sig)
            donors.append(sub)
            return True
        return False

    # Reserve up to 3 slots for cross-formula SpecEmbed-v3 analogs when available
    n_cross_reserve = 3 if cross_formula_smiles else 0
    same_cap = max(2, max_donors - n_cross_reserve) if seed_smiles else 0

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

        sc_raw = atom_scores.get(smi) if atom_scores is not None else None
        sc = sc_raw[:n] if (sc_raw is not None and len(sc_raw) >= n) else None

        # A. Atom-pLDDT confidence pruning (highest priority when available!)
        if sc is not None:
            rank = np.argsort(-sc)
            for frac in (0.90, 0.78, 0.62):
                k = max(3, min(n - 1, int(round(n * frac))))
                _try_add(_extract_connected_subgraph(elems, kek, charges, rank[:k].tolist()), same_cap)
            # Drop low-confidence atoms (p_atom < 0.45) directly
            hi_idx = [i for i in range(n) if float(sc[i]) >= 0.45]
            if 3 <= len(hi_idx) < n:
                _try_add(_extract_connected_subgraph(elems, kek, charges, hi_idx), same_cap)

        # B. Single-ring deletion (exact fix for QID 2973 missing-ring & substituted ring systems!)
        rings = [list(r) for r in mol.GetRingInfo().AtomRings() if 3 <= len(r) <= 8]
        if rings:
            ring_membership = np.zeros(n, dtype=np.int32)
            for r_at in rings:
                for a in r_at:
                    ring_membership[a] += 1

            def _ring_drop_key(
                r_at: list[int], _sc=sc, _rm=ring_membership
            ) -> tuple[float, float]:
                # Drop lowest Atom-pLDDT ring first, tie-breaking by fewest shared fusion atoms (peripheral ring!)
                mean_p = float(np.mean([_sc[a] for a in r_at])) if _sc is not None else 0.5
                n_shared = float(sum(1 for a in r_at if _rm[a] > 1))
                return (mean_p, n_shared)

            rings.sort(key=_ring_drop_key)
            for r_at in rings[:2]:
                # First try deleting only non-bridgehead atoms of the ring, then the whole ring
                non_shared = {a for a in r_at if ring_membership[a] == 1}
                for drop_set in (non_shared, set(r_at)):
                    if not drop_set or len(drop_set) >= n - 2:
                        continue
                    keep = [i for i in range(n) if i not in drop_set]
                    if _try_add(_extract_connected_subgraph(elems, kek, charges, keep), same_cap):
                        break

        # C. Acyclic linker / amide / ester / glycosidic bond cuts (keeps the higher-pLDDT or larger half!)
        cut_cands: list[tuple[float, list[int]]] = []
        for b in mol.GetBonds():
            if b.IsInRing() or int(round(b.GetBondTypeAsDouble())) != 1:
                continue
            u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            # Focus on exocyclic or heteroatom-adjacent linkers
            if not (in_ring[u] or in_ring[v] or elems[u] != 6 or elems[v] != 6):
                continue
            # Split across bond (u, v) via BFS from u without crossing (u, v)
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
                    p_score = float(np.mean([sc[a] for a in part])) if sc is not None else float(len(part)) / n
                    cut_cands.append((p_score, part))
        cut_cands.sort(key=lambda x: -x[0])
        for _, part in cut_cands[:2]:
            _try_add(_extract_connected_subgraph(elems, kek, charges, part), same_cap)

        # D. Peripheral leaf/branch drop & Murcko scaffold fallback
        deg = (kek > 0).sum(axis=1)
        leaves = [i for i in range(n) if deg[i] == 1 and in_ring[i] == 0]
        if leaves:
            if sc is not None:
                leaves.sort(key=lambda i: float(sc[i]))
            else:
                leaves.sort(key=lambda i: (-(int(elems[i]) != 6), -i))
            for drop_k in (1, 2):
                if len(leaves) >= drop_k:
                    drop_set = set(leaves[:drop_k])
                    keep = [i for i in range(n) if i not in drop_set]
                    _try_add(_extract_connected_subgraph(elems, kek, charges, keep), same_cap)

        scaf = MurckoScaffold.GetScaffoldForMol(mol)
        if scaf is not None and 3 <= scaf.GetNumAtoms() < n:
            m_idx = mol.GetSubstructMatch(scaf)
            if m_idx:
                _try_add(_extract_connected_subgraph(elems, kek, charges, list(m_idx)), same_cap)

    # E. Cross-formula SpecEmbed-v3 analog cores (formula-constrained pruning!)
    if cross_formula_smiles:
        for smi in cross_formula_smiles[:6]:
            if len(donors) >= max_donors:
                break
            arr = _mol_kekule_arrays(smi)
            if arr is None:
                continue
            mol, elems, kek, charges, in_ring = arr
            if len(elems) < 4:
                continue
            sc_raw = atom_scores.get(smi) if atom_scores is not None else None
            sc = sc_raw[: len(elems)] if (sc_raw is not None and len(sc_raw) >= len(elems)) else None
            for sub in _prune_cross_formula_donor(mol, elems, kek, charges, in_ring, target_formula, sc):
                _try_add(sub, max_donors)
                if len(donors) >= max_donors:
                    break

    return donors


def _mkey_and_fp_chunk(smis: list[str]) -> list[tuple[str, str, bytes]]:
    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    out: list[tuple[str, str, bytes]] = []
    for s in smis:
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            out.append((s, "", bytes(256)))
            continue
        mk = metric_key(s) or ""
        fp = np.packbits(gen.GetFingerprintAsNumPy(mol).astype(np.uint8)).tobytes()
        out.append((s, mk, fp))
    return out


def _resolve_mkeys_and_fps(
    smis: list[str],
    mkey_cache: dict[str, str],
    fp_cache: dict[str, np.ndarray],
    mk_store: MetricKeys | None,
    workers: int = 4,
) -> None:
    """Resolve canonical tautomer `metric_key` and Morgan2-2048 packed bits for unique SMILES in parallel."""
    missing = sorted({s for s in smis if s and (s not in mkey_cache or s not in fp_cache)})
    if not missing:
        return
    # Fast persistent metric_key lookup where available
    if mk_store is not None:
        need_mk = [s for s in missing if s not in mkey_cache]
        if need_mk:
            try:
                held_map = mk_store.held(pl.Series("smiles", need_mk))
                if isinstance(held_map, dict):
                    for s in need_mk:
                        v = held_map.get(s)
                        if v:
                            mkey_cache[s] = v.decode("ascii") if isinstance(v, (bytes, bytearray)) else str(v)
            except Exception:
                pass
    still = [s for s in missing if s not in mkey_cache or s not in fp_cache]
    if still:
        chunks = [still[i : i + 64] for i in range(0, len(still), 64)]
        ctx = mp.get_context("forkserver")
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
            for res in ex.map(_mkey_and_fp_chunk, chunks):
                for s, mk, fp_b in res:
                    if s not in mkey_cache:
                        mkey_cache[s] = mk
                    fp_cache[s] = np.frombuffer(fp_b, dtype=np.uint8).copy()


def _soft_fp_tanimoto(pred_probs: np.ndarray, fp_packed: np.ndarray | None) -> float:
    """Continuous Tanimoto between predicted `(2048,)` Morgan2 probabilities and binary candidate Morgan2."""
    if fp_packed is None or not fp_packed.any():
        return 0.0
    bits = np.unpackbits(fp_packed).astype(np.float32)
    inter = float(np.dot(pred_probs, bits))
    denom = float(pred_probs.sum() + bits.sum() - inter)
    return inter / max(denom, 1e-6)


def _load_fh_top2_map(panel: str) -> dict[int, list[tuple[str, float]]]:
    """Load strictly blind `FormulaHead +-20ppm` Top-2 `(formula, prob)` per `qid`."""
    path = check_unsealed(DATA_ROOT / FH_BLIND_PARQUET)
    df = pl.read_parquet(path).filter(pl.col("panel") == panel).sort(["qid", "fh_rank"])
    out: dict[int, list[tuple[str, float]]] = defaultdict(list)
    for qid, form, prob in df.select(["qid", "formula", "fh_prob"]).iter_rows():
        lst = out[int(qid)]
        if len(lst) < 2 and form and all(f != form for f, _ in lst):
            lst.append((str(form), float(prob)))
    return out


def _derangement(n: int, seed: int) -> np.ndarray:
    """Deterministic fixed-point-free permutation for matched foreign-spectrum controls."""
    if n <= 1:
        return np.arange(n, dtype=np.int64)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    for i in range(n):
        if perm[i] == i:
            j = (i + 1) % n
            perm[i], perm[j] = perm[j], perm[i]
    return perm


@torch.inference_mode()
def retrieve_specembed_v3_analogs(
    records: list[dict[str, Any]],
    sp_store: SpectrumStore,
    spec_field: str,
    device: torch.device,
    *,
    v4_clean_forbid: set[str] | None = None,
    shuffle_spec: bool = False,
    top_k: int = 6,
) -> list[list[str]]:
    """Retrieve strictly blind Top-K cross-formula `SpecEmbed-ANN v3` analogs per query.

    When `v4_clean_forbid` is provided (default: ALL `v4_embargo` keys + ALL eval truth keys +
    ALL H2-embargoed `library_open_v2` keys), guarantees 0% overlap with any eval panel or sibling
    embargoed series!
    """
    ckpt_p = check_unsealed(DATA_ROOT / DEFAULT_SPECEMBED_V3_CKPT)
    cache_dir = check_unsealed(DATA_ROOT / DEFAULT_SPECEMBED_V3_CACHE)
    lib_dir = check_unsealed(DATA_ROOT / "data/library_open_v2")

    se_model, _ = load_specembed_checkpoint(ckpt_p, device)
    n_q = len(records)
    perm = _derangement(n_q, seed=20269999) if (shuffle_spec and n_q > 1) else np.arange(n_q, dtype=np.int64)
    q_df = pl.DataFrame(
        {
            "qid": [int(r["qid"]) for r in records],
            "spectra": [[int(s) for s in records[int(perm[i])][spec_field]] for i in range(n_q)],
        }
    )
    z_q, _, _ = encode_query_bags_specembed(se_model, q_df, sp_store, device, batch_size=256, use_fp16=True)
    del se_model
    torch.cuda.empty_cache()

    emb_lib = np.load(cache_dir / "embeddings.npy", mmap_mode="r")
    keys_df = pl.read_parquet(cache_dir / "keys.parquet", columns=["key", "mol_id"])
    lib_keys = keys_df["key"].to_list()
    lib_mids = keys_df["mol_id"].to_numpy()
    st_df = pl.read_parquet(lib_dir / "structures.parquet", columns=["mol_id", "smiles", "n_heavy", "train_ik14s"])
    mid_to_smi = dict(zip(st_df["mol_id"].to_list(), st_df["smiles"].to_list(), strict=True))
    mid_to_nh = dict(zip(st_df["mol_id"].to_list(), st_df["n_heavy"].to_list(), strict=True))
    mid_to_tiks = dict(zip(st_df["mol_id"].to_list(), st_df["train_ik14s"].to_list(), strict=True))
    del keys_df, st_df

    # Precompute global clean-bank mask (excludes ALL v4_embargo + H2-embargoed library keys!)
    global_blocked = np.zeros(len(lib_keys), dtype=np.bool_)
    if v4_clean_forbid:
        for i, lk in enumerate(lib_keys):
            k14 = str(lk)[:14]
            if k14 in v4_clean_forbid:
                global_blocked[i] = True
                continue
            tiks = mid_to_tiks.get(int(lib_mids[i])) or []
            if any(str(t)[:14] in v4_clean_forbid for t in tiks if t):
                global_blocked[i] = True

    # GPU chunked matmul against 406k FP16 library bank (< 0.4s on RTX 5090!)
    zq_f = z_q.float()
    top_n = 64
    best_scores = torch.full((n_q, top_n), -1e9, device=device, dtype=torch.float32)
    best_idx = torch.zeros((n_q, top_n), device=device, dtype=torch.long)
    chunk = 65536
    for c0 in range(0, len(emb_lib), chunk):
        c1 = min(c0 + chunk, len(emb_lib))
        eb = torch.from_numpy(np.asarray(emb_lib[c0:c1], dtype=np.float16)).to(device=device, dtype=torch.float32)
        sims = zq_f @ eb.T  # (Q, C)
        if v4_clean_forbid:
            blk_t = torch.from_numpy(global_blocked[c0:c1]).to(device)
            sims.masked_fill_(blk_t[None, :], -1e9)
        k_cur = min(top_n, c1 - c0)
        v_cur, i_cur = torch.topk(sims, k=k_cur, dim=-1)
        i_cur = i_cur + c0
        comb_v = torch.cat((best_scores, v_cur), dim=-1)
        comb_i = torch.cat((best_idx, i_cur), dim=-1)
        top_v, top_p = torch.topk(comb_v, k=top_n, dim=-1)
        best_scores = top_v
        best_idx = torch.gather(comb_i, 1, top_p)
        del eb, sims

    top_idx_np = best_idx.cpu().numpy()
    del z_q, zq_f, best_scores, best_idx
    torch.cuda.empty_cache()

    out: list[list[str]] = []
    for qi, rec in enumerate(records):
        forbid = {str(rec["truth_key"])[:14], str(rec.get("truth_ik14", ""))[:14]}
        for smk in rec.get("seed_mks", []):
            forbid.add(str(smk)[:14])
        smis: list[str] = []
        seen_s: set[str] = set()
        for row_i in top_idx_np[qi].tolist():
            if global_blocked[row_i]:
                continue
            lk = str(lib_keys[row_i])[:14]
            if lk in forbid:
                continue
            mid = int(lib_mids[row_i])
            nh = int(mid_to_nh.get(mid, 0))
            if not 4 <= nh <= 96:
                continue
            smi = mid_to_smi.get(mid, "")
            if smi and smi not in seen_s:
                seen_s.add(smi)
                smis.append(smi)
                if len(smis) >= top_k:
                    break
        out.append(smis)
    return out


@torch.inference_mode()
def score_donors_with_plddt(
    specuni: torch.nn.Module,
    plddt_head: torch.nn.Module,
    records: list[dict[str, Any]],
    cross_donors: list[list[str]],
    packed_spectra: PackedSpectra,
    spec_field: str,
    work_dir: Path,
    device: torch.device,
    *,
    shuffle_spec: bool = False,
) -> list[dict[str, np.ndarray]]:
    """Compute per-atom `Atom-pLDDT` `p_atom` maps for same-formula seeds + cross-formula analogs."""
    n_q = len(records)
    perm = _derangement(n_q, seed=20269999) if (shuffle_spec and n_q > 1) else np.arange(n_q, dtype=np.int64)
    bags: list[dict[str, Any]] = []
    for qi, rec in enumerate(records):
        smis = list(dict.fromkeys(list(rec.get("seed_smiles", [])[:4]) + list(cross_donors[qi][:6])))
        scans = [int(s) for s in records[int(perm[qi])][spec_field]]
        if smis and scans:
            bags.append({"qid": int(rec["qid"]), "spectra": scans, "smiles": smis})
    if not bags:
        return [{} for _ in range(n_q)]
    work_dir.mkdir(parents=True, exist_ok=True)
    sc_map = score_smiles_bags_plddt(
        specuni,
        plddt_head,
        bags,
        packed_spectra,
        work_dir,
        device,
        batch_queries=4,
        chunk_k=16,
        need_atom_maps=True,
    )
    out: list[dict[str, np.ndarray]] = []
    for rec in records:
        q_sc = sc_map.get(int(rec["qid"]), {})
        out.append({smi: ent["p_atom"] for smi, ent in q_sc.items() if "p_atom" in ent})
    return out


@torch.inference_mode()
def evaluate_panel(
    model: GraphCompletionDecoder,
    records: list[dict[str, Any]],
    sp_store: SpectrumStore,
    adduct_lut: np.ndarray,
    pol_lut: np.ndarray,
    spec_field: str,
    device: torch.device,
    mkey_cache: dict[str, str],
    fp_cache: dict[str, np.ndarray],
    mk_store: MetricKeys | None,
    *,
    formula_field: str = "blind_formula",
    fh_top2_map: dict[int, list[tuple[str, float]]] | None = None,
    mode: str = "hybrid",   # "empty" | "partial" | "hybrid"
    draws_empty: int = 32,
    draws_per_donor: int = 8,
    max_donors: int = 10,
    rounds: int = 12,
    shuffle_spec: bool = False,
    cross_donors_by_q: list[list[str]] | None = None,
    atom_scores_by_q: list[dict[str, np.ndarray]] | None = None,
    specuni: torch.nn.Module | None = None,
    plddt_head: torch.nn.Module | None = None,
    packed_spectra: PackedSpectra | None = None,
    rerank_work_dir: Path | None = None,
    seed: int = 20261205,
) -> tuple[dict[str, Any], list[list[tuple[str, str, float]]], list[list[tuple[str, str, float]]]]:
    """Run GraphCompletionDecoder v2 on a panel with strict canonical `metric_key` dedupe BEFORE capping.

    Returns `(summary, native_proposals_per_q, reranked_proposals_per_q)`.
    """
    t0 = time.monotonic()
    n_q = len(records)
    perm = _derangement(n_q, seed=20269999) if (shuffle_spec and n_q > 1) else np.arange(n_q, dtype=np.int64)

    packed_specs = [
        _load_query_scans(sp_store, adduct_lut, pol_lut, [int(s) for s in records[int(perm[i])][spec_field]])
        for i in range(n_q)
    ]

    # Phase 1: Generate all raw draws on GPU + predict per-query Morgan2-2048 probabilities
    raw_by_q: list[list[tuple[int, int, str, float]]] = []
    pred_fp_by_q: list[np.ndarray] = []
    all_gen_smis: list[str] = []
    total_draws = 0
    total_valid = 0

    for qi, rec in enumerate(records):
        qid = int(rec["qid"])
        sp = packed_specs[qi]

        if fh_top2_map is not None:
            f_menu = fh_top2_map.get(qid) or [(str(rec[formula_field]), 1.0)]
            if len(f_menu) == 2:
                p2 = f_menu[1][1]
                quotas = [20, 12] if p2 >= 0.05 else [24, 8]
            else:
                quotas = [32]
        else:
            f_menu = [(str(rec[formula_field]), 1.0)]
            quotas = [32]

        # Predict Morgan2-2048 substructure probs from top-1 formula + query scans ONCE
        fvec0, pmass0 = _formula_vec_and_mass(f_menu[0][0])
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda", cache_enabled=False):
            fp_p0 = model.predict_fp_probs(
                torch.from_numpy(sp["peak_mz"][None]).to(device),
                torch.from_numpy(sp["peak_nl"][None]).to(device),
                torch.from_numpy(sp["peak_int"][None]).to(device),
                torch.from_numpy(sp["peak_adduct"][None]).to(device),
                torch.from_numpy(sp["peak_ce"][None]).to(device),
                torch.from_numpy(sp["peak_has_ce"][None]).to(device),
                torch.from_numpy(sp["peak_pol"][None]).to(device),
                torch.from_numpy(sp["peak_mask"][None]).to(device),
                torch.tensor([pmass0], dtype=torch.float32, device=device),
                torch.from_numpy(fvec0[None]).to(device),
            )
        pred_fp_by_q.append(fp_p0[0].cpu().numpy())

        q_raw: list[tuple[int, int, str, float]] = []
        for fi, ((form, _fprob), quota) in enumerate(zip(f_menu, quotas, strict=True)):
            fvec, pmass = _formula_vec_and_mass(form)
            scale = quota / 32.0
            n_d_max = max(2, int(round(max_donors * scale))) if len(f_menu) > 1 else max_donors
            n_emp_q = max(8, int(round((draws_empty if mode == "empty" else max(16, draws_empty // 2)) * scale)))

            jobs: list[tuple[tuple[np.ndarray, np.ndarray, np.ndarray] | None, int]] = []
            if mode in ("partial", "hybrid"):
                a_sc = atom_scores_by_q[qi] if atom_scores_by_q is not None else None
                c_smis = cross_donors_by_q[qi] if cross_donors_by_q is not None else None
                donors = build_partial_donors_for_query(
                    rec.get("seed_smiles", []),
                    form,
                    atom_scores=a_sc,
                    cross_formula_smiles=c_smis,
                    max_donors=n_d_max,
                )
                for d_sub in donors:
                    jobs.append((d_sub, draws_per_donor))
            if mode == "empty" or mode == "hybrid" or not jobs:
                jobs.append((None, n_emp_q))

            for a in range(0, len(jobs), 4):
                sub_jobs = jobs[a : a + 4]
                bs = len(sub_jobs)
                n_dr = max(d for _, d in sub_jobs)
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

                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda", cache_enabled=False):
                    out_rows = model.sample_complete(
                        [form] * bs,
                        pmz_t, pnl_t, pint_t, padd_t, pce_t, phce_t, ppol_t, pmask_t, pmass_t, fvec_t,
                        donor_subgraphs=[j[0] for j in sub_jobs],
                        draws=n_dr,
                        rounds=rounds,
                        temperatures=(0.25, 0.45, 0.70, 1.00),
                        seed=seed + qi * 97 + fi * 13 + a,
                        compute_metric_key=False,
                    )
                for ji, row in enumerate(out_rows):
                    want_d = sub_jobs[ji][1]
                    for smi, ik14, _mk, sc in row[:want_d]:
                        total_draws += 1
                        if smi and ik14:
                            total_valid += 1
                            q_raw.append((fi, quota, smi, float(sc)))
                            all_gen_smis.append(smi)
        raw_by_q.append(q_raw)

    t_gpu_s = time.monotonic() - t0

    # Phase 2: Resolve canonical `metric_key` & Morgan2-2048 for ALL unique generated SMILES BEFORE capping!
    _resolve_mkeys_and_fps(all_gen_smis, mkey_cache, fp_cache, mk_store, workers=4)

    # Deduplicate per query BEFORE capping
    dedup_by_q: list[dict[int, tuple[int, dict[str, tuple[str, float, int]]]]] = []
    pre_cap_hit_qids: list[int] = []
    total_unique_mk_pre_cap = 0

    for qi, rec in enumerate(records):
        qid = int(rec["qid"])
        tkey = str(rec["truth_key"])
        excl_keys = set(rec.get("seed_mks", []))
        for s_seed in rec.get("seed_smiles", []):
            mk_s = mkey_cache.get(s_seed)
            if mk_s:
                excl_keys.add(mk_s)

        by_fi_mk: dict[int, tuple[int, dict[str, tuple[str, float, int]]]] = {}
        all_mks_pre_cap: set[str] = set()
        fp_q = pred_fp_by_q[qi]
        for fi, quota, smi, sc in raw_by_q[qi]:
            mk = mkey_cache.get(smi, "")
            if not mk or mk in excl_keys:
                continue
            all_mks_pre_cap.add(mk)
            if fi not in by_fi_mk:
                by_fi_mk[fi] = (quota, {})
            d_mk = by_fi_mk[fi][1]
            # Native v2 score: taken-frontier + bonded-edge log-prob + predicted Morgan2 soft-Tanimoto!
            sc_nat = float(sc) + 1.5 * _soft_fp_tanimoto(fp_q, fp_cache.get(smi))
            prev = d_mk.get(mk)
            if prev is None:
                d_mk[mk] = (smi, sc_nat, 1)
            else:
                d_mk[mk] = (prev[0] if prev[1] >= sc_nat else smi, max(prev[1], sc_nat), prev[2] + 1)
        total_unique_mk_pre_cap += len(all_mks_pre_cap)
        if tkey in all_mks_pre_cap:
            pre_cap_hit_qids.append(qid)
        dedup_by_q.append(by_fi_mk)

    # Optional Phase 3: Frozen SpecUni v29 + Atom-pLDDT reranking of ALL unique pre-cap proposals!
    specuni_scores_by_qid: dict[int, dict[str, dict]] = {}
    if specuni is not None and plddt_head is not None and packed_spectra is not None and rerank_work_dir is not None:
        rerank_bags: list[dict[str, Any]] = []
        for qi, rec in enumerate(records):
            cand_smis = list(
                dict.fromkeys(
                    smi
                    for _, d_mk in dedup_by_q[qi].values()
                    for smi, _sc, _cnt in d_mk.values()
                )
            )
            scans = [int(s) for s in records[int(perm[qi])][spec_field]]
            if cand_smis and scans:
                rerank_bags.append({"qid": int(rec["qid"]), "spectra": scans, "smiles": cand_smis})
        if rerank_bags:
            rerank_work_dir.mkdir(parents=True, exist_ok=True)
            specuni_scores_by_qid = score_smiles_bags_plddt(
                specuni,
                plddt_head,
                rerank_bags,
                packed_spectra,
                rerank_work_dir,
                device,
                batch_queries=4,
                chunk_k=32,
                need_atom_maps=False,
            )

    def _cap_and_score(use_specuni: bool) -> tuple[list[list[tuple[str, str, float]]], dict[str, Any]]:
        props_out: list[list[tuple[str, str, float]]] = []
        h8, h16, h32, hh32, oe32 = [], [], [], [], []
        for qi, rec in enumerate(records):
            qid = int(rec["qid"])
            tkey = str(rec["truth_key"])
            excl_keys = set(rec.get("seed_mks", []))
            for s_seed in rec.get("seed_smiles", []):
                mk_s = mkey_cache.get(s_seed)
                if mk_s:
                    excl_keys.add(mk_s)
            su_q = specuni_scores_by_qid.get(qid, {}) if use_specuni else {}

            final_props: list[tuple[str, str, float]] = []
            seen_mk: set[str] = set(excl_keys)
            for fi in sorted(dedup_by_q[qi].keys()):
                quota, d_mk = dedup_by_q[qi][fi]
                if use_specuni and su_q:
                    def _key_fn(kv, _su=su_q):
                        smi_k, sc_k, cnt_k = kv[1]
                        st_k = _su.get(smi_k)
                        if st_k is not None and np.isfinite(st_k["ll_fwd"]):
                            return -(float(st_k["ll_fwd"]) + 0.15 * float(st_k["mol_score"]))
                        return -(sc_k + 0.15 * np.log1p(cnt_k) - 100.0)
                    ranked = sorted(d_mk.items(), key=_key_fn)
                else:
                    ranked = sorted(d_mk.items(), key=lambda kv: -(kv[1][1] + 0.15 * np.log1p(kv[1][2])))
                added_f = 0
                for mk, (smi, sc, _cnt) in ranked:
                    if mk in seen_mk:
                        continue
                    seen_mk.add(mk)
                    st_k = su_q.get(smi) if use_specuni else None
                    out_sc = float(st_k["ll_fwd"] + 0.15 * st_k["mol_score"]) if st_k is not None else float(sc)
                    final_props.append((mk, smi, out_sc))
                    added_f += 1
                    if added_f >= quota or len(final_props) >= 32:
                        break
            final_props = final_props[:32]
            props_out.append(final_props)
            if tkey in {x[0] for x in final_props[:8]}:
                h8.append(qid)
            if tkey in {x[0] for x in final_props[:16]}:
                h16.append(qid)
            if tkey in {x[0] for x in final_props[:32]}:
                h32.append(qid)
                if rec.get("is_heavy_500"):
                    hh32.append(qid)
                if rec.get("is_one_edit_28") or rec.get("is_c3_1edit"):
                    oe32.append(qid)
        return props_out, {
            "hits_8": len(h8),
            "hits_16": len(h16),
            "hits_32": len(h32),
            "rate_32": round(len(h32) / max(n_q, 1), 4),
            "heavy_hits_32": len(hh32),
            "one_edit_hits_32": len(oe32),
            "mean_unique_32": round(float(np.mean([len(p) for p in props_out])), 2),
            "hit_qids_8": h8,
            "hit_qids_16": h16,
            "hit_qids_32": h32,
            "heavy_hit_qids_32": hh32,
        }

    native_props, nat_m = _cap_and_score(use_specuni=False)
    rerank_props, rr_m = _cap_and_score(use_specuni=bool(specuni_scores_by_qid))

    wall_s = time.monotonic() - t0
    n_heavy = sum(1 for r in records if r.get("is_heavy_500"))
    print(
        f"[eval] n={n_q} field={formula_field} fh2={fh_top2_map is not None} mode={mode} shuf={shuffle_spec}: "
        f"valid={total_valid}/{total_draws} ({total_valid / max(total_draws, 1):.4f}) "
        f"pre_cap={len(pre_cap_hit_qids)} "
        f"nat@8/16/32={nat_m['hits_8']}/{nat_m['hits_16']}/{nat_m['hits_32']} (heavy={nat_m['heavy_hits_32']}/{n_heavy}) "
        f"su29@8/16/32={rr_m['hits_8']}/{rr_m['hits_16']}/{rr_m['hits_32']} (heavy={rr_m['heavy_hits_32']}/{n_heavy}) "
        f"gpu={t_gpu_s:.1f}s total={wall_s:.1f}s",
        flush=True,
    )
    summary = {
        "n_queries": n_q,
        "formula_field": formula_field,
        "fh_top2": fh_top2_map is not None,
        "mode": mode,
        "shuffle_spec": shuffle_spec,
        "seed": seed,
        "total_draws": total_draws,
        "total_valid": total_valid,
        "validity_rate": round(total_valid / max(total_draws, 1), 5),
        "raw_hits_pre_cap": len(pre_cap_hit_qids),
        "n_heavy": n_heavy,
        "mean_unique_mk_pre_cap": round(total_unique_mk_pre_cap / max(n_q, 1), 2),
        "pre_cap_hit_qids": pre_cap_hit_qids,
        **nat_m,
        "specuni_rerank": rr_m,
        "gpu_wall_s": round(t_gpu_s, 2),
        "wall_s": round(wall_s, 2),
        "ms_per_query_5090_gpu": round(1000.0 * t_gpu_s / max(n_q, 1), 1),
    }
    return summary, native_props, rerank_props


@torch.inference_mode()
def score_w1_c3_mrr(
    c3_records: list[dict[str, Any]],
    gc_proposals: list[list[tuple[str, str, float]]],
    specuni: torch.nn.Module,
    plddt_head: torch.nn.Module,
    spectra_w1: PackedSpectra,
    device: torch.device,
    work_dir: Path,
) -> dict[str, Any]:
    """Inject GraphCompletionDecoder @32 canonical proposals into blind W1 C3/np Top-64 DB pool & score with SpecUni v29."""
    w1_in = check_unsealed(DATA_ROOT / "data/tmp/iso_rag_20261125/wide-donors/w1-input")
    w1_pk = check_unsealed(DATA_ROOT / "data/tmp/iso_unified_20261124/w1-packed")
    lists_in = pl.read_parquet(w1_in / "lists_s3.parquet")
    store_w1 = PackedStore(w1_pk / "packed")

    c3_bags = {int(r["bag_id"]) for r in c3_records}
    lists_c3 = lists_in.filter(pl.col("bag_id").is_in(list(c3_bags))).sort("bag_id", "rank")
    row_smi_cache: dict[int, str] = {}
    db_by_bag: dict[int, list[tuple[str, str]]] = defaultdict(list)
    for r in lists_c3.iter_rows(named=True):
        bid = int(r["bag_id"])
        if len(db_by_bag[bid]) >= 64:
            continue
        row_id = int(r["row"])
        smi = row_smi_cache.get(row_id)
        if smi is None:
            mol = mol_from_packed(store_w1, row_id)
            smi = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False) if mol is not None else ""
            row_smi_cache[row_id] = smi
        if smi:
            mk = str(r.get("key") or r.get("ik14") or "")[:14]
            db_by_bag[bid].append((mk, smi))

    cands_db: dict[int, list[tuple[str, str]]] = {}
    cands_db_gc: dict[int, list[tuple[str, str]]] = {}
    for qi, rec in enumerate(c3_records):
        qid = int(rec["qid"])
        bid = int(rec["bag_id"])
        tkey = str(rec["truth_key"])
        db_rows = [(mk, s) for mk, s in db_by_bag.get(bid, []) if mk != tkey]
        cands_db[qid] = db_rows
        seen = {mk for mk, _ in db_rows}
        comb = list(db_rows)
        for mk, smi, _sc in gc_proposals[qi]:
            if mk not in seen:
                seen.add(mk)
                comb.append((mk, smi))
        cands_db_gc[qid] = comb

    work_dir.mkdir(parents=True, exist_ok=True)
    q_bags = [
        {
            "qid": int(rec["qid"]),
            "spectra": [int(s) for s in rec["w1_spectra"]],
            "smiles": [s for _, s in cands_db_gc[int(rec["qid"])]],
        }
        for rec in c3_records
    ]
    scores_map = score_smiles_bags_plddt(
        specuni, plddt_head, q_bags, spectra_w1, work_dir, device, need_atom_maps=False
    )

    def _eval_pool(pool: dict[int, list[tuple[str, str]]], fn) -> dict[str, float]:
        starts, q_rows, is_t, sc_l, k_l = [], [], [], [], []
        reach = 0
        for qi, rec in enumerate(c3_records):
            qid = int(rec["qid"])
            tk = str(rec["truth_key"])
            rows = pool.get(qid, [])
            if not rows:
                continue
            starts.append(len(is_t))
            q_rows.append(qi)
            sc_q = scores_map.get(qid, {})
            found = False
            for mk, smi in rows:
                t = mk == tk
                if t:
                    found = True
                st = sc_q.get(smi)
                is_t.append(t)
                sc_l.append(float(fn(st)) if st is not None else float("nan"))
                k_l.append(mk)
            if found:
                reach += 1
        rr = np.zeros(len(c3_records), dtype=np.float64)
        if starts:
            sub_rr = grouped_rr(
                np.asarray(starts, dtype=np.int64),
                np.asarray(is_t, dtype=np.bool_),
                np.asarray(sc_l, dtype=np.float64),
                keys=np.asarray(k_l, dtype=object),
            )
            sub_rr = np.where(np.isnan(sub_rr), 0.0, sub_rr)
            for si, qi in enumerate(q_rows):
                rr[qi] = sub_rr[si]
        return {
            "reach": int(reach),
            "mrr_expected": round(float(rr.mean()), 5),
            "top1": round(float((rr >= 0.999).mean()), 4),
            "top5": round(float((rr >= 0.2).mean()), 4),
            "top10": round(float((rr >= 0.1).mean()), 4),
        }

    return {
        "db_only": _eval_pool(cands_db, lambda st: st["ll_fwd"]),
        "db_plus_gc_ll_fwd": _eval_pool(cands_db_gc, lambda st: st["ll_fwd"]),
        "db_plus_gc_ll_fwd_plddt": _eval_pool(cands_db_gc, lambda st: st["ll_fwd"] + 0.15 * st["mol_score"]),
    }


def _load_v4_h2_clean_forbid() -> set[str]:
    """Build strict V4+H2 clean donor bank forbid set (ZERO H2 file access; verifies mask + structures SHA-256)."""
    from scripts.specworld.build_specembed_v3_distill_index import load_verified_h2_library_embargo_mask

    forbid = set(load_v4_embargo_keys(DATA_ROOT / "data"))
    mask_path = check_unsealed(DATA_ROOT / "data/splits/h2_embargo_mask_library_open_v2.npy")
    mask_meta_path = check_unsealed(DATA_ROOT / "data/splits/h2_embargo_mask_library_open_v2.json")
    lib_struct_path = check_unsealed(DATA_ROOT / "data/library_open_v2/structures.parquet")
    h2_mask, _ = load_verified_h2_library_embargo_mask(mask_path, mask_meta_path, lib_struct_path)
    lib_full = pl.read_parquet(lib_struct_path, columns=["key", "train_ik14s"])
    if lib_full.height != len(h2_mask):
        raise RuntimeError(
            f"H2 mask row count mismatch: structures.parquet has {lib_full.height} rows != mask len {len(h2_mask)}"
        )
    lib_df = lib_full.filter(pl.Series(h2_mask))
    for k, tiks in zip(lib_df["key"].to_list(), lib_df["train_ik14s"].to_list(), strict=True):
        if k:
            forbid.add(str(k)[:14])
        if tiks:
            for t in tiks:
                if t:
                    forbid.add(str(t)[:14])
    return forbid


def compute_portfolio_union(
    znp_records: list[dict[str, Any]],
    w1_c3_records: list[dict[str, Any]],
    gc_z_arm: dict[str, Any],
    gc_w1_arm: dict[str, Any],
    *,
    modular_regime: str = "v4clean",
) -> dict[str, Any]:
    """Compare GraphCompletionDecoder vs 3-way portfolio under BOTH one shared @32 budget AND separate caps."""
    v2_rep = json.loads((DATA_ROOT / ISOREFINE_V2_REPORT).read_text())
    th_rep = json.loads((DATA_ROOT / TRACK_H_REPORT).read_text())
    mod_rep = json.loads((DATA_ROOT / MODULAR_V2_REPORT).read_text())

    v2_arm = v2_rep["v2_cotrain_plddt"]
    v4_arm = th_rep["specgen_v4_matched64"]

    v2_z_16 = set(v2_arm["z_np_204"]["hit_qids_16"])
    v2_z_32 = set(v2_arm["z_np_204"]["hit_qids_32"])
    v4_z_32 = set(v4_arm["z_np_204"]["hit_qids_32"])
    m_z_8 = set(mod_rep[f"{modular_regime}_z_np_blind"].get("hit_qids_k8", []))
    m_z_32 = set(mod_rep[f"{modular_regime}_z_np_blind"]["hit_qids_k32"])
    port3_z = v2_z_32 | v4_z_32 | m_z_32
    z_heavy = {int(r["qid"]) for r in znp_records if r["is_heavy_500"]}

    gc_z_8 = set(gc_z_arm["hit_qids_8"])
    gc_z_16 = set(gc_z_arm["hit_qids_16"])
    gc_z_32 = set(gc_z_arm["hit_qids_32"])

    v2_w1_16 = set(v2_arm["w1_c3np_97"]["hit_qids_16"])
    v2_w1_32 = set(v2_arm["w1_c3np_97"]["hit_qids_32"])
    v4_w1_32 = set(v4_arm["w1_c3np_97"]["hit_qids_32"])
    w1_heavy = {int(r["qid"]) for r in w1_c3_records if r["is_heavy_500"]}
    gc_w1_16 = set(gc_w1_arm["hit_qids_16"])
    gc_w1_32 = set(gc_w1_arm["hit_qids_32"])

    return {
        "modular_regime": modular_regime,
        "z_np_204": {
            "portfolio_3way_sep32": len(port3_z),
            "portfolio_3way_heavy": len(port3_z & z_heavy),
            "gc_standalone_32": len(gc_z_32),
            "gc_heavy_32": len(gc_z_32 & z_heavy),
            "shared_cap32_gc16_plus_v2_16": len(gc_z_16 | v2_z_16),
            "shared_cap32_gc8_plus_mod8_plus_v2_16": len(gc_z_8 | m_z_8 | v2_z_16),
            "net_new_beyond_3way_sep32": len(gc_z_32 - port3_z),
            "net_new_heavy_beyond_3way": len((gc_z_32 - port3_z) & z_heavy),
            "union_4way_sep32": len(port3_z | gc_z_32),
            "union_4way_heavy": len((port3_z | gc_z_32) & z_heavy),
            "net_new_qids": sorted(gc_z_32 - port3_z),
        },
        "w1_c3np_97": {
            "v2_plus_v4_sep32": len(v2_w1_32 | v4_w1_32),
            "gc_standalone_32": len(gc_w1_32),
            "gc_heavy_32": len(gc_w1_32 & w1_heavy),
            "shared_cap32_gc16_plus_v2_16": len(gc_w1_16 | v2_w1_16),
            "net_new_beyond_v2_v4_sep32": len(gc_w1_32 - (v2_w1_32 | v4_w1_32)),
            "union_with_v2_v4_sep32": len(v2_w1_32 | v4_w1_32 | gc_w1_32),
            "net_new_w1_qids": sorted(gc_w1_32 - (v2_w1_32 | v4_w1_32)),
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--rounds", type=int, default=12)
    ap.add_argument("--draws-empty", type=int, default=32)
    ap.add_argument("--draws-per-donor", type=int, default=8)
    ap.add_argument("--max-donors", type=int, default=10)
    ap.add_argument("--skip-mrr", action="store_true")
    ap.add_argument("--seed", type=int, default=20261205)
    args = ap.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    work_root = args.out.parent / f"work_{args.out.stem}"
    work_root.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_expandable_segments()
    _enable_cuda_fast_math(device)

    with usage.Scope() as sc:
        ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
        cfg = GraphCompletionConfig.from_dict(ckpt["config"])
        model = GraphCompletionDecoder(cfg).to(device).eval()
        weights = ckpt.get("ema_model", ckpt["model"])
        cleaned = {k.removeprefix("_orig_mod."): v for k, v in weights.items()}
        model.load_state_dict(cleaned, strict=True)

        sp_store = SpectrumStore(check_unsealed(DATA_ROOT / DEFAULT_SPECTRA_STORE))
        adduct_lut = _build_store_adduct_lut(sp_store)
        pol_lut = _build_store_pol_lut(sp_store)

        znp_records = json.loads((DATA_ROOT / PREP_EVAL_DIR / "znp_records.json").read_text())
        npex_records = json.loads((DATA_ROOT / PREP_EVAL_DIR / "npex_records.json").read_text())
        w1_c3_records = [r for r in npex_records if r["cls"] == "C3"]

        mk_store: MetricKeys | None = None
        try:
            mk_store = MetricKeys()
        except Exception:
            mk_store = None
        mkey_cache: dict[str, str] = {}
        fp_cache: dict[str, np.ndarray] = {}
        all_seed_smis = [s for r in (*znp_records, *w1_c3_records) for s in r.get("seed_smiles", [])]
        _resolve_mkeys_and_fps(all_seed_smis, mkey_cache, fp_cache, mk_store, workers=4)

        # 0. Retrieve strictly V4+H2-clean cross-formula SpecEmbed-ANN v3 analogs (real AND shuffled foreign control!)
        v4_h2_forbid = _load_v4_h2_clean_forbid()
        for r in (*znp_records, *npex_records):
            for col in ("truth_key", "truth_ik14"):
                k = str(r.get(col, ""))[:14]
                if k:
                    v4_h2_forbid.add(k)
        print(
            f"[0/4] Retrieving strictly V4+H2-clean SpecEmbed-ANN v3 analogs "
            f"(blocked={len(v4_h2_forbid):,} embargo keys, real + foreign control)...",
            flush=True,
        )
        z_se_real = retrieve_specembed_v3_analogs(
            znp_records, sp_store, "raw_spectra", device, v4_clean_forbid=v4_h2_forbid, shuffle_spec=False
        )
        z_se_shuf = retrieve_specembed_v3_analogs(
            znp_records, sp_store, "raw_spectra", device, v4_clean_forbid=v4_h2_forbid, shuffle_spec=True
        )
        w1_se_real = retrieve_specembed_v3_analogs(
            w1_c3_records, sp_store, "w1_spectra", device, v4_clean_forbid=v4_h2_forbid, shuffle_spec=False
        )
        w1_se_shuf = retrieve_specembed_v3_analogs(
            w1_c3_records, sp_store, "w1_spectra", device, v4_clean_forbid=v4_h2_forbid, shuffle_spec=True
        )

        # Build PackedSpectra for z_np & load PackedSpectra for W1, plus frozen SpecUni v29 + Atom-pLDDT
        scan_ids_z = sorted({int(s) for r in znp_records for s in r["raw_spectra"]})
        spectra_znp = PackedSpectra.build(sp_store, ids=np.asarray(scan_ids_z, dtype=np.int64), max_peaks=128)
        spectra_w1 = PackedSpectra.load(check_unsealed(DATA_ROOT / "data/tmp/iso_unified_20261124/w1-packed/spectra"))
        specuni = load_frozen_specuni(DATA_ROOT / DEFAULT_SPECUNI_CKPT, device)
        plddt_head, _ = load_plddt_head(DATA_ROOT / DEFAULT_PLDDT_CKPT, device)

        print("[0.5/4] Scoring same-formula & cross-formula donors with Atom-pLDDT...", flush=True)
        z_atom_sc = score_donors_with_plddt(
            specuni, plddt_head, znp_records, z_se_real, spectra_znp, "raw_spectra",
            work_root / "plddt_z_real", device, shuffle_spec=False,
        )
        z_atom_sc_shuf = score_donors_with_plddt(
            specuni, plddt_head, znp_records, z_se_shuf, spectra_znp, "raw_spectra",
            work_root / "plddt_z_shuf", device, shuffle_spec=True,
        )
        w1_atom_sc = score_donors_with_plddt(
            specuni, plddt_head, w1_c3_records, w1_se_real, spectra_w1, "w1_spectra",
            work_root / "plddt_w1_real", device, shuffle_spec=False,
        )
        w1_atom_sc_shuf = score_donors_with_plddt(
            specuni, plddt_head, w1_c3_records, w1_se_shuf, spectra_w1, "w1_spectra",
            work_root / "plddt_w1_shuf", device, shuffle_spec=True,
        )

        report: dict[str, Any] = {
            "ckpt": str(args.ckpt),
            "ckpt_arm": ckpt.get("arm", "unknown"),
            "ckpt_step": int(ckpt.get("step", 0)),
            "rounds": args.rounds,
            "max_donors": args.max_donors,
            "draws_per_donor": args.draws_per_donor,
        }

        # 1. z_np (204q, 96 heavy): blind FH Top-2, matched-seed foreign control, empty-only, oracle
        fh_znp = _load_fh_top2_map("z_np")
        z_fh2_hyb, _, _ = evaluate_panel(
            model, znp_records, sp_store, adduct_lut, pol_lut, "raw_spectra", device, mkey_cache, fp_cache, mk_store,
            formula_field="blind_formula", fh_top2_map=fh_znp, mode="hybrid",
            draws_empty=args.draws_empty, draws_per_donor=args.draws_per_donor,
            max_donors=args.max_donors, rounds=args.rounds, seed=args.seed,
            cross_donors_by_q=z_se_real, atom_scores_by_q=z_atom_sc,
            specuni=specuni, plddt_head=plddt_head, packed_spectra=spectra_znp,
            rerank_work_dir=work_root / "rr_z_fh2_hyb",
        )
        z_shuf_hyb, _, _ = evaluate_panel(
            model, znp_records, sp_store, adduct_lut, pol_lut, "raw_spectra", device, mkey_cache, fp_cache, mk_store,
            formula_field="blind_formula", fh_top2_map=fh_znp, mode="hybrid",
            draws_empty=args.draws_empty, draws_per_donor=args.draws_per_donor,
            max_donors=args.max_donors, rounds=args.rounds, shuffle_spec=True, seed=args.seed,
            cross_donors_by_q=z_se_shuf, atom_scores_by_q=z_atom_sc_shuf,
            specuni=specuni, plddt_head=plddt_head, packed_spectra=spectra_znp,
            rerank_work_dir=work_root / "rr_z_shuf_hyb",
        )
        z_blind_emp, _, _ = evaluate_panel(
            model, znp_records, sp_store, adduct_lut, pol_lut, "raw_spectra", device, mkey_cache, fp_cache, mk_store,
            formula_field="blind_formula", fh_top2_map=fh_znp, mode="empty",
            draws_empty=args.draws_empty, rounds=args.rounds, seed=args.seed,
            specuni=specuni, plddt_head=plddt_head, packed_spectra=spectra_znp,
            rerank_work_dir=work_root / "rr_z_emp",
        )
        z_emp_shuf, _, _ = evaluate_panel(
            model, znp_records, sp_store, adduct_lut, pol_lut, "raw_spectra", device, mkey_cache, fp_cache, mk_store,
            formula_field="blind_formula", fh_top2_map=fh_znp, mode="empty",
            draws_empty=args.draws_empty, rounds=args.rounds, shuffle_spec=True, seed=args.seed,
            specuni=specuni, plddt_head=plddt_head, packed_spectra=spectra_znp,
            rerank_work_dir=work_root / "rr_z_emp_shuf",
        )
        z_same_only, _, _ = evaluate_panel(
            model, znp_records, sp_store, adduct_lut, pol_lut, "raw_spectra", device, mkey_cache, fp_cache, mk_store,
            formula_field="blind_formula", fh_top2_map=fh_znp, mode="hybrid",
            draws_empty=args.draws_empty, draws_per_donor=args.draws_per_donor,
            max_donors=args.max_donors, rounds=args.rounds, seed=args.seed,
            cross_donors_by_q=None, atom_scores_by_q=z_atom_sc,
            specuni=specuni, plddt_head=plddt_head, packed_spectra=spectra_znp,
            rerank_work_dir=work_root / "rr_z_same_only",
        )
        z_oracle_hyb, _, _ = evaluate_panel(
            model, znp_records, sp_store, adduct_lut, pol_lut, "raw_spectra", device, mkey_cache, fp_cache, mk_store,
            formula_field="truth_formula", mode="hybrid",
            draws_empty=args.draws_empty, draws_per_donor=args.draws_per_donor,
            max_donors=args.max_donors, rounds=args.rounds, seed=args.seed,
            cross_donors_by_q=z_se_real, atom_scores_by_q=z_atom_sc,
            specuni=specuni, plddt_head=plddt_head, packed_spectra=spectra_znp,
            rerank_work_dir=work_root / "rr_z_oracle",
        )

        # 2. W1 C3/np (97q): blind hybrid, matched-seed foreign control, blind empty, empty foreign, oracle hybrid
        w1_blind_hyb, w1_nat_props, w1_rr_props = evaluate_panel(
            model, w1_c3_records, sp_store, adduct_lut, pol_lut, "w1_spectra", device, mkey_cache, fp_cache, mk_store,
            formula_field="blind_formula", mode="hybrid",
            draws_empty=args.draws_empty, draws_per_donor=args.draws_per_donor,
            max_donors=args.max_donors, rounds=args.rounds, seed=args.seed + 101,
            cross_donors_by_q=w1_se_real, atom_scores_by_q=w1_atom_sc,
            specuni=specuni, plddt_head=plddt_head, packed_spectra=spectra_w1,
            rerank_work_dir=work_root / "rr_w1_hyb",
        )
        w1_shuf_hyb, _, _ = evaluate_panel(
            model, w1_c3_records, sp_store, adduct_lut, pol_lut, "w1_spectra", device, mkey_cache, fp_cache, mk_store,
            formula_field="blind_formula", mode="hybrid",
            draws_empty=args.draws_empty, draws_per_donor=args.draws_per_donor,
            max_donors=args.max_donors, rounds=args.rounds, shuffle_spec=True, seed=args.seed + 101,
            cross_donors_by_q=w1_se_shuf, atom_scores_by_q=w1_atom_sc_shuf,
            specuni=specuni, plddt_head=plddt_head, packed_spectra=spectra_w1,
            rerank_work_dir=work_root / "rr_w1_shuf_hyb",
        )
        w1_blind_emp, _, _ = evaluate_panel(
            model, w1_c3_records, sp_store, adduct_lut, pol_lut, "w1_spectra", device, mkey_cache, fp_cache, mk_store,
            formula_field="blind_formula", mode="empty",
            draws_empty=args.draws_empty, rounds=args.rounds, seed=args.seed + 101,
            specuni=specuni, plddt_head=plddt_head, packed_spectra=spectra_w1,
            rerank_work_dir=work_root / "rr_w1_emp",
        )
        w1_emp_shuf, _, _ = evaluate_panel(
            model, w1_c3_records, sp_store, adduct_lut, pol_lut, "w1_spectra", device, mkey_cache, fp_cache, mk_store,
            formula_field="blind_formula", mode="empty",
            draws_empty=args.draws_empty, rounds=args.rounds, shuffle_spec=True, seed=args.seed + 101,
            specuni=specuni, plddt_head=plddt_head, packed_spectra=spectra_w1,
            rerank_work_dir=work_root / "rr_w1_emp_shuf",
        )
        w1_oracle_hyb, _, _ = evaluate_panel(
            model, w1_c3_records, sp_store, adduct_lut, pol_lut, "w1_spectra", device, mkey_cache, fp_cache, mk_store,
            formula_field="truth_formula", mode="hybrid",
            draws_empty=args.draws_empty, draws_per_donor=args.draws_per_donor,
            max_donors=args.max_donors, rounds=args.rounds, seed=args.seed + 101,
            cross_donors_by_q=w1_se_real, atom_scores_by_q=w1_atom_sc,
            specuni=specuni, plddt_head=plddt_head, packed_spectra=spectra_w1,
            rerank_work_dir=work_root / "rr_w1_oracle",
        )

        report["donor_bank_policy"] = "strict_v4_h2_clean_proper_subgraph"
        report["z_np_fh_top2_hybrid"] = z_fh2_hyb
        report["z_np_fh_top2_same_formula_only"] = z_same_only
        report["z_np_fh_top2_foreign_control"] = z_shuf_hyb
        report["z_np_fh_top2_empty"] = z_blind_emp
        report["z_np_fh_top2_empty_foreign_control"] = z_emp_shuf
        report["z_np_oracle_hybrid"] = z_oracle_hyb
        report["w1_c3np_blind_hybrid"] = w1_blind_hyb
        report["w1_c3np_blind_foreign_control"] = w1_shuf_hyb
        report["w1_c3np_blind_empty"] = w1_blind_emp
        report["w1_c3np_blind_empty_foreign_control"] = w1_emp_shuf
        report["w1_c3np_oracle_hybrid"] = w1_oracle_hyb
        report["union_vs_portfolio_fh_top2_native"] = compute_portfolio_union(
            znp_records, w1_c3_records, z_fh2_hyb, w1_blind_hyb, modular_regime="v4clean"
        )
        report["union_vs_portfolio_fh_top2_specuni_rerank"] = compute_portfolio_union(
            znp_records, w1_c3_records, z_fh2_hyb["specuni_rerank"], w1_blind_hyb["specuni_rerank"], modular_regime="v4clean"
        )
        report["union_vs_portfolio_oracle_specuni_rerank"] = compute_portfolio_union(
            znp_records, w1_c3_records, z_oracle_hyb["specuni_rerank"], w1_oracle_hyb["specuni_rerank"], modular_regime="v4clean"
        )

        # 3. Full-chain W1 C3/np MRR with SpecUni v29 + Atom-pLDDT reranking
        if not args.skip_mrr:
            report["w1_c3np_mrr_native32"] = score_w1_c3_mrr(
                w1_c3_records, w1_nat_props, specuni, plddt_head, spectra_w1, device, work_root / "mrr_nat"
            )
            report["w1_c3np_mrr_reranked32"] = score_w1_c3_mrr(
                w1_c3_records, w1_rr_props, specuni, plddt_head, spectra_w1, device, work_root / "mrr_rr"
            )

        del specuni, plddt_head
        gc.collect()
        torch.cuda.empty_cache()

        # 4. Pure FP16 T4 safety check on 16 heavy z_np queries
        heavy_16 = [r for r in znp_records if r["is_heavy_500"]][:16]
        m16 = copy.deepcopy(model).to(device=device, dtype=torch.float16).eval()
        fp16_t0 = time.monotonic()
        fp16_nans = 0
        fp16_valid = 0
        fp16_draws = 0
        for qi, rec in enumerate(heavy_16):
            form = str(rec["blind_formula"])
            sp = _load_query_scans(sp_store, adduct_lut, pol_lut, [int(s) for s in rec["raw_spectra"]])
            fvec, pmass = _formula_vec_and_mass(form)
            res16 = m16.sample_complete(
                [form],
                torch.from_numpy(sp["peak_mz"][None]).to(device),
                torch.from_numpy(sp["peak_nl"][None]).to(device),
                torch.from_numpy(sp["peak_int"][None]).to(device=device, dtype=torch.float16),
                torch.from_numpy(sp["peak_adduct"][None]).to(device),
                torch.from_numpy(sp["peak_ce"][None]).to(device=device, dtype=torch.float16),
                torch.from_numpy(sp["peak_has_ce"][None]).to(device=device, dtype=torch.float16),
                torch.from_numpy(sp["peak_pol"][None]).to(device),
                torch.from_numpy(sp["peak_mask"][None]).to(device),
                torch.tensor([pmass], dtype=torch.float32, device=device),
                torch.from_numpy(fvec[None]).to(device=device, dtype=torch.float16),
                draws=16, rounds=args.rounds, seed=args.seed + 500 + qi, compute_metric_key=False,
            )
            for smi, ik14, _mk, sc_v in res16[0]:
                fp16_draws += 1
                if not np.isfinite(sc_v):
                    fp16_nans += 1
                if smi and ik14:
                    fp16_valid += 1
        fp16_wall = time.monotonic() - fp16_t0
        del m16
        report["fp16_t4_safety"] = {
            "n_heavy_queries": len(heavy_16),
            "draws": fp16_draws,
            "valid": fp16_valid,
            "validity_rate": round(fp16_valid / max(fp16_draws, 1), 5),
            "nans": fp16_nans,
            "ms_per_query_5090": round(1000.0 * fp16_wall / max(len(heavy_16), 1), 1),
            "proj_2xt4_400q_min": round((1000.0 * fp16_wall / max(len(heavy_16), 1)) * 1.25 * 400.0 / 60_000.0, 2),
        }

        peak_vram = torch.cuda.max_memory_reserved() / (1024**3) if device.type == "cuda" else 0.0
        report["peak_vram_reserved_gib"] = round(peak_vram, 3)

    args.out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)
    print(f"[scope] {sc.report()}", flush=True)


if __name__ == "__main__":
    main()
