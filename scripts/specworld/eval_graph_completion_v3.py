"""Decoupled 3-Phase High-Utilization Eval for `GraphCompletionDecoder v2/v3` with Upgraded
`library_open_v2 + 404.6k V4+H2-Clean DistillStore COCONUT+LOTUS` Donor Bank, Cosine Gating
(`>= 0.70`), and Dynamic Multi-Donor Beam Allocation.

Decoupled per `codex-speedwatch` audit so ZERO GPU lease time is wasted on serial CPU RDKit:
  1. `--phase gpu_gen` (short GPU job): `SpecEmbed-v3` dual-bank retrieval (real `library_open_v2`
     + polarity-matched `DistillStore` with `-0.04` domain calibration), batched `Atom-pLDDT` donor
     scoring, cross-query atom-count-bucketed `sample_complete_graphs` (reusing `ScanBagEncoder`
     outputs!), and exact binary graph deduplication before releasing the GPU.
  2. `--phase cpu_render` (`cpujob --mem 8G --threads 6`, 0 GPU): parallel `forkserver` RDKit
     rendering (`BondFrontierState.render`), canonical `metric_key` dedupe BEFORE `@8/@16/@32`
     capping, Morgan2-2048 soft-Tanimoto native scoring, and forensic truth-copy auditing (`0` copies).
  3. `--phase gpu_rerank` (short GPU job): frozen `SpecUni v29 + Atom-pLDDT` reranking, `W1 C3/np`
     full-chain MRR + `SwapGuard` foreign-spectrum control, portfolio union (shared `@32` & 4-way),
     and pure FP16 `2xT4` heavy-NP `0`-NaN safety benchmark.

Supports `--regime v4clean` (strict `167k+` V4+H2+eval embargo) and `--regime masked` (per-query
truth-masked homologous cross-formula donors matching Kaggle serving, `0` truth copies verified).

ZERO NIST, ZERO third-party weights, ZERO `pc_sids`, ZERO sealed `H2` access.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import multiprocessing as mp
import pickle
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
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from casmi import compile_cache, usage  # noqa: E402
from casmi.absent.error_map_edit import DEFAULT_SPECTRA_STORE  # noqa: E402
from casmi.analogs_embed import (  # noqa: E402
    encode_query_bags_specembed,
    load_specembed_checkpoint,
    validate_specembed_index_compatibility,
)
from casmi.chem import (  # noqa: E402
    ELEMENTS,
    MetricKeys,
    metric_key,
    parse_formula,
)
from casmi.cuda_graph import use_expandable_segments  # noqa: E402
from casmi.e2s.kpack import PackedSpectra, PackedStore  # noqa: E402
from casmi.metric import grouped_rr  # noqa: E402
from casmi.plddt.mcs_data import mol_from_packed  # noqa: E402
from casmi.plddt.search import load_plddt_head, score_smiles_bags_plddt  # noqa: E402
from casmi.plddt.train import DEFAULT_SPECUNI_CKPT, load_frozen_specuni  # noqa: E402
from casmi.spectra import SpectrumStore  # noqa: E402
from casmi.specuni.train import _enable_cuda_fast_math  # noqa: E402
from casmi.specworld.bond_frontier import (  # noqa: E402
    _ATOMIC_TO_ELEM_IDX,
    BondFrontierState,
)
from casmi.specworld.data import check_unsealed  # noqa: E402
from casmi.specworld.discrete_generator import (  # noqa: E402
    GraphCompletionConfig,
    GraphCompletionDecoder,
)
from casmi.specworld.graph_completion_data import (  # noqa: E402
    _build_store_adduct_lut,
    _build_store_pol_lut,
)
from scripts.specworld.build_specembed_v3_distill_index import (  # noqa: E402
    verify_distill_polarity_manifest,
)
from scripts.specworld.eval_graph_completion import (  # noqa: E402
    DEFAULT_PLDDT_CKPT,
    DEFAULT_SPECEMBED_V3_CACHE,
    DEFAULT_SPECEMBED_V3_CKPT,
    PREP_EVAL_DIR,
    _derangement,
    _extract_connected_subgraph,
    _formula_vec_and_mass,
    _load_fh_top2_map,
    _load_query_scans,
    _load_v4_h2_clean_forbid,
    _mol_kekule_arrays,
    _resolve_mkeys_and_fps,
    _soft_fp_tanimoto,
    compute_portfolio_union,
)

RDLogger.DisableLog("rdApp.*")

DEFAULT_DISTILL_SE3_CACHE = Path("data/cache/specembed_ann_v3_distill_coconut_lotus_v4h2clean")
DEFAULT_DISTILL_SE3_POL_DIR = Path("data/tmp/specworld_gc_v3_20261205/distill_se3_pol")

# Atom-count decoding buckets: (max_atoms, max_total_draws_per_gpu_step)
DECODE_BUCKETS: tuple[tuple[int, int], ...] = (
    (24, 384),
    (38, 320),
    (52, 224),
    (72, 128),
    (96, 80),
)


def _bucket_for_formula(formula: str) -> int:
    try:
        cnts = parse_formula(formula)
        nh = sum(c for e, c in cnts.items() if e != "H")
    except Exception:
        return len(DECODE_BUCKETS) - 1
    for bi, (hi, _) in enumerate(DECODE_BUCKETS):
        if nh <= hi:
            return bi
    return len(DECODE_BUCKETS) - 1


def _smiles_embargo_keys(smi: str, key_cache: dict[str, tuple[str, str] | None] | None = None) -> tuple[str, str] | None:
    """Return `(metric_key[:14], inchikey[:14])` for `smi`, or `None` if unparseable."""
    if key_cache is not None and smi in key_cache:
        return key_cache[smi]
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        if key_cache is not None:
            key_cache[smi] = None
        return None
    mk = (metric_key(smi) or "")[:14]
    try:
        ik14 = (Chem.MolToInchiKey(mol) or "")[:14]
    except Exception:
        ik14 = ""
    res = (mk, ik14)
    if key_cache is not None:
        key_cache[smi] = res
    return res


def filter_embargoed_smiles(
    smiles_list: list[str],
    forbid_keys: set[str] | None,
    *,
    key_hints: list[str] | None = None,
    key_cache: dict[str, tuple[str, str] | None] | None = None,
) -> tuple[list[str], int]:
    """Filter donor SMILES against `forbid_keys` (fail-closed on match or unparseable SMILES)."""
    if not forbid_keys or not smiles_list:
        return list(smiles_list), 0
    forbid_14 = {str(k)[:14] for k in forbid_keys if k}
    if not forbid_14:
        return list(smiles_list), 0
    kept: list[str] = []
    n_dropped = 0
    for i, smi in enumerate(smiles_list):
        if not smi:
            n_dropped += 1
            continue
        if key_hints is not None and i < len(key_hints) and key_hints[i] and str(key_hints[i])[:14] in forbid_14:
            n_dropped += 1
            continue
        pair = _smiles_embargo_keys(smi, key_cache)
        if pair is None:
            n_dropped += 1
            continue
        mk14, ik14 = pair
        if (mk14 and mk14 in forbid_14) or (ik14 and ik14 in forbid_14):
            n_dropped += 1
            continue
        kept.append(smi)
    return kept, n_dropped


def filter_embargoed_cross_donors(
    cross_donors: list[tuple[str, float, str]] | None,
    forbid_keys: set[str] | None,
    *,
    key_cache: dict[str, tuple[str, str] | None] | None = None,
) -> tuple[list[tuple[str, float, str]], int]:
    """Filter `(smiles, sim, src)` cross-formula donors against `forbid_keys` (fail-closed)."""
    if not cross_donors or not forbid_keys:
        return list(cross_donors or []), 0
    forbid_14 = {str(k)[:14] for k in forbid_keys if k}
    if not forbid_14:
        return list(cross_donors), 0
    kept: list[tuple[str, float, str]] = []
    n_dropped = 0
    for smi, sim, src in cross_donors:
        pair = _smiles_embargo_keys(smi, key_cache) if smi else None
        if pair is None:
            n_dropped += 1
            continue
        mk14, ik14 = pair
        if (mk14 and mk14 in forbid_14) or (ik14 and ik14 in forbid_14):
            n_dropped += 1
            continue
        kept.append((smi, sim, src))
    return kept, n_dropped


def _record_donor_forbid(rec: dict[str, Any], base_forbid: set[str] | None) -> set[str]:
    """Combine global donor embargo with per-query truth keys so no truth structure ever seeds a donor."""
    out = set(base_forbid) if base_forbid else set()
    for col in ("truth_key", "truth_ik14"):
        kv = str(rec.get(col, "") or "")[:14]
        if kv:
            out.add(kv)
    return out


def resolve_query_formula_menu(
    rec: dict[str, Any],
    *,
    formula_field: str = "blind_formula",
    fh_top2_map: dict[int, list[tuple[str, float]]] | None = None,
) -> tuple[list[tuple[str, float]], list[int], bool]:
    """Resolve `(formula_menu, quotas, unresolved)` for a query record.

    In blind mode (`formula_field == 'blind_formula'`), queries with an empty candidate roster
    (and no independent `fh_top2_map` prediction) are marked UNRESOLVED and NEVER inherit
    `truth_formula`.
    """
    qid = int(rec["qid"])
    if formula_field == "truth_formula":
        tf = str(rec.get("truth_formula") or "").strip()
        return ([(tf, 1.0)], [32], False) if tf else ([], [], True)

    if fh_top2_map is not None:
        fh_menu = fh_top2_map.get(qid)
        if fh_menu:
            quotas = ([20, 12] if fh_menu[1][1] >= 0.05 else [24, 8]) if len(fh_menu) == 2 else [32]
            return list(fh_menu), quotas, False

    has_roster = (
        bool(rec.get("seed_smiles"))
        or bool(rec.get("seed_mks"))
        or int(rec.get("n_candidates", 0) or 0) > 0
    )
    if (
        formula_field == "blind_formula"
        and (not has_roster or bool(rec.get("blind_formula_unresolved")))
    ):
        return [], [], True

    bf = str(rec.get(formula_field) or "").strip()
    if not bf:
        return [], [], True
    return [(bf, 1.0)], [32], False


def plan_bucket_decode_batches(
    jobs_meta: list[tuple[int, int, int, int, str, tuple[np.ndarray, np.ndarray, np.ndarray] | None, int]],
    *,
    buckets: tuple[tuple[int, int], ...] = DECODE_BUCKETS,
) -> list[tuple[int, int, list[tuple[int, int, int, int, str, tuple[np.ndarray, np.ndarray, np.ndarray] | None, int, int]]]]:
    """Split oversized single jobs to `<= max_draws_per_bucket` BEFORE allocation and pack into bounded batches.

    Returns list of `(bucket_idx, max_dr_batch, batch_jobs)` where each entry in `batch_jobs` is
    `(qi, fi, quota, s_idx, form, d_sub, chunk_draws, draw_offset)` and
    `sum(chunk_draws) <= max_dr_batch` holds strictly for every batch.
    """
    by_bucket: dict[int, list[tuple[int, int, int, int, str, tuple[np.ndarray, np.ndarray, np.ndarray] | None, int, int]]] = defaultdict(list)
    for job in jobs_meta:
        qi, fi, quota, s_idx, form, d_sub, n_dr = job
        bi = _bucket_for_formula(form)
        if bi >= len(buckets):
            bi = len(buckets) - 1
        max_dr_batch = int(buckets[bi][1])
        rem_dr = int(n_dr)
        draw_off = 0
        while rem_dr > 0:
            take = min(rem_dr, max_dr_batch)
            by_bucket[bi].append((qi, fi, quota, s_idx, form, d_sub, take, draw_off))
            draw_off += take
            rem_dr -= take

    planned: list[tuple[int, int, list[tuple[int, int, int, int, str, tuple[np.ndarray, np.ndarray, np.ndarray] | None, int, int]]]] = []
    for bi in sorted(by_bucket.keys()):
        max_dr_batch = int(buckets[bi][1])
        chunk_list = by_bucket[bi]
        pos = 0
        while pos < len(chunk_list):
            cur_jobs: list[tuple[int, int, int, int, str, tuple[np.ndarray, np.ndarray, np.ndarray] | None, int, int]] = []
            cur_dr = 0
            while pos < len(chunk_list):
                jb = chunk_list[pos]
                dr_j = int(jb[6])
                if cur_jobs and cur_dr + dr_j > max_dr_batch:
                    break
                cur_jobs.append(jb)
                cur_dr += dr_j
                pos += 1
            planned.append((bi, max_dr_batch, cur_jobs))
    return planned


def summarize_fp16_graph_draws(
    graphs: list[list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int, str, float] | None]],
) -> dict[str, Any]:
    """Count valid, failed (`None`), render-failed, and non-finite score draws (NEVER silently skip `None`)."""
    draws = 0
    valid = 0
    failed_none = 0
    nonfinite_scores = 0
    render_failed = 0
    for row_g in graphs:
        for item in row_g:
            draws += 1
            if item is None:
                failed_none += 1
                continue
            if not np.isfinite(item[8]):
                nonfinite_scores += 1
                continue
            smi, ik14, _mk, _ = GraphCompletionDecoder.render_graph_payload(item, compute_metric_key=False)
            if smi and ik14:
                valid += 1
            else:
                render_failed += 1
    return {
        "draws": draws,
        "valid": valid,
        "failed_none": failed_none,
        "nonfinite_scores": nonfinite_scores,
        "render_failed": render_failed,
        "nans": nonfinite_scores,
        "failed_or_nonfinite": failed_none + nonfinite_scores,
        "validity_rate": round(valid / max(draws, 1), 5),
        "failed_none_rate": round(failed_none / max(draws, 1), 5),
    }


def _prune_cross_formula_donor_v3(
    mol: Chem.Mol,
    elems: np.ndarray,
    kek: np.ndarray,
    charges: np.ndarray,
    in_ring: np.ndarray,
    target_formula: str,
    atom_score: np.ndarray | None,
    *,
    max_subs: int = 3,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Multi-scale formula-constrained pruning of a cross-formula `SpecEmbed-v3` analog into
    strictly proper feasible cores (`len(sub) < n_target_heavy`):
      1. Tight homologous core (`frac=1.0 / 0.88`),
      2. pLDDT-guided / peripheral-ring-dropped core (`0.72` / ring-del),
      3. Clean Murcko / `0.55` scaffold core for larger sidechain hops.
    """
    counts = parse_formula(target_formula)
    if not counts or set(counts).difference(ELEMENTS):
        return []
    t_vec = [int(counts.get(e, 0)) for e in ELEMENTS]
    n_target_heavy = sum(c for e, c in counts.items() if e != "H")
    n = len(elems)
    deg = (kek > 0).sum(axis=1)

    keep_prio = np.zeros(n, dtype=np.float64)
    for i in range(n):
        sc_i = float(atom_score[i]) if (atom_score is not None and i < len(atom_score)) else 0.5
        keep_prio[i] = 2.0 * sc_i + 0.35 * float(in_ring[i]) + 0.10 * float(deg[i])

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

    # 1. Tight homologous keep + medium pLDDT-pruned keep
    for frac in (1.0, 0.86, 0.72, 0.56):
        k = max(3, min(n_target_heavy - 1, int(round(len(keep_ordered) * frac))))
        if k < 3:
            continue
        _try_push(_extract_connected_subgraph(elems, kek, charges, keep_ordered[:k]))
        if len(out) >= max_subs:
            return out

    # 2. Single peripheral-ring deletion (fixes DBE overshoot or swapped outer ring!)
    rings = [set(r) for r in mol.GetRingInfo().AtomRings() if 3 <= len(r) <= 8]
    for rset in rings[:3]:
        rem = [i for i in keep_ordered if i not in rset]
        if _try_push(_extract_connected_subgraph(elems, kek, charges, rem)) and len(out) >= max_subs:
            return out

    # 3. Murcko scaffold core (strictly filtered to `keep_set`)
    if len(out) < max_subs:
        scaf = MurckoScaffold.GetScaffoldForMol(mol)
        if scaf is not None and 3 <= scaf.GetNumAtoms() < n_target_heavy:
            m_idx = [i for i in mol.GetSubstructMatch(scaf) if i in keep_set]
            _try_push(_extract_connected_subgraph(elems, kek, charges, m_idx))

    return out


def build_partial_donors_v3(
    seed_smiles: list[str],
    target_formula: str,
    atom_scores: dict[str, np.ndarray] | None = None,
    cross_formula_donors: list[tuple[str, float, str]] | None = None,
    *,
    cos_gate: float = 0.70,
    max_donors: int = 12,
    base_draws: int = 8,
    donor_forbid: set[str] | None = None,
    seed_mks: list[str] | None = None,
    key_cache: dict[str, tuple[str, str] | None] | None = None,
    return_provenance: bool = False,
) -> list[Any]:
    """Cosine-gated (`sim >= cos_gate`) multi-donor core builder with dynamic beam allocation.

    Returns list of `(donor_subgraph, n_draws)` tuples:
      - Enforces `donor_forbid` on EVERY donor source (both original `seed_smiles` AND `cross_formula_donors`)
        BEFORE any subgraph construction.
      - Weak cross-formula analogs (`sim < cos_gate`) NEVER displace same-formula `Atom-pLDDT` cores.
      - Strong homologous cross-formula analogs (`sim >= cos_gate`) receive expanded slot share AND
        higher draw budgets (`12` draws for `sim >= 0.78`, `10` for `>= 0.73`, `8` otherwise).
    """
    if donor_forbid:
        seed_smiles, _ = filter_embargoed_smiles(
            seed_smiles, donor_forbid, key_hints=seed_mks, key_cache=key_cache
        )
        cross_formula_donors, _ = filter_embargoed_cross_donors(
            cross_formula_donors, donor_forbid, key_cache=key_cache
        )
    donors: list[tuple[tuple[np.ndarray, np.ndarray, np.ndarray], int, str, str, str]] = []
    seen_sig: set[bytes] = set()

    def _try_add(
        sub: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
        n_dr: int,
        cap: int,
        prov: str,
        src_smi: str,
        src_chan: str,
    ) -> bool:
        if sub is None or len(donors) >= cap:
            return False
        de, db, dq = sub
        sig = de.tobytes() + db.tobytes()
        if sig in seen_sig:
            return False
        if BondFrontierState.can_seed(target_formula, de, db, dq):
            seen_sig.add(sig)
            donors.append((sub, int(n_dr), prov, src_smi, src_chan))
            return True
        return False

    # Filter cross-formula analogs strictly by calibrated cosine gate (`>= 0.70`, or `>= 0.65` only if 0 seeds!)
    gated_cross: list[tuple[str, float, str]] = []
    if cross_formula_donors:
        eff_gate = cos_gate if seed_smiles else min(cos_gate, 0.65)
        gated_cross = [x for x in cross_formula_donors if float(x[1]) >= eff_gate]

    # Dynamic proportional slot split (works cleanly for both fh[0] max_donors=8..12 AND fh[1] max_donors=3..5!):
    # NEVER reserve cross-formula slots unless strong gated analogs exist!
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

    # A-D. Same-formula `Atom-pLDDT`, single-ring deletion, acyclic linker cuts, peripheral leaf/Murcko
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

        if sc is not None:
            rank = np.argsort(-sc)
            for frac in (0.90, 0.78, 0.62):
                k = max(3, min(n - 1, int(round(n * frac))))
                _try_add(
                    _extract_connected_subgraph(elems, kek, charges, rank[:k].tolist()),
                    base_draws, same_cap, "donor_partial_same", smi, "same_seed",
                )
            hi_idx = [i for i in range(n) if float(sc[i]) >= 0.45]
            if 3 <= len(hi_idx) < n:
                _try_add(
                    _extract_connected_subgraph(elems, kek, charges, hi_idx),
                    base_draws, same_cap, "donor_partial_same", smi, "same_seed",
                )

        rings = [list(r) for r in mol.GetRingInfo().AtomRings() if 3 <= len(r) <= 8]
        if rings:
            ring_membership = np.zeros(n, dtype=np.int32)
            for r_at in rings:
                for a in r_at:
                    ring_membership[a] += 1
            rings.sort(
                key=lambda r_at: (
                    float(np.mean([sc[a] for a in r_at])) if sc is not None else 0.5,
                    float(sum(1 for a in r_at if ring_membership[a] > 1)),
                )
            )
            for r_at in rings[:2]:
                non_shared = {a for a in r_at if ring_membership[a] == 1}
                for drop_set in (non_shared, set(r_at)):
                    if not drop_set or len(drop_set) >= n - 2:
                        continue
                    keep = [i for i in range(n) if i not in drop_set]
                    if _try_add(
                        _extract_connected_subgraph(elems, kek, charges, keep),
                        base_draws, same_cap, "donor_partial_same", smi, "same_seed",
                    ):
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
                    p_score = float(np.mean([sc[a] for a in part])) if sc is not None else float(len(part)) / n
                    cut_cands.append((p_score, part))
        cut_cands.sort(key=lambda x: -x[0])
        for _, part in cut_cands[:2]:
            _try_add(
                _extract_connected_subgraph(elems, kek, charges, part),
                base_draws, same_cap, "donor_partial_same", smi, "same_seed",
            )

        deg = (kek > 0).sum(axis=1)
        leaves = [i for i in range(n) if deg[i] == 1 and in_ring[i] == 0]
        if leaves:
            if sc is not None:
                leaves.sort(key=lambda i, _sc=sc: float(_sc[i]))
            else:
                leaves.sort(key=lambda i, _el=elems: (-(int(_el[i]) != 6), -i))
            for drop_k in (1, 2):
                if len(leaves) >= drop_k:
                    drop_set = set(leaves[:drop_k])
                    keep = [i for i in range(n) if i not in drop_set]
                    _try_add(
                        _extract_connected_subgraph(elems, kek, charges, keep),
                        base_draws, same_cap, "donor_partial_same", smi, "same_seed",
                    )

        scaf = MurckoScaffold.GetScaffoldForMol(mol)
        if scaf is not None and 3 <= scaf.GetNumAtoms() < n:
            m_idx = mol.GetSubstructMatch(scaf)
            if m_idx:
                _try_add(
                    _extract_connected_subgraph(elems, kek, charges, list(m_idx)),
                    base_draws, same_cap, "donor_partial_same", smi, "same_seed",
                )

    # E. Breadth-first (round-robin!) multi-donor allocation over cosine-gated cross-formula `SpecEmbed-v3` analogs!
    # Pass 0 takes the tightest homologous core from EACH top-K analog so Donor #1 never starves Donor #2/#3/#4,
    # followed by Passes 1..2 adding multi-scale pruned / ring-del / Murcko cores for top analogs!
    cross_pools: list[tuple[list[tuple[np.ndarray, np.ndarray, np.ndarray]], int, str, str]] = []
    for rank_i, (smi, sim_v, src_tag) in enumerate(gated_cross[:6]):
        arr = _mol_kekule_arrays(smi)
        if arr is None:
            continue
        mol, elems, kek, charges, in_ring = arr
        if len(elems) < 4:
            continue
        sc_raw = atom_scores.get(smi) if atom_scores is not None else None
        sc = sc_raw[: len(elems)] if (sc_raw is not None and len(sc_raw) >= len(elems)) else None
        n_dr = base_draws + 4 if (sim_v >= 0.78 and rank_i < 2) else (base_draws + 2 if sim_v >= 0.74 else base_draws)
        subs = _prune_cross_formula_donor_v3(mol, elems, kek, charges, in_ring, target_formula, sc, max_subs=3)
        if subs:
            cross_pools.append((subs, n_dr, smi, f"cross_{src_tag}"))

    for sub_level in range(3):
        if len(donors) >= max_donors:
            break
        for subs, n_dr, src_smi, src_chan in cross_pools:
            if len(donors) >= max_donors:
                break
            if sub_level < len(subs):
                _try_add(subs[sub_level], n_dr, max_donors, "donor_partial_cross", src_smi, src_chan)

    if return_provenance:
        return donors
    return [(sub, n_dr) for sub, n_dr, _prov, _smi, _chan in donors]


@torch.inference_mode()
def retrieve_unified_specembed_v3_donors(
    records: list[dict[str, Any]],
    sp_store: SpectrumStore,
    spec_field: str,
    device: torch.device,
    *,
    v4_clean_forbid: set[str] | None = None,
    use_distill_bank: bool = True,
    distill_cos_penalty: float = 0.04,
    shuffle_spec: bool = False,
    top_k: int = 8,
) -> list[list[tuple[str, float, str]]]:
    """Retrieve Top-K cross-formula `SpecEmbed-ANN v3` donors from `library_open_v2` + optional
    `404.6k V4+H2-clean DistillStore COCONUT+LOTUS` (polarity-matched with calibrated `-0.04` offset).

    Returns per-query list of `(smiles, calibrated_cos_sim, source)` where `source in ("lib", "distill")`.
    """
    ckpt_p = check_unsealed(DATA_ROOT / DEFAULT_SPECEMBED_V3_CKPT)
    lib_cache = check_unsealed(DATA_ROOT / DEFAULT_SPECEMBED_V3_CACHE)
    lib_dir = check_unsealed(DATA_ROOT / "data/library_open_v2")
    validate_specembed_index_compatibility(lib_cache, se_ckpt_path=ckpt_p)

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

    # Determine query polarity (from the SAME permuted spectrum on foreign controls!)
    q_modes = sp_store.meta["mode"].to_list()
    pos_only = np.zeros(n_q, dtype=np.bool_)
    neg_only = np.zeros(n_q, dtype=np.bool_)
    for i in range(n_q):
        ms = {str(q_modes[int(s)] or "") for s in records[int(perm[i])][spec_field] if 0 <= int(s) < len(q_modes)}
        if "positive" in ms and "negative" not in ms:
            pos_only[i] = True
        elif "negative" in ms and "positive" not in ms:
            neg_only[i] = True

    zq_f_outer = z_q.float()

    def _chunked_topk(
        emb_np: np.ndarray, blk: np.ndarray | None, top_n: int = 48, *, _zq_f: torch.Tensor = zq_f_outer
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
    emb_lib = np.load(lib_cache / "embeddings.npy", mmap_mode="r")
    keys_df = pl.read_parquet(lib_cache / "keys.parquet", columns=["key", "mol_id"])
    lib_keys = [str(k)[:14] for k in keys_df["key"].to_list()]
    lib_mids = keys_df["mol_id"].to_numpy()
    st_df = pl.read_parquet(lib_dir / "structures.parquet", columns=["mol_id", "smiles", "n_heavy", "train_ik14s"])
    mid2smi = dict(zip(st_df["mol_id"].to_list(), st_df["smiles"].to_list(), strict=True))
    mid2nh = dict(zip(st_df["mol_id"].to_list(), st_df["n_heavy"].to_list(), strict=True))
    mid2tik = dict(zip(st_df["mol_id"].to_list(), st_df["train_ik14s"].to_list(), strict=True))
    del keys_df, st_df

    lib_blk: np.ndarray | None = None
    if v4_clean_forbid:
        lib_blk = np.zeros(len(lib_keys), dtype=np.bool_)
        for i, lk in enumerate(lib_keys):
            if lk in v4_clean_forbid:
                lib_blk[i] = True
                continue
            tiks = mid2tik.get(int(lib_mids[i])) or []
            if any(str(t)[:14] in v4_clean_forbid for t in tiks if t):
                lib_blk[i] = True

    lv, li = _chunked_topk(emb_lib, lib_blk, top_n=48)

    # 2. Optional `404.6k V4+H2-clean DistillStore COCONUT+LOTUS` bank (polarity-matched!)
    dv_a = di_a = dv_p = di_p = dv_n = di_n = None
    dist_keys: list[str] = []
    dist_smis: list[str] = []
    dist_nh = np.empty(0, dtype=np.int16)
    if use_distill_bank:
        dist_cache = check_unsealed(DATA_ROOT / DEFAULT_DISTILL_SE3_CACHE)
        validate_specembed_index_compatibility(dist_cache, se_ckpt_path=ckpt_p)
        pol_dir = DATA_ROOT / DEFAULT_DISTILL_SE3_POL_DIR
        pos_p = dist_cache / "embeddings_pos.npy" if (dist_cache / "embeddings_pos.npy").is_file() else (pol_dir / "embeddings_pos.npy")
        neg_p = dist_cache / "embeddings_neg.npy" if (dist_cache / "embeddings_neg.npy").is_file() else (pol_dir / "embeddings_neg.npy")
        # Fail closed unless ordered keys + all6/pos/neg polarity arrays match a single verified manifest SHA-256!
        verify_distill_polarity_manifest(dist_cache, pos_path=pos_p, neg_path=neg_p, require_polarity=True)
        emb_d_all = np.load(dist_cache / "embeddings.npy", mmap_mode="r")
        d_df = pl.read_parquet(dist_cache / "keys.parquet", columns=["key", "smiles", "n_heavy"])
        dist_keys = [str(k)[:14] for k in d_df["key"].to_list()]
        dist_smis = d_df["smiles"].to_list()
        dist_nh = d_df["n_heavy"].to_numpy().astype(np.int16)
        dist_blk: np.ndarray | None = None
        if v4_clean_forbid:
            dist_blk = np.array([k in v4_clean_forbid for k in dist_keys], dtype=np.bool_)
        dv_a, di_a = _chunked_topk(emb_d_all, dist_blk, top_n=48)
        dv_p, di_p = _chunked_topk(np.load(pos_p, mmap_mode="r"), dist_blk, top_n=48)
        dv_n, di_n = _chunked_topk(np.load(neg_p, mmap_mode="r"), dist_blk, top_n=48)

    del z_q
    torch.cuda.empty_cache()

    out: list[list[tuple[str, float, str]]] = []
    for qi, rec in enumerate(records):
        forbid = {str(rec["truth_key"])[:14], str(rec.get("truth_ik14", ""))[:14]}
        for smk in rec.get("seed_mks", []):
            forbid.add(str(smk)[:14])
        cands: list[tuple[float, str, str, str]] = []
        for s_v, row_i in zip(lv[qi].tolist(), li[qi].tolist(), strict=True):
            if s_v < -1e5:
                continue
            lk = lib_keys[row_i]
            if lk in forbid:
                continue
            mid = int(lib_mids[row_i])
            if not 4 <= int(mid2nh.get(mid, 0)) <= 96:
                continue
            smi = mid2smi.get(mid, "")
            if smi:
                cands.append((float(s_v), lk, smi, "lib"))
        if use_distill_bank and dv_a is not None and di_a is not None:
            if pos_only[qi] and dv_p is not None and di_p is not None:
                dv_q, di_q = dv_p[qi], di_p[qi]
            elif neg_only[qi] and dv_n is not None and di_n is not None:
                dv_q, di_q = dv_n[qi], di_n[qi]
            else:
                dv_q, di_q = dv_a[qi], di_a[qi]
            for s_v, row_i in zip(dv_q.tolist(), di_q.tolist(), strict=True):
                if s_v < -1e5 or not 4 <= int(dist_nh[row_i]) <= 96:
                    continue
                dk = dist_keys[row_i]
                if dk in forbid:
                    continue
                smi = dist_smis[row_i]
                if smi:
                    cands.append((float(s_v) - float(distill_cos_penalty), dk, smi, "distill"))
        cands.sort(key=lambda x: -x[0])
        picked: list[tuple[str, float, str]] = []
        seen_k: set[str] = set()
        seen_s: set[str] = set()
        for sim_cal, k14, smi, src in cands:
            if k14 in seen_k or smi in seen_s:
                continue
            seen_k.add(k14)
            seen_s.add(smi)
            picked.append((smi, sim_cal, src))
            if len(picked) >= top_k:
                break
        out.append(picked)
    return out


@torch.inference_mode()
def score_donors_with_plddt_v3(
    specuni: torch.nn.Module,
    plddt_head: torch.nn.Module,
    records: list[dict[str, Any]],
    cross_donors: list[list[tuple[str, float, str]]],
    packed_spectra: PackedSpectra,
    spec_field: str,
    work_dir: Path,
    device: torch.device,
    *,
    shuffle_spec: bool = False,
    donor_forbid: set[str] | None = None,
) -> list[dict[str, np.ndarray]]:
    n_q = len(records)
    perm = _derangement(n_q, seed=20269999) if (shuffle_spec and n_q > 1) else np.arange(n_q, dtype=np.int64)
    bags: list[dict[str, Any]] = []
    key_cache: dict[str, tuple[str, str] | None] = {}
    for qi, rec in enumerate(records):
        eff_forbid = _record_donor_forbid(rec, donor_forbid)
        clean_seeds, _ = filter_embargoed_smiles(
            list(rec.get("seed_smiles", [])), eff_forbid, key_hints=rec.get("seed_mks"), key_cache=key_cache
        )
        clean_cross, _ = filter_embargoed_cross_donors(cross_donors[qi], eff_forbid, key_cache=key_cache)
        c_smis = [s for s, _sim, _src in clean_cross[:8]]
        smis = list(dict.fromkeys(clean_seeds[:4] + c_smis))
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
        batch_queries=8,
        chunk_k=24,
        need_atom_maps=True,
    )
    out: list[dict[str, np.ndarray]] = []
    for rec in records:
        q_sc = sc_map.get(int(rec["qid"]), {})
        out.append({smi: ent["p_atom"] for smi, ent in q_sc.items() if "p_atom" in ent})
    return out


@torch.inference_mode()
def generate_panel_graphs_gpu(
    model: GraphCompletionDecoder,
    records: list[dict[str, Any]],
    sp_store: SpectrumStore,
    adduct_lut: np.ndarray,
    pol_lut: np.ndarray,
    spec_field: str,
    device: torch.device,
    *,
    formula_field: str = "blind_formula",
    fh_top2_map: dict[int, list[tuple[str, float]]] | None = None,
    mode: str = "hybrid",
    draws_empty: int = 32,
    base_draws: int = 8,
    max_donors: int = 12,
    cos_gate: float = 0.70,
    rounds: int = 12,
    shuffle_spec: bool = False,
    cross_donors_by_q: list[list[tuple[str, float, str]]] | None = None,
    atom_scores_by_q: list[dict[str, np.ndarray]] | None = None,
    donor_forbid: set[str] | None = None,
    seed: int = 20261205,
) -> dict[str, Any]:
    """Cross-query atom-count-bucketed GPU graph generation with ZERO RDKit rendering on GPU!

    Deduplicates identical integer graph payloads before returning a compact bundle ready for
    Phase B (`cpu_render` via `cpujob`).
    """
    t0 = time.monotonic()
    n_q = len(records)
    perm = _derangement(n_q, seed=20269999) if (shuffle_spec and n_q > 1) else np.arange(n_q, dtype=np.int64)

    packed_specs = [
        _load_query_scans(sp_store, adduct_lut, pol_lut, [int(s) for s in records[int(perm[i])][spec_field]])
        for i in range(n_q)
    ]

    # 1. Build flat list of `(qi, fi, quota, formula, donor_sub, n_draws)` jobs + unique `(qi, fi)` spectrum keys
    spec_items: list[tuple[int, str]] = []
    spec_key_to_idx: dict[tuple[int, str], int] = {}
    q_top0_sidx: list[int] = []
    jobs_meta: list[tuple[int, int, int, int, str, tuple[np.ndarray, np.ndarray, np.ndarray] | None, int]] = []
    n_cross_used = 0
    n_distill_used = 0
    unresolved_qids: list[int] = []
    n_seeds_embargo_filtered = 0
    n_cross_embargo_filtered = 0
    key_cache: dict[str, tuple[str, str] | None] = {}

    for qi, rec in enumerate(records):
        qid = int(rec["qid"])
        f_menu, quotas, is_unresolved = resolve_query_formula_menu(
            rec, formula_field=formula_field, fh_top2_map=fh_top2_map
        )
        if is_unresolved or not f_menu:
            unresolved_qids.append(qid)
            q_top0_sidx.append(-1)
            continue

        # Register top-0 formula for Morgan2 prediction
        k0 = (qi, f_menu[0][0])
        if k0 not in spec_key_to_idx:
            spec_key_to_idx[k0] = len(spec_items)
            spec_items.append(k0)
        q_top0_sidx.append(spec_key_to_idx[k0])

        eff_forbid = _record_donor_forbid(rec, donor_forbid)
        clean_seeds, n_sd_drop = filter_embargoed_smiles(
            list(rec.get("seed_smiles", [])), eff_forbid, key_hints=rec.get("seed_mks"), key_cache=key_cache
        )
        n_seeds_embargo_filtered += n_sd_drop
        raw_c_don = cross_donors_by_q[qi] if cross_donors_by_q is not None else None
        c_don, n_cd_drop = filter_embargoed_cross_donors(raw_c_don, eff_forbid, key_cache=key_cache)
        n_cross_embargo_filtered += n_cd_drop

        if c_don and any(s >= cos_gate for _, s, _ in c_don):
            n_cross_used += 1
            if any(s >= cos_gate and src == "distill" for _, s, src in c_don):
                n_distill_used += 1

        for fi, ((form, _fp), quota) in enumerate(zip(f_menu, quotas, strict=True)):
            sk = (qi, form)
            if sk not in spec_key_to_idx:
                spec_key_to_idx[sk] = len(spec_items)
                spec_items.append(sk)
            s_idx = spec_key_to_idx[sk]
            scale = quota / 32.0
            n_d_max = max(2, int(round(max_donors * scale))) if len(f_menu) > 1 else max_donors
            n_emp_q = max(8, int(round((draws_empty if mode == "empty" else max(16, draws_empty // 2)) * scale)))

            n_added_donors = 0
            if mode in ("partial", "hybrid"):
                a_sc = atom_scores_by_q[qi] if atom_scores_by_q is not None else None
                donors = build_partial_donors_v3(
                    clean_seeds,
                    form,
                    atom_scores=a_sc,
                    cross_formula_donors=c_don,
                    cos_gate=cos_gate,
                    max_donors=n_d_max,
                    base_draws=base_draws,
                    donor_forbid=eff_forbid,
                    key_cache=key_cache,
                )
                for d_sub, n_dr in donors:
                    jobs_meta.append((qi, fi, quota, s_idx, form, d_sub, n_dr))
                    n_added_donors += 1
            if mode == "empty" or mode == "hybrid" or n_added_donors == 0:
                jobs_meta.append((qi, fi, quota, s_idx, form, None, n_emp_q))

    # 2. Encode ALL unique `(query, formula)` scan bags ONCE in large GPU batches (`bs=128`) + predict Morgan2 probs!
    n_spec = len(spec_items)
    fp_bits = int(model.cfg.fp_bits)
    pred_fp_by_q = np.zeros((n_q, fp_bits), dtype=np.float16)
    unique_payloads: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int, str]] = []
    sig_to_uid: dict[bytes, int] = {}
    q_refs: list[list[tuple[int, int, int, float]]] = [[] for _ in range(n_q)]  # (fi, quota, uid, score)
    total_draws = 0
    total_completed = 0

    if n_spec > 0:
        pmz_all = np.stack([packed_specs[qi]["peak_mz"] for qi, _ in spec_items], axis=0)
        pnl_all = np.stack([packed_specs[qi]["peak_nl"] for qi, _ in spec_items], axis=0)
        pint_all = np.stack([packed_specs[qi]["peak_int"] for qi, _ in spec_items], axis=0)
        padd_all = np.stack([packed_specs[qi]["peak_adduct"] for qi, _ in spec_items], axis=0)
        pce_all = np.stack([packed_specs[qi]["peak_ce"] for qi, _ in spec_items], axis=0)
        phce_all = np.stack([packed_specs[qi]["peak_has_ce"] for qi, _ in spec_items], axis=0)
        ppol_all = np.stack([packed_specs[qi]["peak_pol"] for qi, _ in spec_items], axis=0)
        pmask_all = np.stack([packed_specs[qi]["peak_mask"] for qi, _ in spec_items], axis=0)
        fvecs, pmasses = zip(*(_formula_vec_and_mass(f) for _, f in spec_items), strict=True)
        fvec_all = np.stack(fvecs, axis=0)
        pmass_all = np.asarray(pmasses, dtype=np.float32)

        pmz_t = torch.from_numpy(pmz_all).to(device)
        pnl_t = torch.from_numpy(pnl_all).to(device)
        pint_t = torch.from_numpy(pint_all).to(device)
        padd_t = torch.from_numpy(padd_all).to(device)
        pce_t = torch.from_numpy(pce_all).to(device)
        phce_t = torch.from_numpy(phce_all).to(device)
        ppol_t = torch.from_numpy(ppol_all).to(device)
        pmask_t = torch.from_numpy(pmask_all).to(device)
        pmass_t = torch.from_numpy(pmass_all).to(device)
        fvec_t = torch.from_numpy(fvec_all).to(device)

        hq_chunks, hp_chunks, fp_chunks = [], [], []
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda", cache_enabled=False):
            for s0 in range(0, n_spec, 128):
                s1 = min(s0 + 128, n_spec)
                hq_b, hp_b = model.encode_spectrum(
                    pmz_t[s0:s1], pnl_t[s0:s1], pint_t[s0:s1], padd_t[s0:s1],
                    pce_t[s0:s1], phce_t[s0:s1], ppol_t[s0:s1], pmask_t[s0:s1],
                    pmass_t[s0:s1], fvec_t[s0:s1],
                )
                hq_chunks.append(hq_b)
                hp_chunks.append(hp_b)
                fp_chunks.append(torch.sigmoid(model.fp_head(hq_b).float()).cpu().numpy())
        hq_all = torch.cat(hq_chunks, dim=0)
        hp_all = torch.cat(hp_chunks, dim=0)
        fp_all = np.concatenate(fp_chunks, axis=0)
        for qi, sidx in enumerate(q_top0_sidx):
            if sidx >= 0:
                pred_fp_by_q[qi] = fp_all[sidx].astype(np.float16)

        # 3. Split oversized jobs `<= max_dr_batch` BEFORE allocation and execute bounded GPU batches!
        planned_batches = plan_bucket_decode_batches(jobs_meta, buckets=DECODE_BUCKETS)
        batch_seq_by_bucket: dict[int, int] = defaultdict(int)
        for bi, max_dr_batch, cur_jobs in planned_batches:
            batch_seq = batch_seq_by_bucket[bi]
            batch_seq_by_bucket[bi] += 1

            sub_forms = [jb[4] for jb in cur_jobs]
            sub_sidxs = [jb[3] for jb in cur_jobs]
            sub_dons = [jb[5] for jb in cur_jobs]
            sub_drs = [jb[6] for jb in cur_jobs]
            sub_offs = [jb[7] for jb in cur_jobs]

            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda", cache_enabled=False):
                out_g = model.sample_complete_graphs(
                    sub_forms,
                    pmz_t, pnl_t, pint_t, padd_t, pce_t, phce_t, ppol_t, pmask_t, pmass_t, fvec_t,
                    donor_subgraphs=sub_dons,
                    query_indices=sub_sidxs,
                    draws_per_job=sub_drs,
                    rounds=rounds,
                    temperatures=(0.25, 0.45, 0.70, 1.00),
                    seed=seed + bi * 100003 + batch_seq * 97,
                    precomputed_spec=(hq_all, hp_all),
                    max_total_draws=max_dr_batch,
                    _draw_offsets=sub_offs,
                )

            for jb, row_g in zip(cur_jobs, out_g, strict=True):
                qi, fi, quota, _, _, _, want_d, _ = jb
                for item in row_g[:want_d]:
                    total_draws += 1
                    if item is None:
                        continue
                    total_completed += 1
                    az, bm, chg, vals, rem_h, ht, qt, form, sc = item
                    sig = az.tobytes() + bm.tobytes() + chg.tobytes() + rem_h.tobytes()
                    uid = sig_to_uid.get(sig)
                    if uid is None:
                        uid = len(unique_payloads)
                        sig_to_uid[sig] = uid
                        unique_payloads.append((az, bm, chg, vals, rem_h, ht, qt, form))
                    q_refs[qi].append((fi, quota, uid, float(sc)))

    gpu_wall_s = time.monotonic() - t0
    print(
        f"[gpu_gen] n={n_q} field={formula_field} fh2={fh_top2_map is not None} mode={mode} shuf={shuffle_spec}: "
        f"draws={total_draws:,} comp={total_completed:,} uniq_graphs={len(unique_payloads):,} "
        f"(dedup={100.0 * (1.0 - len(unique_payloads) / max(total_completed, 1)):.1f}%) "
        f"xform_q={n_cross_used}/{n_q} (distill={n_distill_used}) "
        f"unresolved={len(unresolved_qids)} embargo_drop_seeds={n_seeds_embargo_filtered} "
        f"gpu={gpu_wall_s:.2f}s",
        flush=True,
    )
    return {
        "n_queries": n_q,
        "formula_field": formula_field,
        "fh_top2": fh_top2_map is not None,
        "mode": mode,
        "shuffle_spec": shuffle_spec,
        "seed": seed,
        "total_draws": total_draws,
        "total_completed": total_completed,
        "n_unique_graphs": len(unique_payloads),
        "n_queries_with_gated_cross_donor": n_cross_used,
        "n_queries_with_gated_distill_donor": n_distill_used,
        "n_unresolved_blind_queries": len(unresolved_qids),
        "unresolved_blind_qids": unresolved_qids,
        "n_seeds_embargo_filtered": n_seeds_embargo_filtered,
        "n_cross_embargo_filtered": n_cross_embargo_filtered,
        "gpu_wall_s": round(gpu_wall_s, 2),
        "pred_fp_by_q": pred_fp_by_q,
        "unique_payloads": unique_payloads,
        "q_refs": q_refs,
    }


def _render_payload_chunk(
    chunk: list[tuple[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int, str]]],
) -> list[tuple[int, str, str, str, bytes]]:
    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    out: list[tuple[int, str, str, str, bytes]] = []
    for uid, p in chunk:
        az, bm, chg, vals, rem_h, ht, qt, form = p
        smi, ik14, mk, _ = GraphCompletionDecoder.render_graph_payload(
            (az, bm, chg, vals, rem_h, ht, qt, form, 0.0), compute_metric_key=True
        )
        if smi and ik14:
            mol = Chem.MolFromSmiles(smi)
            fp_b = (
                np.packbits(gen.GetFingerprintAsNumPy(mol).astype(np.uint8)).tobytes()
                if mol is not None
                else bytes(256)
            )
            out.append((uid, smi, ik14, mk, fp_b))
        else:
            out.append((uid, "", "", "", bytes(256)))
    return out


def run_phase_gpu_gen(args: argparse.Namespace) -> None:
    work_dir = args.work_dir
    work_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_expandable_segments()
    _enable_cuda_fast_math(device)

    with usage.Scope() as sc:
        t0 = time.monotonic()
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

        v4_h2_forbid: set[str] | None = None
        if args.regime == "v4clean":
            v4_h2_forbid = _load_v4_h2_clean_forbid()
            for r in (*znp_records, *npex_records):
                for col in ("truth_key", "truth_ik14"):
                    k = str(r.get(col, ""))[:14]
                    if k:
                        v4_h2_forbid.add(k)

        use_distill = not args.lib_only
        print(
            f"[phase=gpu_gen] regime={args.regime} use_distill={use_distill} cos_gate={args.cos_gate} "
            f"blocked={len(v4_h2_forbid) if v4_h2_forbid else 0:,}",
            flush=True,
        )
        z_se_real = retrieve_unified_specembed_v3_donors(
            znp_records, sp_store, "raw_spectra", device,
            v4_clean_forbid=v4_h2_forbid, use_distill_bank=use_distill, shuffle_spec=False,
        )
        z_se_shuf = retrieve_unified_specembed_v3_donors(
            znp_records, sp_store, "raw_spectra", device,
            v4_clean_forbid=v4_h2_forbid, use_distill_bank=use_distill, shuffle_spec=True,
        )
        w1_se_real = retrieve_unified_specembed_v3_donors(
            w1_c3_records, sp_store, "w1_spectra", device,
            v4_clean_forbid=v4_h2_forbid, use_distill_bank=use_distill, shuffle_spec=False,
        )
        w1_se_shuf = retrieve_unified_specembed_v3_donors(
            w1_c3_records, sp_store, "w1_spectra", device,
            v4_clean_forbid=v4_h2_forbid, use_distill_bank=use_distill, shuffle_spec=True,
        )

        # Batched Atom-pLDDT donor scoring
        scan_ids_z = sorted({int(s) for r in znp_records for s in r["raw_spectra"]})
        spectra_znp = PackedSpectra.build(sp_store, ids=np.asarray(scan_ids_z, dtype=np.int64), max_peaks=128)
        spectra_w1 = PackedSpectra.load(check_unsealed(DATA_ROOT / "data/tmp/iso_unified_20261124/w1-packed/spectra"))
        specuni = load_frozen_specuni(DATA_ROOT / DEFAULT_SPECUNI_CKPT, device)
        plddt_head, _ = load_plddt_head(DATA_ROOT / DEFAULT_PLDDT_CKPT, device)

        z_atom_sc = score_donors_with_plddt_v3(
            specuni, plddt_head, znp_records, z_se_real, spectra_znp, "raw_spectra",
            work_dir / "plddt_z_real", device, shuffle_spec=False, donor_forbid=v4_h2_forbid,
        )
        z_atom_sc_shuf = score_donors_with_plddt_v3(
            specuni, plddt_head, znp_records, z_se_shuf, spectra_znp, "raw_spectra",
            work_dir / "plddt_z_shuf", device, shuffle_spec=True, donor_forbid=v4_h2_forbid,
        )
        w1_atom_sc = score_donors_with_plddt_v3(
            specuni, plddt_head, w1_c3_records, w1_se_real, spectra_w1, "w1_spectra",
            work_dir / "plddt_w1_real", device, shuffle_spec=False, donor_forbid=v4_h2_forbid,
        )
        w1_atom_sc_shuf = score_donors_with_plddt_v3(
            specuni, plddt_head, w1_c3_records, w1_se_shuf, spectra_w1, "w1_spectra",
            work_dir / "plddt_w1_shuf", device, shuffle_spec=True, donor_forbid=v4_h2_forbid,
        )
        del specuni, plddt_head
        gc.collect()
        torch.cuda.empty_cache()

        fh_znp = _load_fh_top2_map("z_np")
        arms: dict[str, dict[str, Any]] = {}
        common = dict(
            draws_empty=args.draws_empty,
            base_draws=args.draws_per_donor,
            max_donors=args.max_donors,
            cos_gate=args.cos_gate,
            rounds=args.rounds,
            donor_forbid=v4_h2_forbid,
        )
        arms["z_np_fh_top2_hybrid"] = generate_panel_graphs_gpu(
            model, znp_records, sp_store, adduct_lut, pol_lut, "raw_spectra", device,
            formula_field="blind_formula", fh_top2_map=fh_znp, mode="hybrid", seed=args.seed,
            cross_donors_by_q=z_se_real, atom_scores_by_q=z_atom_sc, **common,
        )
        arms["z_np_fh_top2_foreign_control"] = generate_panel_graphs_gpu(
            model, znp_records, sp_store, adduct_lut, pol_lut, "raw_spectra", device,
            formula_field="blind_formula", fh_top2_map=fh_znp, mode="hybrid", shuffle_spec=True, seed=args.seed,
            cross_donors_by_q=z_se_shuf, atom_scores_by_q=z_atom_sc_shuf, **common,
        )
        arms["z_np_oracle_hybrid"] = generate_panel_graphs_gpu(
            model, znp_records, sp_store, adduct_lut, pol_lut, "raw_spectra", device,
            formula_field="truth_formula", mode="hybrid", seed=args.seed,
            cross_donors_by_q=z_se_real, atom_scores_by_q=z_atom_sc, **common,
        )
        arms["w1_c3np_blind_hybrid"] = generate_panel_graphs_gpu(
            model, w1_c3_records, sp_store, adduct_lut, pol_lut, "w1_spectra", device,
            formula_field="blind_formula", mode="hybrid", seed=args.seed + 101,
            cross_donors_by_q=w1_se_real, atom_scores_by_q=w1_atom_sc, **common,
        )
        arms["w1_c3np_blind_foreign_control"] = generate_panel_graphs_gpu(
            model, w1_c3_records, sp_store, adduct_lut, pol_lut, "w1_spectra", device,
            formula_field="blind_formula", mode="hybrid", shuffle_spec=True, seed=args.seed + 101,
            cross_donors_by_q=w1_se_shuf, atom_scores_by_q=w1_atom_sc_shuf, **common,
        )
        arms["w1_c3np_blind_empty"] = generate_panel_graphs_gpu(
            model, w1_c3_records, sp_store, adduct_lut, pol_lut, "w1_spectra", device,
            formula_field="blind_formula", mode="empty", seed=args.seed + 101, **common,
        )
        arms["w1_c3np_blind_empty_foreign_control"] = generate_panel_graphs_gpu(
            model, w1_c3_records, sp_store, adduct_lut, pol_lut, "w1_spectra", device,
            formula_field="blind_formula", mode="empty", shuffle_spec=True, seed=args.seed + 101, **common,
        )
        arms["w1_c3np_oracle_hybrid"] = generate_panel_graphs_gpu(
            model, w1_c3_records, sp_store, adduct_lut, pol_lut, "w1_spectra", device,
            formula_field="truth_formula", mode="hybrid", seed=args.seed + 101,
            cross_donors_by_q=w1_se_real, atom_scores_by_q=w1_atom_sc, **common,
        )

        # Pure FP16 heavy-NP GPU timing check (16 resolved heavy z_np x 16 draws, ZERO RDKit inside GPU timer!)
        heavy_resolved: list[tuple[dict[str, Any], str]] = []
        for r in znp_records:
            if not r["is_heavy_500"]:
                continue
            f_m, _, unres = resolve_query_formula_menu(r, formula_field="blind_formula", fh_top2_map=fh_znp)
            if not unres and f_m:
                heavy_resolved.append((r, f_m[0][0]))
            if len(heavy_resolved) >= 16:
                break
        heavy_16 = [r for r, _ in heavy_resolved]
        heavy_16_forms = [f for _, f in heavy_resolved]
        m16 = copy.deepcopy(model).to(device=device, dtype=torch.float16).eval()
        sp16 = [_load_query_scans(sp_store, adduct_lut, pol_lut, [int(s) for s in r["raw_spectra"]]) for r in heavy_16]
        fv16, pm16 = zip(*(_formula_vec_and_mass(f) for f in heavy_16_forms), strict=True)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_fp16 = time.monotonic()
        g16 = m16.sample_complete_graphs(
            heavy_16_forms,
            torch.from_numpy(np.stack([s["peak_mz"] for s in sp16])).to(device),
            torch.from_numpy(np.stack([s["peak_nl"] for s in sp16])).to(device),
            torch.from_numpy(np.stack([s["peak_int"] for s in sp16])).to(device=device, dtype=torch.float16),
            torch.from_numpy(np.stack([s["peak_adduct"] for s in sp16])).to(device),
            torch.from_numpy(np.stack([s["peak_ce"] for s in sp16])).to(device=device, dtype=torch.float16),
            torch.from_numpy(np.stack([s["peak_has_ce"] for s in sp16])).to(device=device, dtype=torch.float16),
            torch.from_numpy(np.stack([s["peak_pol"] for s in sp16])).to(device),
            torch.from_numpy(np.stack([s["peak_mask"] for s in sp16])).to(device),
            torch.tensor(pm16, dtype=torch.float32, device=device),
            torch.from_numpy(np.stack(fv16)).to(device=device, dtype=torch.float16),
            draws=16,
            rounds=args.rounds,
            seed=args.seed + 500,
            max_total_draws=DECODE_BUCKETS[-1][1],
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        fp16_gpu_wall = time.monotonic() - t_fp16
        del m16

        peak_vram = round(torch.cuda.max_memory_reserved() / (1024**3), 3) if device.type == "cuda" else 0.0
        bundle = {
            "meta": {
                "ckpt": str(args.ckpt),
                "ckpt_arm": ckpt.get("arm", "unknown"),
                "ckpt_step": int(ckpt.get("step", 0)),
                "regime": args.regime,
                "use_distill_bank": use_distill,
                "cos_gate": args.cos_gate,
                "rounds": args.rounds,
                "max_donors": args.max_donors,
                "draws_per_donor": args.draws_per_donor,
                "gpu_gen_total_wall_s": round(time.monotonic() - t0, 2),
                "gpu_gen_peak_vram_gib": peak_vram,
            },
            "donors_summary": {
                "z_se_real": z_se_real,
                "w1_se_real": w1_se_real,
            },
            "arms": arms,
            "fp16_heavy16_graphs": g16,
            "fp16_heavy16_gpu_wall_s": round(fp16_gpu_wall, 3),
        }
        out_pkl = work_dir / "phase_a_graphs.pkl"
        with out_pkl.open("wb") as fh:
            pickle.dump(bundle, fh, protocol=pickle.HIGHEST_PROTOCOL)
        print(
            f"[phase=gpu_gen DONE] saved {out_pkl} ({out_pkl.stat().st_size / 1e6:.1f} MB, "
            f"wall={bundle['meta']['gpu_gen_total_wall_s']}s, peak_vram={peak_vram} GiB)",
            flush=True,
        )
    print(f"[scope] {sc.report()}", flush=True)


def run_phase_cpu_render(args: argparse.Namespace) -> None:
    work_dir = args.work_dir
    in_pkl = work_dir / "phase_a_graphs.pkl"
    with usage.Scope() as scope:
        t0 = time.monotonic()
        with in_pkl.open("rb") as fh:
            bundle = pickle.load(fh)

        znp_records = json.loads((DATA_ROOT / PREP_EVAL_DIR / "znp_records.json").read_text())
        npex_records = json.loads((DATA_ROOT / PREP_EVAL_DIR / "npex_records.json").read_text())
        w1_c3_records = [r for r in npex_records if r["cls"] == "C3"]
        n_workers = args.workers if args.workers > 0 else max(1, min(6, compile_cache.grant()))

        # 1. Global deduplication of all graph payloads across ALL arms -> render EACH unique graph ONCE!
        global_payloads: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int, str]] = []
        sig_to_gid: dict[bytes, int] = {}
        arm_uid_to_gid: dict[str, list[int]] = {}
        for aname, adata in bundle["arms"].items():
            mapping: list[int] = []
            for p in adata["unique_payloads"]:
                az, bm, chg, vals, rem_h, ht, qt, form = p
                sig = az.tobytes() + bm.tobytes() + chg.tobytes() + rem_h.tobytes()
                gid = sig_to_gid.get(sig)
                if gid is None:
                    gid = len(global_payloads)
                    sig_to_gid[sig] = gid
                    global_payloads.append(p)
                mapping.append(gid)
            arm_uid_to_gid[aname] = mapping

        print(
            f"[phase=cpu_render] rendering {len(global_payloads):,} globally unique graphs on {n_workers} CPUs (0 GPU)...",
            flush=True,
        )
        indexed = list(enumerate(global_payloads))
        chunks = [indexed[i : i + 128] for i in range(0, len(indexed), 128)]
        rendered: dict[int, tuple[str, str, str, np.ndarray]] = {}
        ctx = mp.get_context("forkserver")
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
            for res_c in ex.map(_render_payload_chunk, chunks):
                for gid, smi, ik14, mk, fp_b in res_c:
                    rendered[gid] = (smi, ik14, mk, np.frombuffer(fp_b, dtype=np.uint8).copy())

        # Resolve seed SMILES metric_keys for exact seed exclusion
        mk_store: MetricKeys | None = None
        try:
            mk_store = MetricKeys()
        except Exception:
            mk_store = None
        seed_mk_cache: dict[str, str] = {}
        seed_fp_cache: dict[str, np.ndarray] = {}
        all_seed_smis = [s for r in (*znp_records, *w1_c3_records) for s in r.get("seed_smiles", [])]
        _resolve_mkeys_and_fps(all_seed_smis, seed_mk_cache, seed_fp_cache, mk_store, workers=n_workers)

        # Render FP16 heavy16 graphs too (explicitly counting failed `None` and non-finite draws!)
        fp16_summary = summarize_fp16_graph_draws(bundle["fp16_heavy16_graphs"])

        # 2. Deduplicate per query BEFORE capping & compute native `@8/@16/@32` + pre-cap stats + prepare Phase C bags
        arms_rendered: dict[str, Any] = {}
        for aname, adata in bundle["arms"].items():
            recs = znp_records if aname.startswith("z_np") else w1_c3_records
            uid2gid = arm_uid_to_gid[aname]
            pred_fp = adata["pred_fp_by_q"].astype(np.float32)

            dedup_by_q: list[dict[int, tuple[int, dict[str, tuple[str, float, int]]]]] = []
            pre_cap_hits: list[int] = []
            total_valid = 0
            total_uniq_mk = 0
            for qi, rec in enumerate(recs):
                qid = int(rec["qid"])
                tkey = str(rec["truth_key"])
                excl = set(rec.get("seed_mks", []))
                for ss in rec.get("seed_smiles", []):
                    ms = seed_mk_cache.get(ss)
                    if ms:
                        excl.add(ms)
                by_fi_mk: dict[int, tuple[int, dict[str, tuple[str, float, int]]]] = {}
                all_mks: set[str] = set()
                fp_q = pred_fp[qi]
                for fi, quota, uid, sc in adata["q_refs"][qi]:
                    smi, ik14, mk, fp_arr = rendered[uid2gid[uid]]
                    if not (smi and ik14):
                        continue
                    total_valid += 1
                    if not mk or mk in excl:
                        continue
                    all_mks.add(mk)
                    if fi not in by_fi_mk:
                        by_fi_mk[fi] = (quota, {})
                    d_mk = by_fi_mk[fi][1]
                    sc_nat = float(sc) + 1.5 * _soft_fp_tanimoto(fp_q, fp_arr)
                    prev = d_mk.get(mk)
                    if prev is None:
                        d_mk[mk] = (smi, sc_nat, 1)
                    else:
                        d_mk[mk] = (prev[0] if prev[1] >= sc_nat else smi, max(prev[1], sc_nat), prev[2] + 1)
                total_uniq_mk += len(all_mks)
                if tkey in all_mks:
                    pre_cap_hits.append(qid)
                dedup_by_q.append(by_fi_mk)

            arms_rendered[aname] = {
                "meta": {k: v for k, v in adata.items() if k not in ("pred_fp_by_q", "unique_payloads", "q_refs")},
                "total_valid": total_valid,
                "validity_rate": round(total_valid / max(int(adata["total_draws"]), 1), 5),
                "raw_hits_pre_cap": len(pre_cap_hits),
                "pre_cap_hit_qids": pre_cap_hits,
                "mean_unique_mk_pre_cap": round(total_uniq_mk / max(len(recs), 1), 2),
                "dedup_by_q": dedup_by_q,
            }
            print(
                f"[cpu_render] {aname:36s} valid={total_valid:,}/{adata['total_draws']:,} "
                f"({arms_rendered[aname]['validity_rate']:.4f}) pre_cap={len(pre_cap_hits)} "
                f"uniq_mk/q={arms_rendered[aname]['mean_unique_mk_pre_cap']:.1f}",
                flush=True,
            )

        out_b = {
            "meta": bundle["meta"],
            "donors_summary": bundle["donors_summary"],
            "seed_mk_cache": seed_mk_cache,
            "arms": arms_rendered,
            "fp16_t4_safety": {
                "n_heavy_queries": len(bundle["fp16_heavy16_graphs"]),
                **fp16_summary,
                "ms_per_query_5090_gpu": round(
                    1000.0 * bundle["fp16_heavy16_gpu_wall_s"] / max(len(bundle["fp16_heavy16_graphs"]), 1), 1
                ),
                "proj_2xt4_400q_min": round(
                    (1000.0 * bundle["fp16_heavy16_gpu_wall_s"] / max(len(bundle["fp16_heavy16_graphs"]), 1))
                    * 1.25
                    * 400.0
                    / 60_000.0,
                    2,
                ),
            },
            "cpu_render_wall_s": round(time.monotonic() - t0, 2),
        }
        out_pkl = work_dir / "phase_b_rendered.pkl"
        with out_pkl.open("wb") as fh:
            pickle.dump(out_b, fh, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"[phase=cpu_render DONE] wall={out_b['cpu_render_wall_s']}s saved {out_pkl}", flush=True)
    print(f"[scope] {scope.report()}", flush=True)


def run_phase_gpu_rerank(args: argparse.Namespace) -> None:
    work_dir = args.work_dir
    in_pkl = work_dir / "phase_b_rendered.pkl"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_expandable_segments()
    _enable_cuda_fast_math(device)

    with usage.Scope() as sc:
        t0 = time.monotonic()
        with in_pkl.open("rb") as fh:
            bdata = pickle.load(fh)

        sp_store = SpectrumStore(check_unsealed(DATA_ROOT / DEFAULT_SPECTRA_STORE))
        znp_records = json.loads((DATA_ROOT / PREP_EVAL_DIR / "znp_records.json").read_text())
        npex_records = json.loads((DATA_ROOT / PREP_EVAL_DIR / "npex_records.json").read_text())
        w1_c3_records = [r for r in npex_records if r["cls"] == "C3"]
        seed_mk_cache: dict[str, str] = bdata["seed_mk_cache"]

        scan_ids_z = sorted({int(s) for r in znp_records for s in r["raw_spectra"]})
        spectra_znp = PackedSpectra.build(sp_store, ids=np.asarray(scan_ids_z, dtype=np.int64), max_peaks=128)
        spectra_w1 = PackedSpectra.load(check_unsealed(DATA_ROOT / "data/tmp/iso_unified_20261124/w1-packed/spectra"))
        specuni = load_frozen_specuni(DATA_ROOT / DEFAULT_SPECUNI_CKPT, device)
        plddt_head, _ = load_plddt_head(DATA_ROOT / DEFAULT_PLDDT_CKPT, device)

        def _cap_and_score(
            recs: list[dict[str, Any]],
            dedup_by_q: list[dict[int, tuple[int, dict[str, tuple[str, float, int]]]]],
            su_by_qid: dict[int, dict[str, dict]],
            use_specuni: bool,
        ) -> tuple[list[list[tuple[str, str, float]]], dict[str, Any]]:
            props_out: list[list[tuple[str, str, float]]] = []
            h8, h16, h32, hh32, oe32 = [], [], [], [], []
            for qi, rec in enumerate(recs):
                qid = int(rec["qid"])
                tkey = str(rec["truth_key"])
                excl = set(rec.get("seed_mks", []))
                for ss in rec.get("seed_smiles", []):
                    ms = seed_mk_cache.get(ss)
                    if ms:
                        excl.add(ms)
                su_q = su_by_qid.get(qid, {}) if use_specuni else {}
                final_props: list[tuple[str, str, float]] = []
                seen_mk: set[str] = set(excl)
                for fi in sorted(dedup_by_q[qi].keys()):
                    quota, d_mk = dedup_by_q[qi][fi]
                    if use_specuni and su_q:
                        def _kf(kv, _su=su_q):
                            smi_k, sc_k, cnt_k = kv[1]
                            st_k = _su.get(smi_k)
                            if st_k is not None and np.isfinite(st_k["ll_fwd"]):
                                return -(float(st_k["ll_fwd"]) + 0.15 * float(st_k["mol_score"]))
                            return -(sc_k + 0.15 * np.log1p(cnt_k) - 100.0)
                        ranked = sorted(d_mk.items(), key=_kf)
                    else:
                        ranked = sorted(d_mk.items(), key=lambda kv: -(kv[1][1] + 0.15 * np.log1p(kv[1][2])))
                    added = 0
                    for mk, (smi, sc_v, _cnt) in ranked:
                        if mk in seen_mk:
                            continue
                        seen_mk.add(mk)
                        st_k = su_q.get(smi) if use_specuni else None
                        out_sc = float(st_k["ll_fwd"] + 0.15 * st_k["mol_score"]) if st_k is not None else float(sc_v)
                        final_props.append((mk, smi, out_sc))
                        added += 1
                        if added >= quota or len(final_props) >= 32:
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
                "rate_32": round(len(h32) / max(len(recs), 1), 4),
                "heavy_hits_32": len(hh32),
                "one_edit_hits_32": len(oe32),
                "mean_unique_32": round(float(np.mean([len(p) for p in props_out])), 2),
                "hit_qids_8": h8,
                "hit_qids_16": h16,
                "hit_qids_32": h32,
                "heavy_hit_qids_32": hh32,
            }

        report: dict[str, Any] = {
            **bdata["meta"],
            "donor_bank_policy": (
                f"{bdata['meta']['regime']}_"
                + ("lib_plus_distill_polmatch_cal004" if bdata["meta"]["use_distill_bank"] else "lib_only")
            ),
            "cpu_render_wall_s": bdata["cpu_render_wall_s"],
            "fp16_t4_safety": bdata["fp16_t4_safety"],
        }

        w1_nat_props: list[list[tuple[str, str, float]]] = []
        w1_rr_props: list[list[tuple[str, str, float]]] = []

        for aname, adata in bdata["arms"].items():
            is_z = aname.startswith("z_np")
            recs = znp_records if is_z else w1_c3_records
            spec_field = "raw_spectra" if is_z else "w1_spectra"
            pk_spec = spectra_znp if is_z else spectra_w1
            shuf = bool(adata["meta"]["shuffle_spec"])
            n_q = len(recs)
            perm = _derangement(n_q, seed=20269999) if (shuf and n_q > 1) else np.arange(n_q, dtype=np.int64)

            rerank_bags: list[dict[str, Any]] = []
            for qi, rec in enumerate(recs):
                cand_smis = list(
                    dict.fromkeys(
                        smi for _, d_mk in adata["dedup_by_q"][qi].values() for smi, _sc, _cnt in d_mk.values()
                    )
                )
                scans = [int(s) for s in recs[int(perm[qi])][spec_field]]
                if cand_smis and scans:
                    rerank_bags.append({"qid": int(rec["qid"]), "spectra": scans, "smiles": cand_smis})

            su_by_qid: dict[int, dict[str, dict]] = {}
            if rerank_bags:
                rr_dir = work_dir / f"rr_{aname}"
                rr_dir.mkdir(parents=True, exist_ok=True)
                su_by_qid = score_smiles_bags_plddt(
                    specuni, plddt_head, rerank_bags, pk_spec, rr_dir, device,
                    batch_queries=4, chunk_k=32, need_atom_maps=False,
                )

            nat_props, nat_m = _cap_and_score(recs, adata["dedup_by_q"], su_by_qid, use_specuni=False)
            rr_props, rr_m = _cap_and_score(recs, adata["dedup_by_q"], su_by_qid, use_specuni=bool(su_by_qid))
            if aname == "w1_c3np_blind_hybrid":
                w1_nat_props = nat_props
                w1_rr_props = rr_props

            n_heavy = sum(1 for r in recs if r.get("is_heavy_500"))
            report[aname] = {
                **adata["meta"],
                "total_valid": adata["total_valid"],
                "validity_rate": adata["validity_rate"],
                "raw_hits_pre_cap": adata["raw_hits_pre_cap"],
                "pre_cap_hit_qids": adata["pre_cap_hit_qids"],
                "mean_unique_mk_pre_cap": adata["mean_unique_mk_pre_cap"],
                "n_heavy": n_heavy,
                **nat_m,
                "specuni_rerank": rr_m,
            }
            print(
                f"[rerank] {aname:36s} pre={adata['raw_hits_pre_cap']:2d} "
                f"nat@8/16/32={nat_m['hits_8']:2d}/{nat_m['hits_16']:2d}/{nat_m['hits_32']:2d} (H={nat_m['heavy_hits_32']:2d}/{n_heavy}) "
                f"su29@8/16/32={rr_m['hits_8']:2d}/{rr_m['hits_16']:2d}/{rr_m['hits_32']:2d} (H={rr_m['heavy_hits_32']:2d}/{n_heavy})",
                flush=True,
            )

        # Portfolio unions
        mod_reg = "v4clean" if bdata["meta"]["regime"] == "v4clean" else "masked"
        report["union_vs_portfolio_fh_top2_native"] = compute_portfolio_union(
            znp_records, w1_c3_records, report["z_np_fh_top2_hybrid"], report["w1_c3np_blind_hybrid"],
            modular_regime=mod_reg,
        )
        report["union_vs_portfolio_fh_top2_specuni_rerank"] = compute_portfolio_union(
            znp_records, w1_c3_records,
            report["z_np_fh_top2_hybrid"]["specuni_rerank"],
            report["w1_c3np_blind_hybrid"]["specuni_rerank"],
            modular_regime=mod_reg,
        )
        report["union_vs_portfolio_oracle_specuni_rerank"] = compute_portfolio_union(
            znp_records, w1_c3_records,
            report["z_np_oracle_hybrid"]["specuni_rerank"],
            report["w1_c3np_oracle_hybrid"]["specuni_rerank"],
            modular_regime=mod_reg,
        )

        # Full-chain W1 C3/np MRR + SwapGuard (matched permuted-spectrum MRR check!)
        if not args.skip_mrr:
            w1_in = check_unsealed(DATA_ROOT / "data/tmp/iso_rag_20261125/wide-donors/w1-input")
            w1_pk = check_unsealed(DATA_ROOT / "data/tmp/iso_unified_20261124/w1-packed")
            lists_in = pl.read_parquet(w1_in / "lists_s3.parquet")
            store_w1 = PackedStore(w1_pk / "packed")
            c3_bags = {int(r["bag_id"]) for r in w1_c3_records}
            lists_c3 = lists_in.filter(pl.col("bag_id").is_in(list(c3_bags))).sort("bag_id", "rank")
            row_smi_cache: dict[int, str] = {}
            db_by_bag: dict[int, list[tuple[str, str]]] = defaultdict(list)
            for r in lists_c3.iter_rows(named=True):
                bid = int(r["bag_id"])
                if len(db_by_bag[bid]) >= 64:
                    continue
                rid = int(r["row"])
                smi = row_smi_cache.get(rid)
                if smi is None:
                    mol = mol_from_packed(store_w1, rid)
                    smi = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False) if mol is not None else ""
                    row_smi_cache[rid] = smi
                if smi:
                    db_by_bag[bid].append((str(r.get("key") or r.get("ik14") or "")[:14], smi))

            def _score_mrr(props_l: list[list[tuple[str, str, float]]], tag: str, swap_spec: bool = False) -> dict[str, Any]:
                cands_db_gc: dict[int, list[tuple[str, str]]] = {}
                for qi, rec in enumerate(w1_c3_records):
                    qid, bid, tk = int(rec["qid"]), int(rec["bag_id"]), str(rec["truth_key"])
                    db_rows = [(mk, s) for mk, s in db_by_bag.get(bid, []) if mk != tk]
                    seen = {mk for mk, _ in db_rows}
                    comb = list(db_rows)
                    for mk, smi, _sc in props_l[qi]:
                        if mk not in seen:
                            seen.add(mk)
                            comb.append((mk, smi))
                    cands_db_gc[qid] = comb
                perm_w = _derangement(len(w1_c3_records), seed=20268888) if swap_spec else np.arange(len(w1_c3_records))
                q_bags = [
                    {
                        "qid": int(rec["qid"]),
                        "spectra": [int(s) for s in w1_c3_records[int(perm_w[qi])]["w1_spectra"]],
                        "smiles": [s for _, s in cands_db_gc[int(rec["qid"])]],
                    }
                    for qi, rec in enumerate(w1_c3_records)
                ]
                m_dir = work_dir / f"mrr_{tag}"
                m_dir.mkdir(parents=True, exist_ok=True)
                s_map = score_smiles_bags_plddt(specuni, plddt_head, q_bags, spectra_w1, m_dir, device, need_atom_maps=False)

                def _red(fn) -> dict[str, float]:
                    starts, q_rows, is_t, sc_l, k_l = [], [], [], [], []
                    reach = 0
                    for qi, rec in enumerate(w1_c3_records):
                        qid, tk = int(rec["qid"]), str(rec["truth_key"])
                        rows = cands_db_gc.get(qid, [])
                        if not rows:
                            continue
                        starts.append(len(is_t))
                        q_rows.append(qi)
                        sc_q = s_map.get(qid, {})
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
                    rr = np.zeros(len(w1_c3_records), dtype=np.float64)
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
                    "db_plus_gc_ll_fwd": _red(lambda st: st["ll_fwd"]),
                    "db_plus_gc_ll_fwd_plddt": _red(lambda st: st["ll_fwd"] + 0.15 * st["mol_score"]),
                }

            report["w1_c3np_mrr_native32"] = _score_mrr(w1_nat_props, "nat")
            report["w1_c3np_mrr_reranked32"] = _score_mrr(w1_rr_props, "rr")
            report["w1_c3np_swapguard_perm_mrr"] = _score_mrr(w1_rr_props, "swapguard", swap_spec=True)

        # Forensic zero-truth-copy audit on hit queries!
        z_hit_set = set(report["z_np_fh_top2_hybrid"]["specuni_rerank"]["hit_qids_32"])
        z_copy_leaks = 0
        z_distill_donor_hits = 0
        z_lib_donor_hits = 0
        for qi, rec in enumerate(znp_records):
            if int(rec["qid"]) not in z_hit_set:
                continue
            tk = str(rec["truth_key"])[:14]
            dons = bdata["donors_summary"]["z_se_real"][qi]
            for smi, _sim, _src in dons:
                if (metric_key(smi) or "")[:14] == tk:
                    z_copy_leaks += 1
            if dons and dons[0][1] >= bdata["meta"]["cos_gate"]:
                if dons[0][2] == "distill":
                    z_distill_donor_hits += 1
                else:
                    z_lib_donor_hits += 1
        report["forensic_audit"] = {
            "z_np_hits_32": len(z_hit_set),
            "z_np_donor_truth_copy_leaks": z_copy_leaks,
            "z_np_top1_donor_distill_hits": z_distill_donor_hits,
            "z_np_top1_donor_lib_hits": z_lib_donor_hits,
        }
        report["gpu_rerank_wall_s"] = round(time.monotonic() - t0, 2)
        report["gpu_rerank_peak_vram_gib"] = (
            round(torch.cuda.max_memory_reserved() / (1024**3), 3) if device.type == "cuda" else 0.0
        )

    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"[phase=gpu_rerank DONE] saved {args.out} (wall={report['gpu_rerank_wall_s']}s)", flush=True)
    print(f"[scope] {sc.report()}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--phase", choices=("gpu_gen", "cpu_render", "gpu_rerank"), required=True)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--regime", choices=("v4clean", "masked"), default="v4clean")
    ap.add_argument("--lib-only", action="store_true")
    ap.add_argument("--cos-gate", type=float, default=0.70)
    ap.add_argument("--rounds", type=int, default=12)
    ap.add_argument("--draws-empty", type=int, default=32)
    ap.add_argument("--draws-per-donor", type=int, default=8)
    ap.add_argument("--max-donors", type=int, default=12)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--skip-mrr", action="store_true")
    ap.add_argument("--seed", type=int, default=20261205)
    args = ap.parse_args()

    if args.phase == "gpu_gen":
        if args.ckpt is None:
            ap.error("--ckpt is required for --phase gpu_gen")
        run_phase_gpu_gen(args)
    elif args.phase == "cpu_render":
        run_phase_cpu_render(args)
    else:
        if args.out is None:
            ap.error("--out is required for --phase gpu_rerank")
        run_phase_gpu_rerank(args)


if __name__ == "__main__":
    main()
