"""Brutally Honest Blind + Oracle Benchmark for `GraphCompletionDecoder` (`BondFrontierState`).

Evaluates on the exact matched Track H / IsoRefine v2 panels:
  1. `z_np` (`204q`, including `96q` heavy `>= 500 Da` and `28q` 1-edit),
  2. `W1 C3/np` (`97q`, including `15q` heavy `>= 500 Da` and `96q` zero-tautomer).

Measures:
  - BOTH **predicted-formula (strictly blind `FH Top-2` split + DB Top-1)** AND **oracle-formula** arms,
  - BOTH **empty-start de-novo** AND **hybrid partial-donor + empty-start completion**,
  - Exact formula-valid connected RDKit sanitization rate (target `>= 99%` / `100%`),
  - Strict canonical `metric_key` deduplication BEFORE capping at `@8`/`@16`/`@32` (logging BOTH
    pre-cap raw hits across all attempted draws AND post-cap `@8/@16/@32` hits!),
  - Matched-formula, shared-RNG-seed foreign-spectrum control on BOTH `z_np` and `W1 C3/np`,
  - BOTH ONE shared canonical `@32` union (`GC@16 U v2@16` and `GC@8 U Mod@8 U v2@16`) AND separate-cap
    union vs the 3-way portfolio (`IsoRefine v2 + Modular NP v2 + SpecGen v4`: `16/204` `z_np`, `2/96` heavy),
  - Full-chain `W1 C3/np` (`97q`) MRR (`casmi.metric.grouped_rr`, 1 rival per `metric_key`) when injected
    into blind Top-64 DB candidates (`lists_s3.parquet`) and scored by frozen `SpecUni v29`,
  - Pure FP16 (`torch.float16`) 0-NaN safety and `2xT4` latency projection.

ZERO NIST, ZERO third-party pretrained weights, ZERO `pc_sids`, ZERO sealed `H2` access.
"""

from __future__ import annotations

import argparse
import copy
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
from rdkit.Chem.Scaffolds import MurckoScaffold

ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = ROOT if (ROOT / "data/library_open_v2").exists() else ROOT.parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from casmi import usage  # noqa: E402
from casmi.absent.error_map_edit import DEFAULT_SPECTRA_STORE  # noqa: E402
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
from casmi.metric import grouped_rr  # noqa: E402
from casmi.plddt.mcs_data import mol_from_packed  # noqa: E402
from casmi.plddt.search import load_plddt_head, score_smiles_bags_plddt  # noqa: E402
from casmi.plddt.train import DEFAULT_SPECUNI_CKPT, load_frozen_specuni  # noqa: E402
from casmi.spectra import SpectrumStore  # noqa: E402
from casmi.specuni.train import _enable_cuda_fast_math  # noqa: E402
from casmi.specworld.bond_frontier import BondFrontierState, kekulize_drawn_bonds  # noqa: E402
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


def _mol_kekule_arrays(smi: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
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
    return elems, kek, charges, np.array([int(a.IsInRing()) for a in mol.GetAtoms()], dtype=np.int8)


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


def build_partial_donors_for_query(
    seed_smiles: list[str],
    target_formula: str,
    atom_scores: list[np.ndarray] | None = None,
    *,
    max_donors: int = 8,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Extract diverse feasible partial donor subgraphs from blind DB seeds."""
    donors: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    seen_sig: set[bytes] = set()

    def _try_add(sub: tuple[np.ndarray, np.ndarray, np.ndarray] | None) -> None:
        if sub is None or len(donors) >= max_donors:
            return
        de, db, dq = sub
        sig = de.tobytes() + db.tobytes()
        if sig in seen_sig:
            return
        if BondFrontierState.can_seed(target_formula, de, db, dq):
            seen_sig.add(sig)
            donors.append(sub)

    for si, smi in enumerate(seed_smiles[:4]):
        arr = _mol_kekule_arrays(smi)
        if arr is None:
            continue
        elems, kek, charges, in_ring = arr
        n = len(elems)
        if n < 4:
            continue

        sc = atom_scores[si] if (atom_scores is not None and si < len(atom_scores) and len(atom_scores[si]) == n) else None
        if sc is not None:
            rank = np.argsort(-sc)
            for frac in (0.93, 0.84, 0.68, 0.50):
                k = max(3, min(n - 1, int(round(n * frac))))
                _try_add(_extract_connected_subgraph(elems, kek, charges, rank[:k].tolist()))

        deg = (kek > 0).sum(axis=1)
        leaves = [i for i in range(n) if deg[i] == 1 and in_ring[i] == 0]
        if leaves:
            leaves.sort(key=lambda i: (-(int(elems[i]) != 6), -i))
            for drop_k in (1, 2):
                if len(leaves) >= drop_k:
                    drop_set = set(leaves[:drop_k])
                    keep = [i for i in range(n) if i not in drop_set]
                    _try_add(_extract_connected_subgraph(elems, kek, charges, keep))
            b_drop = {leaves[0]}
            cur = leaves[0]
            for _ in range(3):
                nbs = [int(v) for v in np.flatnonzero(kek[cur]) if int(v) not in b_drop and in_ring[v] == 0 and deg[v] <= 2]
                if not nbs:
                    break
                cur = nbs[0]
                b_drop.add(cur)
            if len(b_drop) >= 2 and n - len(b_drop) >= 3:
                _try_add(_extract_connected_subgraph(elems, kek, charges, [i for i in range(n) if i not in b_drop]))

        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            scaf = MurckoScaffold.GetScaffoldForMol(mol)
            if scaf is not None and 3 <= scaf.GetNumAtoms() < n:
                m_idx = mol.GetSubstructMatch(scaf)
                if m_idx:
                    _try_add(_extract_connected_subgraph(elems, kek, charges, list(m_idx)))
        start = int(np.argmax(deg + 2 * in_ring))
        for frac in (0.85, 0.62):
            target_k = max(3, min(n - 1, int(round(n * frac))))
            vis = [start]
            seen = {start}
            head = 0
            while head < len(vis) and len(vis) < target_k:
                u = vis[head]
                head += 1
                nbs = np.flatnonzero(kek[u]).tolist()
                nbs.sort(key=lambda v: -(int(in_ring[v]) * 10 + int(deg[v])))
                for v in nbs:
                    if v not in seen:
                        seen.add(v)
                        vis.append(v)
                        if len(vis) >= target_k:
                            break
            _try_add(_extract_connected_subgraph(elems, kek, charges, vis))

        if len(donors) >= max_donors:
            break
    return donors


def _mkey_chunk(smis: list[str]) -> list[tuple[str, str]]:
    RDLogger.DisableLog("rdApp.*")
    return [(s, metric_key(s) or "") for s in smis]


def _resolve_mkeys_cached(
    smis: list[str],
    local_cache: dict[str, str],
    mk_store: MetricKeys | None,
    workers: int = 4,
) -> dict[str, str]:
    """Resolve canonical tautomer `metric_key` for every unique SMILES using persistent cache + 4 workers."""
    missing = sorted({s for s in smis if s and s not in local_cache})
    if missing and mk_store is not None:
        try:
            held_map = mk_store.held(pl.Series("smiles", missing))
            still: list[str] = []
            for s in missing:
                v = held_map.get(s) if isinstance(held_map, dict) else None
                if v:
                    local_cache[s] = v.decode("ascii") if isinstance(v, (bytes, bytearray)) else str(v)
                else:
                    still.append(s)
            missing = still
        except Exception:
            pass
    if missing:
        chunks = [missing[i : i + 64] for i in range(0, len(missing), 64)]
        ctx = mp.get_context("forkserver")
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
            for res in ex.map(_mkey_chunk, chunks):
                for s, mk in res:
                    local_cache[s] = mk
    return local_cache


def _load_fh_top2_map(panel: str) -> dict[int, list[tuple[str, float]]]:
    """Load strictly blind `FormulaHead ±20ppm` Top-2 `(formula, prob)` per `qid`."""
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
def evaluate_panel(
    model: GraphCompletionDecoder,
    records: list[dict[str, Any]],
    sp_store: SpectrumStore,
    adduct_lut: np.ndarray,
    pol_lut: np.ndarray,
    spec_field: str,
    device: torch.device,
    mkey_cache: dict[str, str],
    mk_store: MetricKeys | None,
    *,
    formula_field: str = "blind_formula",
    fh_top2_map: dict[int, list[tuple[str, float]]] | None = None,
    mode: str = "hybrid",   # "empty" | "partial" | "hybrid"
    draws_empty: int = 32,
    draws_per_donor: int = 8,
    max_donors: int = 6,
    rounds: int = 10,
    shuffle_spec: bool = False,
    atom_scores_by_q: list[list[np.ndarray]] | None = None,
    seed: int = 20261204,
) -> tuple[dict[str, Any], list[list[tuple[str, str, float]]]]:
    """Run GraphCompletionDecoder on a panel with strict canonical `metric_key` dedupe BEFORE capping."""
    t0 = time.monotonic()
    n_q = len(records)

    packed_specs = [
        _load_query_scans(sp_store, adduct_lut, pol_lut, [int(s) for s in r[spec_field]])
        for r in records
    ]
    if shuffle_spec and n_q > 1:
        # Matched-formula, shared-RNG-seed foreign-spectrum control: swap ONLY the spectrum!
        perm = _derangement(n_q, seed=20269999)
        packed_specs = [packed_specs[int(p)] for p in perm]

    # Phase 1: Generate all raw draws on GPU across the entire panel
    raw_by_q: list[list[tuple[int, int, str, float]]] = []  # per q: list of (f_idx, quota, smi, score)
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

        q_raw: list[tuple[int, int, str, float]] = []
        for fi, ((form, _fprob), quota) in enumerate(zip(f_menu, quotas, strict=True)):
            fvec, pmass = _formula_vec_and_mass(form)
            scale = quota / 32.0
            n_d_max = max(2, int(round(max_donors * scale))) if len(f_menu) > 1 else max_donors
            n_emp_q = max(8, int(round((draws_empty if mode == "empty" else max(16, draws_empty // 2)) * scale)))

            jobs: list[tuple[tuple[np.ndarray, np.ndarray, np.ndarray] | None, int]] = []
            if mode in ("partial", "hybrid"):
                a_sc = atom_scores_by_q[qi] if atom_scores_by_q is not None else None
                donors = build_partial_donors_for_query(
                    rec.get("seed_smiles", []), form, atom_scores=a_sc, max_donors=n_d_max
                )
                for d_sub in donors:
                    jobs.append((d_sub, draws_per_donor))
            if mode == "empty" or (mode == "hybrid") or not jobs:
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
                        temperatures=(0.20, 0.40, 0.65, 0.95),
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

    # Phase 2: Resolve canonical tautomer `metric_key` for ALL unique generated SMILES in parallel BEFORE capping!
    _resolve_mkeys_cached(all_gen_smis, mkey_cache, mk_store, workers=4)

    proposals_per_q: list[list[tuple[str, str, float]]] = []
    pre_cap_hit_qids: list[int] = []
    hit8_qids: list[int] = []
    hit16_qids: list[int] = []
    hit32_qids: list[int] = []
    heavy_hit32_qids: list[int] = []
    one_edit_hit32_qids: list[int] = []
    total_unique_mk_pre_cap = 0

    for qi, rec in enumerate(records):
        qid = int(rec["qid"])
        tkey = str(rec["truth_key"])
        excl_keys = set(rec.get("seed_mks", []))
        # Also resolve canonical metric_keys of input seed_smiles so tautomer seed repeats are excluded!
        for s_seed in rec.get("seed_smiles", []):
            mk_s = mkey_cache.get(s_seed)
            if mk_s:
                excl_keys.add(mk_s)

        # Group by formula slot, deduplicating strictly by canonical `metric_key` BEFORE capping!
        by_fi_mk: dict[int, tuple[int, dict[str, tuple[str, float, int]]]] = {}
        all_mks_pre_cap: set[str] = set()
        for fi, quota, smi, sc in raw_by_q[qi]:
            mk = mkey_cache.get(smi, "")
            if not mk or mk in excl_keys:
                continue
            all_mks_pre_cap.add(mk)
            if fi not in by_fi_mk:
                by_fi_mk[fi] = (quota, {})
            d_mk = by_fi_mk[fi][1]
            prev = d_mk.get(mk)
            if prev is None:
                d_mk[mk] = (smi, sc, 1)
            else:
                d_mk[mk] = (prev[0] if prev[1] >= sc else smi, max(prev[1], sc), prev[2] + 1)

        total_unique_mk_pre_cap += len(all_mks_pre_cap)
        if tkey in all_mks_pre_cap:
            pre_cap_hit_qids.append(qid)

        final_props: list[tuple[str, str, float]] = []
        seen_mk: set[str] = set(excl_keys)
        for fi in sorted(by_fi_mk.keys()):
            quota, d_mk = by_fi_mk[fi]
            ranked = sorted(d_mk.items(), key=lambda kv: -(kv[1][1] + 0.15 * np.log1p(kv[1][2])))
            added_f = 0
            for mk, (smi, sc, _cnt) in ranked:
                if mk in seen_mk:
                    continue
                seen_mk.add(mk)
                final_props.append((mk, smi, float(sc)))
                added_f += 1
                if added_f >= quota or len(final_props) >= 32:
                    break
        final_props = final_props[:32]
        proposals_per_q.append(final_props)

        mks_8 = {x[0] for x in final_props[:8]}
        mks_16 = {x[0] for x in final_props[:16]}
        mks_32 = {x[0] for x in final_props[:32]}
        if tkey in mks_8:
            hit8_qids.append(qid)
        if tkey in mks_16:
            hit16_qids.append(qid)
        if tkey in mks_32:
            hit32_qids.append(qid)
            if rec.get("is_heavy_500"):
                heavy_hit32_qids.append(qid)
            if rec.get("is_one_edit_28") or rec.get("is_c3_1edit"):
                one_edit_hit32_qids.append(qid)

    wall_s = time.monotonic() - t0
    n_heavy = sum(1 for r in records if r.get("is_heavy_500"))
    print(
        f"[eval] n={n_q} field={formula_field} fh2={fh_top2_map is not None} mode={mode} shuf={shuffle_spec}: "
        f"valid={total_valid}/{total_draws} ({total_valid / max(total_draws, 1):.4f}) "
        f"pre_cap={len(pre_cap_hit_qids)} hits@8={len(hit8_qids)} hits@16={len(hit16_qids)} "
        f"hits@32={len(hit32_qids)} heavy={len(heavy_hit32_qids)}/{n_heavy} "
        f"gpu={t_gpu_s:.1f}s total={wall_s:.1f}s ({1000.0 * t_gpu_s / max(n_q, 1):.1f} ms/q gpu)",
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
        "hits_8": len(hit8_qids),
        "hits_16": len(hit16_qids),
        "hits_32": len(hit32_qids),
        "rate_32": round(len(hit32_qids) / max(n_q, 1), 4),
        "heavy_hits_32": len(heavy_hit32_qids),
        "n_heavy": n_heavy,
        "one_edit_hits_32": len(one_edit_hit32_qids),
        "mean_unique_mk_pre_cap": round(total_unique_mk_pre_cap / max(n_q, 1), 2),
        "mean_unique_32": round(float(np.mean([len(p) for p in proposals_per_q])), 2),
        "pre_cap_hit_qids": pre_cap_hit_qids,
        "hit_qids_8": hit8_qids,
        "hit_qids_16": hit16_qids,
        "hit_qids_32": hit32_qids,
        "heavy_hit_qids_32": heavy_hit32_qids,
        "gpu_wall_s": round(t_gpu_s, 2),
        "wall_s": round(wall_s, 2),
        "ms_per_query_5090_gpu": round(1000.0 * t_gpu_s / max(n_q, 1), 1),
    }
    return summary, proposals_per_q


@torch.inference_mode()
def score_w1_c3_mrr(
    c3_records: list[dict[str, Any]],
    gc_proposals: list[list[tuple[str, str, float]]],
    device: torch.device,
    work_dir: Path,
) -> dict[str, Any]:
    """Inject GraphCompletionDecoder @32 canonical proposals into blind W1 C3/np Top-64 DB pool & score with SpecUni v29."""
    w1_in = check_unsealed(DATA_ROOT / "data/tmp/iso_rag_20261125/wide-donors/w1-input")
    w1_pk = check_unsealed(DATA_ROOT / "data/tmp/iso_unified_20261124/w1-packed")
    lists_in = pl.read_parquet(w1_in / "lists_s3.parquet")
    store_w1 = PackedStore(w1_pk / "packed")
    spectra_w1 = PackedSpectra.load(w1_pk / "spectra")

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

    specuni = load_frozen_specuni(DATA_ROOT / DEFAULT_SPECUNI_CKPT, device)
    plddt_head, _ = load_plddt_head(DATA_ROOT / DEFAULT_PLDDT_CKPT, device)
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


def compute_portfolio_union(
    znp_records: list[dict[str, Any]],
    w1_c3_records: list[dict[str, Any]],
    gc_z_arm: dict[str, Any],
    gc_w1_arm: dict[str, Any],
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
    m_z_8 = set(mod_rep["masked_z_np_blind"].get("hit_qids_k8", []))
    m_z_32 = set(mod_rep["masked_z_np_blind"]["hit_qids_k32"])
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
    ap.add_argument("--max-donors", type=int, default=8)
    ap.add_argument("--skip-mrr", action="store_true")
    ap.add_argument("--seed", type=int, default=20261204)
    args = ap.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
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
        # Pre-resolve input seed_smiles canonical keys so tautomer seed repeats are strictly excluded
        all_seed_smis = [s for r in (*znp_records, *w1_c3_records) for s in r.get("seed_smiles", [])]
        _resolve_mkeys_cached(all_seed_smis, mkey_cache, mk_store, workers=4)

        report: dict[str, Any] = {
            "ckpt": str(args.ckpt),
            "ckpt_arm": ckpt.get("arm", "unknown"),
            "ckpt_step": int(ckpt.get("step", 0)),
            "rounds": args.rounds,
            "max_donors": args.max_donors,
            "draws_per_donor": args.draws_per_donor,
        }

        # 1. z_np (204q, 96 heavy): blind FH Top-2 split, matched-seed foreign control, empty-only, oracle
        fh_znp = _load_fh_top2_map("z_np")
        z_fh2_hyb, _ = evaluate_panel(
            model, znp_records, sp_store, adduct_lut, pol_lut, "raw_spectra", device, mkey_cache, mk_store,
            formula_field="blind_formula", fh_top2_map=fh_znp, mode="hybrid",
            draws_empty=args.draws_empty, draws_per_donor=args.draws_per_donor,
            max_donors=args.max_donors, rounds=args.rounds, seed=args.seed,
        )
        z_shuf_hyb, _ = evaluate_panel(
            model, znp_records, sp_store, adduct_lut, pol_lut, "raw_spectra", device, mkey_cache, mk_store,
            formula_field="blind_formula", fh_top2_map=fh_znp, mode="hybrid",
            draws_empty=args.draws_empty, draws_per_donor=args.draws_per_donor,
            max_donors=args.max_donors, rounds=args.rounds, shuffle_spec=True, seed=args.seed,  # EXACT same seed!
        )
        z_blind_emp, _ = evaluate_panel(
            model, znp_records, sp_store, adduct_lut, pol_lut, "raw_spectra", device, mkey_cache, mk_store,
            formula_field="blind_formula", fh_top2_map=fh_znp, mode="empty",
            draws_empty=args.draws_empty, rounds=args.rounds, seed=args.seed,
        )
        z_oracle_hyb, _ = evaluate_panel(
            model, znp_records, sp_store, adduct_lut, pol_lut, "raw_spectra", device, mkey_cache, mk_store,
            formula_field="truth_formula", mode="hybrid",
            draws_empty=args.draws_empty, draws_per_donor=args.draws_per_donor,
            max_donors=args.max_donors, rounds=args.rounds, seed=args.seed,
        )

        # 2. W1 C3/np (97q): blind hybrid, matched-seed foreign control, blind empty, oracle hybrid
        w1_blind_hyb, w1_props = evaluate_panel(
            model, w1_c3_records, sp_store, adduct_lut, pol_lut, "w1_spectra", device, mkey_cache, mk_store,
            formula_field="blind_formula", mode="hybrid",
            draws_empty=args.draws_empty, draws_per_donor=args.draws_per_donor,
            max_donors=args.max_donors, rounds=args.rounds, seed=args.seed + 101,
        )
        w1_shuf_hyb, _ = evaluate_panel(
            model, w1_c3_records, sp_store, adduct_lut, pol_lut, "w1_spectra", device, mkey_cache, mk_store,
            formula_field="blind_formula", mode="hybrid",
            draws_empty=args.draws_empty, draws_per_donor=args.draws_per_donor,
            max_donors=args.max_donors, rounds=args.rounds, shuffle_spec=True, seed=args.seed + 101,  # EXACT same seed!
        )
        w1_blind_emp, _ = evaluate_panel(
            model, w1_c3_records, sp_store, adduct_lut, pol_lut, "w1_spectra", device, mkey_cache, mk_store,
            formula_field="blind_formula", mode="empty",
            draws_empty=args.draws_empty, rounds=args.rounds, seed=args.seed + 101,
        )
        w1_emp_shuf, _ = evaluate_panel(
            model, w1_c3_records, sp_store, adduct_lut, pol_lut, "w1_spectra", device, mkey_cache, mk_store,
            formula_field="blind_formula", mode="empty",
            draws_empty=args.draws_empty, rounds=args.rounds, shuffle_spec=True, seed=args.seed + 101,
        )
        w1_oracle_hyb, _ = evaluate_panel(
            model, w1_c3_records, sp_store, adduct_lut, pol_lut, "w1_spectra", device, mkey_cache, mk_store,
            formula_field="truth_formula", mode="hybrid",
            draws_empty=args.draws_empty, draws_per_donor=args.draws_per_donor,
            max_donors=args.max_donors, rounds=args.rounds, seed=args.seed + 101,
        )

        report["z_np_fh_top2_hybrid"] = z_fh2_hyb
        report["z_np_fh_top2_foreign_control"] = z_shuf_hyb
        report["z_np_fh_top2_empty"] = z_blind_emp
        report["z_np_oracle_hybrid"] = z_oracle_hyb
        report["w1_c3np_blind_hybrid"] = w1_blind_hyb
        report["w1_c3np_blind_foreign_control"] = w1_shuf_hyb
        report["w1_c3np_blind_empty"] = w1_blind_emp
        report["w1_c3np_blind_empty_foreign_control"] = w1_emp_shuf
        report["w1_c3np_oracle_hybrid"] = w1_oracle_hyb
        report["union_vs_portfolio_fh_top2"] = compute_portfolio_union(
            znp_records, w1_c3_records, z_fh2_hyb, w1_blind_hyb
        )
        report["union_vs_portfolio_oracle"] = compute_portfolio_union(
            znp_records, w1_c3_records, z_oracle_hyb, w1_oracle_hyb
        )

        # 3. Pure FP16 T4 safety check on 16 heavy z_np queries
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

        # 4. Full-chain W1 C3/np MRR with SpecUni v29 + Atom-pLDDT reranking
        if not args.skip_mrr:
            report["w1_c3np_mrr"] = score_w1_c3_mrr(
                w1_c3_records, w1_props, device, args.out.parent / f"mrr_pack_{args.out.stem}"
            )

        peak_vram = torch.cuda.max_memory_reserved() / (1024**3) if device.type == "cuda" else 0.0
        report["peak_vram_reserved_gib"] = round(peak_vram, 3)

    args.out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)
    print(f"[scope] {sc.report()}", flush=True)


if __name__ == "__main__":
    main()
