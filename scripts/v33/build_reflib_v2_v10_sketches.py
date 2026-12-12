#!/usr/bin/env python3
"""Build persistent once-ever `reflib_v2` per-peak 32-dim `(frag_sketch_32, comp_sketch_32)` store.

Default mode: ``--mode q_unif`` (Track 245 winner: 0.6816 AUC vs 0.6781 Forward-v8 posterior,
100% fold-invariant, ZERO GPU, `< 15 min` on 8 CPU cores via `nogil=True` Numba kernels).
Optional mode: ``--mode v10_post`` (GPU Forward-v10 posterior — single ckpt, 2-fold mean, or 2-fold OOF).

Writes compact, memory-mappable `.npy` arrays directly via `open_memmap` (bounded `< 2 GiB` RSS):
  - `spec_off.npy (N_spec+1,) int64`
  - `peak_mz.npy (N_peaks,) float32`
  - `peak_in.npy (N_peaks,) float16`
  - `frag_sketch_32.npy (N_peaks, 32) float16`
  - `comp_sketch_32.npy (N_peaks, 32) float16`
  - `peak_matched.npy (N_peaks,) uint8`
  - `peak_entropy.npy (N_peaks,) float16`
  - `meta.json`

Both `q_unif` and `v10_post` share the EXACT bit-for-bit identical 32-dim basis-invariant feature space
(`r1+r2` WL CountSketch `[0..15]` + substructure provenance `[16..23]` + scale-free elemental `[24..31]`)
as candidate `cand_sketch` in `scripts/v33/score_and_pack_v33_bilateral.py`.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import multiprocessing as mp
import os
import resource
import sys
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch

_WT_ROOT = Path(__file__).resolve().parents[2]
_DATA_ROOT = _WT_ROOT if (_WT_ROOT / "data/db").is_dir() else _WT_ROOT.parents[1]
for _p in (str(_WT_ROOT / "src"), str(_WT_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from casmi import compile_cache  # noqa: E402
from casmi.chem import adduct_carrier, parse_adduct  # noqa: E402
from casmi.cuda_graph import use_expandable_segments  # noqa: E402
from casmi.forward.data import (  # noqa: E402
    I_C,
    I_H,
    I_N,
    I_O,
    LANE64_DC,
    LANE64_DH_LOSS,
    LANE64_DN,
    LANE64_DO,
    LANE64_NL_MASS_DELTA,
    item_table,
    item_table_v10,
)
from casmi.forward.serve_scorer import (  # noqa: E402
    ServeScanRecord,
    load_native_forward_v5,
    normalize_adduct_alias,
)
from casmi.molstore import Heavy3CutMolStore, MolStore, mol_cache  # noqa: E402
from casmi.oof_folds import oof_folds_for_skel_and_ik14, resolve_ik14_to_skel  # noqa: E402
from casmi.structure import featurise  # noqa: E402
from casmi.v33.forward_scoring import (  # noqa: E402
    SKETCH_FULL_DIM,
    compute_mol_atom_sketch_basis_numba,
    compute_peak_q_unif_sketches_numba,
    normalize_subset_sketch_np,
    route_fold_to_group,
    score_bags_v33_single_pass,
    verify_oof_ckpt_excluded_folds,
)

DATA = _DATA_ROOT / "data"
DEFAULT_REFLIB_V2 = DATA / "reflib_v2"
DEFAULT_OUT_DIR = DATA / "cache/reflib_v2_v10_sketches"


def _peak_rss_mb() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def _infer_lib_domain(lib_name: str) -> str:
    s = str(lib_name or "").strip().lower()
    if "enveda" in s or "tims" in s:
        return "timstof"
    if "riken" in s or "msdial" in s or "qtof" in s:
        return "qtof"
    return "orbitrap"


def _build_formula_csr(frag_formula: np.ndarray, u_cnt: int) -> tuple[np.ndarray, np.ndarray]:
    valid = (frag_formula >= 0) & (frag_formula < u_cnt)
    f_idx = np.flatnonzero(valid).astype(np.int32)
    u_val = frag_formula[f_idx]
    order = np.argsort(u_val, kind="mergesort")
    u_sorted = u_val[order]
    f_sorted = f_idx[order]
    off = np.searchsorted(u_sorted, np.arange(u_cnt + 1)).astype(np.int32)
    return off, f_sorted


def _select_top_peaks_sorted(
    mz_raw: np.ndarray,
    in_raw: np.ndarray,
    max_peaks: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Keep top `max_peaks` finite positive-intensity peaks sorted by ascending m/z, max-normalized intensity."""
    mz = np.asarray(mz_raw, dtype=np.float64)
    inten = np.asarray(in_raw, dtype=np.float32)
    ok = np.isfinite(mz) & np.isfinite(inten) & (mz > 1.0) & (inten > 0.0)
    mz = mz[ok]
    inten = inten[ok]
    n = int(mz.size)
    if n == 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)
    if n > max_peaks:
        top = np.argpartition(-inten, max_peaks - 1)[:max_peaks]
        mz = mz[top]
        inten = inten[top]
    ord_mz = np.argsort(mz, kind="mergesort")
    mz = mz[ord_mz].astype(np.float32)
    inten = inten[ord_mz].astype(np.float32)
    mx = float(inten.max())
    if mx > 0.0:
        inten = inten / mx
    return mz, inten


def _parse_adduct_carrier_info(adduct_str: str, is_neg: bool) -> tuple[int, float, int]:
    """Return `(charge, carrier_mass, carrier_h)` for `item_table` / `item_table_v10`."""
    norm = normalize_adduct_alias(adduct_str, ionization_mode="negative" if is_neg else "positive")
    try:
        parsed = parse_adduct(norm)
        chg = int(parsed[1]) if parsed is not None else (-1 if is_neg else 1)
        cm, carr = adduct_carrier(norm)
        cm_f = float(cm) if (cm is not None and math.isfinite(float(cm))) else float("nan")
        ch_i = int(carr.get("H", 0)) if carr else 0
        return chg, cm_f, ch_i
    except Exception:
        return (-1 if is_neg else 1), float("nan"), 0


def _extract_mol_arrays_for_q_unif(ms: MolStore, r: int) -> dict[str, Any] | None:
    st = int(ms.status[r])
    if st == 2:
        return None
    if st == 1 and hasattr(ms, "_upgrade_row"):
        rec = ms._upgrade_row(r)
        af = np.asarray(rec.atom_feat, dtype=np.int8)
        bd = np.asarray(rec.bonds, dtype=np.int16).reshape(-1, 2)
        bf = np.asarray(rec.bond_feat, dtype=np.int8)
        flo = np.asarray(rec.frag_lo, dtype=np.uint64)
        fhi = np.asarray(rec.frag_hi, dtype=np.uint64)
        fcuts = np.asarray(rec.frag_cuts, dtype=np.int8)
        ff = np.asarray(rec.frag_formula, dtype=np.int32)
        forms = np.asarray(rec.formulas, dtype=np.int16)
        fmass = np.asarray(rec.formula_mass, dtype=np.float64)
    else:
        a0, a1 = int(ms.atom_off[r]), int(ms.atom_off[r + 1])
        b0, b1 = int(ms.bond_off[r]), int(ms.bond_off[r + 1])
        f0, f1 = int(ms.frag_off[r]), int(ms.frag_off[r + 1])
        u0, u1 = int(ms.formula_off[r]), int(ms.formula_off[r + 1])
        af = np.asarray(ms.atom_feat[a0:a1], dtype=np.int8)
        bd = np.asarray(ms.bonds[b0:b1], dtype=np.int16).reshape(-1, 2)
        bf = np.asarray(ms.bond_feat[b0:b1], dtype=np.int8)
        flo = np.asarray(ms.frag_lo[f0:f1], dtype=np.uint64)
        fhi = np.asarray(ms.frag_hi[f0:f1], dtype=np.uint64)
        fcuts = np.asarray(ms.frag_cuts[f0:f1], dtype=np.int8)
        ff = np.asarray(ms.frag_formula[f0:f1], dtype=np.int32)
        forms = np.asarray(ms.formulas[u0:u1], dtype=np.int16)
        fmass = np.asarray(ms.formula_mass[u0:u1], dtype=np.float64)
    u_cnt = int(len(fmass))
    if u_cnt == 0 or af.shape[0] == 0:
        return None
    u_off, u_idx = _build_formula_csr(ff, u_cnt)
    order = np.argsort(fmass, kind="mergesort").astype(np.int64)
    atom_basis = compute_mol_atom_sketch_basis_numba(af, bd, bf)
    return {
        "atom_basis": atom_basis,
        "frag_lo": np.ascontiguousarray(flo, dtype=np.uint64),
        "frag_hi": np.ascontiguousarray(fhi, dtype=np.uint64),
        "frag_cuts": np.ascontiguousarray(fcuts, dtype=np.int8),
        "u_frag_off": u_off,
        "u_frag_idx": u_idx,
        "formula_mass": np.ascontiguousarray(fmass, dtype=np.float64),
        "formula_order": order,
        "formula_c": np.ascontiguousarray(forms[:, I_C], dtype=np.int16),
        "formula_h": np.ascontiguousarray(forms[:, I_H], dtype=np.int16),
        "formula_n": np.ascontiguousarray(forms[:, I_N], dtype=np.int16),
        "formula_o": np.ascontiguousarray(forms[:, I_O], dtype=np.int16),
    }


def _read_reflib_mol_smiles(reflib_dir: Path, n_mol: int) -> list[str]:
    heap = np.load(reflib_dir / "mol_smiles_heap.npy", mmap_mode="r")
    off = np.load(reflib_dir / "mol_smiles_off.npy")
    return [bytes(heap[int(off[i]) : int(off[i + 1])]).decode("utf-8", errors="ignore") for i in range(n_mol)]


def _q_unif_worker_shard(args: tuple[Any, ...]) -> tuple[int, int, int]:
    """Process a disjoint chunk of `(m_id, mc_r, spec_ids)` in its own OS process (zero GIL)."""
    (
        worker_id,
        reflib_dir_s,
        out_dir_s,
        work_items,
        max_peaks,
        use_v10_64_items,
    ) = args
    reflib_dir = Path(reflib_dir_s)
    out_dir = Path(out_dir_s)

    spec_adduct = np.load(reflib_dir / "spec_adduct.npy", mmap_mode="r")
    adduct_names = [str(x) for x in np.load(reflib_dir / "adduct_names.npy").tolist()]
    is_neg = np.load(reflib_dir / "is_neg.npy", mmap_mode="r")
    r_peak_off = np.load(reflib_dir / "peak_off.npy", mmap_mode="r")
    r_peak_mz = np.load(reflib_dir / "peak_mz.npy", mmap_mode="r")
    r_peak_in = np.load(reflib_dir / "peak_in.npy", mmap_mode="r")

    spec_off = np.load(out_dir / "spec_off.npy", mmap_mode="r")
    mm_mz = np.lib.format.open_memmap(out_dir / "peak_mz.npy", mode="r+")
    mm_in = np.lib.format.open_memmap(out_dir / "peak_in.npy", mode="r+")
    mm_frag = np.lib.format.open_memmap(out_dir / "frag_sketch_32.npy", mode="r+")
    mm_comp = np.lib.format.open_memmap(out_dir / "comp_sketch_32.npy", mode="r+")
    mm_mat = np.lib.format.open_memmap(out_dir / "peak_matched.npy", mode="r+")
    mm_ent = np.lib.format.open_memmap(out_dir / "peak_entropy.npy", mode="r+")

    mc = mol_cache()
    ms_use = Heavy3CutMolStore(mc, max_cache_bytes=128 << 20)
    adduct_carrier_cache: dict[tuple[str, bool], tuple[int, float, int]] = {}
    for ad_s in adduct_names:
        for neg_b in (False, True):
            adduct_carrier_cache[(ad_s, neg_b)] = _parse_adduct_carrier_info(ad_s, neg_b)

    loc_mols = 0
    loc_matched = 0
    for _m_id, mc_r, specs_m in work_items:
        mrec = _extract_mol_arrays_for_q_unif(ms_use, int(mc_r)) if int(mc_r) >= 0 else None
        it_cache: dict[tuple[int, float, int], tuple[np.ndarray, np.ndarray]] = {}
        for s in specs_m:
            o0, o1 = int(spec_off[s]), int(spec_off[s + 1])
            if o1 <= o0:
                continue
            ra, rb = int(r_peak_off[s]), int(r_peak_off[s + 1])
            mz_k, in_k = _select_top_peaks_sorted(r_peak_mz[ra:rb], r_peak_in[ra:rb], int(max_peaks))
            nk = min(int(mz_k.size), o1 - o0)
            if nk == 0:
                continue
            mm_mz[o0 : o0 + nk] = mz_k[:nk]
            mm_in[o0 : o0 + nk] = in_k[:nk].astype(np.float16)
            if mrec is None:
                continue
            ad_idx = int(spec_adduct[s])
            ad_s = adduct_names[ad_idx] if ad_idx < len(adduct_names) else "[M+H]+"
            neg_b = bool(is_neg[s])
            ckey = adduct_carrier_cache.get((ad_s, neg_b))
            if ckey is None:
                ckey = _parse_adduct_carrier_info(ad_s, neg_b)
            it_pair = it_cache.get(ckey)
            if it_pair is None:
                chg, cm, ch = ckey
                if use_v10_64_items:
                    it_pair = item_table_v10(
                        mrec["formula_mass"],
                        mrec["formula_c"],
                        mrec["formula_h"],
                        mrec["formula_n"],
                        mrec["formula_o"],
                        chg,
                        cm,
                        ch,
                        2,
                        LANE64_DC,
                        LANE64_DH_LOSS,
                        LANE64_DN,
                        LANE64_DO,
                        LANE64_NL_MASS_DELTA,
                    )
                else:
                    it_pair = item_table(
                        mrec["formula_mass"],
                        mrec["formula_h"],
                        mrec["formula_o"],
                        chg,
                        cm,
                        ch,
                        2,
                    )
                it_cache[ckey] = it_pair
            it_mz, it_val = it_pair
            f_sk, c_sk, mat, ent = compute_peak_q_unif_sketches_numba(
                mz_k[:nk].astype(np.float64),
                mrec["atom_basis"],
                mrec["frag_lo"],
                mrec["frag_hi"],
                mrec["frag_cuts"],
                mrec["u_frag_off"],
                mrec["u_frag_idx"],
                mrec["formula_mass"],
                mrec["formula_order"],
                it_mz,
                it_val,
            )
            mm_frag[o0 : o0 + nk] = f_sk.astype(np.float16)
            mm_comp[o0 : o0 + nk] = c_sk.astype(np.float16)
            mm_mat[o0 : o0 + nk] = mat
            mm_ent[o0 : o0 + nk] = ent.astype(np.float16)
            loc_matched += int(mat.sum())
        loc_mols += 1
    mm_mz.flush()
    mm_in.flush()
    mm_frag.flush()
    mm_comp.flush()
    mm_mat.flush()
    mm_ent.flush()
    return int(worker_id), int(loc_mols), int(loc_matched)


def build_sketch_store(
    reflib_dir: Path,
    out_dir: Path,
    *,
    mode: str = "q_unif",
    max_peaks: int = 32,
    use_v10_64_items: bool = True,
    foldA_ckpt: Path | None = None,
    foldB_ckpt: Path | None = None,
    v10_routing: str = "ensemble_mean",
    mol_store: MolStore | None = None,
    workers: int = 4,
    chunk_mols: int = 2048,
    pair_budget: int | None = None,
    device: torch.device | None = None,
    limit_mols: int | None = None,
    skip_oof_check: bool = False,
) -> dict[str, Any]:
    """Build the persistent mmap-friendly `reflib_v2` per-peak 32-dim `(frag_sketch_32, comp_sketch_32)` store."""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    if mode not in ("q_unif", "v10_post"):
        raise ValueError(f"Unknown mode={mode!r}; expected 'q_unif' or 'v10_post'")

    spec_mol = np.load(reflib_dir / "spec_mol.npy")
    spec_adduct = np.load(reflib_dir / "spec_adduct.npy")
    adduct_names = [str(x) for x in np.load(reflib_dir / "adduct_names.npy").tolist()]
    spec_ce = np.load(reflib_dir / "spec_ce.npy")
    spec_lib = np.load(reflib_dir / "spec_lib.npy")
    lib_names = [str(x) for x in np.load(reflib_dir / "lib_names.npy").tolist()]
    precursor_mz = np.load(reflib_dir / "precursor_mz.npy")
    is_neg = np.load(reflib_dir / "is_neg.npy")
    r_peak_off = np.load(reflib_dir / "peak_off.npy")
    r_peak_mz = np.load(reflib_dir / "peak_mz.npy", mmap_mode="r")
    r_peak_in = np.load(reflib_dir / "peak_in.npy", mmap_mode="r")
    mol_ik14 = np.load(reflib_dir / "mol_ik14.npy")

    n_spec = int(len(precursor_mz))
    n_mol_total = int(len(mol_ik14))
    all_smiles = _read_reflib_mol_smiles(reflib_dir, n_mol_total)

    # Group spectra by molecule ID (deduplicates unique molecules for BOTH q_unif and v10_post!).
    mol_to_specs: dict[int, list[int]] = defaultdict(list)
    for s in range(n_spec):
        m = int(spec_mol[s])
        if limit_mols is not None and m >= int(limit_mols):
            continue
        mol_to_specs[m].append(s)
    active_mols = sorted(mol_to_specs.keys())

    # Pass 1: compute exact kept peak counts per spectrum -> spec_off & preallocate memmaps!
    t_p1 = time.perf_counter()
    spec_lens = np.zeros(n_spec, dtype=np.int64)
    active_specs = [s for m in active_mols for s in mol_to_specs[m]]
    for s in active_specs:
        a, b = int(r_peak_off[s]), int(r_peak_off[s + 1])
        if b <= a:
            continue
        mz_s = np.asarray(r_peak_mz[a:b], dtype=np.float64)
        in_s = np.asarray(r_peak_in[a:b], dtype=np.float32)
        n_ok = int(np.sum(np.isfinite(mz_s) & np.isfinite(in_s) & (mz_s > 1.0) & (in_s > 0.0)))
        spec_lens[s] = min(n_ok, int(max_peaks))
    spec_off = np.concatenate(([0], np.cumsum(spec_lens))).astype(np.int64)
    tot_peaks = int(spec_off[-1])
    np.save(out_dir / "spec_off.npy", spec_off)

    mm_mz = np.lib.format.open_memmap(out_dir / "peak_mz.npy", mode="w+", dtype=np.float32, shape=(tot_peaks,))
    mm_in = np.lib.format.open_memmap(out_dir / "peak_in.npy", mode="w+", dtype=np.float16, shape=(tot_peaks,))
    mm_frag = np.lib.format.open_memmap(
        out_dir / "frag_sketch_32.npy", mode="w+", dtype=np.float16, shape=(tot_peaks, SKETCH_FULL_DIM)
    )
    mm_comp = np.lib.format.open_memmap(
        out_dir / "comp_sketch_32.npy", mode="w+", dtype=np.float16, shape=(tot_peaks, SKETCH_FULL_DIM)
    )
    mm_mat = np.lib.format.open_memmap(out_dir / "peak_matched.npy", mode="w+", dtype=np.uint8, shape=(tot_peaks,))
    mm_ent = np.lib.format.open_memmap(out_dir / "peak_entropy.npy", mode="w+", dtype=np.float16, shape=(tot_peaks,))

    print(
        f"[reflib_sketches:{mode}] active_mols={len(active_mols)}/{n_mol_total} "
        f"active_specs={len(active_specs)}/{n_spec} tot_peaks={tot_peaks:,} "
        f"(pass1={time.perf_counter() - t_p1:.1f}s)",
        flush=True,
    )

    # Ensure all active SMILES exist in MolStore.
    if mol_store is None:
        mc = mol_cache()
        uniq_smis = sorted({all_smiles[m] for m in active_mols if all_smiles[m]})
        uniq_mc_idx = np.asarray(
            featurise.ensure(
                pl.Series("smiles", uniq_smis, dtype=pl.String),
                {"molstore": mc},
                workers=max(1, min(int(workers), 8)),
            )["molstore"],
            dtype=np.int64,
        )
        smi_to_mc = dict(zip(uniq_smis, uniq_mc_idx.tolist(), strict=True))
        ms_use: MolStore = Heavy3CutMolStore(mc, max_cache_bytes=512 << 20)
    else:
        ms_use = mol_store
        # Caller supplied a pre-indexed MolStore aligned 1-to-1 with reflib mol IDs (e.g. unit tests).
        smi_to_mc = {all_smiles[m]: m for m in active_mols if m < len(ms_use) and all_smiles[m]}

    adduct_carrier_cache: dict[tuple[str, bool], tuple[int, float, int]] = {}
    for ad_s in adduct_names:
        for neg_b in (False, True):
            adduct_carrier_cache[(ad_s, neg_b)] = _parse_adduct_carrier_info(ad_s, neg_b)

    total_matched = 0
    n_mols_done = 0

    if mode == "q_unif":
        n_threads = max(1, min(int(workers), 8))

        if mol_store is None and n_threads > 1 and len(active_mols) >= 512:
            # True multi-process parallel build via forkserver: zero GIL contention,
            # zero IPC of arrays (each worker writes strictly disjoint spec_off slices
            # into the preallocated memmaps). Release parent handles before spawning.
            mm_mz.flush()
            mm_in.flush()
            mm_frag.flush()
            mm_comp.flush()
            mm_mat.flush()
            mm_ent.flush()
            del mm_mz, mm_in, mm_frag, mm_comp, mm_mat, mm_ent

            # Dynamic fine-grained chunks (~2048 mols/task) prevent straggler serialization.
            tasks: list[tuple[Any, ...]] = []
            task_chunk = max(256, min(int(chunk_mols), 2048))
            for tid, c0 in enumerate(range(0, len(active_mols), task_chunk)):
                sub_mols = active_mols[c0 : c0 + task_chunk]
                work_items = [
                    (m_id, int(smi_to_mc.get(all_smiles[m_id], -1)), mol_to_specs[m_id])
                    for m_id in sub_mols
                ]
                tasks.append((tid, str(reflib_dir), str(out_dir), work_items, int(max_peaks), bool(use_v10_64_items)))

            ctx = mp.get_context("forkserver")
            with ProcessPoolExecutor(max_workers=n_threads, mp_context=ctx) as ex:
                futs = [ex.submit(_q_unif_worker_shard, t) for t in tasks]
                done_chunks = 0
                for fut in as_completed(futs):
                    _tid, dm, dmat = fut.result()
                    n_mols_done += dm
                    total_matched += dmat
                    done_chunks += 1
                    if done_chunks % 8 == 0 or done_chunks == len(tasks):
                        print(
                            f"[reflib_sketches:q_unif:mp{n_threads}] {n_mols_done:,}/{len(active_mols):,} mols "
                            f"({done_chunks}/{len(tasks)} chunks) | matched_peaks={total_matched:,}/{tot_peaks:,} "
                            f"({100.0 * total_matched / max(tot_peaks, 1):.1f}%) | "
                            f"wall={time.perf_counter() - t0:.1f}s rss={_peak_rss_mb():.0f}MB",
                            flush=True,
                        )
            mm_mz = np.lib.format.open_memmap(out_dir / "peak_mz.npy", mode="r+")
            mm_in = np.lib.format.open_memmap(out_dir / "peak_in.npy", mode="r+")
            mm_frag = np.lib.format.open_memmap(out_dir / "frag_sketch_32.npy", mode="r+")
            mm_comp = np.lib.format.open_memmap(out_dir / "comp_sketch_32.npy", mode="r+")
            mm_mat = np.lib.format.open_memmap(out_dir / "peak_matched.npy", mode="r+")
            mm_ent = np.lib.format.open_memmap(out_dir / "peak_entropy.npy", mode="r+")
        else:
            def _process_one_mol(m_id: int) -> tuple[int, int]:
                smi = all_smiles[m_id]
                mc_r = smi_to_mc.get(smi, -1)
                specs_m = mol_to_specs[m_id]
                mrec = _extract_mol_arrays_for_q_unif(ms_use, mc_r) if mc_r >= 0 else None
                it_cache: dict[tuple[int, float, int], tuple[np.ndarray, np.ndarray]] = {}
                loc_matched = 0
                for s in specs_m:
                    o0, o1 = int(spec_off[s]), int(spec_off[s + 1])
                    if o1 <= o0:
                        continue
                    ra, rb = int(r_peak_off[s]), int(r_peak_off[s + 1])
                    mz_k, in_k = _select_top_peaks_sorted(r_peak_mz[ra:rb], r_peak_in[ra:rb], max_peaks)
                    nk = min(int(mz_k.size), o1 - o0)
                    if nk == 0:
                        continue
                    mm_mz[o0 : o0 + nk] = mz_k[:nk]
                    mm_in[o0 : o0 + nk] = in_k[:nk].astype(np.float16)
                    if mrec is None:
                        continue
                    ad_s = adduct_names[int(spec_adduct[s])] if int(spec_adduct[s]) < len(adduct_names) else "[M+H]+"
                    neg_b = bool(is_neg[s])
                    ckey = adduct_carrier_cache.get((ad_s, neg_b))
                    if ckey is None:
                        ckey = _parse_adduct_carrier_info(ad_s, neg_b)
                    it_pair = it_cache.get(ckey)
                    if it_pair is None:
                        chg, cm, ch = ckey
                        if use_v10_64_items:
                            it_pair = item_table_v10(
                                mrec["formula_mass"],
                                mrec["formula_c"],
                                mrec["formula_h"],
                                mrec["formula_n"],
                                mrec["formula_o"],
                                chg,
                                cm,
                                ch,
                                2,
                                LANE64_DC,
                                LANE64_DH_LOSS,
                                LANE64_DN,
                                LANE64_DO,
                                LANE64_NL_MASS_DELTA,
                            )
                        else:
                            it_pair = item_table(
                                mrec["formula_mass"],
                                mrec["formula_h"],
                                mrec["formula_o"],
                                chg,
                                cm,
                                ch,
                                2,
                            )
                        it_cache[ckey] = it_pair
                    it_mz, it_val = it_pair
                    f_sk, c_sk, mat, ent = compute_peak_q_unif_sketches_numba(
                        mz_k[:nk].astype(np.float64),
                        mrec["atom_basis"],
                        mrec["frag_lo"],
                        mrec["frag_hi"],
                        mrec["frag_cuts"],
                        mrec["u_frag_off"],
                        mrec["u_frag_idx"],
                        mrec["formula_mass"],
                        mrec["formula_order"],
                        it_mz,
                        it_val,
                    )
                    mm_frag[o0 : o0 + nk] = f_sk.astype(np.float16)
                    mm_comp[o0 : o0 + nk] = c_sk.astype(np.float16)
                    mm_mat[o0 : o0 + nk] = mat
                    mm_ent[o0 : o0 + nk] = ent.astype(np.float16)
                    loc_matched += int(mat.sum())
                return 1, loc_matched

            for c0 in range(0, len(active_mols), max(1, int(chunk_mols))):
                sub_mols = active_mols[c0 : c0 + chunk_mols]
                if getattr(ms_use, "has_overlay", False):
                    mc_rows = np.unique(
                        np.fromiter(
                            (smi_to_mc[all_smiles[m]] for m in sub_mols if all_smiles[m] in smi_to_mc),
                            dtype=np.int64,
                        )
                    )
                    if len(mc_rows):
                        ms_use.precompute_rows(mc_rows, threads=n_threads)
                if n_threads > 1 and len(sub_mols) >= 32:
                    with ThreadPoolExecutor(max_workers=n_threads) as ex:
                        for dm, dmat in ex.map(_process_one_mol, sub_mols):
                            n_mols_done += dm
                            total_matched += dmat
                else:
                    for m_id in sub_mols:
                        dm, dmat = _process_one_mol(m_id)
                        n_mols_done += dm
                        total_matched += dmat
                if n_mols_done % (chunk_mols * 4) == 0 or c0 + len(sub_mols) >= len(active_mols):
                    print(
                        f"[reflib_sketches:q_unif] {n_mols_done:,}/{len(active_mols):,} mols | "
                        f"matched_peaks={total_matched:,}/{tot_peaks:,} ({100.0 * total_matched / max(tot_peaks, 1):.1f}%) | "
                        f"wall={time.perf_counter() - t0:.1f}s rss={_peak_rss_mb():.0f}MB",
                        flush=True,
                    )
    else:
        # GPU Forward-v10 posterior mode (single ckpt, 2-fold ensemble_mean, or 2-fold oof2fold).
        dev = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if dev.type == "cuda":
            use_expandable_segments()
        if foldA_ckpt is None:
            raise ValueError("--mode v10_post requires --foldA-ckpt (and optionally --foldB-ckpt)")
        has_two = foldB_ckpt is not None
        if has_two and v10_routing == "oof2fold" and not skip_oof_check:
            verify_oof_ckpt_excluded_folds(foldA_ckpt, {0, 1})
            verify_oof_ckpt_excluded_folds(foldB_ckpt, {2, 3})

        mol_group: dict[int, str] = {}
        if has_two and v10_routing == "oof2fold":
            ik_arr = mol_ik14[np.asarray(active_mols, dtype=np.int64)]
            try:
                sk_arr = resolve_ik14_to_skel([ik_arr])[0]
            except FileNotFoundError:
                sk_arr = None
            fids = oof_folds_for_skel_and_ik14(ik_arr, sk_arr, 4)
            for m_id, fid in zip(active_mols, fids.tolist(), strict=True):
                mol_group[m_id] = route_fold_to_group(int(fid))

        def _score_mols_with_ckpt(
            ckpt: Path,
            target_mols: list[int],
        ) -> tuple[dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]], int]:
            model, _cfg, ad_vocab = load_native_forward_v5(ckpt, device=dev)
            amp_dtype = torch.bfloat16 if dev.type == "cuda" else None
            out_map: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
            hwm = None
            loc_mat = 0
            for c0 in range(0, len(target_mols), max(1, int(chunk_mols))):
                sub_m = target_mols[c0 : c0 + chunk_mols]
                q_scans: list[list[ServeScanRecord]] = []
                cand_mol_l: list[int] = []
                cand_q_l: list[int] = []
                spec_ids_per_q: list[list[int]] = []
                peak_sel_per_spec: dict[int, tuple[np.ndarray, np.ndarray]] = {}

                for m_id in sub_m:
                    mc_r = smi_to_mc.get(all_smiles[m_id], -1)
                    if mc_r < 0:
                        continue
                    scans_m: list[ServeScanRecord] = []
                    sids_m: list[int] = []
                    for s in mol_to_specs[m_id]:
                        o0, o1 = int(spec_off[s]), int(spec_off[s + 1])
                        if o1 <= o0:
                            continue
                        ra, rb = int(r_peak_off[s]), int(r_peak_off[s + 1])
                        mz_k, in_k = _select_top_peaks_sorted(r_peak_mz[ra:rb], r_peak_in[ra:rb], max_peaks)
                        if mz_k.size == 0:
                            continue
                        peak_sel_per_spec[s] = (mz_k, in_k)
                        ad_s = adduct_names[int(spec_adduct[s])] if int(spec_adduct[s]) < len(adduct_names) else "[M+H]+"
                        ce_v = float(spec_ce[s])
                        ce_t = (ce_v,) if (math.isfinite(ce_v) and ce_v > 0.0) else ()
                        dom_s = _infer_lib_domain(lib_names[int(spec_lib[s])] if int(spec_lib[s]) < len(lib_names) else "")
                        scans_m.append(
                            ServeScanRecord(
                                mz=mz_k.astype(np.float64),
                                intensity=in_k.astype(np.float32),
                                precursor_mz=float(precursor_mz[s]),
                                adduct=ad_s,
                                ce=ce_t,
                                domain=dom_s,
                            )
                        )
                        sids_m.append(s)
                    if not scans_m:
                        continue
                    qi = len(q_scans)
                    q_scans.append(scans_m)
                    spec_ids_per_q.append(sids_m)
                    cand_mol_l.append(mc_r)
                    cand_q_l.append(qi)

                if not cand_mol_l:
                    continue
                _, st = score_bags_v33_single_pass(
                    model,
                    ad_vocab,
                    ms_use,
                    np.asarray(cand_mol_l, dtype=np.int64),
                    np.asarray(cand_q_l, dtype=np.int64),
                    q_scans,
                    device=dev,
                    amp_dtype=amp_dtype,
                    pair_budget=pair_budget,
                    max_peaks=int(max_peaks),
                    workers=max(1, min(int(workers), 4)),
                    use_domain_em=False,
                    need_per_peak=False,
                    need_attrib=False,
                    need_sketches=True,
                    need_pred_absent=False,
                    use_compile=(dev.type == "cuda"),
                    min_shape=hwm,
                    shape_headroom=1.25 if hwm is None else 1.0,
                )
                hwm = st.get("ragged_shape", hwm)
                pp = st["per_peak"]
                if pp is None:
                    continue
                inst_q = pp["inst_q"]
                inst_spos = pp["inst_spos"]
                inst_pk_off = pp["inst_pk_off"]
                p_mat = pp["peak_matched"]
                p_ent = pp["peak_ent"]
                p_f = pp["peak_frag_sk"]
                p_c = pp["peak_comp_sk"]
                packed_sp = pp["packed_sp"]
                inst_spec = pp["inst_spec"]

                for ii in range(len(inst_q)):
                    qi = int(inst_q[ii])
                    spos = int(inst_spos[ii])
                    if spos >= len(spec_ids_per_q[qi]):
                        continue
                    s_id = spec_ids_per_q[qi][spos]
                    pa, pb = int(inst_pk_off[ii]), int(inst_pk_off[ii + 1])
                    sid_p = int(inst_spec[ii])
                    sp0, sp1 = int(packed_sp.off[sid_p]), int(packed_sp.off[sid_p + 1])
                    mz_p = np.asarray(packed_sp.mz[sp0:sp1], dtype=np.float32)
                    in_p = np.asarray(packed_sp.w[sp0:sp1], dtype=np.float32)
                    mx_i = float(in_p.max()) if in_p.size else 1.0
                    in_p = (in_p / max(mx_i, 1e-12)).astype(np.float16)
                    mat_i = p_mat[pa:pb].astype(np.uint8)
                    ent_i = p_ent[pa:pb].astype(np.float16) if p_ent is not None else np.zeros(pb - pa, dtype=np.float16)
                    f_i = p_f[pa:pb] if p_f is not None else np.zeros((pb - pa, SKETCH_FULL_DIM), dtype=np.float16)
                    c_i = p_c[pa:pb] if p_c is not None else np.zeros((pb - pa, SKETCH_FULL_DIM), dtype=np.float16)
                    out_map[s_id] = (mz_p, in_p, f_i, c_i, mat_i, ent_i)
                    loc_mat += int(mat_i.sum())
            del model
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            gc.collect()
            return out_map, loc_mat

        if has_two and v10_routing == "oof2fold":
            mols_A = [m for m in active_mols if mol_group[m] == "foldA"]
            mols_B = [m for m in active_mols if mol_group[m] == "foldB"]
            res_A, _ = _score_mols_with_ckpt(foldA_ckpt, mols_A)
            res_B, _ = _score_mols_with_ckpt(foldB_ckpt, mols_B)  # type: ignore[arg-type]
            combined = {**res_A, **res_B}
            for s, (mz_p, in_p, f_i, c_i, mat_i, ent_i) in combined.items():
                o0, o1 = int(spec_off[s]), int(spec_off[s + 1])
                nk = min(len(mz_p), o1 - o0)
                if nk > 0:
                    mm_mz[o0 : o0 + nk] = mz_p[:nk]
                    mm_in[o0 : o0 + nk] = in_p[:nk]
                    mm_frag[o0 : o0 + nk] = f_i[:nk]
                    mm_comp[o0 : o0 + nk] = c_i[:nk]
                    mm_mat[o0 : o0 + nk] = mat_i[:nk]
                    mm_ent[o0 : o0 + nk] = ent_i[:nk]
                    total_matched += int(mat_i[:nk].sum())
        elif has_two:
            # 2-fold ensemble mean (streamed chunk-by-chunk if huge, or per-fold map for bounded chunks).
            for c0 in range(0, len(active_mols), max(1, int(chunk_mols) * 4)):
                sub_m = active_mols[c0 : c0 + chunk_mols * 4]
                res_A, _ = _score_mols_with_ckpt(foldA_ckpt, sub_m)
                res_B, _ = _score_mols_with_ckpt(foldB_ckpt, sub_m)  # type: ignore[arg-type]
                for s in set(res_A.keys()) | set(res_B.keys()):
                    o0, o1 = int(spec_off[s]), int(spec_off[s + 1])
                    if s in res_A and s in res_B and len(res_A[s][0]) == len(res_B[s][0]):
                        mz_p, in_p, fA, cA, mA, eA = res_A[s]
                        _, _, fB, cB, mB, eB = res_B[s]
                        f_i = normalize_subset_sketch_np(0.5 * (fA.astype(np.float32) + fB.astype(np.float32))).astype(np.float16)
                        c_i = normalize_subset_sketch_np(0.5 * (cA.astype(np.float32) + cB.astype(np.float32))).astype(np.float16)
                        mat_i = np.maximum(mA, mB)
                        ent_i = (0.5 * (eA.astype(np.float32) + eB.astype(np.float32))).astype(np.float16)
                    else:
                        mz_p, in_p, f_i, c_i, mat_i, ent_i = res_A.get(s, res_B[s])
                    nk = min(len(mz_p), o1 - o0)
                    if nk > 0:
                        mm_mz[o0 : o0 + nk] = mz_p[:nk]
                        mm_in[o0 : o0 + nk] = in_p[:nk]
                        mm_frag[o0 : o0 + nk] = f_i[:nk]
                        mm_comp[o0 : o0 + nk] = c_i[:nk]
                        mm_mat[o0 : o0 + nk] = mat_i[:nk]
                        mm_ent[o0 : o0 + nk] = ent_i[:nk]
                        total_matched += int(mat_i[:nk].sum())
        else:
            res_A, _ = _score_mols_with_ckpt(foldA_ckpt, active_mols)
            for s, (mz_p, in_p, f_i, c_i, mat_i, ent_i) in res_A.items():
                o0, o1 = int(spec_off[s]), int(spec_off[s + 1])
                nk = min(len(mz_p), o1 - o0)
                if nk > 0:
                    mm_mz[o0 : o0 + nk] = mz_p[:nk]
                    mm_in[o0 : o0 + nk] = in_p[:nk]
                    mm_frag[o0 : o0 + nk] = f_i[:nk]
                    mm_comp[o0 : o0 + nk] = c_i[:nk]
                    mm_mat[o0 : o0 + nk] = mat_i[:nk]
                    mm_ent[o0 : o0 + nk] = ent_i[:nk]
                    total_matched += int(mat_i[:nk].sum())

    mm_mz.flush()
    mm_in.flush()
    mm_frag.flush()
    mm_comp.flush()
    mm_mat.flush()
    mm_ent.flush()

    wall_s = round(time.perf_counter() - t0, 2)
    peak_vram_gib = round(torch.cuda.max_memory_allocated() / float(1 << 30), 3) if torch.cuda.is_available() else 0.0
    meta = {
        "format": "casmi_reflib_v2_v10_sketches_v1",
        "mode": mode,
        "v10_routing": v10_routing if mode == "v10_post" else "fold_invariant_q_unif",
        "sketch_dim_per_half": SKETCH_FULL_DIM,
        "wl_radii": [1, 2],
        "max_peaks_per_spec": int(max_peaks),
        "use_v10_64_items": bool(use_v10_64_items),
        "reflib_v2_dir": str(reflib_dir),
        "foldA_ckpt": str(foldA_ckpt) if foldA_ckpt else None,
        "foldB_ckpt": str(foldB_ckpt) if foldB_ckpt else None,
        "n_spectra": n_spec,
        "n_active_spectra": len(active_specs),
        "n_mols": len(active_mols),
        "n_peaks": tot_peaks,
        "n_matched_peaks": int(total_matched),
        "matched_rate": round(float(total_matched) / max(tot_peaks, 1), 4),
        "wall_s": wall_s,
        "peak_rss_mb": round(_peak_rss_mb(), 1),
        "peak_vram_gib": peak_vram_gib,
    }
    tmp_meta = out_dir / f".meta.json.tmp.{os.getpid()}"
    tmp_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    os.replace(tmp_meta, out_dir / "meta.json")
    print(f"[reflib_sketches:{mode}] DONE -> {out_dir} | {json.dumps(meta)}", flush=True)
    return meta


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build persistent reflib_v2 per-peak 32-dim (frag, comp) sketch store")
    ap.add_argument("--reflib-v2-dir", type=Path, default=DEFAULT_REFLIB_V2)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--mode", choices=("q_unif", "v10_post"), default="q_unif", help="q_unif (Track 245 winner, CPU, default) or v10_post (GPU)")
    ap.add_argument("--max-peaks", type=int, default=32, help="Max top-intensity peaks kept per template spectrum")
    ap.add_argument("--items-42", action="store_true", help="Use 42-lane v8 items instead of 64-lane v10 items in q_unif mode")
    ap.add_argument("--foldA-ckpt", type=Path, default=None, help="Forward-v10 foldA ckpt (or single ckpt) for --mode v10_post")
    ap.add_argument("--foldB-ckpt", type=Path, default=None, help="Optional Forward-v10 foldB ckpt for --mode v10_post")
    ap.add_argument("--v10-routing", choices=("ensemble_mean", "oof2fold"), default="ensemble_mean")
    ap.add_argument("--chunk-mols", type=int, default=2048)
    ap.add_argument("--pair-budget", type=int, default=None)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--limit-mols", type=int, default=None, help="Optional molecule cap for profiling/testing")
    ap.add_argument("--skip-oof-check", action="store_true")
    args = ap.parse_args(argv)

    workers = args.workers if args.workers > 0 else max(1, min(compile_cache.grant(), 8))
    build_sketch_store(
        args.reflib_v2_dir,
        args.out_dir,
        mode=args.mode,
        max_peaks=args.max_peaks,
        use_v10_64_items=not bool(args.items_42),
        foldA_ckpt=args.foldA_ckpt,
        foldB_ckpt=args.foldB_ckpt,
        v10_routing=args.v10_routing,
        workers=workers,
        chunk_mols=args.chunk_mols,
        pair_budget=args.pair_budget,
        device=torch.device(args.device),
        limit_mols=args.limit_mols,
        skip_oof_check=bool(args.skip_oof_check),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
