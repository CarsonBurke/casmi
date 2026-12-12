"""Fast zero-rebuild 4-panel + table_perm + W1 fusion + attribution gate evaluator for TreeCrossFormer.

Scores directly from existing packed eval stores (`packed/` + `spectra/` + `fp_sidecars/`) with ZERO RDKit calls:
  1. `np500/table` (kin2 top-64) & `np500/table_perm` (kin2 top-64):
     - Standalone MRR@25, `table_perm <= 0.100`, within-query `right-vs-perm Spearman <= 0.30`,
     - `right - permuted` contrast MRR,
     - Zero-cost `disable_tree_bias=True` ablation & scan-count stratification (`1` vs `2-4` vs `>4` scans),
     - 5-fold family-OOF `e2e_v7 + TreeCrossFormer` on `NP500` (`setrank` folds, target >= .662!).
  2. `W1` (`2,736` copy-qual, `1,713` donor-disjoint):
     - Standalone MRR@25, `top30` dense-e180 truncation `z_corr`,
     - 5-fold family-OOF `W1 full + TreeCrossFormer` & `spec4_omni + TreeCrossFormer` on `disjoint_1713`!
  3. `H1-K128` (`154` CASMI-2022 standards, 0% CE): standalone MRR@25 + heavy (`>= 550 Da`).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
import torch
from scipy.optimize import minimize
from scipy.stats import spearmanr

from casmi.inverse.annotate import N_ANN, TOL_ABS, TOL_PPM, annotate, formula_counts, ion_deltas
from casmi.inverse.data import pack_first_fit
from casmi.inverse.fragments import N_FRAGMENT_STATS
from casmi.isoformer.c1_sidecar import C1CandidateStore, attach_c1_features
from casmi.isoformer.library_data import LibrarySidecar, move_library
from casmi.molgraph import BONDS_PER_TOKEN, MAX_ATOMS
from casmi.molstore import N_ATOM_FEAT
from casmi.spectra import MAX_CE_VALUES, SpectrumStore
from casmi.specuni.denoise import DenoiseConfig, denoise_scan
from casmi.treecross.data import ROOT, _scan_energy_features
from casmi.treecross.model import TreeCrossConfig, TreeCrossFormer, load_warm_start
from casmi.treecross.rag import apply_rag_head, assemble_sidecar_for_treecross


class PackedEvalMols:
    """Zero-copy mmap reader over an eval table's `packed/` directory + its `fp_sidecar`."""

    def __init__(self, packed_dir: Path, fp_sidecar_dir: Path):
        self.atom_feat = np.load(packed_dir / "atom_feat.npy", mmap_mode="r")
        self.atom_off = np.load(packed_dir / "atom_off.npy", mmap_mode="r")
        self.bonds = np.load(packed_dir / "bonds.npy", mmap_mode="r")
        self.bond_feat = np.load(packed_dir / "bond_feat.npy", mmap_mode="r")
        self.bond_off = np.load(packed_dir / "bond_off.npy", mmap_mode="r")
        self.frag_lo = np.load(packed_dir / "frag_lo.npy", mmap_mode="r")
        self.frag_hi = np.load(packed_dir / "frag_hi.npy", mmap_mode="r")
        self.frag_cuts = np.load(packed_dir / "frag_cuts.npy", mmap_mode="r")
        self.frag_formula = np.load(packed_dir / "frag_formula.npy", mmap_mode="r")
        self.frag_off = np.load(packed_dir / "frag_off.npy", mmap_mode="r")
        self.formula_mass = np.load(packed_dir / "formula_mass.npy", mmap_mode="r")
        self.formula_off = np.load(packed_dir / "formula_off.npy", mmap_mode="r")

        self.row_to_local = np.load(fp_sidecar_dir / "row_to_local.npy", mmap_mode="r")
        self.fp_off = np.load(fp_sidecar_dir / "fp_off.npy", mmap_mode="r")
        self.fp_idx = np.load(fp_sidecar_dir / "fp_idx.npy", mmap_mode="r")
        self.fp_val = np.load(fp_sidecar_dir / "fp_val.npy", mmap_mode="r")

    def gather_molecules(self, rows: np.ndarray, a_max: int = 96, max_cuts: int = 2, row_len: int = 136) -> dict:
        """Pack `N` unique eval rows into GraphTower + FP + sorted-mass 2-cut fragment tensors on host."""
        rows = np.asarray(rows, dtype=np.int64)
        N = len(rows)
        atoms = (self.atom_off[rows + 1] - self.atom_off[rows]).astype(np.int64)
        sizes = 1 + np.minimum(atoms, row_len - 1)
        row_p, start_p = pack_first_fit(sizes, row_len, max(1, N))
        n_rows = int(row_p.max()) + 1 if N > 0 and (row_p >= 0).any() else 1
        B_cap = BONDS_PER_TOKEN * row_len

        g_feat = np.zeros((n_rows * row_len, N_ATOM_FEAT), dtype=np.uint8)
        g_kind = np.zeros((n_rows * row_len,), dtype=np.uint8)
        g_mol = np.zeros((n_rows * row_len,), dtype=np.int16)
        g_bond_pos = np.zeros((n_rows, B_cap, 2), dtype=np.uint8)
        g_bond = np.zeros((n_rows, B_cap), dtype=np.uint8)
        g_mol_tok = np.zeros((N,), dtype=np.int32)
        g_tok = np.zeros((N, a_max + 1), dtype=np.int32)
        g_len = np.ones((N,), dtype=np.int16)
        bond_adj = np.zeros((N, a_max, a_max), dtype=np.uint8)

        used_b = np.zeros(n_rows, dtype=np.int64)
        fp_idx_parts, fp_val_parts, fp_row_parts = [], [], []
        f_lo_parts, f_hi_parts, f_cuts_parts, f_mass_parts = [], [], [], []
        f_start = np.zeros(N, dtype=np.int64)
        f_len = np.zeros(N, dtype=np.int64)
        f_hi_off = np.full(N, -1, dtype=np.int64)
        f_cur = 0
        h_cur = 0

        for i, mol_r in enumerate(rows.tolist()):
            # 1. FP
            loc = int(self.row_to_local[mol_r]) if 0 <= mol_r < len(self.row_to_local) else -1
            if loc >= 0:
                fo0, fo1 = int(self.fp_off[loc]), int(self.fp_off[loc + 1])
                if fo1 > fo0:
                    fp_idx_parts.append(np.asarray(self.fp_idx[fo0:fo1], dtype=np.int16))
                    fp_val_parts.append(np.asarray(self.fp_val[fo0:fo1], dtype=np.uint8))
                    fp_row_parts.append(np.full(fo1 - fo0, i, dtype=np.int32))

            # 2. Graph
            r_idx = int(row_p[i])
            if r_idx >= 0:
                o = int(start_p[i])
                a0, a1 = int(self.atom_off[mol_r]), int(self.atom_off[mol_r + 1])
                n = min(a1 - a0, row_len - 1)
                base = r_idx * row_len + o
                g_kind[base] = 1
                g_mol[base] = i
                g_mol_tok[i] = base
                g_len[i] = 1 + n
                g_tok[i, :] = base
                lim = min(n, a_max)
                if lim > 0:
                    g_tok[i, 1 : 1 + lim] = base + 1 + np.arange(lim, dtype=np.int32)
                    ar = np.arange(lim, dtype=np.int64)
                    bond_adj[i, ar, ar] = 5
                if n > 0:
                    g_feat[base + 1 : base + 1 + n] = np.asarray(self.atom_feat[a0 : a0 + n], dtype=np.uint8)
                    g_kind[base + 1 : base + 1 + n] = 2
                    g_mol[base + 1 : base + 1 + n] = i
                b0, b1 = int(self.bond_off[mol_r]), int(self.bond_off[mol_r + 1])
                m = b1 - b0
                if m > 0 and used_b[r_idx] + m <= B_cap:
                    uv = np.asarray(self.bonds[b0:b1], dtype=np.int64)
                    bt = np.asarray(self.bond_feat[b0:b1, 0], dtype=np.uint8)
                    ok_b = (uv[:, 0] < n) & (uv[:, 1] < n)
                    uv = uv[ok_b]
                    bt = bt[ok_b]
                    m_ok = len(uv)
                    if m_ok > 0:
                        e0 = int(used_b[r_idx])
                        g_bond_pos[r_idx, e0 : e0 + m_ok, 0] = o + 1 + uv[:, 0].astype(np.uint8)
                        g_bond_pos[r_idx, e0 : e0 + m_ok, 1] = o + 1 + uv[:, 1].astype(np.uint8)
                        g_bond[r_idx, e0 : e0 + m_ok] = bt
                        used_b[r_idx] += m_ok
                        in_a = (uv[:, 0] < a_max) & (uv[:, 1] < a_max)
                        if in_a.any():
                            uu = uv[in_a, 0]
                            vv = uv[in_a, 1]
                            tt = np.clip(bt[in_a], 1, 4)
                            bond_adj[i, uu, vv] = tt
                            bond_adj[i, vv, uu] = tt

            # 3. 2-cut fragments sorted by mass for GPU Triton `match_fragments`
            fr0, fr1 = int(self.frag_off[mol_r]), int(self.frag_off[mol_r + 1])
            fm0 = int(self.formula_off[mol_r])
            if fr1 > fr0:
                cuts = np.asarray(self.frag_cuts[fr0:fr1], dtype=np.uint8)
                keep = cuts <= max_cuts
                if keep.any():
                    cuts = cuts[keep]
                    lo = np.asarray(self.frag_lo[fr0:fr1], dtype=np.uint64)[keep].view(np.int64)
                    ff = np.asarray(self.frag_formula[fr0:fr1], dtype=np.int64)[keep]
                    ms = np.asarray(self.formula_mass[fm0 + ff], dtype=np.float64)
                    ord_m = np.argsort(ms, kind="quicksort")
                    ms, cuts, lo = ms[ord_m], cuts[ord_m], lo[ord_m]
                    nf = len(ms)
                    f_start[i] = f_cur
                    f_len[i] = nf
                    f_lo_parts.append(lo)
                    f_cuts_parts.append(cuts)
                    f_mass_parts.append(ms)
                    f_cur += nf
                    # Only fault `frag_hi.npy` (17 GB on switch-pack!) for the <0.5% of molecules with >64 atoms!
                    if atoms[i] > 64:
                        hi = np.asarray(self.frag_hi[fr0:fr1], dtype=np.uint64)[keep].view(np.int64)[ord_m]
                        f_hi_off[i] = h_cur
                        f_hi_parts.append(hi)
                        h_cur += nf

        return {
            "n_mols": N,
            "fp_idx": np.concatenate(fp_idx_parts) if fp_idx_parts else np.zeros(0, dtype=np.int16),
            "fp_val": np.concatenate(fp_val_parts) if fp_val_parts else np.zeros(0, dtype=np.uint8),
            "fp_row": np.concatenate(fp_row_parts) if fp_row_parts else np.zeros(0, dtype=np.int32),
            "g_feat": g_feat,
            "g_kind": g_kind,
            "g_mol": g_mol,
            "g_bond_pos": g_bond_pos,
            "g_bond": g_bond,
            "g_mol_tok": g_mol_tok,
            "g_tok": g_tok,
            "g_len": g_len,
            "mol_bond_adj": bond_adj,
            "f_start": f_start,
            "f_len": f_len,
            "f_hi_off": f_hi_off,
            "f_lo": np.concatenate(f_lo_parts) if f_lo_parts else np.zeros(1, dtype=np.int64),
            "f_hi": np.concatenate(f_hi_parts) if f_hi_parts else np.zeros(1, dtype=np.int64),
            "f_cuts": np.concatenate(f_cuts_parts) if f_cuts_parts else np.zeros(1, dtype=np.uint8),
            "f_masses": np.concatenate(f_mass_parts) if f_mass_parts else np.zeros(1, dtype=np.float64),
        }


def _load_adduct_deltas(adducts_path: Path | None = None) -> np.ndarray:
    if adducts_path is not None:
        from casmi.spectra import AdductVocab

        adducts = AdductVocab([ln.strip() for ln in adducts_path.read_text().splitlines() if ln.strip()])
    else:
        adducts = SpectrumStore(ROOT / "data/corpus/spectra_store").adducts
    n = len(adducts.charge)
    out = np.full((n, 2), np.nan, dtype=np.float64)
    for a in range(n):
        out[a] = ion_deltas(int(adducts.charge[a]), float(adducts.carrier_mass[a]))
    return out


@torch.no_grad()
def score_panel_with_cache(
    model: TreeCrossFormer,
    queries_df: pl.DataFrame,
    cands_df: pl.DataFrame,
    spectra_dir: Path,
    packed_dir: Path,
    fp_sidecar_dir: Path,
    device: torch.device,
    *,
    id_col: str = "qid",
    row_col: str = "row",
    chunk_cands: int = 32,
    batch_queries: int = 8,
    eval_s_max: int = 8,
    eval_p_max: int = 128,
    trunc_top30: bool = False,
    sort_scans: bool = True,
    disable_tree_bias: bool = False,
    disable_mist_bias: bool = False,
    library_sidecar: LibrarySidecar | None = None,
    c1_store: C1CandidateStore | None = None,
    return_h_base: bool = False,
    adducts_path: Path | None = None,
    tta_enabled: bool = False,
) -> tuple[pl.DataFrame, np.ndarray | None, dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]]:
    """Score any eval panel with TreeCrossFormer, optionally caching `h_base` and running full-bag copy-closed RAG."""
    cfg = model.cfg
    P = max(cfg.p_max, int(eval_p_max))
    S = max(cfg.s_max, int(eval_s_max))
    A = max(cfg.a_max, 96)
    denoise_cfg = DenoiseConfig.from_mode(getattr(cfg, "denoise_mode", "raw"))
    need_cache = bool(return_h_base or (library_sidecar is not None and model.lib_readout is not None))
    mols = PackedEvalMols(packed_dir, fp_sidecar_dir)
    add_deltas = _load_adduct_deltas(adducts_path)

    sp_off = np.load(spectra_dir / "off.npy", mmap_mode="r")
    sp_mz = np.load(spectra_dir / "mz.npy", mmap_mode="r")
    sp_w = np.load(spectra_dir / "w.npy", mmap_mode="r")
    sp_pmz = np.load(spectra_dir / "precursor_mz.npy", mmap_mode="r")
    sp_add = np.load(spectra_dir / "adduct_id.npy", mmap_mode="r")
    sp_ce = np.load(spectra_dir / "ce.npy", mmap_mode="r")
    sp_chg = np.load(spectra_dir / "charge.npy", mmap_mode="r") if (spectra_dir / "charge.npy").exists() else None

    if device.type == "cuda":
        from casmi.kernels.fragment_match import log1p_table, match_fragments

        log1p_t = log1p_table(device)
    else:
        log1p_t = None

    q_map = {row[id_col]: row["spectra"] for row in queries_df.select(id_col, "spectra").iter_rows(named=True)}
    cands_with_idx = cands_df.with_row_index("_out_idx")
    has_formula = "formula" in cands_with_idx.columns
    if not has_formula:
        cands_with_idx = cands_with_idx.with_columns(pl.lit("").alias("formula"))

    groups = (
        cands_with_idx.group_by([id_col, "formula"], maintain_order=True)
        .agg(pl.col("_out_idx"), pl.col(row_col))
    )
    g_qids = groups[id_col].to_list()
    g_forms = groups["formula"].to_list()
    g_oidx = groups["_out_idx"].to_list()
    g_rows = groups[row_col].to_list()
    f_vecs = formula_counts(g_forms)

    scores = np.full(cands_df.height, np.nan, dtype=np.float32)
    bi_scores = np.full(cands_df.height, np.nan, dtype=np.float32)
    expl_all = np.zeros(cands_df.height, dtype=np.float32) if need_cache else None
    h_base_all = np.zeros((cands_df.height, cfg.d_cross), dtype=np.float16) if (need_cache and not tta_enabled) else None
    h_base_views: list[np.ndarray] | None = None
    expl_views: list[np.ndarray] | None = None
    bag_peaks: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}

    eff_c = max(16, chunk_cands)
    formula_context = cfg.use_peak_comp or (cfg.use_comparative and cfg.comp_same_formula_only)
    work_items: list[tuple[int, np.ndarray, np.ndarray]] = []
    for gi in range(len(g_qids)):
        oi = np.asarray(g_oidx[gi], dtype=np.int64)
        rw = np.asarray(g_rows[gi], dtype=np.int64)
        group_chunk = len(oi) if formula_context else eff_c
        for c0 in range(0, len(oi), group_chunk):
            work_items.append((gi, oi[c0 : c0 + group_chunk], rw[c0 : c0 + group_chunk]))
    # Bucket by candidate width (avoids padding C=2 groups to C=80!) while sweeping packed rows monotonically per bucket.
    if len(work_items) > batch_queries:
        work_items.sort(key=lambda item: (len(item[1]) // 8, int(item[2].min()) if len(item[2]) > 0 else 0))

    def _prep_chunk(chunk: list[tuple[int, np.ndarray, np.ndarray]]) -> tuple:
        B_q = len(chunk)
        C = max(len(x[1]) for x in chunk)

        all_rows = np.unique(np.concatenate([x[2] for x in chunk]))
        r2m = {int(r): i for i, r in enumerate(all_rows.tolist())}
        mol_pack = mols.gather_molecules(all_rows, a_max=A, max_cuts=2)

        cand_mol = np.zeros((B_q, C), dtype=np.int64)
        cand_valid = np.zeros((B_q, C), dtype=np.bool_)
        peak_sid_np = np.full((B_q, P), -1, dtype=np.int64)
        peak_lpos_np = np.full((B_q, P), -1, dtype=np.int64)
        mz = np.zeros((B_q, P), dtype=np.float64)
        pmz = np.zeros((B_q, P), dtype=np.float32)
        w = np.zeros((B_q, P), dtype=np.float32)
        peak_valid = np.zeros((B_q, P), dtype=np.bool_)
        scan_idx = np.zeros((B_q, P), dtype=np.int64)
        adduct = np.zeros((B_q, P), dtype=np.int64)
        polarity = np.zeros((B_q, P), dtype=np.int64)
        ce = np.full((B_q, P, MAX_CE_VALUES), np.nan, dtype=np.float32)
        ann = np.zeros((B_q, P, N_ANN), dtype=np.int16)

        s_valid = np.zeros((B_q, S), dtype=np.bool_)
        s_add = np.zeros((B_q, S), dtype=np.int64)
        s_pol = np.zeros((B_q, S), dtype=np.int64)
        s_ce = np.full((B_q, S, MAX_CE_VALUES), np.nan, dtype=np.float32)
        s_energy = np.zeros((B_q, S, 4), dtype=np.float32)
        s_deltas = np.full((B_q, S, 2), np.nan, dtype=np.float64)

        for bi, (gi, _oi, rw) in enumerate(chunk):
            nc = len(rw)
            cand_mol[bi, :nc] = [r2m[int(r)] for r in rw.tolist()]
            cand_valid[bi, :nc] = True
            sids = list(q_map.get(g_qids[gi], ()))
            # Sort by (pol, adduct, ce_mean, -n_peaks, sid) before striding so dual-pol / multi-CE bags span full spread!
            if sort_scans and len(sids) > 1:
                def _sk(s_id: int) -> tuple[int, int, float, int, int]:
                    chg_x = int(sp_chg[s_id]) if sp_chg is not None else 1
                    pol_x = 1 if chg_x > 0 else (0 if chg_x < 0 else 2)
                    ce_v = sp_ce[s_id]
                    ce_arr = np.atleast_1d(np.asarray(ce_v, dtype=np.float64))
                    fin = ce_arr[np.isfinite(ce_arr) & (ce_arr > 0.0)]
                    n_pk = int(sp_off[s_id + 1] - sp_off[s_id])
                    return (pol_x, int(sp_add[s_id]), float(fin.mean()) if len(fin) else -1.0, -n_pk, int(s_id))

                sids = sorted(sids, key=_sk)
            if len(sids) > S:
                pick = np.linspace(0, len(sids) - 1, S).round().astype(np.int64)
                sids = [sids[int(k)] for k in pick]
            n_sc = len(sids)
            if n_sc == 0:
                continue
            p_cur = 0
            fvec = f_vecs[gi]
            for s_i, sid in enumerate(sids):
                lo, hi = int(sp_off[sid]), int(sp_off[sid + 1])
                if hi <= lo:
                    continue
                p_mz = np.asarray(sp_mz[lo:hi], dtype=np.float64)
                p_w = np.asarray(sp_w[lo:hi], dtype=np.float32)
                p_w = np.maximum(p_w, 0.0)
                lpos = np.arange(hi - lo, dtype=np.int64)
                w_sum = float(p_w.sum())
                if w_sum <= 0:
                    continue
                pmz_s = float(sp_pmz[sid])
                add_s = int(sp_add[sid])
                chg_s = int(sp_chg[sid]) if sp_chg is not None else 1
                if denoise_cfg.enabled:
                    p_mz, p_w, keep_dn = denoise_scan(
                        p_mz, p_w, pmz_s, denoise_cfg, charge=chg_s if chg_s != 0 else 1
                    )
                    lpos = lpos[keep_dn]
                if trunc_top30 and len(p_w) > 30:
                    top_i = np.argpartition(p_w, -30)[-30:]
                    keep = top_i[p_w[top_i] >= 0.10 * p_w.max()]
                    if len(keep) < 2:
                        keep = top_i
                    keep.sort()
                    p_mz, p_w, lpos = p_mz[keep], p_w[keep], lpos[keep]

                rem_scans = max(1, n_sc - s_i)
                quota_i = (P - p_cur) // rem_scans if s_i < n_sc - 1 else (P - p_cur)
                take = min(len(p_w), quota_i)
                if len(p_w) > take:
                    sel = np.argpartition(p_w, -take)[-take:]
                    sel.sort()
                    p_mz, p_w, lpos = p_mz[sel], p_w[sel], lpos[sel]
                n_take = len(p_w)
                if n_take == 0 or p_cur + n_take > P:
                    continue
                p_w = p_w / max(float(p_w.sum()), 1e-8)

                pol_s = 1 if chg_s > 0 else (0 if chg_s < 0 else 2)
                ce_raw = sp_ce[sid]
                ce_s = np.full(MAX_CE_VALUES, np.nan, dtype=np.float32)
                if np.ndim(ce_raw) == 0:
                    ce_s[0] = float(ce_raw)
                else:
                    l_c = min(len(ce_raw), MAX_CE_VALUES)
                    ce_s[:l_c] = ce_raw[:l_c]
                ce_s = np.where(np.isfinite(ce_s) & (ce_s > 0.0), ce_s, np.nan).astype(np.float32)

                dlt = (
                    add_deltas[add_s]
                    if (0 <= add_s < len(add_deltas) and np.isfinite(add_deltas[add_s, 0]))
                    else ion_deltas(chg_s if chg_s != 0 else 1, np.nan)
                )
                s_valid[bi, s_i] = True
                s_add[bi, s_i] = max(add_s, 0)
                s_pol[bi, s_i] = pol_s
                s_ce[bi, s_i] = ce_s
                s_energy[bi, s_i] = _scan_energy_features(p_mz, p_w, pmz_s)
                s_deltas[bi, s_i] = dlt

                sl = slice(p_cur, p_cur + n_take)
                mz[bi, sl] = p_mz
                pmz[bi, sl] = pmz_s
                w[bi, sl] = p_w
                peak_valid[bi, sl] = True
                scan_idx[bi, sl] = s_i
                adduct[bi, sl] = max(add_s, 0)
                polarity[bi, sl] = pol_s
                ce[bi, sl] = ce_s
                peak_sid_np[bi, sl] = int(sid)
                peak_lpos_np[bi, sl] = lpos
                if fvec.sum() > 0:
                    ann_sub = np.zeros((n_take, N_ANN), dtype=np.int16)
                    annotate(fvec, p_mz, dlt, ann_sub)
                    ann[bi, sl] = ann_sub
                p_cur += n_take

        return (
            chunk, B_q, C, mol_pack, cand_mol, cand_valid, peak_sid_np, peak_lpos_np,
            mz, pmz, w, peak_valid, scan_idx, adduct, polarity, ce, ann,
            s_valid, s_add, s_pol, s_ce, s_energy, s_deltas,
        )

    if formula_context:
        chunks_all = []
        pending = []
        width = 0
        for item in work_items:
            item_width = len(item[1])
            padded_pairs = max(width, item_width) * (len(pending) + 1)
            if pending and (len(pending) == batch_queries or padded_pairs > eff_c * batch_queries):
                chunks_all.append(pending)
                pending, width = [], 0
            pending.append(item)
            width = max(width, item_width)
        if pending:
            chunks_all.append(pending)
    else:
        chunks_all = [work_items[w0 : w0 + batch_queries] for w0 in range(0, len(work_items), batch_queries)]
    n_chunks = len(chunks_all)
    t_score0 = time.monotonic()
    n_pref = 1 if (device.type == "cuda" and n_chunks >= 8) else 0

    def _iter_prepared():
        if n_pref == 0:
            for ch in chunks_all:
                yield _prep_chunk(ch)
            return
        with ThreadPoolExecutor(max_workers=n_pref) as ex:
            q_futs: deque = deque()
            it = iter(chunks_all)
            for _ in range(min(2, n_chunks)):
                q_futs.append(ex.submit(_prep_chunk, next(it)))
            while q_futs:
                res = q_futs.popleft().result()
                nxt = next(it, None)
                if nxt is not None:
                    q_futs.append(ex.submit(_prep_chunk, nxt))
                yield res

    for ch_i, (
        chunk, B_q, C, mol_pack, cand_mol, cand_valid, peak_sid_np, peak_lpos_np,
        mz, pmz, w, peak_valid, scan_idx, adduct, polarity, ce, ann,
        s_valid, s_add, s_pol, s_ce, s_energy, s_deltas,
    ) in enumerate(_iter_prepared(), start=1):
        if need_cache:
            for bi, (gi, _oi, _rw) in enumerate(chunk):
                qid_k = int(g_qids[gi])
                if qid_k not in bag_peaks:
                    bag_peaks[qid_k] = (
                        peak_sid_np[bi].copy(),
                        peak_lpos_np[bi].copy(),
                        w[bi].copy(),
                        peak_valid[bi].copy(),
                    )

        batch = {
            "n_mols": mol_pack["n_mols"],
            "cand_mol": torch.from_numpy(cand_mol).to(device),
            "cand_valid": torch.from_numpy(cand_valid).to(device),
            "mz": torch.from_numpy(mz).to(device),
            "pmz": torch.from_numpy(pmz).to(device),
            "w": torch.from_numpy(w).to(device),
            "peak_valid": torch.from_numpy(peak_valid).to(device),
            "scan_idx": torch.from_numpy(scan_idx).to(device),
            "adduct": torch.from_numpy(adduct).to(device),
            "polarity": torch.from_numpy(polarity).to(device),
            "ce": torch.from_numpy(ce).to(device),
            "ann": torch.from_numpy(ann).to(device),
            "s_valid": torch.from_numpy(s_valid).to(device),
            "s_add": torch.from_numpy(s_add).to(device),
            "s_pol": torch.from_numpy(s_pol).to(device),
            "s_ce": torch.from_numpy(s_ce).to(device),
            "s_energy": torch.from_numpy(s_energy).to(device),
            "mol_n_frags": torch.from_numpy(mol_pack["f_len"].astype(np.float32)).to(device),
            **{
                k: torch.from_numpy(mol_pack[k]).to(device)
                for k in (
                    "fp_idx", "fp_val", "fp_row", "g_feat", "g_kind", "g_mol",
                    "g_bond_pos", "g_bond", "g_mol_tok", "g_tok", "g_len", "mol_bond_adj",
                )
            },
        }

        frag_code = torch.zeros((B_q, C, P), dtype=torch.uint8, device=device)
        frag_stat = torch.zeros((B_q, C, P, N_FRAGMENT_STATS), dtype=torch.float32, device=device)
        frag_atoms = torch.zeros((B_q, C, P, A), dtype=torch.bool, device=device)
        if device.type == "cuda" and mol_pack["f_len"].sum() > 0:
            f_start_t = torch.from_numpy(mol_pack["f_start"]).to(device)
            f_len_t = torch.from_numpy(mol_pack["f_len"]).to(device)
            f_hi_off_t = torch.from_numpy(mol_pack["f_hi_off"]).to(device)
            f_lo_t = torch.from_numpy(mol_pack["f_lo"]).to(device)
            f_hi_t = torch.from_numpy(mol_pack["f_hi"]).to(device)
            f_cuts_t = torch.from_numpy(mol_pack["f_cuts"]).to(device)
            f_masses_t = torch.from_numpy(mol_pack["f_masses"]).to(device)
            s_deltas_t = torch.from_numpy(s_deltas).to(device)
            s_ok = batch["s_valid"] & (~torch.isnan(s_deltas_t[..., 0]))
            for s_i in range(S):
                active_b = torch.nonzero(s_ok[:, s_i], as_tuple=False).squeeze(-1)
                if active_b.numel() == 0:
                    continue
                is_s = batch["peak_valid"][active_b] & (batch["scan_idx"][active_b] == s_i)
                if not is_s.any():
                    continue
                Ba = active_b.numel()
                q_mz = torch.where(is_s, batch["mz"][active_b], torch.full_like(batch["mz"][active_b], -1e9)).contiguous()
                n_q = torch.full((Ba,), P, dtype=torch.int32, device=device)
                deltas_s = s_deltas_t[active_b, s_i].contiguous()
                pair_bc = torch.nonzero(batch["cand_valid"][active_b], as_tuple=False)
                if pair_bc.numel() == 0:
                    continue
                p_b, p_c = pair_bc[:, 0], pair_bc[:, 1]
                p_mol = batch["cand_mol"][active_b[p_b], p_c].to(torch.int32)
                p_spec = p_b.to(torch.int32)
                p_dest = torch.arange(len(p_b), dtype=torch.int32, device=device)
                o_code = torch.zeros((len(p_b), P), dtype=torch.uint8, device=device)
                o_atoms = torch.zeros((len(p_b), P, MAX_ATOMS), dtype=torch.uint8, device=device)
                o_stat = torch.zeros((len(p_b), P, N_FRAGMENT_STATS), dtype=torch.float32, device=device)
                match_fragments(
                    p_mol, p_spec, p_dest, f_start_t, f_len_t, f_start_t, f_hi_off_t,
                    f_masses_t, f_cuts_t, f_lo_t, f_hi_t, q_mz, n_q, deltas_s, log1p_t,
                    o_code, o_atoms, o_stat, TOL_PPM, TOL_ABS,
                )
                b_glob = active_b[p_b]
                m_s = is_s[p_b]
                frag_code[b_glob, p_c] = torch.where(m_s, o_code, frag_code[b_glob, p_c])
                frag_stat[b_glob, p_c] = torch.where(m_s[..., None], o_stat, frag_stat[b_glob, p_c])
                frag_atoms[b_glob, p_c] = torch.where(m_s[..., None], o_atoms[..., :A].bool(), frag_atoms[b_glob, p_c])

        batch["frag_code"] = frag_code
        batch["frag_stat"] = frag_stat
        batch["frag_atoms"] = frag_atoms

        from casmi.device import inference_autocast_dtype

        amp_dt = inference_autocast_dtype(device, fp32=False)
        cand_formula_id = None
        if formula_context and has_formula:
            # Each work item holds one complete (query, formula) group.
            group_ids = torch.tensor([gi for gi, _, _ in chunk], device=device)
            cand_formula_id = group_ids[:, None].expand(B_q, C)
        if tta_enabled:
            from casmi.treecross.tta import TREECROSS_PROD_V1_SPECS, score_treecross_tta_prod_v1

            with torch.autocast(device.type, dtype=amp_dt, enabled=(device.type == "cuda" and amp_dt is not None)):
                sc_t, bi_t, h_list, ex_list = score_treecross_tta_prod_v1(
                    model,
                    batch,
                    enabled=True,
                    cand_formula_id=cand_formula_id,
                    disable_tree_bias=disable_tree_bias,
                    disable_mist_bias=disable_mist_bias,
                    return_per_view_h=need_cache,
                    return_per_view_expl=need_cache,
                )
            sc_np = sc_t.float().cpu().numpy()
            bi_np = bi_t.float().cpu().numpy()
            hb_views_np = [hb.to(torch.float16).cpu().numpy() for _, hb in h_list] if (need_cache and h_list) else None
            ex_views_np = [ex.float().cpu().numpy() for _, ex in ex_list] if (need_cache and ex_list) else None
            if need_cache and hb_views_np is not None:
                if h_base_views is None:
                    h_base_views = [
                        np.zeros((cands_df.height, cfg.d_cross), dtype=np.float16) for _ in TREECROSS_PROD_V1_SPECS
                    ]
                if ex_views_np is not None and expl_views is None:
                    expl_views = [
                        np.zeros(cands_df.height, dtype=np.float32) for _ in TREECROSS_PROD_V1_SPECS
                    ]
                for bi, (_gi, oi, _rw) in enumerate(chunk):
                    scores[oi] = sc_np[bi, : len(oi)]
                    bi_scores[oi] = bi_np[bi, : len(oi)]
                    for v_i, hbv in enumerate(hb_views_np):
                        h_base_views[v_i][oi] = hbv[bi, : len(oi)]
                    if expl_views is not None and ex_views_np is not None:
                        w_ex = np.zeros(len(oi), dtype=np.float32)
                        for v_i, ((_, w_v), exv) in enumerate(zip(TREECROSS_PROD_V1_SPECS, ex_views_np, strict=True)):
                            expl_views[v_i][oi] = exv[bi, : len(oi)]
                            w_ex += float(w_v) * exv[bi, : len(oi)]
                        if expl_all is not None:
                            expl_all[oi] = w_ex
            else:
                for bi, (_gi, oi, _rw) in enumerate(chunk):
                    scores[oi] = sc_np[bi, : len(oi)]
                    bi_scores[oi] = bi_np[bi, : len(oi)]
        else:
            with torch.autocast(device.type, dtype=amp_dt, enabled=(device.type == "cuda" and amp_dt is not None)):
                out = model(
                    batch,
                    cand_formula_id=cand_formula_id,
                    disable_tree_bias=disable_tree_bias,
                    disable_mist_bias=disable_mist_bias,
                    return_h=need_cache,
                )
            sc_np = out.score.float().cpu().numpy()
            zm_c = out.z_mol[batch["cand_mol"].clamp(0, out.z_mol.shape[0] - 1)]
            bi_np = (out.z_spec[:, None, :] * zm_c).sum(dim=-1).float().cpu().numpy()
            hb_np = out.h_base.to(torch.float16).cpu().numpy() if (need_cache and out.h_base is not None) else None
            ex_np = out.explained_bag.float().cpu().numpy() if (need_cache and out.explained_bag is not None) else None
            for bi, (_gi, oi, _rw) in enumerate(chunk):
                scores[oi] = sc_np[bi, : len(oi)]
                bi_scores[oi] = bi_np[bi, : len(oi)]
                if h_base_all is not None and hb_np is not None:
                    h_base_all[oi] = hb_np[bi, : len(oi)]
                if expl_all is not None and ex_np is not None:
                    expl_all[oi] = ex_np[bi, : len(oi)]

        if n_chunks >= 200 and (ch_i % max(1, n_chunks // 5) == 0 or ch_i == n_chunks):
            el = time.monotonic() - t_score0
            print(f"  score_panel progress: {ch_i}/{n_chunks} chunks ({100.0 * ch_i / n_chunks:.0f}%) in {el:.1f}s", flush=True)

    out_df = cands_df.with_columns(pl.Series("tc_score", scores), pl.Series("tc_bi", bi_scores))
    if expl_all is not None:
        out_df = out_df.with_columns(pl.Series("tc_expl", expl_all))

    # Full-bag copy-closed RAG pass over ALL candidates & formulas of each bag (zero chunk-boundary distortion!)
    has_rag_cache = (h_base_views is not None) if tta_enabled else (h_base_all is not None)
    if library_sidecar is not None and model.lib_readout is not None and has_rag_cache:
        rag_scores = np.full(cands_df.height, np.nan, dtype=np.float32)
        b_all = cands_df[id_col].to_numpy().astype(np.int64)
        r_all = cands_df[row_col].to_numpy().astype(np.int64)
        f_list = cands_df["formula"].fill_null("").to_list() if "formula" in cands_df.columns else [""] * cands_df.height
        f2i: dict[str, int] = {}
        f_all = np.empty(len(f_list), dtype=np.int64)
        for i, fv in enumerate(f_list):
            if not fv:
                f_all[i] = -1
                continue
            v = f2i.get(fv)
            if v is None:
                v = len(f2i)
                f2i[fv] = v
            f_all[i] = v
        ord_b = np.argsort(b_all, kind="mergesort")
        b_s = b_all[ord_b]
        if len(b_s) == 0:
            bag_groups: list[tuple[int, np.ndarray]] = []
        else:
            st = np.flatnonzero(np.r_[True, np.diff(b_s) != 0])
            en = np.r_[st[1:], len(b_s)]
            bag_groups = [(int(b_s[s_i]), ord_b[s_i:e_i]) for s_i, e_i in zip(st.tolist(), en.tolist(), strict=True)]

        view_triples: list[tuple[float, np.ndarray, np.ndarray | None]]
        if tta_enabled and h_base_views is not None:
            from casmi.treecross.tta import TREECROSS_PROD_V1_SPECS

            view_triples = [
                (w, hbv, expl_views[v_i] if expl_views is not None else expl_all)
                for v_i, ((_, w), hbv) in enumerate(zip(TREECROSS_PROD_V1_SPECS, h_base_views, strict=True))
            ]
        else:
            assert h_base_all is not None
            view_triples = [(1.0, h_base_all, expl_all)]

        rag_bs = 16
        for g0 in range(0, len(bag_groups), rag_bs):
            sub_g = bag_groups[g0 : g0 + rag_bs]
            B = len(sub_g)
            C_b = max(len(idx) for _, idx in sub_g)
            bag_ids_np = np.full((B,), -1, dtype=np.int64)
            cand_rows_np = np.full((B, C_b), -1, dtype=np.int64)
            cand_valid_np = np.zeros((B, C_b), dtype=bool)
            fid_np = np.full((B, C_b), -1, dtype=np.int64)
            p_sid_np = np.full((B, P), -1, dtype=np.int64)
            p_lpos_np = np.full((B, P), -1, dtype=np.int64)
            p_w_np = np.zeros((B, P), dtype=np.float32)
            p_val_np = np.zeros((B, P), dtype=bool)
            for j, (bid, idx) in enumerate(sub_g):
                nc = len(idx)
                bag_ids_np[j] = bid
                cand_rows_np[j, :nc] = r_all[idx]
                cand_valid_np[j, :nc] = True
                fid_np[j, :nc] = f_all[idx]
                if bid in bag_peaks:
                    ps, plp, pw, pv = bag_peaks[bid]
                    p_sid_np[j, : len(ps)] = ps
                    p_lpos_np[j, : len(plp)] = plp
                    p_w_np[j, : len(pw)] = pw
                    p_val_np[j, : len(pv)] = pv
            ev_cpu = assemble_sidecar_for_treecross(library_sidecar, bag_ids_np, cand_rows_np, p_sid_np, p_lpos_np, p_val_np)
            if c1_store is not None:
                ev_cpu = attach_c1_features(ev_cpu, c1_store.assemble(bag_ids_np, cand_rows_np))
            ev = move_library(ev_cpu, device)
            p_val_t = torch.from_numpy(p_val_np).to(device)
            c_val_t = torch.from_numpy(cand_valid_np).to(device)
            p_w_t = torch.from_numpy(p_w_np).to(device)
            fid_t = torch.from_numpy(fid_np).to(device)
            sc0_t = None
            if not tta_enabled:
                sc0_b = np.zeros((B, C_b), dtype=np.float32)
                for j, (_bid, idx) in enumerate(sub_g):
                    sc0_b[j, : len(idx)] = scores[idx]
                sc0_t = torch.from_numpy(sc0_b).to(device)
            acc_np = np.zeros((B, C_b), dtype=np.float32)
            for weight_v, h_src, ex_src in view_triples:
                h_np = np.zeros((B, C_b, cfg.d_cross), dtype=np.float16)
                for j, (_bid, idx) in enumerate(sub_g):
                    h_np[j, : len(idx)] = h_src[idx]
                expl_t = None
                if ex_src is not None:
                    ex_b = np.zeros((B, C_b), dtype=np.float32)
                    for j, (_bid, idx) in enumerate(sub_g):
                        ex_b[j, : len(idx)] = ex_src[idx]
                    expl_t = torch.from_numpy(ex_b).to(device)
                sc_r, _ = apply_rag_head(
                    model,
                    torch.from_numpy(h_np).to(device),
                    ev,
                    p_val_t,
                    c_val_t,
                    p_w_t,
                    cand_formula_id=fid_t,
                    score_0=sc0_t,
                    explained_bag=expl_t,
                )
                acc_np += float(weight_v) * sc_r.float().cpu().numpy()
            for j, (_bid, idx) in enumerate(sub_g):
                rag_scores[idx] = acc_np[j, : len(idx)]
        out_df = out_df.with_columns(pl.Series("tc_rag_score", rag_scores))

    return out_df, (h_base_all if return_h_base else None), bag_peaks


@torch.no_grad()
def score_panel(
    model: TreeCrossFormer,
    queries_df: pl.DataFrame,
    cands_df: pl.DataFrame,
    spectra_dir: Path,
    packed_dir: Path,
    fp_sidecar_dir: Path,
    device: torch.device,
    *,
    id_col: str = "qid",
    row_col: str = "row",
    chunk_cands: int = 32,
    batch_queries: int = 8,
    eval_s_max: int = 8,
    eval_p_max: int = 128,
    trunc_top30: bool = False,
    sort_scans: bool = True,
    disable_tree_bias: bool = False,
    disable_mist_bias: bool = False,
    library_sidecar: LibrarySidecar | None = None,
    c1_store: C1CandidateStore | None = None,
    adducts_path: Path | None = None,
    tta_enabled: bool = False,
) -> pl.DataFrame:
    df, _, _ = score_panel_with_cache(
        model,
        queries_df,
        cands_df,
        spectra_dir,
        packed_dir,
        fp_sidecar_dir,
        device,
        id_col=id_col,
        row_col=row_col,
        chunk_cands=chunk_cands,
        batch_queries=batch_queries,
        eval_s_max=eval_s_max,
        eval_p_max=eval_p_max,
        trunc_top30=trunc_top30,
        sort_scans=sort_scans,
        disable_tree_bias=disable_tree_bias,
        disable_mist_bias=disable_mist_bias,
        library_sidecar=library_sidecar,
        c1_store=c1_store,
        return_h_base=False,
        adducts_path=adducts_path,
        tta_enabled=tta_enabled,
    )
    return df


def _mrr25_denom(df: pl.DataFrame, q_col: str, t_col: str, sc_col: str, denom: int) -> float:
    r = df.with_columns(pl.col(sc_col).fill_nan(-1e9).fill_null(-1e9).rank(method="average", descending=True).over(q_col).alias("_rk"))
    t = r.filter(pl.col(t_col)).group_by(q_col).agg(pl.col("_rk").min().alias("_rk"))
    return float(t.select(pl.when(pl.col("_rk") <= 25).then(1.0 / pl.col("_rk")).otherwise(0.0).sum()).item()) / float(denom)


def run_eval_gate(
    ckpt_path: Path,
    out_dir: Path,
    *,
    include_np500: bool = True,
    include_w1: bool = True,
    include_h1: bool = True,
    eval_s_max: int = 8,
    eval_p_max: int = 128,
    sort_scans: bool = True,
    rag_eval: bool = False,
    warm_start: bool = False,
    use_peak_comp: bool | None = None,
    use_comparative: bool | None = None,
    comp_same_formula_only: bool | None = None,
) -> dict:
    t0 = time.monotonic()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    mc = dict(ck["model_config"])
    mc.setdefault("use_cleaved_bond", False)
    mc.setdefault("use_intensity_budget", False)
    mc.setdefault("use_yield_head", False)
    mc.setdefault("use_view_bridge", False)
    mc.setdefault("use_ssmax", False)
    mc.setdefault("use_p2a_hit_bias", False)
    mc.setdefault("frag_dropout", 0.0)
    mc.setdefault("use_library_rag", False)
    mc.setdefault("rag_dropout", 0.25)
    mc.setdefault("rag_direct_gate_scale", 2.0)
    mc.setdefault("grad_checkpoint_layers", False)
    if use_peak_comp is not None:
        mc["use_peak_comp"] = use_peak_comp
    if use_comparative is not None:
        mc["use_comparative"] = use_comparative
    if comp_same_formula_only is not None or (warm_start and "comp_same_formula_only" not in mc):
        mc["comp_same_formula_only"] = True if comp_same_formula_only is None else comp_same_formula_only
    mcfg = TreeCrossConfig.from_checkpoint(mc)
    model = TreeCrossFormer(mcfg).to(device)
    if warm_start:
        load_warm_start(model, ck["model"])
    else:
        model.load_state_dict(ck["model"])
    model.eval()
    use_rag = bool(rag_eval and model.lib_readout is not None)
    formula_context = mcfg.use_peak_comp or (mcfg.use_comparative and mcfg.comp_same_formula_only)
    out_dir.mkdir(parents=True, exist_ok=True)
    fp_root = ROOT / "data/tmp/gemini_20261125/fp_sidecars"
    flash_root = ROOT / "data/tmp/iso_rag_20261125/v4-flash-sidecars"
    results: dict = {
        "ckpt": str(ckpt_path),
        "step": ck.get("step"),
        "eval_s_max": eval_s_max,
        "eval_p_max": eval_p_max,
        "sort_scans": bool(sort_scans),
        "rag_eval": use_rag,
    }

    # 1. NP500/table & NP500/table_perm (kin2 top-64, strictly no-RAG for anti-shortcut gate) + B_tree=0 + 5-fold OOF fusion!
    if include_np500:
        arch = ROOT / "data/tmp/verifier_20261122/np500"
        np500_scored = {}
        for name in ("table", "table_perm"):
            tdir = arch / name
            qdf = pl.read_parquet(tdir / "queries.parquet")
            tdf = pl.read_parquet(tdir / "table.parquet").filter(pl.col("pool") == "db")
            prop = pl.read_parquet(tdir / "scores/kin2.parquet")
            sc_col = "score" if "score" in prop.columns else [c for c in prop.columns if c not in ("qid", "ik14", "row", "key")][0]
            jcols = [c for c in ("qid", "row", "ik14") if c in tdf.columns and c in prop.columns]
            sub = tdf.join(prop.select(*jcols, pl.col(sc_col).alias("_prop")), on=jcols, how="inner")
            sub = sub.with_columns(pl.col("_prop").rank(method="ordinal", descending=True).over("qid").alias("_prk")).filter(pl.col("_prk") <= 64)
            sc = score_panel(
                model, qdf, sub, tdir / "spectra", tdir / "packed", fp_root / "np500", device,
                chunk_cands=64, batch_queries=8, eval_s_max=eval_s_max, eval_p_max=eval_p_max, sort_scans=sort_scans,
            )
            sc.write_parquet(out_dir / f"np500_{name}_k64.parquet")
            np500_scored[name] = sc
            results[f"np500_{name}_k64"] = round(_mrr25_denom(sc, "qid", "is_true", "tc_score", 500), 5)
            results[f"np500_{name}_k64_bi"] = round(_mrr25_denom(sc, "qid", "is_true", "tc_bi", 500), 5)
            if name == "table":
                sc_notree = score_panel(
                    model, qdf, sub, tdir / "spectra", tdir / "packed", fp_root / "np500", device,
                    chunk_cands=64, batch_queries=8, eval_s_max=eval_s_max, eval_p_max=eval_p_max,
                    sort_scans=sort_scans, disable_tree_bias=True,
                )
                results["np500_table_k64_notree"] = round(_mrr25_denom(sc_notree, "qid", "is_true", "tc_score", 500), 5)

        # Compute within-query right-vs-perm Spearman & right-minus-perm contrast MRR!
        rt_df = np500_scored["table"].select("qid", "ik14", "is_true", pl.col("tc_score").alias("sc_right"))
        pm_df = np500_scored["table_perm"].select("qid", "ik14", pl.col("tc_score").alias("sc_perm"))
        rp = rt_df.join(pm_df, on=["qid", "ik14"], how="inner")
        rhos = []
        for _q, g in rp.group_by("qid"):
            if g.height >= 10:
                a, b = g["sc_right"].to_numpy(), g["sc_perm"].to_numpy()
                if np.std(a) > 1e-8 and np.std(b) > 1e-8:
                    rhos.append(float(spearmanr(a, b).statistic))
        rp = rp.with_columns((pl.col("sc_right") - pl.col("sc_perm")).alias("sc_contrast"))
        results["np500_right_perm_spearman_med"] = round(float(np.median(rhos)), 5) if rhos else None
        results["np500_contrast_mrr25"] = round(_mrr25_denom(rp, "qid", "is_true", "sc_contrast", 500), 5)
        results["perm_gate_pass"] = bool(results["np500_table_perm_k64"] <= 0.100)

        # 5-fold family-OOF fusion on NP500 with e2e_v7 (and kin2 + s1p_xe)!
        slots_p = ROOT / "data/tmp/setrank_20261124/cv/np500.slots.parquet"
        v7_p = ROOT / "data/tmp/gemini_20261125/e2e_v7/np500-table-k64.parquet"
        if slots_p.is_file() and v7_p.is_file():
            slots = pl.read_parquet(slots_p).rename({"score": "kin2"})
            qmeta = pl.read_parquet(ROOT / "data/tmp/setrank_20261124/cv/np500.queries.parquet").select("qid", "fold")
            v7 = pl.read_parquet(v7_p, columns=["qid", "ik14", "score"]).rename({"score": "e2e_v7"})
            tc = rt_df.group_by(["qid", "ik14"]).agg(pl.col("sc_right").max().alias("tc_score"))
            m = slots.join(v7.unique(subset=["qid", "ik14"]), on=["qid", "ik14"], how="left").join(tc, on=["qid", "ik14"], how="left").join(qmeta, on="qid", how="left")

            def _z(c):
                v = pl.col(c).cast(pl.Float64)
                v = pl.when(v.is_finite()).then(v)
                sd = v.std(ddof=0).over("qid")
                return pl.when(sd > 0).then((v - v.mean().over("qid")) / sd).otherwise(0.0).fill_null(0.0)

            def _oof(use_cols):
                X = np.column_stack([m.select(_z(c)).to_series().to_numpy() for c in use_cols])
                y = m["correct"].to_numpy().astype(bool)
                qids = m["qid"].to_numpy()
                folds = m["fold"].to_numpy().astype(np.int32)
                order = np.argsort(qids, kind="mergesort")
                inv = np.empty_like(order)
                inv[order] = np.arange(len(order))
                qo = qids[order]
                st = np.flatnonzero(np.r_[True, np.diff(qo) != 0])
                en = np.r_[st[1:], len(qo)]
                qf = folds[order[st]]
                Xo, yo = X[order], y[order]
                sl = [(s, e, qf[i]) for i, (s, e) in enumerate(zip(st, en, strict=True)) if yo[s:e].any()]
                oof = np.zeros(len(X))
                for vf in np.unique(folds):
                    tr = [(s, e) for s, e, f in sl if f != vf]
                    def lg(wv, _tr=tr):
                        loss = 0.05 * float(np.dot(wv, wv))
                        g = 0.10 * wv.copy()
                        for s, e in _tr:
                            z_ = Xo[s:e] @ wv
                            z_ -= z_.max()
                            p = np.exp(z_)
                            p /= p.sum()
                            yt = yo[s:e].astype(np.float64)
                            yt /= yt.sum()
                            loss -= float((yt * np.log(np.clip(p, 1e-12, 1.0))).sum())
                            g += Xo[s:e].T @ (p - yt)
                        return loss / len(_tr), g / len(_tr)
                    wv = minimize(lg, np.zeros(len(use_cols)), jac=True, method="L-BFGS-B").x
                    msk = folds[order] == vf
                    oof[msk] = Xo[msk] @ wv
                return round(_mrr25_denom(m.with_columns(pl.Series("_o", oof[inv])), "qid", "correct", "_o", 500), 5)

            results["np500_oof_v7_plus_tc"] = _oof(["e2e_v7", "tc_score"])
            results["np500_oof_v7_k2_tc"] = _oof(["e2e_v7", "kin2", "tc_score"])
            results["np500_oof_v7_k2_s1p_tc"] = _oof(["e2e_v7", "kin2", "s1p_xe", "tc_score"])

        # 1b. NP500-K128 copy-closed Flash v3 RAG eval (500 primary bags, BOTH norag & rag in one pass!)
        if use_rag:
            np_in = ROOT / "data/tmp/iso_rag_20261125/wide-donors/np500-k128-input"
            np_ev = ROOT / "data/tmp/iso_unified_20261124/eval/np500-k128"
            np_b = pl.read_parquet(np_in / "bags.parquet")
            np_c = pl.read_parquet(np_in / "lists_s3.parquet")
            np_lbl_b = pl.read_parquet(np_ev / "bags.parquet").filter(pl.col("variant") == "primary")
            np_lbl_c = pl.read_parquet(np_ev / "lists_s3.parquet", columns=["bag_id", "qid", "ik14", "is_true"])
            p_ids = np_lbl_b["bag_id"].implode()
            np_b = np_b.filter(pl.col("bag_id").is_in(p_ids))
            np_c = (
                np_c.filter(pl.col("bag_id").is_in(p_ids))
                .join(np_lbl_c, on=["bag_id", "qid", "ik14"], how="left")
                .with_columns(pl.col("is_true").fill_null(False))
            )
            np_sc_lib = LibrarySidecar.open(
                flash_root / "np500-k128-r25",
                np_in,
                np_in / "read-table/spectra",
                np_in / "read-table/packed",
                donor_readout=True,
                flash_analog=True,
            )
            np_k128_sc = score_panel(
                model, np_b, np_c, np_in / "read-table/spectra", np_in / "read-table/packed", fp_root / "np500", device,
                id_col="bag_id", chunk_cands=64, batch_queries=8, eval_s_max=eval_s_max, eval_p_max=eval_p_max,
                sort_scans=sort_scans, library_sidecar=np_sc_lib,
            )
            np_k128_sc.write_parquet(out_dir / "np500_k128.parquet")
            results["np500_k128_norag"] = round(_mrr25_denom(np_k128_sc, "bag_id", "is_true", "tc_score", np_lbl_b.height), 5)
            results["np500_k128_rag"] = round(_mrr25_denom(np_k128_sc, "bag_id", "is_true", "tc_rag_score", np_lbl_b.height), 5)
            results["np500_k128_bi"] = round(_mrr25_denom(np_k128_sc, "bag_id", "is_true", "tc_bi", np_lbl_b.height), 5)

    # 2. H1-K128 (0% CE, official 154 primary bags; norag + optional copy-closed Flash v3 RAG in one pass)
    if include_h1:
        h1_in = ROOT / "data/tmp/iso_rag_20261125/wide-donors/h1-k128-input"
        h1_ev = ROOT / "data/tmp/iso_unified_20261124/eval/h1-k128"
        h1_b = pl.read_parquet(h1_in / "bags.parquet")
        h1_c = pl.read_parquet(h1_in / "lists_s3.parquet")
        if formula_context and "formula" not in h1_c.columns:
            h1_form = pl.read_parquet(h1_in / "read-table/table.parquet", columns=["qid", "row", "formula"]).unique(
                subset=["qid", "row"]
            )
            h1_c = h1_c.join(
                h1_form.cast({"qid": h1_c.schema["qid"], "row": h1_c.schema["row"]}),
                on=["qid", "row"], how="left",
            )
        h1_lbl_b = pl.read_parquet(h1_ev / "bags.parquet").filter(pl.col("variant") == "primary")
        h1_lbl_c = pl.read_parquet(h1_ev / "lists_s3.parquet", columns=["bag_id", "qid", "ik14", "is_true"])
        prim_ids = h1_lbl_b["bag_id"].implode()
        h1_b = h1_b.filter(pl.col("bag_id").is_in(prim_ids))
        h1_c = h1_c.filter(pl.col("bag_id").is_in(prim_ids)).join(h1_lbl_c, on=["bag_id", "qid", "ik14"], how="left").with_columns(pl.col("is_true").fill_null(False))
        h1_lib = (
            LibrarySidecar.open(
                flash_root / "h1-k128-r25",
                h1_in,
                h1_in / "read-table/spectra",
                h1_in / "read-table/packed",
                donor_readout=True,
                flash_analog=True,
            )
            if use_rag
            else None
        )
        h1_sc = score_panel(
            model, h1_b, h1_c, h1_in / "read-table/spectra", h1_in / "read-table/packed", fp_root / "h1-k128", device,
            id_col="bag_id", chunk_cands=64, batch_queries=8, eval_s_max=eval_s_max, eval_p_max=eval_p_max,
            sort_scans=sort_scans, library_sidecar=h1_lib,
        )
        h1_sc.write_parquet(out_dir / "h1_k128.parquet")
        results["h1_k128_primary_154"] = round(_mrr25_denom(h1_sc, "bag_id", "is_true", "tc_score", h1_lbl_b.height), 5)
        results["h1_k128_primary_154_bi"] = round(_mrr25_denom(h1_sc, "bag_id", "is_true", "tc_bi", h1_lbl_b.height), 5)
        heavy_ids = h1_lbl_b.filter(pl.col("mass") >= 550)["bag_id"].implode()
        n_heavy = h1_lbl_b.filter(pl.col("mass") >= 550).height
        results["h1_k128_heavy"] = round(_mrr25_denom(h1_sc.filter(pl.col("bag_id").is_in(heavy_ids)), "bag_id", "is_true", "tc_score", n_heavy), 5)
        if use_rag and "tc_rag_score" in h1_sc.columns:
            results["h1_k128_primary_154_rag"] = round(_mrr25_denom(h1_sc, "bag_id", "is_true", "tc_rag_score", h1_lbl_b.height), 5)
            results["h1_k128_heavy_rag"] = round(_mrr25_denom(h1_sc.filter(pl.col("bag_id").is_in(heavy_ids)), "bag_id", "is_true", "tc_rag_score", n_heavy), 5)

    # 3. W1 (2,736 strict + 1,713 disjoint + W1 full/spec4_omni lift; norag + optional copy-closed Flash v3 RAG in one pass)
    if include_w1:
        w1_in = ROOT / "data/tmp/iso_rag_20261125/wide-donors/w1-input"
        w1_pk = ROOT / "data/tmp/iso_unified_20261124/w1-packed"
        w1_b = pl.read_parquet(w1_in / "bags.parquet")
        w1_c = pl.read_parquet(w1_in / "lists_s3.parquet")
        if "formula" not in w1_c.columns:
            rt_f = pl.read_parquet(w1_pk / "table.parquet", columns=["qid", "row", "formula"]).unique(subset=["qid", "row"])
            w1_c = w1_c.join(rt_f.cast({"qid": w1_c.schema["qid"], "row": w1_c.schema["row"]}), on=["qid", "row"], how="left")
        w1_lib = (
            LibrarySidecar.open(
                flash_root / "w1-r25",
                w1_in,
                w1_pk / "spectra",
                w1_pk / "packed",
                donor_readout=True,
                flash_analog=True,
            )
            if use_rag
            else None
        )
        w1_sc = score_panel(
            model, w1_b, w1_c, w1_pk / "spectra", w1_pk / "packed", fp_root / "w1", device,
            id_col="bag_id", chunk_cands=64, batch_queries=8, eval_s_max=eval_s_max, eval_p_max=eval_p_max,
            sort_scans=sort_scans, library_sidecar=w1_lib,
        )
        w1_sc.write_parquet(out_dir / "w1.parquet")

        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        from scripts.w1_autopsy.inputs import load
        from scripts.w1_autopsy.report import rank

        pack = load(ROOT / "data", include_v3=True)
        e2e_v7 = pl.read_parquet(ROOT / "data/tmp/gemini_20261125/e2e_v7/w1.parquet", columns=["bag_id", "qid", "ik14", "score"]).rename({"score": "e2e_v7"})

        def _eval_w1_col(col_name: str) -> dict:
            agg = w1_sc.group_by(["bag_id", "ik14"]).agg(pl.col(col_name).max().alias("tc_score"))
            df = pack.rows.join(e2e_v7, on=["bag_id", "qid", "ik14"], how="inner").join(agg, on=["bag_id", "ik14"], how="left").with_columns(pl.col("tc_score").fill_null(-10.0))
            z_tc = (pl.col("tc_score") - pl.col("tc_score").mean().over("bag_id")) / pl.col("tc_score").std(ddof=0).over("bag_id").clip(lower_bound=1e-6)
            df = df.with_columns(
                (pl.col("e2e_v7") + 0.5 * pl.col("e2e_v7").std(ddof=0).over("bag_id") * z_tc).alias("v7_plus_tc50"),
                (pl.col("full") + 0.25 * pl.col("full").std(ddof=0).over("bag_id") * z_tc).alias("full_plus_tc25"),
                (pl.col("noprov") + 0.5 * pl.col("noprov").std(ddof=0).over("bag_id") * z_tc).alias("noprov_plus_tc50"),
            )
            per = rank(pack.queries, df, ("tc_score", "e2e_v7", "v7_plus_tc50", "noprov", "noprov_plus_tc50", "full", "full_plus_tc25"))
            strict = per.filter("guarded")
            disj = strict.filter(~pl.col("any_candidate_identity_donor"))
            return {
                "strict_2736": {c: round(float(strict[c].mean()), 5) for c in ("tc_score", "e2e_v7", "v7_plus_tc50", "noprov", "noprov_plus_tc50", "full", "full_plus_tc25")},
                "disjoint_1713": {c: round(float(disj[c].mean()), 5) for c in ("tc_score", "e2e_v7", "v7_plus_tc50", "noprov", "noprov_plus_tc50", "full", "full_plus_tc25")},
                "pub_c2_disj": {c: round(float(disj.filter((pl.col("pool") == "pub") & (pl.col("cls") == "C2"))[c].mean()), 5) for c in ("tc_score", "e2e_v7", "v7_plus_tc50", "full", "full_plus_tc25")},
                "np_c2_disj": {c: round(float(disj.filter((pl.col("pool") == "np") & (pl.col("cls") == "C2"))[c].mean()), 5) for c in ("tc_score", "e2e_v7", "v7_plus_tc50", "full", "full_plus_tc25")},
            }

        results["w1"] = _eval_w1_col("tc_score")
        if use_rag and "tc_rag_score" in w1_sc.columns:
            results["w1_rag"] = _eval_w1_col("tc_rag_score")

    results["elapsed_s"] = round(time.monotonic() - t0, 1)
    (out_dir / "gate.json").write_text(json.dumps(results, indent=2) + "\n")
    print("TREECROSS GATE RESULT:", json.dumps(results, indent=2), flush=True)
    return results


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Evaluate TreeCrossFormer standalone & fusion gate")
    checkpoints = p.add_mutually_exclusive_group(required=True)
    checkpoints.add_argument("--ckpt", type=Path)
    checkpoints.add_argument(
        "--init-from", type=Path, help="Evaluate a pretrained checkpoint with zero-initialized additions",
    )
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--use-peak-comp", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--use-comparative", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--comp-same-formula-only", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--l2sp-weight", type=float, default=0.0, help="Training-only weight, must be zero for evaluation")
    p.add_argument("--no-np500", action="store_true")
    p.add_argument("--no-w1", action="store_true")
    p.add_argument("--no-h1", action="store_true")
    p.add_argument("--eval-s-max", type=int, default=8)
    p.add_argument("--eval-p-max", type=int, default=128)
    p.add_argument("--sort-scans", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--rag-eval", action="store_true")
    args = p.parse_args(argv)
    if args.l2sp_weight != 0.0:
        p.error("--l2sp-weight applies to training only")
    run_eval_gate(
        args.ckpt if args.init_from is None else args.init_from,
        args.out_dir,
        include_np500=not args.no_np500,
        include_w1=not args.no_w1,
        include_h1=not args.no_h1,
        eval_s_max=args.eval_s_max,
        eval_p_max=args.eval_p_max,
        sort_scans=bool(args.sort_scans),
        rag_eval=bool(args.rag_eval),
        warm_start=args.init_from is not None,
        use_peak_comp=args.use_peak_comp,
        use_comparative=args.use_comparative,
        comp_same_formula_only=args.comp_same_formula_only,
    )


if __name__ == "__main__":
    main()
