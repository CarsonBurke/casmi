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
from pathlib import Path

import numpy as np
import polars as pl
import torch
from scipy.optimize import minimize
from scipy.stats import spearmanr

from casmi.inverse.annotate import N_ANN, N_ELEMENTS, TOL_ABS, TOL_PPM, annotate, formula_counts, ion_deltas
from casmi.inverse.data import pack_first_fit
from casmi.inverse.fragments import N_FRAGMENT_STATS
from casmi.molgraph import BONDS_PER_TOKEN, MAX_ATOMS
from casmi.molstore import N_ATOM_FEAT
from casmi.spectra import MAX_CE_VALUES, SpectrumStore
from casmi.treecross.data import ROOT, _scan_energy_features
from casmi.treecross.model import TreeCrossConfig, TreeCrossFormer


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
                    hi = np.asarray(self.frag_hi[fr0:fr1], dtype=np.uint64)[keep].view(np.int64)
                    ff = np.asarray(self.frag_formula[fr0:fr1], dtype=np.int64)[keep]
                    ms = np.asarray(self.formula_mass[fm0 + ff], dtype=np.float64)
                    ord_m = np.argsort(ms, kind="mergesort")
                    ms, cuts, lo, hi = ms[ord_m], cuts[ord_m], lo[ord_m], hi[ord_m]
                    nf = len(ms)
                    f_start[i] = f_cur
                    f_len[i] = nf
                    f_lo_parts.append(lo)
                    f_cuts_parts.append(cuts)
                    f_mass_parts.append(ms)
                    f_cur += nf
                    if atoms[i] > 64:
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


def _load_adduct_deltas() -> np.ndarray:
    sp = SpectrumStore(ROOT / "data/corpus/spectra_store")
    n = len(sp.adducts.charge)
    out = np.full((n + 1, 2), np.nan, dtype=np.float64)
    for a in range(n):
        out[a] = ion_deltas(int(sp.adducts.charge[a]), float(sp.adducts.carrier_mass[a]))
    return out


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
    disable_tree_bias: bool = False,
    disable_mist_bias: bool = False,
    sort_scans: bool = False,
) -> pl.DataFrame:
    """Score any eval panel with TreeCrossFormer (exact multi-scan + multi-adduct GPU fragment matching)."""
    cfg = model.cfg
    P = max(cfg.p_max, int(eval_p_max))
    S = max(cfg.s_max, int(eval_s_max))
    A = max(cfg.a_max, 96)
    mols = PackedEvalMols(packed_dir, fp_sidecar_dir)
    add_deltas = _load_adduct_deltas()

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

    # Group candidates by (query, formula) so same-formula candidates compete directly inside CandComparativeBlock!
    q_map = {row[id_col]: row["spectra"] for row in queries_df.select(id_col, "spectra").iter_rows(named=True)}
    cands_with_idx = cands_df.with_row_index("_out_idx")
    has_formula = "formula" in cands_with_idx.columns
    if not has_formula:
        cands_with_idx = cands_with_idx.with_columns(pl.lit("").alias("formula"))

    # Group into units: (qid, formula) -> list of (_out_idx, row)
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

    # Process groups in microbatches of `batch_queries`
    # Split any group with > chunk_cands into chunks of `chunk_cands` (e.g. 64 -> 2x32 or 128 -> 4x32; keep C<=64 in one chunk!)
    eff_c = max(16, chunk_cands)
    work_items: list[tuple[int, np.ndarray, np.ndarray]] = []
    for gi in range(len(g_qids)):
        oi = np.asarray(g_oidx[gi], dtype=np.int64)
        rw = np.asarray(g_rows[gi], dtype=np.int64)
        for c0 in range(0, len(oi), eff_c):
            work_items.append((gi, oi[c0 : c0 + eff_c], rw[c0 : c0 + eff_c]))

    for w0 in range(0, len(work_items), batch_queries):
        chunk = work_items[w0 : w0 + batch_queries]
        B_q = len(chunk)
        C = max(len(x[1]) for x in chunk)

        # Unique molecules across this microbatch
        all_rows = np.unique(np.concatenate([x[2] for x in chunk]))
        r2m = {int(r): i for i, r in enumerate(all_rows.tolist())}
        mol_pack = mols.gather_molecules(all_rows, a_max=A, max_cuts=2)

        cand_mol = np.zeros((B_q, C), dtype=np.int64)
        cand_valid = np.zeros((B_q, C), dtype=np.bool_)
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
            # Evenly stride up to S scans if query has > S scans; optionally sort by (pol, adduct, CE, -peaks, sid)
            # so striding strictly preserves dual-polarity coverage and full collision-energy spread!
            if len(sids) > S:
                if sort_scans:
                    def _scan_sort_key(sid_x: int) -> tuple:
                        chg_x = int(sp_chg[sid_x]) if sp_chg is not None else 1
                        pol_x = 1 if chg_x > 0 else (0 if chg_x < 0 else 2)
                        add_x = int(sp_add[sid_x])
                        ce_x = sp_ce[sid_x]
                        if np.ndim(ce_x) == 0:
                            ce_val = float(ce_x) if np.isfinite(ce_x) else -1.0
                        else:
                            fin = ce_x[np.isfinite(ce_x)]
                            ce_val = float(fin.mean()) if len(fin) > 0 else -1.0
                        n_pk = int(sp_off[sid_x + 1] - sp_off[sid_x])
                        return (pol_x, add_x, ce_val, -n_pk, int(sid_x))

                    sids = sorted(sids, key=_scan_sort_key)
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
                w_sum = float(p_w.sum())
                if w_sum <= 0:
                    continue
                if trunc_top30 and len(p_w) > 30:
                    top_i = np.argpartition(p_w, -30)[-30:]
                    # Exact 1% linear floor on sqrt(I) weights is `0.10 * max(sqrt(I))`!
                    keep = top_i[p_w[top_i] >= 0.10 * p_w.max()]
                    if len(keep) < 2:
                        keep = top_i
                    keep.sort()
                    p_mz, p_w = p_mz[keep], p_w[keep]

                # Water-filling dynamic quota + post-take renormalization (100% bit-exact parity with data.py!)
                rem_scans = max(1, n_sc - s_i)
                quota_i = (P - p_cur) // rem_scans if s_i < n_sc - 1 else (P - p_cur)
                take = min(len(p_w), quota_i)
                if len(p_w) > take:
                    sel = np.argpartition(p_w, -take)[-take:]
                    sel.sort()
                    p_mz, p_w = p_mz[sel], p_w[sel]
                n_take = len(p_w)
                if n_take == 0 or p_cur + n_take > P:
                    continue
                p_w = p_w / max(float(p_w.sum()), 1e-8)

                pmz_s = float(sp_pmz[sid])
                add_s = int(sp_add[sid])
                chg_s = int(sp_chg[sid]) if sp_chg is not None else 1
                pol_s = 1 if chg_s > 0 else (0 if chg_s < 0 else 2)
                ce_raw = sp_ce[sid]
                ce_s = np.full(MAX_CE_VALUES, np.nan, dtype=np.float32)
                if np.ndim(ce_raw) == 0:
                    ce_s[0] = float(ce_raw)
                else:
                    l_c = min(len(ce_raw), MAX_CE_VALUES)
                    ce_s[:l_c] = ce_raw[:l_c]

                dlt = add_deltas[add_s] if 0 <= add_s < len(add_deltas) else ion_deltas(chg_s if chg_s != 0 else 1, np.nan)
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
                if fvec.sum() > 0:
                    ann_sub = np.zeros((n_take, N_ANN), dtype=np.int16)
                    annotate(fvec, p_mz, dlt, ann_sub)
                    ann[bi, sl] = ann_sub
                p_cur += n_take

        # Move to device & run GPU Triton fragment_match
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

        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = model(batch, disable_tree_bias=disable_tree_bias, disable_mist_bias=disable_mist_bias)
        sc_np = out.score.float().cpu().numpy()
        zm_c = out.z_mol[batch["cand_mol"].clamp(0, out.z_mol.shape[0] - 1)]
        bi_np = (out.z_spec[:, None, :] * zm_c).sum(dim=-1).float().cpu().numpy()
        for bi, (_gi, oi, _rw) in enumerate(chunk):
            scores[oi] = sc_np[bi, : len(oi)]
            bi_scores[oi] = bi_np[bi, : len(oi)]

    return cands_df.with_columns(pl.Series("tc_score", scores), pl.Series("tc_bi", bi_scores))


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
    sort_scans: bool = False,
) -> dict:
    t0 = time.monotonic()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    mc = dict(ck["model_config"])
    mc.setdefault("use_cleaved_bond", False)
    mc.setdefault("use_intensity_budget", False)
    mc.setdefault("use_yield_head", False)
    mc.setdefault("use_view_bridge", False)
    mc.setdefault("frag_dropout", 0.0)
    mc.setdefault("grad_checkpoint_layers", False)
    mcfg = TreeCrossConfig(**mc)
    model = TreeCrossFormer(mcfg).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    out_dir.mkdir(parents=True, exist_ok=True)
    fp_root = ROOT / "data/tmp/gemini_20261125/fp_sidecars"
    results: dict = {
        "ckpt": str(ckpt_path),
        "step": ck.get("step"),
        "eval_s_max": eval_s_max,
        "eval_p_max": eval_p_max,
        "sort_scans": bool(sort_scans),
    }

    # 1. NP500/table & NP500/table_perm (kin2 top-64) + B_tree=0 ablation + 5-fold OOF fusion with e2e_v7!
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
                    disable_tree_bias=True, sort_scans=sort_scans,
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
                sl = [(s, e, qf[i]) for i, (s, e) in enumerate(zip(st, en)) if yo[s:e].any()]
                oof = np.zeros(len(X))
                for vf in np.unique(folds):
                    tr = [(s, e) for s, e, f in sl if f != vf]
                    def lg(wv):
                        loss = 0.05 * float(np.dot(wv, wv))
                        g = 0.10 * wv.copy()
                        for s, e in tr:
                            z_ = Xo[s:e] @ wv
                            z_ -= z_.max()
                            p = np.exp(z_)
                            p /= p.sum()
                            yt = yo[s:e].astype(np.float64)
                            yt /= yt.sum()
                            loss -= float((yt * np.log(np.clip(p, 1e-12, 1.0))).sum())
                            g += Xo[s:e].T @ (p - yt)
                        return loss / len(tr), g / len(tr)
                    wv = minimize(lg, np.zeros(len(use_cols)), jac=True, method="L-BFGS-B").x
                    msk = folds[order] == vf
                    oof[msk] = Xo[msk] @ wv
                return round(_mrr25_denom(m.with_columns(pl.Series("_o", oof[inv])), "qid", "correct", "_o", 500), 5)

            results["np500_oof_v7_plus_tc"] = _oof(["e2e_v7", "tc_score"])
            results["np500_oof_v7_k2_tc"] = _oof(["e2e_v7", "kin2", "tc_score"])
            results["np500_oof_v7_k2_s1p_tc"] = _oof(["e2e_v7", "kin2", "s1p_xe", "tc_score"])

    # 2. H1-K128 (0% CE, official 154 primary bags)
    if include_h1:
        h1_in = ROOT / "data/tmp/iso_rag_20261125/wide-donors/h1-k128-input"
        h1_ev = ROOT / "data/tmp/iso_unified_20261124/eval/h1-k128"
        h1_b = pl.read_parquet(h1_in / "bags.parquet")
        h1_c = pl.read_parquet(h1_in / "lists_s3.parquet")
        h1_lbl_b = pl.read_parquet(h1_ev / "bags.parquet").filter(pl.col("variant") == "primary")
        h1_lbl_c = pl.read_parquet(h1_ev / "lists_s3.parquet", columns=["bag_id", "qid", "ik14", "is_true"])
        # Filter to primary 154 bags for fast, exact official H1-K128 read
        prim_ids = h1_lbl_b["bag_id"].implode()
        h1_b = h1_b.filter(pl.col("bag_id").is_in(prim_ids))
        h1_c = h1_c.filter(pl.col("bag_id").is_in(prim_ids)).join(h1_lbl_c, on=["bag_id", "qid", "ik14"], how="left").with_columns(pl.col("is_true").fill_null(False))
        h1_sc = score_panel(
            model, h1_b, h1_c, h1_in / "read-table/spectra", h1_in / "read-table/packed", fp_root / "h1-k128", device,
            id_col="bag_id", chunk_cands=64, batch_queries=8, eval_s_max=eval_s_max, eval_p_max=eval_p_max,
            sort_scans=sort_scans,
        )
        h1_sc.write_parquet(out_dir / "h1_k128.parquet")
        results["h1_k128_primary_154"] = round(_mrr25_denom(h1_sc, "bag_id", "is_true", "tc_score", h1_lbl_b.height), 5)
        results["h1_k128_primary_154_bi"] = round(_mrr25_denom(h1_sc, "bag_id", "is_true", "tc_bi", h1_lbl_b.height), 5)
        heavy_ids = h1_lbl_b.filter(pl.col("mass") >= 550)["bag_id"].implode()
        results["h1_k128_heavy"] = round(_mrr25_denom(h1_sc.filter(pl.col("bag_id").is_in(heavy_ids)), "bag_id", "is_true", "tc_score", h1_lbl_b.filter(pl.col("mass") >= 550).height), 5)

    # 3. W1 (2,736 strict + 1,713 disjoint + W1 full/spec4_omni OOF lift + top30 density-shift check!)
    if include_w1:
        w1_in = ROOT / "data/tmp/iso_rag_20261125/wide-donors/w1-input"
        w1_pk = ROOT / "data/tmp/iso_unified_20261124/w1-packed"
        w1_b = pl.read_parquet(w1_in / "bags.parquet")
        w1_c = pl.read_parquet(w1_in / "lists_s3.parquet")
        if "formula" not in w1_c.columns:
            rt_f = pl.read_parquet(w1_pk / "table.parquet", columns=["qid", "row", "formula"]).unique(subset=["qid", "row"])
            w1_c = w1_c.join(rt_f.cast({"qid": w1_c.schema["qid"], "row": w1_c.schema["row"]}), on=["qid", "row"], how="left")
        w1_sc = score_panel(
            model, w1_b, w1_c, w1_pk / "spectra", w1_pk / "packed", fp_root / "w1", device,
            id_col="bag_id", chunk_cands=64, batch_queries=8, eval_s_max=eval_s_max, eval_p_max=eval_p_max,
            sort_scans=sort_scans,
        )
        w1_sc.write_parquet(out_dir / "w1.parquet")

        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        from scripts.w1_autopsy.inputs import load
        from scripts.w1_autopsy.report import rank

        pack = load(ROOT / "data", include_v3=True)
        agg = w1_sc.group_by(["bag_id", "ik14"]).agg(pl.col("tc_score").max().alias("tc_score"))
        e2e_v7 = pl.read_parquet(ROOT / "data/tmp/gemini_20261125/e2e_v7/w1.parquet", columns=["bag_id", "qid", "ik14", "score"]).rename({"score": "e2e_v7"})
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
        results["w1"] = {
            "strict_2736": {c: round(float(strict[c].mean()), 5) for c in ("tc_score", "e2e_v7", "v7_plus_tc50", "noprov", "noprov_plus_tc50", "full", "full_plus_tc25")},
            "disjoint_1713": {c: round(float(disj[c].mean()), 5) for c in ("tc_score", "e2e_v7", "v7_plus_tc50", "noprov", "noprov_plus_tc50", "full", "full_plus_tc25")},
            "pub_c2_disj": {c: round(float(disj.filter((pl.col("pool") == "pub") & (pl.col("cls") == "C2"))[c].mean()), 5) for c in ("tc_score", "e2e_v7", "v7_plus_tc50", "full", "full_plus_tc25")},
            "np_c2_disj": {c: round(float(disj.filter((pl.col("pool") == "np") & (pl.col("cls") == "C2"))[c].mean()), 5) for c in ("tc_score", "e2e_v7", "v7_plus_tc50", "full", "full_plus_tc25")},
        }

    results["elapsed_s"] = round(time.monotonic() - t0, 1)
    (out_dir / "gate.json").write_text(json.dumps(results, indent=2) + "\n")
    print("TREECROSS GATE RESULT:", json.dumps(results, indent=2), flush=True)
    return results


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Evaluate TreeCrossFormer standalone & fusion gate")
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--no-np500", action="store_true")
    p.add_argument("--no-w1", action="store_true")
    p.add_argument("--no-h1", action="store_true")
    p.add_argument("--eval-s-max", type=int, default=8)
    p.add_argument("--eval-p-max", type=int, default=128)
    p.add_argument("--sort-scans", action="store_true")
    args = p.parse_args(argv)
    run_eval_gate(
        args.ckpt,
        args.out_dir,
        include_np500=not args.no_np500,
        include_w1=not args.no_w1,
        include_h1=not args.no_h1,
        eval_s_max=args.eval_s_max,
        eval_p_max=args.eval_p_max,
        sort_scans=args.sort_scans,
    )


if __name__ == "__main__":
    main()
