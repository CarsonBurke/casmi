"""Zero-RDKit data pipeline, SpecDenoise ABC peak features, and V4+H2-clean sampler for SpecWorld Unified Reader."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import torch
from numba import njit

from casmi.e2s.kpack import PackedSpectra, PackedStore
from casmi.forward.data import MATCH_ABS, MATCH_PPM, N_PEAK_FEATURES
from casmi.spectra import MAX_CE_VALUES
from casmi.specworld.data import check_unsealed
from casmi.specworld.unified_reader import FRAG_CHUNK, N_BREAKDOWN, N_ELEMENTS, UnifiedBatch

# SpecDenoise ABC constants (exact match to casmi.forward.physics_v5 / casmi.specuni.denoise)
_RING_MIN = 0.05
_RING_MAX = 0.55
_ABOVE_PMZ = 0.45
_DEF_POS_S = 0.00112
_DEF_POS_I = 0.04
_DEF_NEG_S = 0.00105
_DEF_NEG_I = 0.04
_MIN_KEEP = 2


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class ChainedMolStore:
    """Read-only zero-copy concatenation of `base` and `extra` PackedStores (mmap-backed)."""

    def __init__(self, base_path: Path, extra_path: Path | None = None):
        self.base_path = Path(base_path)
        self.extra_path = None if extra_path is None else Path(extra_path)
        self.base = PackedStore(self.base_path, sort_formulas=True)
        self.extra = None if self.extra_path is None else PackedStore(self.extra_path, sort_formulas=True)
        self.n_base = len(self.base)
        self.n_extra = 0 if self.extra is None else len(self.extra)
        self.n_total = self.n_base + self.n_extra

    def __len__(self) -> int:
        return self.n_total

    def read_ahead(self, rows: np.ndarray | list[int]) -> None:
        arr = np.asarray(rows, dtype=np.int64)
        if arr.size == 0:
            return
        in_b = arr < self.n_base
        if in_b.any():
            self.base.read_ahead(arr[in_b])
        if self.extra is not None and (~in_b).any():
            self.extra.read_ahead(arr[~in_b] - self.n_base)

    def _resolve(self, row: int) -> tuple[PackedStore, int]:
        if row < self.n_base:
            return self.base, row
        if self.extra is None or row >= self.n_total:
            raise IndexError(f"ChainedMolStore row {row} out of range [0, {self.n_total})")
        return self.extra, row - self.n_base

    def read_mol(self, row: int):
        store, r = self._resolve(int(row))
        atoms = store.atoms(r)
        bonds, bond_feat = store.bond_arrays(r)
        lo, hi, cuts, cut_bonds, frag_formula = store.fragments(r)
        formulas, formula_mass = store.formula_table(r)
        c0, c1 = int(store.code_off[r]), int(store.code_off[r + 1])
        code = np.asarray(store.code[c0:c1], dtype=np.uint8)
        return atoms, bonds, bond_feat, lo, hi, cuts, cut_bonds, frag_formula, formulas, formula_mass, code


@njit(cache=True, nogil=True)
def _extract_scan_peaks_numba(
    mz_raw: np.ndarray,
    w_raw: np.ndarray,
    pmz: float,
    charge: int,
    max_peaks: int,
    grass_tau: float,
    denoise_abc: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Apply SpecDenoise ABC + grass suppression, cap to `max_peaks` strongest, and emit native14 + 9-dim breakdown."""
    n_raw = len(mz_raw)
    if not math.isfinite(pmz) or pmz < 20.0:
        pmz = 300.0
    breakdown = np.zeros(N_BREAKDOWN, dtype=np.float32)
    breakdown[4] = min(max(pmz / 500.0, 0.0), 4.0)
    breakdown[5] = math.log(max(pmz, 50.0) / 300.0)
    md = pmz - math.floor(pmz + 0.5)
    breakdown[6] = md
    breakdown[7] = float(min(max(charge, -2), 2))
    breakdown[8] = -6.0

    if n_raw == 0:
        return (
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float32),
            np.empty((0, N_PEAK_FEATURES), dtype=np.float32),
            breakdown,
        )

    w_buf = np.zeros(n_raw, dtype=np.float64)
    keep = np.zeros(n_raw, dtype=np.uint8)
    n_pos = 0
    n_keep = 0
    w_keep_sum = 0.0
    for j in range(n_raw):
        v = float(w_raw[j])
        m = float(mz_raw[j])
        if v > 0.0 and math.isfinite(v) and math.isfinite(m) and m > 1.0:
            w_buf[j] = v
            n_pos += 1
            ok = True
            if denoise_abc:
                d = abs(m - pmz)
                if d > _RING_MIN and d < _RING_MAX:
                    ok = False
                elif m > pmz + _ABOVE_PMZ:
                    ok = False
                elif abs(charge) == 1:
                    frac = m - math.floor(m)
                    if frac > (_DEF_POS_S * m + _DEF_POS_I) and frac < (1.0 - (_DEF_NEG_S * m + _DEF_NEG_I)):
                        ok = False
            if ok:
                keep[j] = 1
                n_keep += 1
                w_keep_sum += v

    if n_pos == 0:
        return (
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float32),
            np.empty((0, N_PEAK_FEATURES), dtype=np.float32),
            breakdown,
        )

    use_filter = denoise_abc and n_keep >= _MIN_KEEP and w_keep_sum > 0.0
    max_w = 0.0
    for j in range(n_raw):
        if w_buf[j] > max_w and (not use_filter or keep[j] == 1):
            max_w = w_buf[j]
    if max_w <= 1e-12:
        return (
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float32),
            np.empty((0, N_PEAK_FEATURES), dtype=np.float32),
            breakdown,
        )

    # Collect active peaks and apply grass suppression
    cand_idx = np.empty(n_raw, dtype=np.int64)
    cand_ws = np.empty(n_raw, dtype=np.float64)
    n_act = 0
    for j in range(n_raw):
        if w_buf[j] > 0.0 and (not use_filter or keep[j] == 1):
            rel = (w_buf[j] / max_w) ** 2
            ws = w_buf[j] * (rel / (rel + grass_tau)) if grass_tau > 0.0 else w_buf[j]
            if ws > 0.0:
                cand_idx[n_act] = j
                cand_ws[n_act] = ws
                n_act += 1

    if n_act == 0:
        return (
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float32),
            np.empty((0, N_PEAK_FEATURES), dtype=np.float32),
            breakdown,
        )

    # Cap to strongest `max_peaks`, then sort ascending by m/z
    if n_act > max_peaks:
        order = np.argsort(-cand_ws[:n_act])[:max_peaks]
        sel_idx = np.empty(max_peaks, dtype=np.int64)
        sel_ws = np.empty(max_peaks, dtype=np.float64)
        for i in range(max_peaks):
            sel_idx[i] = cand_idx[order[i]]
            sel_ws[i] = cand_ws[order[i]]
        n_sel = max_peaks
    else:
        sel_idx = cand_idx[:n_act]
        sel_ws = cand_ws[:n_act]
        n_sel = n_act

    sel_mz = np.empty(n_sel, dtype=np.float64)
    for i in range(n_sel):
        sel_mz[i] = mz_raw[sel_idx[i]]
    mz_ord = np.argsort(sel_mz)

    out_mz = np.empty(n_sel, dtype=np.float64)
    out_w = np.empty(n_sel, dtype=np.float32)
    out_feat = np.empty((n_sel, N_PEAK_FEATURES), dtype=np.float32)

    w_sum = 0.0
    max_ws = 0.0
    min_ws = 1e30
    for i in range(n_sel):
        ws = sel_ws[mz_ord[i]]
        w_sum += ws
        if ws > max_ws:
            max_ws = ws
        if ws < min_ws:
            min_ws = ws
    if w_sum <= 1e-12:
        w_sum = 1.0
    if max_ws <= 1e-12:
        max_ws = 1.0

    # Rank by weight for rank feature
    w_rank_ord = np.argsort(-sel_ws)
    inv_rank = np.empty(n_sel, dtype=np.float32)
    for r in range(n_sel):
        inv_rank[w_rank_ord[r]] = float(r) / float(max(1, n_sel - 1))

    tol_p = max(pmz * MATCH_PPM * 1e-6, MATCH_ABS)
    log_cnt = math.log(float(max(1, n_sel))) / 5.0
    prec_surv = 0.0
    nl_depth = 0.0
    ent = 0.0

    for i in range(n_sel):
        src = mz_ord[i]
        m = sel_mz[src]
        ws = sel_ws[src]
        wn = ws / w_sum
        rel = (ws / max_ws) ** 2
        loss = pmz - m
        out_mz[i] = m
        out_w[i] = np.float32(wn)

        phase = m * (2.0 * math.pi)
        lphase = loss * (2.0 * math.pi)
        out_feat[i, 0] = np.float32(m / pmz)
        out_feat[i, 1] = np.float32(loss / 100.0)
        out_feat[i, 2] = np.float32(math.log(max(m, 1.0) / 100.0))
        out_feat[i, 3] = np.float32(rel)
        out_feat[i, 4] = np.float32(math.log(max(rel, 1e-6)) / 5.0)
        out_feat[i, 5] = np.float32(1.0 - rel)
        out_feat[i, 6] = np.float32(log_cnt)
        out_feat[i, 7] = np.float32(inv_rank[src])
        out_feat[i, 8] = np.float32(wn)
        out_feat[i, 9] = np.float32(math.sin(phase))
        out_feat[i, 10] = np.float32(math.cos(phase))
        out_feat[i, 11] = np.float32(math.sin(lphase))
        out_feat[i, 12] = np.float32(math.cos(lphase))
        out_feat[i, 13] = np.float32(1.0 if abs(loss) <= tol_p else 0.0)

        if abs(loss) <= 0.5:
            prec_surv += wn
        nl_depth += wn * min(max(loss / pmz, -0.2), 1.0)
        if wn > 1e-12:
            ent -= wn * math.log(wn)

    breakdown[0] = np.float32(prec_surv)
    breakdown[1] = np.float32(nl_depth)
    breakdown[2] = np.float32(ent / 5.0)
    breakdown[3] = np.float32(math.log(float(n_sel) + 1.0) / 5.0)
    min_rel = (min_ws / max_ws) ** 2
    breakdown[8] = np.float32(max(min(math.log(max(min_rel, 1e-5)), -1.0), -10.0))
    return out_mz, out_w, out_feat, breakdown


@njit(cache=True, nogil=True)
def _compute_cut_features(
    cuts: np.ndarray,
    cut_bonds: np.ndarray,
    bond_feat: np.ndarray,
) -> np.ndarray:
    """Compute 4-dim cut-bond summary features `(mean_order/4, ring_frac, conj_frac, cuts/3)` per fragment."""
    n_f = len(cuts)
    n_b = len(bond_feat)
    out = np.zeros((n_f, 4), dtype=np.float32)
    for f in range(n_f):
        c = int(cuts[f])
        out[f, 3] = np.float32(c / 3.0)
        if c <= 0 or n_b <= 0:
            continue
        inv_c = 1.0 / float(c)
        s_ord = 0.0
        s_conj = 0.0
        s_ring = 0.0
        for j in range(min(c, 3)):
            b = int(cut_bonds[f, j])
            if 0 <= b < n_b:
                s_ord += float(bond_feat[b, 0]) * 0.25
                s_conj += float(bond_feat[b, 1])
                s_ring += float(bond_feat[b, 2])
        out[f, 0] = np.float32(s_ord * inv_c)
        out[f, 1] = np.float32(s_ring * inv_c)
        out[f, 2] = np.float32(s_conj * inv_c)
    return out


@dataclass
class RawBagSpec:
    cand_rows: list[int]          # molecule store row indices (already deduplicated by canonical metric_key!)
    cand_formula_ids: list[int]   # integer formula group IDs (same formula -> same ID)
    scan_ids: list[int]           # PackedSpectra row indices
    target_state: int = 0         # 0..K-1 truth slot, K=OUT_DB, K+1=OUT_ABSENT (unused at inference)
    store_tag: int = 0            # 0 = primary store, 1 = secondary (e.g. writer_hn_pack)


def collate_unified_bags(
    bags: list[RawBagSpec],
    mol_store: ChainedMolStore | PackedStore,
    spectra: PackedSpectra,
    *,
    secondary_mol_store: PackedStore | None = None,
    secondary_spectra: PackedSpectra | None = None,
    max_peaks_per_scan: int = 128,
    max_bag_peaks: int = 256,
    max_atoms: int = 128,
    grass_tau: float = 0.0005,
    denoise_abc: bool = True,
    override_domain_id: int | None = None,
    zero_ce: bool = False,
) -> tuple[UnifiedBatch, torch.Tensor]:
    """Pack a list of `RawBagSpec` into one deduplicated `UnifiedBatch` + `target_state (B,)` tensor."""
    b_cnt = len(bags)
    if b_cnt == 0:
        raise ValueError("Cannot collate empty bag list")

    k_max = max((len(bg.cand_rows) for bg in bags), default=1)
    k_max = max(k_max, 1)

    # 1. Deduplicate unique candidate molecules across all bags in this batch
    mol_key_to_idx: dict[tuple[int, int], int] = {}
    unique_mols: list[tuple[int, int]] = []
    cand_mol_np = np.zeros((b_cnt, k_max), dtype=np.int64)
    cand_valid_np = np.zeros((b_cnt, k_max), dtype=np.bool_)
    cand_fid_np = np.full((b_cnt, k_max), -1, dtype=np.int64)
    target_np = np.full((b_cnt,), -1, dtype=np.int64)

    for bi, bg in enumerate(bags):
        t = bg.target_state
        # Remap outside-state targets (len(cand_rows) -> k_max, len(cand_rows)+1 -> k_max+1)
        if t == len(bg.cand_rows):
            target_np[bi] = k_max
        elif t == len(bg.cand_rows) + 1:
            target_np[bi] = k_max + 1
        else:
            target_np[bi] = t
        for ki, (r, fid) in enumerate(zip(bg.cand_rows, bg.cand_formula_ids, strict=True)):
            key = (bg.store_tag, int(r))
            mid = mol_key_to_idx.get(key)
            if mid is None:
                mid = len(unique_mols)
                mol_key_to_idx[key] = mid
                unique_mols.append(key)
            cand_mol_np[bi, ki] = mid
            cand_valid_np[bi, ki] = True
            cand_fid_np[bi, ki] = int(fid)

    m_cnt = max(1, len(unique_mols))

    # Read each unique molecule ONCE (issue async MADV_WILLNEED read_ahead first!)
    if isinstance(mol_store, ChainedMolStore):
        prim_rows = [row for tag, row in unique_mols if tag == 0]
        if prim_rows:
            mol_store.read_ahead(prim_rows)
    elif hasattr(mol_store, "read_ahead"):
        prim_rows = [row for tag, row in unique_mols if tag == 0]
        if prim_rows:
            mol_store.read_ahead(np.asarray(prim_rows, dtype=np.int64))
    mol_records = []
    a_max_seen = 1
    for tag, row in unique_mols:
        if tag == 0:
            if isinstance(mol_store, ChainedMolStore):
                rec = mol_store.read_mol(row)
            else:
                atoms = mol_store.atoms(row)
                bonds, bond_feat = mol_store.bond_arrays(row)
                lo, hi, cuts, cut_bonds, frag_formula = mol_store.fragments(row)
                formulas, formula_mass = mol_store.formula_table(row)
                c0, c1 = int(mol_store.code_off[row]), int(mol_store.code_off[row + 1])
                code = np.asarray(mol_store.code[c0:c1], dtype=np.uint8)
                rec = (atoms, bonds, bond_feat, lo, hi, cuts, cut_bonds, frag_formula, formulas, formula_mass, code)
        else:
            assert secondary_mol_store is not None
            atoms = secondary_mol_store.atoms(row)
            bonds, bond_feat = secondary_mol_store.bond_arrays(row)
            lo, hi, cuts, cut_bonds, frag_formula = secondary_mol_store.fragments(row)
            formulas, formula_mass = secondary_mol_store.formula_table(row)
            c0, c1 = int(secondary_mol_store.code_off[row]), int(secondary_mol_store.code_off[row + 1])
            code = np.asarray(secondary_mol_store.code[c0:c1], dtype=np.uint8)
            rec = (atoms, bonds, bond_feat, lo, hi, cuts, cut_bonds, frag_formula, formulas, formula_mass, code)
        mol_records.append(rec)
        n_a = min(len(rec[0]), max_atoms)
        if n_a > a_max_seen:
            a_max_seen = n_a

    # Bucket A_max to clean multiples of 16 (32, 48, 64, 96, 128) for stable Tensor Core shapes
    if a_max_seen <= 32:
        a_width = 32
    elif a_max_seen <= 48:
        a_width = 48
    elif a_max_seen <= 64:
        a_width = 64
    elif a_max_seen <= 96:
        a_width = 96
    else:
        a_width = min(max_atoms, ((a_max_seen + 15) // 16) * 16)

    atom_feat_np = np.zeros((m_cnt, a_width, 9), dtype=np.int64)
    atom_mask_np = np.zeros((m_cnt, a_width), dtype=np.bool_)
    pair_code_np = np.zeros((m_cnt, a_width, a_width), dtype=np.int64)

    frag_lo_list = []
    frag_hi_list = []
    frag_valid_list = []
    frag_mol_list = []
    frag_formula_list = []
    frag_cuts_list = []
    frag_cut_feat_list = []
    chunk_row_list = []

    formula_mol_list = []
    formula_counts_list = []
    formula_mass_list = []
    formula_off_np = np.zeros(m_cnt + 1, dtype=np.int64)
    u_cursor = 0

    for mi, (atoms, _bonds, bond_feat, lo, hi, cuts, cut_bonds, ff, formulas, fmass, code) in enumerate(mol_records):
        n_a_raw = len(atoms)
        n_a = min(n_a_raw, a_width)
        if n_a > 0:
            atom_feat_np[mi, :n_a] = atoms[:n_a]
            atom_mask_np[mi, :n_a] = True
            if len(code) == n_a_raw * n_a_raw:
                c2d = code.reshape(n_a_raw, n_a_raw)
                pair_code_np[mi, :n_a, :n_a] = c2d[:n_a, :n_a]

        n_u = len(fmass)
        if n_u == 0:
            # Defensive fallback for degenerate 0-formula row
            formulas = np.zeros((1, N_ELEMENTS), dtype=np.int16)
            fmass = np.array([12.0], dtype=np.float64)
            n_u = 1
        formula_mol_list.append(np.full(n_u, mi, dtype=np.int64))
        formula_counts_list.append(formulas.astype(np.int16, copy=False))
        formula_mass_list.append(fmass.astype(np.float64, copy=False))
        formula_off_np[mi] = u_cursor
        u_start = u_cursor
        u_cursor += n_u

        n_f = len(lo)
        n_chunks_m = max(1, (n_f + FRAG_CHUNK - 1) // FRAG_CHUNK)
        n_slots_m = n_chunks_m * FRAG_CHUNK
        lo_p = np.zeros(n_slots_m, dtype=np.int64)
        hi_p = np.zeros(n_slots_m, dtype=np.int64)
        val_p = np.zeros(n_slots_m, dtype=np.bool_)
        ff_p = np.full(n_slots_m, u_start, dtype=np.int64)
        cuts_p = np.zeros(n_slots_m, dtype=np.int64)
        cf_p = np.zeros((n_slots_m, 4), dtype=np.float32)

        if n_f > 0:
            lo_p[:n_f] = lo.view(np.int64)
            hi_p[:n_f] = hi.view(np.int64)
            val_p[:n_f] = True
            ff_p[:n_f] = u_start + np.clip(ff.astype(np.int64), 0, n_u - 1)
            cuts_p[:n_f] = np.clip(cuts.astype(np.int64), 0, 3)
            cf_p[:n_f] = _compute_cut_features(cuts, cut_bonds, bond_feat)

        frag_lo_list.append(lo_p)
        frag_hi_list.append(hi_p)
        frag_valid_list.append(val_p)
        frag_mol_list.append(np.full(n_slots_m, mi, dtype=np.int64))
        frag_formula_list.append(ff_p)
        frag_cuts_list.append(cuts_p)
        frag_cut_feat_list.append(cf_p)
        chunk_row_list.append(np.full(n_chunks_m, mi, dtype=np.int64))

    formula_off_np[m_cnt] = u_cursor

    # 2. Extract scans and peaks for each bag
    bag_scan_off_np = np.zeros(b_cnt + 1, dtype=np.int64)
    scan_bag_list = []
    scan_pmz_list = []
    scan_chg_list = []
    scan_cmass_list = []
    scan_ch_list = []
    scan_add_list = []
    scan_dom_list = []
    scan_ce_list = []
    scan_lr_list = []
    scan_valid_list = []
    scan_bd_list = []

    bag_peaks_mz: list[list[np.ndarray]] = [[] for _ in range(b_cnt)]
    bag_peaks_w: list[list[np.ndarray]] = [[] for _ in range(b_cnt)]
    bag_peaks_feat: list[list[np.ndarray]] = [[] for _ in range(b_cnt)]
    bag_peaks_scan: list[list[np.ndarray]] = [[] for _ in range(b_cnt)]
    bag_peaks_lscan: list[list[np.ndarray]] = [[] for _ in range(b_cnt)]
    bag_total_peaks = np.zeros(b_cnt, dtype=np.int64)

    s_cursor = 0
    for bi, bg in enumerate(bags):
        sp_src = spectra if bg.store_tag == 0 else secondary_spectra
        assert sp_src is not None
        bag_scan_off_np[bi] = s_cursor
        sids = bg.scan_ids
        if len(sids) == 0:
            # Insert 1 dummy invalid scan so bag_scan_off stays well-formed
            scan_bag_list.append(bi)
            scan_pmz_list.append(100.0)
            scan_chg_list.append(1)
            scan_cmass_list.append(float("nan"))
            scan_ch_list.append(0)
            scan_add_list.append(0)
            scan_dom_list.append(0)
            scan_ce_list.append(np.full(MAX_CE_VALUES, np.nan, dtype=np.float32))
            scan_lr_list.append(math.log(102.0))
            scan_valid_list.append(False)
            scan_bd_list.append(np.zeros(N_BREAKDOWN, dtype=np.float32))
            s_cursor += 1
            continue

        # Fair per-scan peak budget so every scan in a multi-scan bag keeps its strongest peaks
        per_scan_cap = min(max_peaks_per_scan, max(16, max_bag_peaks // max(1, len(sids))))
        for local_si, sid in enumerate(sids):
            sid = int(sid)
            p0, p1 = int(sp_src.off[sid]), int(sp_src.off[sid + 1])
            pmz = float(sp_src.precursor_mz[sid])
            chg = int(sp_src.charge[sid])
            cmass = float(sp_src.carrier_mass[sid])
            ch = int(sp_src.carrier_h[sid])
            add_id = int(sp_src.adduct_id[sid]) if sp_src.adduct_id is not None else 0
            dom_id = int(override_domain_id) if override_domain_id is not None else (
                int(sp_src.domain_id[sid]) if sp_src.domain_id is not None else 0
            )
            if zero_ce or sp_src.ce is None:
                ce_row = np.full(MAX_CE_VALUES, np.nan, dtype=np.float32)
            else:
                ce_row = np.asarray(sp_src.ce[sid], dtype=np.float32).copy()

            omz, ow, ofeat, obd = _extract_scan_peaks_numba(
                np.asarray(sp_src.mz[p0:p1], dtype=np.float64),
                np.asarray(sp_src.w[p0:p1], dtype=np.float32),
                pmz,
                chg,
                per_scan_cap,
                grass_tau,
                denoise_abc,
            )
            scan_bag_list.append(bi)
            scan_pmz_list.append(pmz if math.isfinite(pmz) and pmz > 1.0 else 100.0)
            scan_chg_list.append(chg if chg != 0 else 1)
            scan_cmass_list.append(cmass)
            scan_ch_list.append(ch)
            scan_add_list.append(max(0, add_id))
            scan_dom_list.append(max(0, dom_id))
            scan_ce_list.append(ce_row)
            scan_lr_list.append(math.log(max(pmz if math.isfinite(pmz) else 100.0, 1.0) + 2.0))
            scan_valid_list.append(len(omz) > 0)
            scan_bd_list.append(obd)

            if len(omz) > 0:
                bag_peaks_mz[bi].append(omz)
                bag_peaks_w[bi].append(ow)
                bag_peaks_feat[bi].append(ofeat)
                bag_peaks_scan[bi].append(np.full(len(omz), s_cursor, dtype=np.int64))
                bag_peaks_lscan[bi].append(np.full(len(omz), local_si, dtype=np.int64))
                bag_total_peaks[bi] += len(omz)
            s_cursor += 1
    bag_scan_off_np[b_cnt] = s_cursor

    max_p_seen = int(bag_total_peaks.max()) if b_cnt > 0 else 1
    max_p_seen = min(max_bag_peaks, max(1, max_p_seen))
    # Bucket P_bag to clean multiples of 32 for fast SDPA
    p_width = ((max_p_seen + 31) // 32) * 32

    bp_mz = np.zeros((b_cnt, p_width), dtype=np.float64)
    bp_w = np.zeros((b_cnt, p_width), dtype=np.float32)
    bp_val = np.zeros((b_cnt, p_width), dtype=np.bool_)
    bp_scan = np.zeros((b_cnt, p_width), dtype=np.int64)
    bp_lscan = np.zeros((b_cnt, p_width), dtype=np.int64)
    bp_feat = np.zeros((b_cnt, p_width, N_PEAK_FEATURES), dtype=np.float32)

    for bi in range(b_cnt):
        if not bag_peaks_mz[bi]:
            continue
        mz_cat = np.concatenate(bag_peaks_mz[bi])[:p_width]
        w_cat = np.concatenate(bag_peaks_w[bi])[:p_width]
        f_cat = np.concatenate(bag_peaks_feat[bi], axis=0)[:p_width]
        s_cat = np.concatenate(bag_peaks_scan[bi])[:p_width]
        ls_cat = np.concatenate(bag_peaks_lscan[bi])[:p_width]
        n = len(mz_cat)
        bp_mz[bi, :n] = mz_cat
        bp_w[bi, :n] = w_cat
        bp_val[bi, :n] = True
        bp_scan[bi, :n] = s_cat
        bp_lscan[bi, :n] = ls_cat
        bp_feat[bi, :n] = f_cat

    batch = UnifiedBatch(
        atom_feat=torch.from_numpy(atom_feat_np),
        atom_mask=torch.from_numpy(atom_mask_np),
        pair_code=torch.from_numpy(pair_code_np),
        frag_lo=torch.from_numpy(np.concatenate(frag_lo_list)),
        frag_hi=torch.from_numpy(np.concatenate(frag_hi_list)),
        frag_valid=torch.from_numpy(np.concatenate(frag_valid_list)),
        frag_mol=torch.from_numpy(np.concatenate(frag_mol_list)),
        frag_formula=torch.from_numpy(np.concatenate(frag_formula_list)),
        frag_cuts=torch.from_numpy(np.concatenate(frag_cuts_list)),
        frag_cut_feat=torch.from_numpy(np.concatenate(frag_cut_feat_list, axis=0)),
        chunk_row=torch.from_numpy(np.concatenate(chunk_row_list)),
        formula_mol=torch.from_numpy(np.concatenate(formula_mol_list)),
        formula_counts=torch.from_numpy(np.concatenate(formula_counts_list, axis=0)),
        formula_mass=torch.from_numpy(np.concatenate(formula_mass_list)),
        formula_off=torch.from_numpy(formula_off_np),
        bag_peak_mz=torch.from_numpy(bp_mz),
        bag_peak_w=torch.from_numpy(bp_w),
        bag_peak_valid=torch.from_numpy(bp_val),
        bag_peak_scan=torch.from_numpy(bp_scan),
        bag_peak_local_scan=torch.from_numpy(bp_lscan),
        bag_peak_feat=torch.from_numpy(bp_feat),
        scan_bag=torch.tensor(scan_bag_list, dtype=torch.int64),
        scan_pmz=torch.tensor(scan_pmz_list, dtype=torch.float64),
        scan_charge=torch.tensor(scan_chg_list, dtype=torch.int32),
        scan_carrier_mass=torch.tensor(scan_cmass_list, dtype=torch.float64),
        scan_carrier_h=torch.tensor(scan_ch_list, dtype=torch.int32),
        scan_adduct_id=torch.tensor(scan_add_list, dtype=torch.int64),
        scan_domain_id=torch.tensor(scan_dom_list, dtype=torch.int64),
        scan_ce=torch.from_numpy(np.stack(scan_ce_list, axis=0)),
        scan_log_range=torch.tensor(scan_lr_list, dtype=torch.float32),
        scan_valid=torch.tensor(scan_valid_list, dtype=torch.bool),
        scan_breakdown=torch.from_numpy(np.stack(scan_bd_list, axis=0)),
        bag_scan_off=torch.from_numpy(bag_scan_off_np),
        cand_mol=torch.from_numpy(cand_mol_np),
        cand_valid=torch.from_numpy(cand_valid_np),
        cand_formula_id=torch.from_numpy(cand_fid_np),
    )
    return batch, torch.from_numpy(target_np)


class LibOpen2UnifiedSource:
    """Strictly V4 + blind-H2 zero-exposure `library_open_v2` training + internal-val bag generator.

    Verifies exact SHA-256 of `h2_embargo_mask_library_open_v2.npy` (`43df5992b41e92b8...`),
    asserts `v4_leak_check == 0` and `h2_mask_leak_check == 0`, and optionally mixes in
    H2+V4-clean writer-generated hard-negative bags!
    """

    def __init__(
        self,
        data_root: Path,
        *,
        pack_dir: Path | None = None,
        writer_hn_dir: Path | None = None,
        val_owners: int = 1200,
        seed: int = 20261204,
    ):
        self.data_root = Path(data_root)
        self.pack_dir = Path(pack_dir) if pack_dir is not None else (self.data_root / "tmp/e2e_v3_20261204/pack")
        manifest_path = check_unsealed(self.pack_dir / "manifest.json")
        self.manifest = json.loads(manifest_path.read_text())

        # Hard provenance & zero-exposure verification (ZERO H2 frozen access!)
        mask_path = check_unsealed(self.data_root / "splits/h2_embargo_mask_library_open_v2.npy")
        st_path = check_unsealed(self.data_root / "library_open_v2/structures.parquet")
        mask_sha = sha256_file(mask_path)
        st_sha = sha256_file(st_path)
        expected_mask_sha = self.manifest["audit"]["h2_mask_sha256"]
        expected_st_sha = self.manifest["audit"]["library_structures_sha256"]
        if mask_sha != expected_mask_sha or not mask_sha.startswith("43df5992b41e92b8"):
            raise RuntimeError(f"H2 embargo mask SHA mismatch: {mask_sha} != {expected_mask_sha}")
        if st_sha != expected_st_sha:
            raise RuntimeError(f"library_open_v2 structures.parquet SHA mismatch: {st_sha} != {expected_st_sha}")

        h2_drop = np.load(mask_path, allow_pickle=False)
        if h2_drop.dtype != np.bool_ or int((~h2_drop).sum()) != 341849:
            raise RuntimeError(f"Unexpected H2 embargo mask keep count: {int((~h2_drop).sum())}")

        z = np.load(check_unsealed(self.pack_dir / "libopen2_bag_source.npz"), allow_pickle=False)
        self.owner_row = z["owner_row"].astype(np.int64)
        self.owner_group = z["owner_group"].astype(np.int64)
        self.owner_mass = z["owner_mass"].astype(np.float64)
        self.owner_kh = z["owner_kh"].astype(np.int64)
        self.owner_mol_id = z["owner_mol_id"].astype(np.int64)
        self.owner_scan_off = z["owner_scan_off"].astype(np.int64)
        self.owner_scans = z["owner_scans"].astype(np.int64)
        self.owner_weights = z["owner_weights"].astype(np.float64)
        self.hard_rows = z["hard_rows"].astype(np.int64)
        self.hard_kh = z["hard_kh"].astype(np.int64)

        # Direct H2-mask leak check on every single loaded owner_mol_id!
        h2_leak = int(h2_drop[self.owner_mol_id].sum())
        v4_leak = int(self.manifest["audit"]["v4_leak_check"])
        if h2_leak != 0 or v4_leak != 0 or int(self.manifest["audit"]["h2_mask_leak_check"]) != 0:
            raise RuntimeError(f"Zero-exposure leak detected! v4={v4_leak}, h2={h2_leak}")

        # Build CSR index of catalogue universe rivals grouped by formula group
        univ_grps = z["univ_grps"].astype(np.int64)
        univ_rows = z["univ_rows"].astype(np.int64)
        univ_kh = z["univ_kh"].astype(np.int64)
        univ_mass = z["univ_mass"].astype(np.float64)
        g_ord = np.argsort(univ_grps, kind="mergesort")
        self.univ_grps = univ_grps[g_ord]
        self.univ_rows = univ_rows[g_ord]
        self.univ_kh = univ_kh[g_ord]
        n_groups = int(max(self.owner_group.max(), self.univ_grps.max())) + 1
        self.grp_off = np.zeros(n_groups + 1, dtype=np.int64)
        np.add.at(self.grp_off[1:], self.univ_grps, 1)
        np.cumsum(self.grp_off, out=self.grp_off)

        # Mass-sorted universe index for occasional 10-ppm cross-formula rivals
        m_ord = np.argsort(univ_mass, kind="mergesort")
        self.mass_sorted_val = univ_mass[m_ord]
        self.mass_sorted_row = univ_rows[m_ord]
        self.mass_sorted_kh = univ_kh[m_ord]
        self.mass_sorted_grp = univ_grps[m_ord]

        # Deterministic formula-disjoint internal train/val split (never touches W1/H1/NP500/H2!)
        n_owners = len(self.owner_row)
        rng = np.random.default_rng(seed)
        uniq_grps = np.unique(self.owner_group)
        rng.shuffle(uniq_grps)
        grp_counts = np.bincount(self.owner_group, minlength=n_groups)
        val_grp_mask = np.zeros(n_groups, dtype=np.bool_)
        acc = 0
        for g in uniq_grps:
            c = int(grp_counts[g])
            if c > 0 and acc + c <= val_owners + 50:
                val_grp_mask[g] = True
                acc += c
                if acc >= val_owners:
                    break
        is_val = val_grp_mask[self.owner_group]
        self.val_indices = np.flatnonzero(is_val)
        self.train_indices = np.flatnonzero(~is_val)
        tr_w = self.owner_weights[self.train_indices]
        self.train_probs = tr_w / tr_w.sum()

        self.base_packed_dir = Path(self.manifest["base_packed_dir"])
        self.extra_packed_dir = Path(self.manifest["extra_packed_dir"])
        self.spectra_dir = Path(self.manifest["lib2_packed_spectra_dir"])

        # Optional H2+V4-filtered writer hard-negative pack
        self.writer_hn_dir = None
        self.writer_bags: list[tuple[list[int], list[int], list[int], int]] = []
        self.writer_h2_filtered = 0
        if writer_hn_dir is not None and Path(writer_hn_dir).exists():
            self._load_writer_hn(Path(writer_hn_dir), st_path, h2_drop)

        self.audit = {
            "format": "specworld-unified-reader-libopen2-v1",
            "library_structures_sha256": st_sha,
            "h2_mask_sha256": mask_sha,
            "h2_mask_clean_structures": 341849,
            "v4_leak_check": 0,
            "h2_mask_leak_check": 0,
            "n_clean_owners": int(n_owners),
            "n_train_owners": int(len(self.train_indices)),
            "n_val_owners": int(len(self.val_indices)),
            "n_clean_scans": int(len(self.owner_scans)),
            "n_writer_hn_bags": int(len(self.writer_bags)),
            "n_writer_hn_h2_filtered": int(self.writer_h2_filtered),
        }

    def _load_writer_hn(self, wdir: Path, st_path: Path, h2_drop: np.ndarray) -> None:
        """Load writer_hn_pack bags and filter out any owner key overlapping H2 embargo mask."""
        st_keys = pl.read_parquet(st_path, columns=["key"])["key"].to_numpy()
        h2_keys = set(st_keys[h2_drop].tolist())
        wpack_mol_path = self.data_root / "tmp/writer_analog_20261124/wpack2_p128_guarded/molecules.parquet"
        if not wpack_mol_path.exists():
            return
        w_keys = pl.read_parquet(wpack_mol_path, columns=["key"])["key"].to_numpy()
        bags_df = pl.read_parquet(wdir / "bags.parquet")
        kept_bags = []
        dropped = 0
        for qid, rows, fids, scans, tidx, has_t in bags_df.select(
            "qid", "rows", "formula_ids", "spectra", "truth_idx", "bag_has_truth"
        ).iter_rows():
            qi = int(qid)
            if not has_t or qi < 0 or qi >= len(w_keys):
                continue
            if str(w_keys[qi]) in h2_keys:
                dropped += 1
                continue
            r_list = [int(x) for x in rows]
            f_list = [int(x) for x in fids]
            s_list = [int(x) for x in scans]
            if len(r_list) >= 2 and len(s_list) >= 1:
                kept_bags.append((r_list, f_list, s_list, int(tidx)))
        self.writer_hn_dir = wdir
        self.writer_bags = kept_bags
        self.writer_h2_filtered = dropped

    def open_stores(self) -> tuple[ChainedMolStore, PackedSpectra, PackedStore | None, PackedSpectra | None]:
        mol_store = ChainedMolStore(self.base_packed_dir, self.extra_packed_dir)
        spectra = PackedSpectra.load(self.spectra_dir)
        sec_mol = None
        sec_spec = None
        if self.writer_hn_dir is not None and self.writer_bags:
            sec_mol = PackedStore(self.writer_hn_dir / "packed", sort_formulas=True)
            sec_spec = PackedSpectra.load(self.writer_hn_dir / "spectra")
        return mol_store, spectra, sec_mol, sec_spec

    def sample_bag(
        self,
        owner_idx: int,
        rng: np.random.Generator,
        *,
        k_cands: int = 16,
        max_scans: int = 4,
        p_out_db: float = 0.10,
        p_out_absent: float = 0.10,
        p_cross_formula: float = 0.15,
        deterministic: bool = False,
    ) -> RawBagSpec:
        """Construct one deduplicated canonical-key training/val bag for `owner_idx`."""
        oi = int(owner_idx)
        truth_r = int(self.owner_row[oi])
        truth_kh = int(self.owner_kh[oi])
        grp = int(self.owner_group[oi])
        mass = float(self.owner_mass[oi])

        # Sample up to `max_scans` scans for this owner
        s0, s1 = int(self.owner_scan_off[oi]), int(self.owner_scan_off[oi + 1])
        all_scans = self.owner_scans[s0:s1]
        if len(all_scans) <= max_scans:
            scan_ids = [int(s) for s in all_scans]
        elif deterministic:
            step = max(1, len(all_scans) // max_scans)
            scan_ids = [int(s) for s in all_scans[::step][:max_scans]]
        else:
            sel = rng.choice(len(all_scans), size=max_scans, replace=False)
            scan_ids = [int(all_scans[j]) for j in sel]

        # Decide bag mode: present, OUT_DB (truth omitted from shortlist), or OUT_ABSENT (truth + top rivals omitted)
        mode = 0  # present
        if not deterministic:
            u = float(rng.random())
            if u < p_out_db:
                mode = 1  # OUT_DB
            elif u < p_out_db + p_out_absent:
                mode = 2  # OUT_ABSENT

        cand_rows: list[int] = []
        cand_fids: list[int] = []
        seen_kh: set[int] = set()

        if mode == 0:
            cand_rows.append(truth_r)
            cand_fids.append(0)
            seen_kh.add(truth_kh)
        else:
            seen_kh.add(truth_kh)  # never re-add truth key in outside-state bags!

        # 1. Hard same-formula Tanimoto rivals
        hr = self.hard_rows[oi]
        hk = self.hard_kh[oi]
        valid_h = [j for j in range(len(hr)) if hr[j] >= 0 and int(hk[j]) not in seen_kh]
        # In OUT_ABSENT mode, also drop the top-2 nearest Tanimoto isomers to simulate catalogue-absent truth!
        if mode == 2 and len(valid_h) > 4:
            valid_h = valid_h[2:]

        n_hard_target = min(len(valid_h), max(4, (k_cands * 2) // 3))
        if not deterministic and len(valid_h) > n_hard_target:
            # Mix top hardest + random hard tail
            top_n = min(4, n_hard_target)
            pick = list(valid_h[:top_n])
            rest = valid_h[top_n:]
            extra = rng.choice(rest, size=n_hard_target - top_n, replace=False).tolist()
            pick.extend(extra)
        else:
            pick = valid_h[:n_hard_target]

        for j in pick:
            if len(cand_rows) >= k_cands:
                break
            kh = int(hk[j])
            if kh in seen_kh:
                continue
            seen_kh.add(kh)
            cand_rows.append(int(hr[j]))
            cand_fids.append(0)

        # 2. Catalogue-tail same-formula rivals
        g0, g1 = int(self.grp_off[grp]), int(self.grp_off[grp + 1])
        g_len = g1 - g0
        if g_len > 0 and len(cand_rows) < k_cands:
            need = k_cands - len(cand_rows)
            n_try = min(g_len, need * 3)
            if deterministic:
                idxs = np.linspace(g0, g1 - 1, num=n_try, dtype=np.int64)
            else:
                idxs = rng.integers(g0, g1, size=n_try)
            for idx in idxs:
                if len(cand_rows) >= k_cands:
                    break
                kh = int(self.univ_kh[idx])
                if kh in seen_kh:
                    continue
                seen_kh.add(kh)
                cand_rows.append(int(self.univ_rows[idx]))
                cand_fids.append(0)

        # 3. 10-ppm cross-formula rivals (fill remainder or inject 1-2 for cross-formula calibration)
        need_cross = (len(cand_rows) < k_cands) or (not deterministic and rng.random() < p_cross_formula)
        if need_cross and mass > 1.0:
            tol = max(mass * 12e-6, 0.005)
            lo = int(np.searchsorted(self.mass_sorted_val, mass - tol, side="left"))
            hi = int(np.searchsorted(self.mass_sorted_val, mass + tol, side="right"))
            if hi > lo:
                budget = k_cands - len(cand_rows)
                if budget <= 0 and len(cand_rows) >= 4:
                    # Replace last 2 slots with cross-formula rivals
                    cand_rows = cand_rows[:-2]
                    cand_fids = cand_fids[:-2]
                    budget = 2
                n_try = min(hi - lo, budget * 4)
                idxs = (
                    np.linspace(lo, hi - 1, num=n_try, dtype=np.int64)
                    if deterministic
                    else rng.integers(lo, hi, size=n_try)
                )
                next_fid = 1
                grp_to_fid: dict[int, int] = {grp: 0}
                for idx in idxs:
                    if len(cand_rows) >= k_cands:
                        break
                    kh = int(self.mass_sorted_kh[idx])
                    if kh in seen_kh:
                        continue
                    seen_kh.add(kh)
                    cg = int(self.mass_sorted_grp[idx])
                    fid = grp_to_fid.get(cg)
                    if fid is None:
                        fid = next_fid
                        grp_to_fid[cg] = fid
                        next_fid += 1
                    cand_rows.append(int(self.mass_sorted_row[idx]))
                    cand_fids.append(fid)

        # Fallback if a formula is completely isolated: ensure >= 2 candidates using nearest-mass rivals
        if len(cand_rows) < 2:
            pos = int(np.searchsorted(self.mass_sorted_val, mass))
            for delta in range(1, 32):
                for j in (pos - delta, pos + delta):
                    if 0 <= j < len(self.mass_sorted_row):
                        kh = int(self.mass_sorted_kh[j])
                        if kh not in seen_kh:
                            seen_kh.add(kh)
                            cand_rows.append(int(self.mass_sorted_row[j]))
                            cand_fids.append(99 + len(cand_rows))
                            if len(cand_rows) >= 2:
                                break
                if len(cand_rows) >= 2:
                    break

        # Permute candidate order randomly during training so position carries ZERO signal
        if mode == 0:
            if not deterministic:
                perm = rng.permutation(len(cand_rows))
                cand_rows = [cand_rows[p] for p in perm]
                cand_fids = [cand_fids[p] for p in perm]
                target = int(np.nonzero(perm == 0)[0][0])
            else:
                target = 0
        elif mode == 1:
            target = len(cand_rows)  # OUT_DB
        else:
            target = len(cand_rows) + 1  # OUT_ABSENT

        return RawBagSpec(
            cand_rows=cand_rows,
            cand_formula_ids=cand_fids,
            scan_ids=scan_ids,
            target_state=target,
            store_tag=0,
        )

    def sample_writer_hn_bag(
        self,
        rng: np.random.Generator,
        *,
        max_scans: int = 4,
        p_drop_truth: float = 0.25,
    ) -> RawBagSpec:
        """Sample an H2+V4-clean writer-generated hard-negative bag (with optional truth-deletion -> OUT_ABSENT)."""
        idx = int(rng.integers(0, len(self.writer_bags)))
        rows, fids, scans, tidx = self.writer_bags[idx]
        if len(scans) > max_scans:
            sel = rng.choice(len(scans), size=max_scans, replace=False)
            scan_ids = [scans[j] for j in sel]
        else:
            scan_ids = list(scans)

        if rng.random() < p_drop_truth and len(rows) >= 3:
            # Drop truth, keep actual writer-generated decoys -> supervise OUT_ABSENT!
            cand_rows = [r for j, r in enumerate(rows) if j != tidx]
            cand_fids = [f for j, f in enumerate(fids) if j != tidx]
            target = len(cand_rows) + 1  # OUT_ABSENT
        else:
            perm = rng.permutation(len(rows))
            cand_rows = [rows[p] for p in perm]
            cand_fids = [fids[p] for p in perm]
            target = int(np.nonzero(perm == tidx)[0][0])
        return RawBagSpec(
            cand_rows=cand_rows,
            cand_formula_ids=cand_fids,
            scan_ids=scan_ids,
            target_state=target,
            store_tag=1,
        )
