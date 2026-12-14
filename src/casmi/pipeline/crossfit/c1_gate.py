from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import re
import shutil
import sys
import tempfile
from array import array
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
from numba import njit
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy.optimize import minimize

from casmi.core.cache import random_access
from casmi.core.chem import ELECTRON, PROTON, metric_key, normalize_adduct_alias, parse_adduct
from casmi.core.data.domains import instrument_domain
from casmi.pipeline.crossfit import ROOT, entropy

MONO = {
    "C": 12.0, "H": 1.00782503207, "D": 2.01410177812, "N": 14.0030740048, "O": 15.99491461956,
    "S": 31.97207100, "P": 30.97376163, "F": 18.99840322, "Cl": 34.96885268, "Br": 78.9183371,
    "I": 126.904473, "Na": 22.9897692809, "K": 38.96370668, "Si": 27.9769265325, "B": 11.0093054,
    "Se": 79.9165213, "As": 74.9215965, "Fe": 55.9349375, "Co": 58.933195, "Cu": 62.9295975,
    "Zn": 63.9291422, "Mg": 23.9850417, "Ca": 39.9625909, "Li": 7.01600455, "Al": 26.98153863,
    "Sn": 119.9021947, "Hg": 201.970643, "Pt": 194.9647911, "Gd": 157.9241039, "Ge": 73.9211778,
    "Sb": 120.9038157, "Te": 129.9062244, "Ti": 47.9479463, "Cr": 51.9405075, "Mn": 54.9380451,
    "Ni": 57.9353429, "Ag": 106.905097, "Au": 196.9665687, "Bi": 208.9803987, "Pb": 207.9766521,
    "W": 183.9509312, "Mo": 97.9054082, "Ru": 101.9043493, "Rh": 102.905504, "Pd": 105.903486,
    "Zr": 89.9047044, "Ba": 137.9052472, "Cs": 132.905451933, "Rb": 84.911789738, "Sr": 87.9056121,
    "Tl": 204.9744275, "V": 50.9439595, "Ga": 68.9255736, "In": 114.903878,
}
TOKEN_RE = re.compile(r"([A-Z][a-z]?)(\d*)")
DIMER_RE = re.compile(r"^\[[2-9]M")
WINDOW_DA = 0.015
WINDOW_PPM = 25.0
TOL_V2 = entropy.TOL_V2
TOL_PPM_V2 = 15.0
C1_GATE_SCHEMA_V1 = "c1_gate_v1"
C1_GATE_SCHEMA_V3 = "c1_gate_v3"
C1_GATE_SCHEMA_V4 = "c1_gate_v4"
C1_GATE_SCHEMA_V5 = "c1_gate_v5"
NEURAL_FEATURE_NAMES = (
    "bitp_cos",
    "bitq_pearson",
    "bitp_cos_hinge85",
)
SPECTRAL_V5_FEATURE_NAMES = (
    "s_logcos",
    "s_logcos_mean",
    "min_expl_int",
    "max_unm_int",
)
FEATURE_NAMES = (
    "s1",
    "margin",
    "s_noprec",
    "log1p_n_frag",
    "same_adduct",
    "pmz_err_ppm_scaled",
    "log1p_n_comp_ge70",
)
FEATURE_NAMES_V3 = (
    "s1",
    "margin",
    "s_noprec",
    "s_noprec_mean",
    "modcos_nl",
    "modcos_nl_mean",
    "frac_scans_ge50",
    "log1p_n_frag",
    "same_adduct",
    "pmz_err_ppm_excess",
    "log1p_n_comp_ge70",
    "gap_to_best",
    "best_sim_hinge80",
    "best_sim_hinge90",
)
FEATURE_NAMES_V4 = FEATURE_NAMES_V3 + NEURAL_FEATURE_NAMES
FEATURE_NAMES_V5 = FEATURE_NAMES_V4 + SPECTRAL_V5_FEATURE_NAMES


def formula_mass(formula: str | None) -> float:
    if not formula:
        return float("nan")
    text = str(formula).strip().rstrip("+-")
    if not text or TOKEN_RE.sub("", text):
        return float("nan")
    total = 0.0
    for element, count in TOKEN_RE.findall(text):
        mass = MONO.get(element)
        if mass is None:
            return float("nan")
        total += mass * (int(count) if count else 1)
    return total


def smiles_exact_mass(smiles: str | None, *, ref_mass: float = float("nan")) -> float:
    if not smiles:
        return float("nan")
    s = str(smiles).strip()
    if not s:
        return float("nan")
    if "." in s:
        frags = [p for p in s.split(".") if p]
        cand_masses: list[tuple[int, float]] = []
        for frag in frags:
            mol = Chem.MolFromSmiles(frag)
            if mol is not None:
                m_val = float(Descriptors.ExactMolWt(mol))
                if np.isfinite(m_val) and m_val > 0.0:
                    cand_masses.append((mol.GetNumHeavyAtoms(), m_val))
        if cand_masses:
            if np.isfinite(ref_mass) and ref_mass > 0.0:
                return min(cand_masses, key=lambda t: abs(t[1] - ref_mass))[1]
            return max(cand_masses, key=lambda t: (t[0], t[1]))[1]
    mol = Chem.MolFromSmiles(s)
    if mol is None:
        return float("nan")
    m_val = float(Descriptors.ExactMolWt(mol))
    return m_val if (np.isfinite(m_val) and m_val > 0.0) else float("nan")


def is_dimer_adduct(adduct: str | None) -> bool:
    if not adduct:
        return False
    return bool(DIMER_RE.match(normalize_adduct_alias(str(adduct))))


def polarity_code(ionization_mode: str | None, adduct: str | None = None) -> int:
    if ionization_mode:
        low = str(ionization_mode).strip().lower()
        if low.startswith("pos") or low == "+":
            return 1
        if low.startswith("neg") or low == "-":
            return -1
    if adduct:
        s = normalize_adduct_alias(str(adduct))
        if s.endswith("+"):
            return 1
        if s.endswith("-"):
            return -1
        pa = parse_adduct(s)
        if pa is not None:
            return 1 if pa.charge > 0 else (-1 if pa.charge < 0 else 0)
    return 0


def search_window_da(
    precursor_mz: float | None,
    base_window_da: float = WINDOW_DA,
    window_ppm: float = WINDOW_PPM,
) -> float:
    base = float(base_window_da)
    if precursor_mz is None or window_ppm <= 0.0:
        return base
    pmz = float(precursor_mz)
    if not np.isfinite(pmz) or pmz <= 0.0:
        return base
    return max(base, float(window_ppm) * 1e-6 * pmz)


def query_neutral_mass(precursor_mz: float | None, adduct: str | None, *, hidden_electron_shift: bool = False, pol: int = 0) -> float:
    if precursor_mz is None:
        return float("nan")
    pmz = float(precursor_mz)
    if not np.isfinite(pmz):
        return float("nan")
    if hidden_electron_shift and pol > 0:
        pmz -= ELECTRON
    default_add = "[M-H]-" if pol < 0 else "[M+H]+"
    pa = parse_adduct(normalize_adduct_alias(str(adduct or default_add)))
    if pa is not None:
        return float(pa.neutral_mass(pmz))
    if pol < 0:
        return pmz + PROTON
    return pmz - PROTON


def _noprec_stats(
    m1: np.ndarray,
    i1: np.ndarray,
    p1: float,
    m2: np.ndarray,
    i2: np.ndarray,
    p2: float,
    tol: float,
    tol_ppm: float = 0.0,
) -> tuple[float, int]:
    return entropy.noprec_stats(m1, i1, p1, m2, i2, p2, tol, tol_ppm)


class _PeakStore:
    def __init__(self, n_rows: int) -> None:
        self._n_rows = int(n_rows)
        self._row_code: np.ndarray | None = None
        self._slabs: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        self._extra: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self._empty_f32 = np.zeros(0, dtype=np.float32)

    def add_slab(
        self,
        row_indices: np.ndarray,
        mz_slab: np.ndarray,
        in_slab: np.ndarray,
        off_slab: np.ndarray,
    ) -> None:
        n = len(row_indices)
        if n == 0:
            return
        if self._row_code is None:
            self._row_code = np.full(self._n_rows, -1, dtype=np.int64)
        s_idx = len(self._slabs)
        self._slabs.append((mz_slab, in_slab, off_slab))
        codes = (np.int64(s_idx) << 32) | np.arange(n, dtype=np.int64)
        self._row_code[row_indices] = codes
        if self._extra:
            for ri in row_indices.tolist():
                self._extra.pop(ri, None)

    def missing_rows(self, need: set[int] | np.ndarray, n_limit: int) -> np.ndarray:
        if not len(need):
            return np.zeros(0, dtype=np.int64)
        if isinstance(need, np.ndarray):
            arr = np.asarray(need, dtype=np.int64).reshape(-1)
        else:
            arr = np.fromiter((int(r) for r in need), dtype=np.int64, count=len(need))
        lim = min(int(n_limit), self._n_rows)
        arr = arr[(arr >= 0) & (arr < lim)]
        if not len(arr):
            return np.zeros(0, dtype=np.int64)
        if self._row_code is not None:
            miss_mask = self._row_code[arr] < 0
            if not miss_mask.any():
                return np.zeros(0, dtype=np.int64)
            arr = arr[miss_mask]
        if self._extra:
            arr = np.array([r for r in arr.tolist() if r not in self._extra], dtype=np.int64)
            if not len(arr):
                return np.zeros(0, dtype=np.int64)
        return np.unique(arr)

    def __contains__(self, r: object) -> bool:
        if not isinstance(r, (int, np.integer)):
            return False
        ri = int(r)
        if self._row_code is not None and 0 <= ri < self._n_rows and int(self._row_code[ri]) >= 0:
            return True
        return ri in self._extra

    def get(self, r: int, default: tuple[np.ndarray, np.ndarray] | None = None) -> tuple[np.ndarray, np.ndarray] | None:
        ri = int(r)
        if self._row_code is not None and 0 <= ri < self._n_rows:
            code = int(self._row_code[ri])
            if code >= 0:
                s_idx = code >> 32
                loc = code & 0xFFFFFFFF
                mz_s, in_s, off_s = self._slabs[s_idx]
                lo, hi = int(off_s[loc]), int(off_s[loc + 1])
                if hi <= lo:
                    return self._empty_f32, self._empty_f32
                return mz_s[lo:hi], in_s[lo:hi]
        return self._extra.get(ri, default)

    def __getitem__(self, r: int) -> tuple[np.ndarray, np.ndarray]:
        got = self.get(r)
        if got is None:
            raise KeyError(r)
        return got

    def __setitem__(self, r: int, val: tuple[np.ndarray, np.ndarray]) -> None:
        ri = int(r)
        if self._row_code is not None and 0 <= ri < self._n_rows:
            self._row_code[ri] = -1
        self._extra[ri] = val

    def update(self, other: Mapping[int, tuple[np.ndarray, np.ndarray]]) -> None:
        for k, v in other.items():
            self[int(k)] = v

    def __len__(self) -> int:
        n_slab = int(np.count_nonzero(self._row_code >= 0)) if self._row_code is not None else 0
        return n_slab + len(self._extra)

    def clear(self) -> None:
        self._row_code = None
        self._slabs.clear()
        self._extra.clear()


class _CleanStore:
    def __init__(self, n_rows: int, chunk_floats: int | None = None) -> None:
        self._n_rows = int(n_rows)
        default_chunk = min(2_097_152, max(4096, self._n_rows * 32))
        self._chunk_floats = max(1024, int(default_chunk if chunk_floats is None else chunk_floats))
        self._row_slot: np.ndarray | None = None
        self._slot_chunk = array("i")
        self._slot_lo = array("i")
        self._slot_hi = array("i")
        self._mz_chunks: list[np.ndarray] = []
        self._in_chunks: list[np.ndarray] = []
        self._pos = 0
        self._empty_f32 = np.zeros(0, dtype=np.float32)

    def get(self, r: int) -> tuple[np.ndarray, np.ndarray] | None:
        if self._row_slot is None or r < 0 or r >= self._n_rows:
            return None
        slot = int(self._row_slot[r])
        if slot < 0:
            return None
        c = self._slot_chunk[slot]
        if c < 0:
            return self._empty_f32, self._empty_f32
        lo = self._slot_lo[slot]
        hi = self._slot_hi[slot]
        return self._mz_chunks[c][lo:hi], self._in_chunks[c][lo:hi]

    def put(self, r: int, mz: np.ndarray, inten: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if r < 0 or r >= self._n_rows:
            return mz, inten
        if self._row_slot is None:
            self._row_slot = np.full(self._n_rows, -1, dtype=np.int32)
        k = len(mz)
        slot = len(self._slot_chunk)
        if k == 0:
            self._slot_chunk.append(-1)
            self._slot_lo.append(0)
            self._slot_hi.append(0)
            self._row_slot[r] = slot
            return self._empty_f32, self._empty_f32
        if not self._mz_chunks or self._pos + k > len(self._mz_chunks[-1]):
            cap = max(self._chunk_floats, k)
            self._mz_chunks.append(np.empty(cap, dtype=np.float32))
            self._in_chunks.append(np.empty(cap, dtype=np.float32))
            self._pos = 0
        c = len(self._mz_chunks) - 1
        lo = self._pos
        hi = lo + k
        mz_buf = self._mz_chunks[c]
        in_buf = self._in_chunks[c]
        mz_buf[lo:hi] = mz
        in_buf[lo:hi] = inten
        self._pos = hi
        self._slot_chunk.append(c)
        self._slot_lo.append(lo)
        self._slot_hi.append(hi)
        self._row_slot[r] = slot
        return mz_buf[lo:hi], in_buf[lo:hi]

    def clear(self) -> None:
        self._row_slot = None
        self._slot_chunk = array("i")
        self._slot_lo = array("i")
        self._slot_hi = array("i")
        self._mz_chunks.clear()
        self._in_chunks.clear()
        self._pos = 0


def _extract_arrow_row_group(
    tbl: pa.Table,
    sel_local: np.ndarray,
    sel_idx: np.ndarray,
    mz_col: str,
    int_col: str,
    peaks: dict[int, tuple[np.ndarray, np.ndarray]] | _PeakStore,
) -> bool:
    mz_col_c = tbl.column(mz_col)
    in_col_c = tbl.column(int_col)
    if mz_col_c.num_chunks != 1 or in_col_c.num_chunks != 1:
        return False
    mz_c = mz_col_c.chunk(0)
    in_c = in_col_c.chunk(0)
    if not isinstance(mz_c, (pa.ListArray, pa.LargeListArray)) or not isinstance(
        in_c, (pa.ListArray, pa.LargeListArray)
    ):
        return False
    if mz_c.offset != 0 or in_c.offset != 0:
        return False
    if mz_c.values.offset != 0 or in_c.values.offset != 0:
        return False
    if not (pa.types.is_floating(mz_c.type.value_type) or pa.types.is_integer(mz_c.type.value_type)):
        return False
    if not (pa.types.is_floating(in_c.type.value_type) or pa.types.is_integer(in_c.type.value_type)):
        return False
    if mz_c.values.null_count != 0 or in_c.values.null_count != 0:
        return False

    mz_off = mz_c.offsets.to_numpy(zero_copy_only=False)
    in_off = in_c.offsets.to_numpy(zero_copy_only=False)
    mz_val = mz_c.values.to_numpy(zero_copy_only=False)
    in_val = in_c.values.to_numpy(zero_copy_only=False)

    lens = np.minimum(
        mz_off[sel_local + 1] - mz_off[sel_local],
        in_off[sel_local + 1] - in_off[sel_local],
    ).astype(np.int64, copy=False)
    if mz_c.null_count > 0:
        mz_valid = mz_c.is_valid().to_numpy(zero_copy_only=False)[sel_local]
        lens = np.where(mz_valid, lens, 0)
    if in_c.null_count > 0:
        in_valid = in_c.is_valid().to_numpy(zero_copy_only=False)[sel_local]
        lens = np.where(in_valid, lens, 0)
    lens = np.maximum(lens, 0)

    out_off = np.empty(len(sel_local) + 1, dtype=np.int64)
    out_off[0] = 0
    np.cumsum(lens, out=out_off[1:])
    tot = int(out_off[-1])
    out_mz = np.empty(tot, dtype=np.float32)
    out_in = np.empty(tot, dtype=np.float32)
    mz_starts = mz_off[sel_local]
    in_starts = in_off[sel_local]
    for ms, is_, k, o in zip(
        mz_starts.tolist(),
        in_starts.tolist(),
        lens.tolist(),
        out_off[:-1].tolist(),
        strict=True,
    ):
        if k > 0:
            out_mz[o : o + k] = mz_val[ms : ms + k]
            out_in[o : o + k] = in_val[is_ : is_ + k]

    if isinstance(peaks, _PeakStore):
        peaks.add_slab(sel_idx, out_mz, out_in, out_off)
    else:
        empty_f32 = np.zeros(0, dtype=np.float32)
        for r, o0, o1 in zip(sel_idx.tolist(), out_off[:-1].tolist(), out_off[1:].tolist(), strict=True):
            if o1 > o0:
                peaks[r] = (out_mz[o0:o1], out_in[o0:o1])
            else:
                peaks[r] = (empty_f32, empty_f32)
    return True


C1_PEAK_MMAP_SCHEMA = "c1_peak_mmap_v1"
_PEAK_MMAP_MIN_ROWS = 50_000
_PEAK_MMAP_CACHE: dict[tuple[str, int, int, str, str], PeakMmapStore | None] = {}


@njit(cache=True, nogil=True)
def _gather_peak_slab_f32(
    mz: np.ndarray,
    inten: np.ndarray,
    off: np.ndarray,
    rows: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(rows)
    out_off = np.empty(n + 1, dtype=np.int64)
    out_off[0] = 0
    total = np.int64(0)
    for i in range(n):
        r = rows[i]
        total += off[r + 1] - off[r]
        out_off[i + 1] = total
    out_mz = np.empty(total, dtype=np.float32)
    out_in = np.empty(total, dtype=np.float32)
    pos = np.int64(0)
    for i in range(n):
        r = rows[i]
        lo = off[r]
        hi = off[r + 1]
        for j in range(lo, hi):
            out_mz[pos] = mz[j]
            out_in[pos] = inten[j]
            pos += 1
    return out_mz, out_in, out_off


class PeakMmapStore:
    def __init__(self, root: Path, n_rows: int, n_peaks: int) -> None:
        self.root = Path(root)
        self.n_rows = int(n_rows)
        self.n_peaks = int(n_peaks)
        self.off = np.memmap(self.root / "off.i64.bin", dtype=np.int64, mode="r", shape=(self.n_rows + 1,))
        if self.n_peaks > 0:
            self.mz = np.memmap(self.root / "mz.f32.bin", dtype=np.float32, mode="r", shape=(self.n_peaks,))
            self.inten = np.memmap(self.root / "in.f32.bin", dtype=np.float32, mode="r", shape=(self.n_peaks,))
        else:
            self.mz = np.zeros(0, dtype=np.float32)
            self.inten = np.zeros(0, dtype=np.float32)
        random_access(self.off)
        if self.n_peaks > 0:
            random_access(self.mz)
            random_access(self.inten)

    def read_into(
        self,
        pq_rows: np.ndarray,
        target_indices: np.ndarray,
        peaks: dict[int, tuple[np.ndarray, np.ndarray]] | _PeakStore,
    ) -> None:
        if not len(pq_rows):
            return
        rows_i64 = np.ascontiguousarray(pq_rows, dtype=np.int64)
        out_mz, out_in, out_off = _gather_peak_slab_f32(self.mz, self.inten, self.off, rows_i64)
        if isinstance(peaks, _PeakStore):
            peaks.add_slab(target_indices, out_mz, out_in, out_off)
        else:
            empty_f32 = np.zeros(0, dtype=np.float32)
            for r, o0, o1 in zip(
                target_indices.tolist(),
                out_off[:-1].tolist(),
                out_off[1:].tolist(),
                strict=True,
            ):
                if o1 > o0:
                    peaks[r] = (out_mz[o0:o1], out_in[o0:o1])
                else:
                    peaks[r] = (empty_f32, empty_f32)


def _peak_mmap_valid(
    cand_dir: Path,
    *,
    source_size: int,
    source_mtime_ns: int | None,
    n_rows: int,
    mz_col: str,
    int_col: str,
) -> PeakMmapStore | None:
    meta_p = cand_dir / "meta.json"
    off_p = cand_dir / "off.i64.bin"
    mz_p = cand_dir / "mz.f32.bin"
    in_p = cand_dir / "in.f32.bin"
    if not (meta_p.is_file() and off_p.is_file() and mz_p.is_file() and in_p.is_file()):
        return None
    try:
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if meta.get("schema") != C1_PEAK_MMAP_SCHEMA:
        return None
    if int(meta.get("source_size", -1)) != int(source_size):
        return None
    if source_mtime_ns is not None and int(meta.get("source_mtime_ns", -1)) != int(source_mtime_ns):
        return None
    if int(meta.get("n_rows", -1)) != int(n_rows):
        return None
    if meta.get("mz_col") != mz_col or meta.get("int_col") != int_col:
        return None
    n_peaks = int(meta.get("n_peaks", -1))
    if n_peaks < 0:
        return None
    try:
        if off_p.stat().st_size != (n_rows + 1) * 8:
            return None
        if mz_p.stat().st_size != n_peaks * 4 or in_p.stat().st_size != n_peaks * 4:
            return None
    except OSError:
        return None
    return PeakMmapStore(cand_dir, n_rows, n_peaks)


def _extract_rg_flat_f32(
    tbl: pa.Table,
    mz_col: str,
    int_col: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mz_c = tbl.column(mz_col).combine_chunks()
    in_c = tbl.column(int_col).combine_chunks()
    n = len(mz_c)
    if (
        (pa.types.is_list(mz_c.type) or pa.types.is_large_list(mz_c.type))
        and (pa.types.is_list(in_c.type) or pa.types.is_large_list(in_c.type))
        and (pa.types.is_floating(mz_c.type.value_type) or pa.types.is_integer(mz_c.type.value_type))
        and (pa.types.is_floating(in_c.type.value_type) or pa.types.is_integer(in_c.type.value_type))
        and mz_c.values.null_count == 0
        and in_c.values.null_count == 0
    ):
        mz_off = mz_c.offsets.to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
        in_off = in_c.offsets.to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
        mz_val = mz_c.values.to_numpy(zero_copy_only=False)
        in_val = in_c.values.to_numpy(zero_copy_only=False)
        mz_lens = mz_off[1:] - mz_off[:-1]
        in_lens = in_off[1:] - in_off[:-1]
        lens = np.minimum(mz_lens, in_lens)
        if mz_c.null_count > 0:
            lens = np.where(mz_c.is_valid().to_numpy(zero_copy_only=False), lens, 0)
        if in_c.null_count > 0:
            lens = np.where(in_c.is_valid().to_numpy(zero_copy_only=False), lens, 0)
        lens = np.maximum(lens, 0)
        if (
            mz_c.null_count == 0
            and in_c.null_count == 0
            and len(mz_val) == len(in_val)
            and bool(np.array_equal(mz_lens, in_lens))
            and int(mz_off[0]) == 0
            and int(in_off[0]) == 0
        ):
            return (
                np.ascontiguousarray(mz_val, dtype=np.float32),
                np.ascontiguousarray(in_val, dtype=np.float32),
                lens.astype(np.int64, copy=False),
            )
        tot = int(lens.sum())
        out_mz = np.empty(tot, dtype=np.float32)
        out_in = np.empty(tot, dtype=np.float32)
        pos = 0
        for ms, is_, k in zip(mz_off[:-1].tolist(), in_off[:-1].tolist(), lens.tolist(), strict=True):
            if k > 0:
                out_mz[pos : pos + k] = mz_val[ms : ms + k]
                out_in[pos : pos + k] = in_val[is_ : is_ + k]
                pos += k
        return out_mz, out_in, lens.astype(np.int64, copy=False)
    df_rg = pl.from_arrow(tbl)
    mz_parts: list[np.ndarray] = []
    in_parts: list[np.ndarray] = []
    lens_l = np.zeros(n, dtype=np.int64)
    for i, (a, b) in enumerate(zip(df_rg[mz_col].to_list(), df_rg[int_col].to_list(), strict=True)):
        ma = np.asarray(a if a is not None else (), dtype=np.float32)
        ib = np.asarray(b if b is not None else (), dtype=np.float32)
        k = min(len(ma), len(ib))
        lens_l[i] = k
        if k > 0:
            mz_parts.append(ma[:k])
            in_parts.append(ib[:k])
    return (
        np.concatenate(mz_parts) if mz_parts else np.zeros(0, dtype=np.float32),
        np.concatenate(in_parts) if in_parts else np.zeros(0, dtype=np.float32),
        lens_l,
    )


def build_peak_mmap(
    path: Path,
    out_dir: Path,
    mz_col: str,
    int_col: str,
) -> PeakMmapStore | None:
    src = Path(path).resolve()
    st = src.stat()
    raw = pq.ParquetFile(src)
    n_rows = int(raw.metadata.num_rows)
    existing = _peak_mmap_valid(
        out_dir,
        source_size=st.st_size,
        source_mtime_ns=st.st_mtime_ns,
        n_rows=n_rows,
        mz_col=mz_col,
        int_col=int_col,
    )
    if existing is not None:
        return existing
    tmp_dir: Path | None = None
    try:
        out_dir.parent.mkdir(parents=True, exist_ok=True)
        tmp_dir = Path(tempfile.mkdtemp(dir=out_dir.parent, prefix=f".{out_dir.name}.", suffix=".tmp"))
        off_arr = np.empty(n_rows + 1, dtype=np.int64)
        off_arr[0] = 0
        row_cur = 0
        peak_cur = 0
        with (
            open(tmp_dir / "mz.f32.bin", "wb") as f_mz,
            open(tmp_dir / "in.f32.bin", "wb") as f_in,
        ):
            for g in range(raw.num_row_groups):
                tbl = raw.read_row_group(g, columns=[mz_col, int_col])
                mz_b, in_b, lens_b = _extract_rg_flat_f32(tbl, mz_col, int_col)
                del tbl
                nr = len(lens_b)
                if nr > 0:
                    cs = np.cumsum(lens_b, dtype=np.int64)
                    off_arr[row_cur + 1 : row_cur + 1 + nr] = peak_cur + cs
                    row_cur += nr
                    peak_cur += int(cs[-1])
                if len(mz_b) > 0:
                    f_mz.write(np.ascontiguousarray(mz_b, dtype=np.float32).tobytes())
                    f_in.write(np.ascontiguousarray(in_b, dtype=np.float32).tobytes())
                del mz_b, in_b, lens_b
        if row_cur != n_rows:
            raise ValueError(f"row count mismatch building peak mmap: {row_cur} != {n_rows}")
        with open(tmp_dir / "off.i64.bin", "wb") as f_off:
            f_off.write(off_arr.tobytes())
        meta = {
            "schema": C1_PEAK_MMAP_SCHEMA,
            "source_size": int(st.st_size),
            "source_mtime_ns": int(st.st_mtime_ns),
            "n_rows": int(n_rows),
            "n_peaks": int(peak_cur),
            "mz_col": mz_col,
            "int_col": int_col,
        }
        (tmp_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        try:
            os.replace(tmp_dir, out_dir)
            tmp_dir = None
        except OSError:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            tmp_dir = None
            return _peak_mmap_valid(
                out_dir,
                source_size=st.st_size,
                source_mtime_ns=st.st_mtime_ns,
                n_rows=n_rows,
                mz_col=mz_col,
                int_col=int_col,
            )
        return PeakMmapStore(out_dir, n_rows, peak_cur)
    except OSError:
        return None
    finally:
        pa.default_memory_pool().release_unused()
        if tmp_dir is not None and tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)


def open_peak_mmap(
    path: Path,
    mz_col: str,
    int_col: str,
    *,
    allow_build: bool = True,
    min_rows: int = _PEAK_MMAP_MIN_ROWS,
) -> PeakMmapStore | None:
    if os.environ.get("CASMI_C1_PEAK_MMAP", "1").strip().lower() in ("0", "false", "off"):
        return None
    src = Path(path)
    if not src.is_file():
        return None
    try:
        res_src = src.resolve()
        st = res_src.stat()
    except OSError:
        return None
    ckey = (str(res_src), int(st.st_size), int(st.st_mtime_ns), mz_col, int_col)
    if ckey in _PEAK_MMAP_CACHE:
        return _PEAK_MMAP_CACHE[ckey]
    try:
        n_rows = int(pq.ParquetFile(res_src).metadata.num_rows)
    except Exception:
        _PEAK_MMAP_CACHE[ckey] = None
        return None

    for sib in (src.parent / f"{src.stem}.peaks_v1", res_src.parent / f"{res_src.stem}.peaks_v1"):
        try:
            got = _peak_mmap_valid(
                sib,
                source_size=st.st_size,
                source_mtime_ns=None,
                n_rows=n_rows,
                mz_col=mz_col,
                int_col=int_col,
            )
        except OSError:
            got = None
        if got is not None:
            _PEAK_MMAP_CACHE[ckey] = got
            return got

    key_str = f"{C1_PEAK_MMAP_SCHEMA}|{res_src}|{st.st_size}|{st.st_mtime_ns}|{mz_col}|{int_col}"
    dig = hashlib.sha256(key_str.encode("utf-8")).hexdigest()[:16]
    cache_dir = ROOT / "data/cache/c1_peaks_v1" / f"{res_src.stem}_{dig}"
    try:
        got = _peak_mmap_valid(
            cache_dir,
            source_size=st.st_size,
            source_mtime_ns=st.st_mtime_ns,
            n_rows=n_rows,
            mz_col=mz_col,
            int_col=int_col,
        )
    except OSError:
        got = None
    if got is not None:
        _PEAK_MMAP_CACHE[ckey] = got
        return got

    deadline_active = bool(os.environ.get("CASMI_DEADLINE_EPOCH", "").strip())
    force_build = os.environ.get("CASMI_C1_PEAK_MMAP_BUILD", "").strip().lower() in ("1", "true", "yes")
    eff_allow_build = bool(allow_build) and (not deadline_active or force_build)
    if eff_allow_build and n_rows >= int(min_rows):
        built = build_peak_mmap(res_src, cache_dir, mz_col, int_col)
        _PEAK_MMAP_CACHE[ckey] = built
        return built
    return None


def _read_parquet_rows(
    path: Path,
    pq_rows: np.ndarray,
    target_indices: np.ndarray,
    mz_col: str,
    int_col: str,
    peaks: dict[int, tuple[np.ndarray, np.ndarray]] | _PeakStore,
) -> None:
    if not len(pq_rows):
        return
    ord_r = np.argsort(pq_rows, kind="stable")
    pq_sorted = pq_rows[ord_r]
    idx_sorted = target_indices[ord_r]
    pmmap = open_peak_mmap(path, mz_col, int_col, allow_build=True)
    if pmmap is not None:
        pmmap.read_into(pq_sorted, idx_sorted, peaks)
        return
    raw = pq.ParquetFile(path)
    base = 0
    try:
        for g in range(raw.num_row_groups):
            n = raw.metadata.row_group(g).num_rows
            lo = int(np.searchsorted(pq_sorted, base, side="left"))
            hi = int(np.searchsorted(pq_sorted, base + n, side="left"))
            if hi > lo:
                sel_local = pq_sorted[lo:hi] - base
                sel_idx = idx_sorted[lo:hi]
                tbl = raw.read_row_group(g, columns=[mz_col, int_col])
                if not _extract_arrow_row_group(tbl, sel_local, sel_idx, mz_col, int_col, peaks):
                    got = pl.from_arrow(tbl)[sel_local]
                    for r, a, b in zip(sel_idx.tolist(), got[mz_col].to_list(), got[int_col].to_list(), strict=True):
                        ma = np.asarray(a if a is not None else (), dtype=np.float32)
                        ib = np.asarray(b if b is not None else (), dtype=np.float32)
                        k = min(len(ma), len(ib))
                        peaks[r] = (ma[:k], ib[:k])
                del tbl
            base += n
    finally:
        pa.default_memory_pool().release_unused()


def _load_structures_canon_map(path: Path) -> dict[str, str]:
    if not path.is_file():
        return {}
    schema = set(pq.read_schema(path).names)
    if "key" not in schema:
        return {}
    cols = ["key", "train_ik14s"] if "train_ik14s" in schema else ["key"]
    df = pl.read_parquet(path, columns=cols)
    out: dict[str, str] = {}
    keys_l = df["key"].cast(pl.String).fill_null("").to_list()
    tiks_l = df["train_ik14s"].to_list() if "train_ik14s" in df.columns else [None] * df.height
    for sk, tiks in zip(keys_l, tiks_l, strict=True):
        if not sk:
            continue
        sk_i = sys.intern(sk)
        out[sk_i] = sk_i
        if tiks:
            for x in tiks:
                if x:
                    out[sys.intern(str(x))] = sk_i
    return out


_INST_DOM_CODE: dict[str, int] = {
    "timstof": 1,
    "qtof": 2,
    "orbitrap": 3,
    "itft": 4,
}
_CE_NUM_RE = re.compile(r"\d+(?:\.\d+)?")
_CE_REJECT_RE = re.compile(r"(?i)%|\b(?:nce|normalized)\b")
_CE_WORD_RE = re.compile(r"(?i)\b(?:hcd|cid|ce|ev|v|stepped|ramp|ramped|nominal)\b")
_CE_ALLOWED_RE = re.compile(r"^[0-9.,;\s/\-\[\]\(\)]+$")
_CE_NEG_RE = re.compile(r"(?:^|[\s,;\[\(\/])-\s*\d")
SAME_CE_FEATURE_NAMES: tuple[str, ...] = (
    "same_ce_cos",
    "same_ce_logcos",
    "same_ce_max_unm",
    "same_ce_log_ratio",
    "same_ce_log1p_nunm5",
)


def _inst_dom_code(inst: object) -> int:
    if inst is None:
        return 0
    s = str(inst).strip()
    if not s:
        return 0
    return _INST_DOM_CODE.get(instrument_domain(s), 0)


def _inst_dom_array(vals: Sequence[object]) -> np.ndarray:
    cache: dict[object, int] = {}
    out = np.empty(len(vals), dtype=np.int8)
    for i, v in enumerate(vals):
        c = cache.get(v)
        if c is None:
            c = _inst_dom_code(v)
            cache[v] = c
        out[i] = c
    return out


def _parse_ce_spec(val: object) -> tuple[float, float, int]:
    if val is None or isinstance(val, bool):
        return float("nan"), float("nan"), 0
    if isinstance(val, (int, float, np.integer, np.floating)):
        fv = float(val)
        return (fv, 0.0, 1) if (math.isfinite(fv) and fv > 0.0) else (float("nan"), float("nan"), 0)
    if isinstance(val, (list, tuple, np.ndarray)):
        nums: list[float] = []
        for x in val:
            if x is None or isinstance(x, bool):
                continue
            try:
                fx = float(x)
            except (TypeError, ValueError):
                continue
            if math.isfinite(fx) and fx > 0.0:
                nums.append(fx)
        if not nums:
            return float("nan"), float("nan"), 0
        if len(nums) == 1:
            return nums[0], 0.0, 1
        return float(sum(nums) / len(nums)), float(max(nums) - min(nums)), 2
    s = str(val).strip()
    if not s or _CE_REJECT_RE.search(s):
        return float("nan"), float("nan"), 0
    cleaned = _CE_WORD_RE.sub(" ", s).strip()
    if not cleaned or not _CE_ALLOWED_RE.match(cleaned) or _CE_NEG_RE.search(cleaned):
        return float("nan"), float("nan"), 0
    nums = [float(x) for x in _CE_NUM_RE.findall(cleaned) if float(x) > 0.0]
    if not nums:
        return float("nan"), float("nan"), 0
    if len(nums) == 1:
        return nums[0], 0.0, 1
    return float(sum(nums) / len(nums)), float(max(nums) - min(nums)), 2


def _parse_ce_column(vals: Sequence[object]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(vals)
    ce_m = np.full(n, np.nan, dtype=np.float32)
    ce_s = np.full(n, np.nan, dtype=np.float32)
    ce_k = np.zeros(n, dtype=np.int8)
    cache: dict[object, tuple[float, float, int]] = {}
    for i, v in enumerate(vals):
        if v is None:
            continue
        key = tuple(v) if isinstance(v, list) else (tuple(v.tolist()) if isinstance(v, np.ndarray) else v)
        got = cache.get(key)
        if got is None:
            got = _parse_ce_spec(v)
            cache[key] = got
        ce_m[i] = got[0]
        ce_s[i] = got[1]
        ce_k[i] = got[2]
    return ce_m, ce_s, ce_k


def same_ce_feature_vector(hit: Mapping[str, object]) -> np.ndarray:
    cos_v = float(hit.get("same_ce_cos", 0.0) or 0.0)
    lc_v = float(hit.get("same_ce_logcos", 0.0) or 0.0)
    unm_v = float(hit.get("same_ce_max_unm", 0.0) or 0.0)
    lr_v = float(hit.get("same_ce_log_ratio", 0.0) or 0.0)
    nu5_raw = float(hit.get("same_ce_n_unm5", 0.0) or 0.0)
    nu5_log = float(np.log1p(max(0.0, nu5_raw))) if math.isfinite(nu5_raw) else float("nan")
    return np.array(
        [
            cos_v,
            lc_v,
            unm_v,
            lr_v,
            nu5_log,
        ],
        dtype=np.float64,
    )


def _is_m_ion_query_adduct(adduct: object, pol: int) -> bool:
    norm = normalize_adduct_alias(str(adduct or ""))
    if pol > 0:
        return norm in ("", "[M+H]+", "[M]+")
    if pol < 0:
        return norm in ("", "[M-H]-", "[M]-")
    return norm in ("", "[M+H]+", "[M]+", "[M-H]-", "[M]-")


def _is_m_ion_alias_pair(qa: str, ra: str) -> bool:
    return (
        (qa == "[M+H]+" and ra == "[M]+")
        or (qa == "[M]+" and ra == "[M+H]+")
        or (qa == "[M-H]-" and ra == "[M]-")
        or (qa == "[M]-" and ra == "[M-H]-")
    )


class LibraryIndex:
    def __init__(
        self,
        train_path: Path,
        *,
        ext_lib_dir: Path | None = None,
        extra_ms2_parquets: Sequence[Path] | None = None,
        own_map: Mapping[str, str] | None = None,
    ) -> None:
        self.train_path = Path(train_path)
        tr_schema = set(pq.read_schema(self.train_path).names)
        cols = ["inchikey14", "normalized_smiles", "molecular_formula", "precursor_mz", "ionization_mode", "adduct"]
        for opt_tc in ("instrument_type", "collision_energy_ev"):
            if opt_tc in tr_schema:
                cols.append(opt_tc)
        meta = pl.scan_parquet(self.train_path).select(cols).collect()
        formulas = meta["molecular_formula"].unique().to_list()
        f_mass = {f: formula_mass(f) for f in formulas}
        self.n_train = meta.height
        self.n_ext = 0
        self.n_extra = 0
        self.ext_spectra_path: Path | None = None
        self.ext_parquet_rows = np.zeros(0, dtype=np.int64)
        self._extra_sources: list[tuple[int, int, Path, np.ndarray, str, str]] = []
        self.alt_ik14s: dict[int, tuple[str, ...]] = {}
        self.ik14_to_canon: dict[str, str] = {}
        if own_map:
            for rk, ck in own_map.items():
                if rk and ck:
                    ck_i = sys.intern(str(ck))
                    self.ik14_to_canon[sys.intern(str(rk))] = ck_i
                    self.ik14_to_canon.setdefault(ck_i, ck_i)

        tr_mass = np.array([f_mass.get(f, np.nan) for f in meta["molecular_formula"].to_list()], dtype=np.float64)
        tr_prec = meta["precursor_mz"].fill_null(np.nan).to_numpy().astype(np.float64)
        tr_ik14 = [sys.intern(s) for s in meta["inchikey14"].fill_null("").to_list()]
        tr_key = [""] * self.n_train
        tr_has_canon = np.zeros(self.n_train, dtype=np.bool_)
        tr_smiles = [sys.intern(s) for s in meta["normalized_smiles"].fill_null("").to_list()]
        tr_adducts = [sys.intern(s) for s in meta["adduct"].fill_null("").to_list()]
        tr_modes = meta["ionization_mode"].fill_null("").to_list()
        tr_pol = np.array([polarity_code(m, a) for m, a in zip(tr_modes, tr_adducts, strict=True)], dtype=np.int8)
        tr_dimer = np.array([is_dimer_adduct(a) for a in tr_adducts], dtype=np.bool_)
        tr_inst_dom = (
            _inst_dom_array(meta["instrument_type"].to_list())
            if "instrument_type" in meta.columns
            else np.zeros(self.n_train, dtype=np.int8)
        )
        if "collision_energy_ev" in meta.columns:
            tr_ce_mean, tr_ce_span, tr_ce_kind = _parse_ce_column(meta["collision_energy_ev"].to_list())
        else:
            tr_ce_mean = np.full(self.n_train, np.nan, dtype=np.float32)
            tr_ce_span = np.full(self.n_train, np.nan, dtype=np.float32)
            tr_ce_kind = np.zeros(self.n_train, dtype=np.int8)

        if ext_lib_dir is not None:
            ext_dir = Path(ext_lib_dir)
            sp_path = ext_dir / "spectra.parquet"
            st_path = ext_dir / "structures.parquet"
            if not sp_path.is_file():
                raise FileNotFoundError(f"missing external C1 spectra parquet: {sp_path}")
            if not st_path.is_file():
                raise FileNotFoundError(f"missing external C1 structures parquet: {st_path}")
            self.ext_spectra_path = sp_path
            sp_schema = set(pq.read_schema(sp_path).names)
            st_schema = set(pq.read_schema(st_path).names)
            sp_cols = ["mol_id", "adduct", "precursor_mz"]
            if "high_res" in sp_schema:
                sp_cols.append("high_res")
            if "mode" in sp_schema:
                sp_cols.append("mode")
            if "instrument" in sp_schema:
                sp_cols.append("instrument")
            elif "instrument_type" in sp_schema:
                sp_cols.append("instrument_type")
            if "ce" in sp_schema:
                sp_cols.append("ce")
            elif "collision_energy_ev" in sp_schema:
                sp_cols.append("collision_energy_ev")
            st_cols = ["mol_id", "key", "smiles"]
            if "mass" in st_schema:
                st_cols.append("mass")
            if "formula" in st_schema:
                st_cols.append("formula")
            if "train_ik14s" in st_schema:
                st_cols.append("train_ik14s")

            sp_df = pl.scan_parquet(sp_path).select(sp_cols).with_row_index("_ext_row")
            if "high_res" in sp_schema:
                sp_df = sp_df.filter(pl.col("high_res").fill_null(False))
            st_df = pl.scan_parquet(st_path).select(st_cols).collect()
            st_keys_all = st_df["key"].cast(pl.String).fill_null("").to_list()
            st_tiks_all = st_df["train_ik14s"].to_list() if "train_ik14s" in st_df.columns else [None] * st_df.height
            for sk, tiks in zip(st_keys_all, st_tiks_all, strict=True):
                if not sk:
                    continue
                sk_i = sys.intern(sk)
                self.ik14_to_canon[sk_i] = sk_i
                if tiks:
                    for x in tiks:
                        if x:
                            self.ik14_to_canon[sys.intern(str(x))] = sk_i
            joined = (
                sp_df.join(st_df.lazy(), on="mol_id", how="inner")
                .filter(
                    pl.col("smiles").is_not_null()
                    & (pl.col("smiles").cast(pl.String).str.len_chars() > 0)
                    & pl.col("key").is_not_null()
                    & (pl.col("key").cast(pl.String).str.len_chars() > 0)
                    & pl.col("adduct").is_not_null()
                    & (pl.col("adduct").cast(pl.String).str.len_chars() > 0)
                    & pl.col("precursor_mz").is_not_null()
                    & pl.col("precursor_mz").cast(pl.Float64).is_finite()
                    & (pl.col("precursor_mz").cast(pl.Float64) > 0.0)
                )
                .collect()
            )
            if joined.height > 0:
                ext_adds = [sys.intern(s) for s in joined["adduct"].cast(pl.String).to_list()]
                ext_modes = joined["mode"].cast(pl.String).fill_null("").to_list() if "mode" in joined.columns else [""] * joined.height
                ext_pol = np.array([polarity_code(m, a) for m, a in zip(ext_modes, ext_adds, strict=True)], dtype=np.int8)
                ext_prec = joined["precursor_mz"].cast(pl.Float64).to_numpy()
                if "mass" in joined.columns:
                    ext_mass = joined["mass"].cast(pl.Float64).fill_null(np.nan).to_numpy().copy()
                else:
                    ext_mass = np.full(joined.height, np.nan, dtype=np.float64)
                bad_m = (~np.isfinite(ext_mass)) | (ext_mass <= 0.0)
                if bad_m.any() and "formula" in joined.columns:
                    ext_forms = joined["formula"].cast(pl.String).fill_null("").to_list()
                    ext_f_cache = {f: formula_mass(f) for f in set(ext_forms[i] for i in np.flatnonzero(bad_m).tolist())}
                    for idx_b in np.flatnonzero(bad_m).tolist():
                        ext_mass[idx_b] = ext_f_cache.get(ext_forms[idx_b], np.nan)
                    bad_m = (~np.isfinite(ext_mass)) | (ext_mass <= 0.0)
                if bad_m.any():
                    for idx_b in np.flatnonzero(bad_m).tolist():
                        ext_mass[idx_b] = query_neutral_mass(float(ext_prec[idx_b]), ext_adds[idx_b], pol=int(ext_pol[idx_b]))
                valid_m = np.isfinite(ext_mass) & (ext_mass > 0.0)
                if not valid_m.all():
                    keep_idx = np.flatnonzero(valid_m).tolist()
                    joined = joined[keep_idx]
                    ext_adds = [ext_adds[i] for i in keep_idx]
                    ext_pol = ext_pol[valid_m]
                    ext_prec = ext_prec[valid_m]
                    ext_mass = ext_mass[valid_m]
                if joined.height > 0:
                    self.n_ext = joined.height
                    self.ext_parquet_rows = joined["_ext_row"].to_numpy().astype(np.int64)
                    ext_keys = [sys.intern(s) for s in joined["key"].cast(pl.String).to_list()]
                    ext_smis = [sys.intern(s) for s in joined["smiles"].cast(pl.String).to_list()]
                    ext_dimer = np.array([is_dimer_adduct(a) for a in ext_adds], dtype=np.bool_)
                    ext_inst_c = "instrument" if "instrument" in joined.columns else ("instrument_type" if "instrument_type" in joined.columns else None)
                    ext_inst_dom = (
                        _inst_dom_array(joined[ext_inst_c].to_list())
                        if ext_inst_c is not None
                        else np.zeros(self.n_ext, dtype=np.int8)
                    )
                    ext_ce_c = "ce" if "ce" in joined.columns else ("collision_energy_ev" if "collision_energy_ev" in joined.columns else None)
                    if ext_ce_c is not None:
                        ext_ce_mean, ext_ce_span, ext_ce_kind = _parse_ce_column(joined[ext_ce_c].to_list())
                    else:
                        ext_ce_mean = np.full(self.n_ext, np.nan, dtype=np.float32)
                        ext_ce_span = np.full(self.n_ext, np.nan, dtype=np.float32)
                        ext_ce_kind = np.zeros(self.n_ext, dtype=np.int8)
                    if "train_ik14s" in joined.columns:
                        for j, (ek, iks_j) in enumerate(zip(ext_keys, joined["train_ik14s"].to_list(), strict=True)):
                            if iks_j:
                                extras = tuple(sys.intern(str(x)) for x in iks_j if x and str(x) != ek)
                                if extras:
                                    self.alt_ik14s[self.n_train + j] = extras
                    tr_mass = np.concatenate([tr_mass, ext_mass])
                    tr_prec = np.concatenate([tr_prec, ext_prec])
                    tr_ik14.extend(ext_keys)
                    tr_key.extend(ext_keys)
                    tr_has_canon = np.concatenate([tr_has_canon, np.ones(self.n_ext, dtype=np.bool_)])
                    tr_smiles.extend(ext_smis)
                    tr_adducts.extend(ext_adds)
                    tr_pol = np.concatenate([tr_pol, ext_pol])
                    tr_dimer = np.concatenate([tr_dimer, ext_dimer])
                    tr_inst_dom = np.concatenate([tr_inst_dom, ext_inst_dom])
                    tr_ce_mean = np.concatenate([tr_ce_mean, ext_ce_mean])
                    tr_ce_span = np.concatenate([tr_ce_span, ext_ce_span])
                    tr_ce_kind = np.concatenate([tr_ce_kind, ext_ce_kind])
        elif not self.ik14_to_canon:
            default_train = ROOT / "data/raw/competition/train.parquet"
            default_struct = ROOT / "data/corpus/structures.parquet"
            if default_struct.is_file() and default_train.is_file():
                try:
                    if self.train_path.resolve() == default_train.resolve():
                        self.ik14_to_canon = _load_structures_canon_map(default_struct)
                except OSError:
                    pass

        if self.ik14_to_canon:
            ik_to_c = self.ik14_to_canon
            for i in range(self.n_train):
                ik = tr_ik14[i]
                if ik:
                    ck = ik_to_c.get(ik)
                    if ck:
                        tr_key[i] = ck
                        tr_has_canon[i] = True

        smi_mass_cache: dict[str, float] = {}
        for extra_p in extra_ms2_parquets or ():
            p = Path(extra_p)
            if not p.is_file():
                raise FileNotFoundError(f"missing extra C1 ms2 parquet: {p}")
            schema = set(pq.read_schema(p).names)
            if "ms2_mzs" in schema and "ms2_normalized_intensities" in schema:
                mz_col, int_col = "ms2_mzs", "ms2_normalized_intensities"
            elif "mz" in schema and "intensity" in schema:
                mz_col, int_col = "mz", "intensity"
            else:
                raise ValueError(f"extra C1 ms2 parquet missing peak columns: {p}")
            smi_col = "normalized_smiles" if "normalized_smiles" in schema else ("smiles" if "smiles" in schema else None)
            key_col = "metric_key" if "metric_key" in schema else ("key" if "key" in schema else ("inchikey14" if "inchikey14" in schema else None))
            if smi_col is None or key_col is None or "precursor_mz" not in schema:
                raise ValueError(f"extra C1 ms2 parquet missing required metadata columns: {p}")
            sel_cols = [smi_col, key_col, "precursor_mz"]
            opt_cols = [
                "inchikey14",
                "ik14",
                "raw_ik14",
                "train_ik14s",
                "molecular_formula",
                "formula",
                "mass",
                "exact_mass",
                "ionization_mode",
                "mode",
                "adduct",
                "high_res",
                "admissible",
                "is_dimer",
                "instrument_type",
                "instrument",
                "collision_energy_ev",
                "collision_energy",
                "ce",
            ]
            for oc in opt_cols:
                if oc in schema and oc not in sel_cols:
                    sel_cols.append(oc)
            ex_lf = pl.scan_parquet(p).select(sel_cols).with_row_index("_src_row")
            if "high_res" in schema:
                ex_lf = ex_lf.filter(pl.col("high_res").fill_null(False))
            if "admissible" in schema:
                ex_lf = ex_lf.filter(pl.col("admissible").fill_null(False))
            ex_df = ex_lf.filter(
                pl.col(smi_col).is_not_null()
                & (pl.col(smi_col).cast(pl.String).str.len_chars() > 0)
                & pl.col(key_col).is_not_null()
                & (pl.col(key_col).cast(pl.String).str.len_chars() > 0)
                & pl.col("precursor_mz").is_not_null()
                & pl.col("precursor_mz").cast(pl.Float64).is_finite()
                & (pl.col("precursor_mz").cast(pl.Float64) > 0.0)
            ).collect()
            if ex_df.height == 0:
                continue
            ex_adds = (
                [sys.intern(s) for s in ex_df["adduct"].cast(pl.String).fill_null("").to_list()]
                if "adduct" in ex_df.columns
                else [""] * ex_df.height
            )
            mode_c = "ionization_mode" if "ionization_mode" in ex_df.columns else ("mode" if "mode" in ex_df.columns else None)
            ex_modes = ex_df[mode_c].cast(pl.String).fill_null("").to_list() if mode_c is not None else [""] * ex_df.height
            ex_pol = np.array([polarity_code(m, a) for m, a in zip(ex_modes, ex_adds, strict=True)], dtype=np.int8)
            ex_prec = ex_df["precursor_mz"].cast(pl.Float64).to_numpy()
            ex_smis_all = [sys.intern(s) for s in ex_df[smi_col].cast(pl.String).to_list()]
            mass_c = "mass" if "mass" in ex_df.columns else ("exact_mass" if "exact_mass" in ex_df.columns else None)
            if mass_c is not None:
                ex_mass = ex_df[mass_c].cast(pl.Float64).fill_null(np.nan).to_numpy().copy()
            else:
                ex_mass = np.full(ex_df.height, np.nan, dtype=np.float64)
            bad_m = (~np.isfinite(ex_mass)) | (ex_mass <= 0.0)
            form_c = "molecular_formula" if "molecular_formula" in ex_df.columns else ("formula" if "formula" in ex_df.columns else None)
            if bad_m.any() and form_c is not None:
                ex_forms = ex_df[form_c].cast(pl.String).fill_null("").to_list()
                ex_f_cache = {f: formula_mass(f) for f in set(ex_forms[i] for i in np.flatnonzero(bad_m).tolist()) if f}
                for idx_b in np.flatnonzero(bad_m).tolist():
                    fv = ex_forms[idx_b]
                    if fv:
                        ex_mass[idx_b] = ex_f_cache.get(fv, np.nan)
                bad_m = (~np.isfinite(ex_mass)) | (ex_mass <= 0.0)
            if bad_m.any():
                for idx_b in np.flatnonzero(bad_m).tolist():
                    smi_b = ex_smis_all[idx_b]
                    q_est = query_neutral_mass(float(ex_prec[idx_b]), ex_adds[idx_b] or None, pol=int(ex_pol[idx_b]))
                    if "." in smi_b:
                        em = smiles_exact_mass(smi_b, ref_mass=q_est)
                    else:
                        em = smi_mass_cache.get(smi_b)
                        if em is None:
                            em = smiles_exact_mass(smi_b)
                            smi_mass_cache[smi_b] = em
                    ex_mass[idx_b] = em if (np.isfinite(em) and em > 0.0) else q_est
            valid_m = np.isfinite(ex_mass) & (ex_mass > 0.0)
            if not valid_m.all():
                keep_idx = np.flatnonzero(valid_m).tolist()
                ex_df = ex_df[keep_idx]
                ex_adds = [ex_adds[i] for i in keep_idx]
                ex_smis_all = [ex_smis_all[i] for i in keep_idx]
                ex_pol = ex_pol[valid_m]
                ex_prec = ex_prec[valid_m]
                ex_mass = ex_mass[valid_m]
            if ex_df.height == 0:
                continue
            start_idx = self.n_train + self.n_ext + self.n_extra
            end_idx = start_idx + ex_df.height
            src_rows = ex_df["_src_row"].to_numpy().astype(np.int64)
            self._extra_sources.append((start_idx, end_idx, p, src_rows, mz_col, int_col))
            self.n_extra += ex_df.height
            ex_is_canon = key_col in ("metric_key", "key")
            ex_keys = [sys.intern(s) for s in ex_df[key_col].cast(pl.String).to_list()]
            ex_dimer = np.array([is_dimer_adduct(a) for a in ex_adds], dtype=np.bool_)
            if "is_dimer" in ex_df.columns:
                ex_dimer |= ex_df["is_dimer"].cast(pl.Boolean, strict=False).fill_null(False).to_numpy().astype(np.bool_)
            ik_c = "inchikey14" if "inchikey14" in ex_df.columns else ("ik14" if "ik14" in ex_df.columns else None)
            ex_ik = ex_df[ik_c].cast(pl.String).fill_null("").to_list() if ik_c is not None else [""] * ex_df.height
            ex_raw_ik = ex_df["raw_ik14"].cast(pl.String).fill_null("").to_list() if "raw_ik14" in ex_df.columns else [""] * ex_df.height
            ex_train_iks = ex_df["train_ik14s"].to_list() if "train_ik14s" in ex_df.columns else [None] * ex_df.height
            for j in range(ex_df.height):
                ek = ex_keys[j]
                if ex_is_canon and ek:
                    self.ik14_to_canon.setdefault(ek, ek)
                alts: list[str] = []
                for cand_a in (ex_ik[j], ex_raw_ik[j]):
                    if cand_a and cand_a != ek and cand_a not in alts:
                        ca_i = sys.intern(cand_a)
                        alts.append(ca_i)
                        if ex_is_canon and ek:
                            self.ik14_to_canon.setdefault(ca_i, ek)
                t_iks = ex_train_iks[j]
                if t_iks:
                    for x in t_iks:
                        sx = str(x)
                        if sx and sx != ek and sx not in alts:
                            sx_i = sys.intern(sx)
                            alts.append(sx_i)
                            if ex_is_canon and ek:
                                self.ik14_to_canon.setdefault(sx_i, ek)
                if alts:
                    self.alt_ik14s[start_idx + j] = tuple(alts)
            tr_mass = np.concatenate([tr_mass, ex_mass])
            tr_prec = np.concatenate([tr_prec, ex_prec])
            tr_ik14.extend(ex_keys)
            tr_key.extend(ex_keys)
            tr_has_canon = np.concatenate([tr_has_canon, np.full(ex_df.height, ex_is_canon, dtype=np.bool_)])
            tr_smiles.extend(ex_smis_all)
            tr_adducts.extend(ex_adds)
            tr_pol = np.concatenate([tr_pol, ex_pol])
            tr_dimer = np.concatenate([tr_dimer, ex_dimer])
            ex_inst_c = "instrument_type" if "instrument_type" in ex_df.columns else ("instrument" if "instrument" in ex_df.columns else None)
            ex_inst_dom = (
                _inst_dom_array(ex_df[ex_inst_c].to_list())
                if ex_inst_c is not None
                else np.zeros(ex_df.height, dtype=np.int8)
            )
            ex_ce_c = (
                "collision_energy_ev"
                if "collision_energy_ev" in ex_df.columns
                else ("ce" if "ce" in ex_df.columns else ("collision_energy" if "collision_energy" in ex_df.columns else None))
            )
            if ex_ce_c is not None:
                ex_ce_mean, ex_ce_span, ex_ce_kind = _parse_ce_column(ex_df[ex_ce_c].to_list())
            else:
                ex_ce_mean = np.full(ex_df.height, np.nan, dtype=np.float32)
                ex_ce_span = np.full(ex_df.height, np.nan, dtype=np.float32)
                ex_ce_kind = np.zeros(ex_df.height, dtype=np.int8)
            tr_inst_dom = np.concatenate([tr_inst_dom, ex_inst_dom])
            tr_ce_mean = np.concatenate([tr_ce_mean, ex_ce_mean])
            tr_ce_span = np.concatenate([tr_ce_span, ex_ce_span])
            tr_ce_kind = np.concatenate([tr_ce_kind, ex_ce_kind])

        self.n = self.n_train + self.n_ext + self.n_extra
        n_non_train = self.n - self.n_train
        self.row_ids = (
            np.concatenate([np.arange(self.n_train, dtype=np.int64), -np.arange(1, n_non_train + 1, dtype=np.int64)])
            if n_non_train > 0
            else np.arange(self.n_train, dtype=np.int64)
        )
        self.mass = tr_mass
        self.precursor = tr_prec
        self.ik14 = tr_ik14
        self.key = tr_key
        self.has_canon_key = tr_has_canon
        self.smiles = tr_smiles
        self.adduct = tr_adducts
        self.pol = tr_pol
        self.dimer = tr_dimer
        self.inst_dom = tr_inst_dom
        self.ce_mean = tr_ce_mean
        self.ce_span = tr_ce_span
        self.ce_kind = tr_ce_kind
        known = np.flatnonzero(np.isfinite(self.mass))
        self.order = known[np.argsort(self.mass[known], kind="stable")]
        self.mass_sorted = self.mass[self.order]
        norm_adducts = [normalize_adduct_alias(a) for a in self.adduct]
        m_ion_flag = np.array([a in ("[M]+", "[M]-") for a in norm_adducts], dtype=np.bool_)
        mh_ion_flag = np.array([a in ("[M+H]+", "[M-H]-") for a in norm_adducts], dtype=np.bool_)
        m_ion_idx = np.flatnonzero(m_ion_flag & np.isfinite(self.precursor) & (self.precursor > 0.0))
        self.m_ion_flag = m_ion_flag
        self.mh_ion_flag = mh_ion_flag
        self.m_ion_order = (
            m_ion_idx[np.argsort(self.precursor[m_ion_idx], kind="stable")]
            if len(m_ion_idx)
            else np.zeros(0, dtype=np.int64)
        )
        self.m_ion_pmz_sorted = (
            self.precursor[self.m_ion_order]
            if len(self.m_ion_order)
            else np.zeros(0, dtype=np.float64)
        )
        rows_by_key: dict[str, list[int]] = {}
        rows_by_ik14: dict[str, list[int]] = {}
        for i in range(self.n):
            ik = self.ik14[i]
            if ik:
                rows_by_ik14.setdefault(ik, []).append(i)
            k = self.key[i]
            if k:
                rows_by_key.setdefault(k, []).append(i)
        for r, alts in self.alt_ik14s.items():
            for a in alts:
                if a:
                    rows_by_ik14.setdefault(a, []).append(r)
        self._rows_by_key = rows_by_key
        self._rows_by_ik14 = rows_by_ik14
        self._smi_mk_cache: dict[str, str | None] = {}
        self._peaks_cache: _PeakStore | None = None
        self._clean_cache: dict[float, _CleanStore] | None = None

    @property
    def has_peak_cache(self) -> bool:
        return self._peaks_cache is not None

    @contextlib.contextmanager
    def peak_cache(self, prefetch_rows: set[int] | np.ndarray | None = None):
        if self._peaks_cache is not None:
            if prefetch_rows is not None and len(prefetch_rows):
                self.load_peaks(prefetch_rows, self._peaks_cache)
            yield self._peaks_cache
            return
        cache = _PeakStore(self.n)
        clean_cache: dict[float, _CleanStore] = {}
        self._peaks_cache = cache
        self._clean_cache = clean_cache
        try:
            if prefetch_rows is not None and len(prefetch_rows):
                self.load_peaks(prefetch_rows, cache)
            yield cache
        finally:
            self._peaks_cache = None
            self._clean_cache = None
            cache.clear()
            for bucket in clean_cache.values():
                bucket.clear()
            clean_cache.clear()

    def clean_ref_peaks(
        self,
        r: int,
        peaks: Mapping[int, tuple[np.ndarray, np.ndarray]] | _PeakStore,
        centroid_da: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        cc = self._clean_cache
        if cc is not None:
            key_c = float(centroid_da)
            bucket = cc.get(key_c)
            if bucket is None:
                bucket = _CleanStore(self.n)
                cc[key_c] = bucket
            got = bucket.get(r)
            if got is not None:
                return got
            mz_a, it_a = peaks[r]
            cleaned = entropy.clean(mz_a, it_a, float(self.precursor[r]), centroid_da=centroid_da)
            return bucket.put(r, cleaned[0], cleaned[1])
        mz_a, it_a = peaks[r]
        return entropy.clean(mz_a, it_a, float(self.precursor[r]), centroid_da=centroid_da)

    def candidate_rows_for_df(
        self,
        df: pl.DataFrame,
        *,
        removed_rows: np.ndarray | None = None,
        removed_keys: set[str] | None = None,
        window_da: float = WINDOW_DA,
        window_ppm: float = WINDOW_PPM,
        include_electron_shift: bool = False,
        positive_only: bool = False,
    ) -> set[int]:
        if df.height == 0:
            return set()
        ok: np.ndarray | None = None
        rem_parts: list[np.ndarray] = []
        if removed_rows is not None and len(removed_rows):
            arr = np.asarray(removed_rows, dtype=np.int64).reshape(-1)
            arr = arr[(arr >= 0) & (arr < self.n_train)]
            if len(arr):
                rem_parts.append(arr)
        if removed_keys:
            key_idx = self.indices_for_keys(removed_keys)
            if len(key_idx):
                rem_parts.append(key_idx)
        if rem_parts:
            ok = np.ones(self.n, dtype=np.bool_)
            ok[np.unique(np.concatenate(rem_parts))] = False

        has_mode = "ionization_mode" in df.columns
        pmz_col = df["precursor_mz"].to_list()
        add_col = df["adduct"].to_list()
        mode_col = df["ionization_mode"].to_list() if has_mode else [None] * df.height
        q_pol = np.array([polarity_code(m, a) for m, a in zip(mode_col, add_col, strict=True)], dtype=np.int8)
        q_dimer = np.array([is_dimer_adduct(a) for a in add_col], dtype=np.bool_)
        need: set[int] = set()
        for i in range(df.height):
            pol_i = int(q_pol[i])
            if positive_only and pol_i <= 0:
                continue
            pmz_v = pmz_col[i]
            if pmz_v is None:
                continue
            pmz_f = float(pmz_v)
            if not np.isfinite(pmz_f):
                continue
            add_v = add_col[i]
            dimer_i = bool(q_dimer[i])
            qn_raw = query_neutral_mass(pmz_v, add_v, hidden_electron_shift=False, pol=pol_i)
            ref_m = max(pmz_f if np.isfinite(pmz_f) else 0.0, qn_raw if np.isfinite(qn_raw) else 0.0)
            strict_win = search_window_da(ref_m if ref_m > 0.0 else None, window_da, window_ppm)
            fetch_win = strict_win + ELECTRON if (include_electron_shift and pol_i > 0) else strict_win
            refs = self.candidates(
                qn_raw,
                pol_i,
                dimer_i,
                window_da=fetch_win,
                ok=ok,
                precursor_mz=pmz_v,
                window_ppm=window_ppm,
                include_m_ion=True,
                query_adduct=add_v,
            )
            if len(refs):
                need.update(refs.tolist())
            if include_electron_shift and pol_i > 0:
                qn_sh = query_neutral_mass(pmz_v, add_v, hidden_electron_shift=True, pol=pol_i)
                if np.isfinite(qn_sh):
                    ref_m_sh = max(pmz_f if np.isfinite(pmz_f) else 0.0, qn_sh)
                    win_sh = search_window_da(ref_m_sh if ref_m_sh > 0.0 else None, window_da, window_ppm)
                    refs_sh = self.candidates(
                        qn_sh,
                        pol_i,
                        dimer_i,
                        window_da=win_sh,
                        ok=ok,
                        precursor_mz=pmz_f - ELECTRON,
                        window_ppm=window_ppm,
                        include_m_ion=True,
                        query_adduct=add_v,
                    )
                    if len(refs_sh):
                        need.update(refs_sh.tolist())
        return need

    def row_matches_keys(self, r: int, keys: set[str]) -> bool:
        ik = self.ik14[r]
        if ik and ik in keys:
            return True
        k = self.key[r]
        if k and k in keys:
            return True
        alts = self.alt_ik14s.get(r)
        return bool(alts and any(a in keys for a in alts))

    def indices_for_keys(self, keys: set[str]) -> np.ndarray:
        if not keys:
            return np.zeros(0, dtype=np.int64)
        hits: list[int] = []
        rbk = self._rows_by_key
        rbi = self._rows_by_ik14
        for k in keys:
            r1 = rbi.get(k)
            if r1:
                hits.extend(r1)
            r2 = rbk.get(k)
            if r2:
                hits.extend(r2)
        if not hits:
            return np.zeros(0, dtype=np.int64)
        return np.unique(np.asarray(hits, dtype=np.int64))

    def _load_missing_peaks(
        self,
        missing: np.ndarray,
        peaks: dict[int, tuple[np.ndarray, np.ndarray]] | _PeakStore,
    ) -> None:
        if not len(missing):
            return
        miss_train = missing[missing < self.n_train]
        if len(miss_train):
            _read_parquet_rows(
                self.train_path,
                miss_train,
                miss_train,
                "ms2_mzs",
                "ms2_normalized_intensities",
                peaks,
            )
        ext_end = self.n_train + self.n_ext
        miss_ext = missing[(missing >= self.n_train) & (missing < ext_end)]
        if len(miss_ext) and self.ext_spectra_path is not None:
            pq_rows = self.ext_parquet_rows[miss_ext - self.n_train]
            _read_parquet_rows(
                self.ext_spectra_path,
                pq_rows,
                miss_ext,
                "mz",
                "intensity",
                peaks,
            )
        for start_idx, end_idx, src_path, src_rows, mz_col, int_col in self._extra_sources:
            miss_s = missing[(missing >= start_idx) & (missing < end_idx)]
            if len(miss_s):
                pq_rows = src_rows[miss_s - start_idx]
                _read_parquet_rows(src_path, pq_rows, miss_s, mz_col, int_col, peaks)

    def load_peaks(
        self,
        need: set[int] | np.ndarray,
        peaks: dict[int, tuple[np.ndarray, np.ndarray]] | _PeakStore,
    ) -> None:
        if not len(need):
            return
        shared = self._peaks_cache
        if shared is not None and peaks is not shared:
            if isinstance(peaks, _PeakStore):
                want = peaks.missing_rows(need, self.n)
            else:
                want = np.array(
                    sorted({int(r) for r in need if 0 <= int(r) < self.n and int(r) not in peaks}),
                    dtype=np.int64,
                )
            if not len(want):
                return
            miss_shared = shared.missing_rows(want, self.n)
            if len(miss_shared):
                self._load_missing_peaks(miss_shared, shared)
            for ri in want.tolist():
                hit = shared.get(ri)
                if hit is not None:
                    peaks[ri] = hit
            return
        if isinstance(peaks, _PeakStore):
            missing = peaks.missing_rows(need, self.n)
        else:
            missing = np.array(
                sorted({int(r) for r in need if 0 <= int(r) < self.n and int(r) not in peaks}),
                dtype=np.int64,
            )
        if not len(missing):
            return
        self._load_missing_peaks(missing, peaks)

    def candidates(
        self,
        neutral_mass: float,
        pol: int,
        dimer: bool,
        window_da: float = WINDOW_DA,
        ok: np.ndarray | None = None,
        *,
        precursor_mz: float | None = None,
        window_ppm: float = WINDOW_PPM,
        include_m_ion: bool = False,
        query_adduct: str | None = None,
    ) -> np.ndarray:
        if not np.isfinite(neutral_mass):
            return np.zeros(0, dtype=np.int64)
        pmz_f = float(precursor_mz) if precursor_mz is not None else float("nan")
        ref_m = float(neutral_mass)
        if np.isfinite(pmz_f) and pmz_f > ref_m:
            ref_m = pmz_f
        eff_win = search_window_da(ref_m, window_da, window_ppm)
        lo = int(np.searchsorted(self.mass_sorted, neutral_mass - eff_win, "left"))
        hi = int(np.searchsorted(self.mass_sorted, neutral_mass + eff_win, "right"))
        refs = self.order[lo:hi]
        if (
            include_m_ion
            and not dimer
            and np.isfinite(pmz_f)
            and pmz_f > 0.0
            and _is_m_ion_query_adduct(query_adduct, pol)
        ):
            if len(self.m_ion_order):
                m_lo = int(np.searchsorted(self.m_ion_pmz_sorted, pmz_f - eff_win, "left"))
                m_hi = int(np.searchsorted(self.m_ion_pmz_sorted, pmz_f + eff_win, "right"))
                if m_hi > m_lo:
                    m_refs = self.m_ion_order[m_lo:m_hi]
                    refs = np.union1d(refs, m_refs) if len(refs) else m_refs
            q_add_n = normalize_adduct_alias(str(query_adduct or ""))
            if q_add_n in ("[M]+", "[M]-"):
                alt_nm = (pmz_f - PROTON) if q_add_n == "[M]+" else (pmz_f + PROTON)
                a_lo = int(np.searchsorted(self.mass_sorted, alt_nm - eff_win, "left"))
                a_hi = int(np.searchsorted(self.mass_sorted, alt_nm + eff_win, "right"))
                if a_hi > a_lo:
                    cand_mh = self.order[a_lo:a_hi]
                    cand_mh = cand_mh[self.mh_ion_flag[cand_mh]]
                    if len(cand_mh):
                        refs = np.union1d(refs, cand_mh) if len(refs) else cand_mh
        if not len(refs):
            return refs
        keep = np.ones(len(refs), dtype=np.bool_)
        if ok is not None:
            keep &= ok[refs]
        if pol != 0:
            rpol = self.pol[refs]
            keep &= (rpol == pol) | (rpol == 0)
        if not dimer:
            keep &= ~self.dimer[refs]
        return refs[keep]


def _score_bag_hits(
    q_row_idx: list[int],
    r_row_idx: list[int],
    s_all: np.ndarray,
    s_noprec: np.ndarray,
    n_frag_direct: np.ndarray,
    s_modcos: np.ndarray,
    n_frag_nl: np.ndarray,
    q_informative: dict[int, bool],
    mids_col: list[str],
    add_col: list,
    q_neutral: np.ndarray,
    lib: LibraryIndex,
    own_map: dict[str, str] | None,
    *,
    s_logcos: np.ndarray | None = None,
    min_expl_int: np.ndarray | None = None,
    max_unm_int: np.ndarray | None = None,
    q_pmz: np.ndarray | None = None,
    w_log_ratio: np.ndarray | None = None,
    n_unm5: np.ndarray | None = None,
    q_inst_dom: np.ndarray | None = None,
    q_ce_mean: np.ndarray | None = None,
    q_ce_span: np.ndarray | None = None,
    q_ce_kind: np.ndarray | None = None,
    r_informative: dict[int, bool] | None = None,
) -> dict[str, dict[str, dict]]:
    per_mol_cand: dict[str, dict[str, dict]] = {}
    q_add_norm_cache: dict[int, str] = {}
    r_add_norm_cache: dict[int, str] = {}

    def _q_add(qi: int) -> str:
        qa = q_add_norm_cache.get(qi)
        if qa is None:
            qa = normalize_adduct_alias(str(add_col[qi] or ""))
            q_add_norm_cache[qi] = qa
        return qa

    def _r_add(ri: int) -> str:
        ra = r_add_norm_cache.get(ri)
        if ra is None:
            ra = normalize_adduct_alias(str(lib.adduct[ri] or ""))
            r_add_norm_cache[ri] = ra
        return ra

    def _same_add(qi: int, ri: int) -> float:
        qa = _q_add(qi)
        ra = _r_add(ri)
        if qa == ra and qa:
            return 1.0
        if _is_m_ion_alias_pair(qa, ra):
            return 1.0
        return 0.0

    lc_list = s_logcos.tolist() if s_logcos is not None else s_modcos.tolist()
    me_list = min_expl_int.tolist() if min_expl_int is not None else s_noprec.tolist()
    mu_list = max_unm_int.tolist() if max_unm_int is not None else [1.0 - float(v) for v in s_noprec.tolist()]
    lr_list = w_log_ratio.tolist() if w_log_ratio is not None else [0.0] * len(q_row_idx)
    nu5_list = n_unm5.tolist() if n_unm5 is not None else [0] * len(q_row_idx)
    has_ce_meta = (
        q_inst_dom is not None
        and q_ce_mean is not None
        and q_ce_span is not None
        and q_ce_kind is not None
        and hasattr(lib, "inst_dom")
        and hasattr(lib, "ce_mean")
        and hasattr(lib, "ce_span")
        and hasattr(lib, "ce_kind")
    )

    for qi, ri, sa, sn, nfd, mc, nfnl, lc, me, mu, lr, nu5 in zip(
        q_row_idx,
        r_row_idx,
        s_all.tolist(),
        s_noprec.tolist(),
        n_frag_direct.tolist(),
        s_modcos.tolist(),
        n_frag_nl.tolist(),
        lc_list,
        me_list,
        mu_list,
        lr_list,
        nu5_list,
        strict=True,
    ):
        ik = lib.ik14[ri]
        if not ik:
            continue
        mid = mids_col[qi]
        k = own_map.get(ik, ik) if own_map is not None else (lib.key[ri] or ik)
        bucket = per_mol_cand.setdefault(mid, {})
        st = bucket.get(k)
        nf = nfd if nfd >= nfnl else nfnl
        best_f = sn if sn >= mc else mc
        ref_rank_key = (float(best_f), float(lc), int(nf), float(sa))
        base_rep = 0.50 * sn + 0.35 * mc + 0.15 * lc
        nl_rep = 0.80 * mc + 0.15 * lc
        pair_sc = base_rep if base_rep >= nl_rep else nl_rep
        rep_key = (1 if best_f > 0.0 else 0, pair_sc, best_f, lc, sa)
        frag_key = (best_f, nf, sn, mc, lc, sa)
        is_same_ce = False
        if (
            has_ce_meta
            and best_f >= 0.50
            and nfd >= 2
            and q_informative.get(qi, False)
            and (r_informative is None or r_informative.get(ri, False))
        ):
            q_id = int(q_inst_dom[qi])
            q_ck = int(q_ce_kind[qi])
            if (
                q_id == 1
                and int(lib.inst_dom[ri]) == 1
                and q_ck > 0
                and int(lib.ce_kind[ri]) == q_ck
                and _same_add(qi, ri) >= 0.5
            ):
                q_cm = float(q_ce_mean[qi])
                r_cm = float(lib.ce_mean[ri])
                q_sp = float(q_ce_span[qi])
                r_sp = float(lib.ce_span[ri])
                if (
                    math.isfinite(q_cm)
                    and math.isfinite(r_cm)
                    and abs(q_cm - r_cm) <= 5.0
                    and math.isfinite(q_sp)
                    and math.isfinite(r_sp)
                    and abs(q_sp - r_sp) <= 5.0
                ):
                    is_same_ce = True
        if st is None:
            sc_map = {qi: (pair_sc, float(sn), float(lc), float(mu), float(lr), int(nu5), float(best_f))} if is_same_ce else {}
            bucket[k] = {
                "per_scan": {qi: [sa, sn, mc, lc, me, mu]},
                "same_ce_scan": sc_map,
                "ref_rows": {int(ri): ref_rank_key},
                "rep_key": rep_key,
                "rep_qi": qi,
                "rep_ri": ri,
                "frag_key": frag_key,
                "n_frag": int(nf),
            }
        else:
            ps = st["per_scan"]
            sc_v = ps.get(qi)
            if sc_v is None:
                ps[qi] = [sa, sn, mc, lc, me, mu]
            else:
                if sa > sc_v[0]:
                    sc_v[0] = sa
                if sn > sc_v[1]:
                    sc_v[1] = sn
                if mc > sc_v[2]:
                    sc_v[2] = mc
                if lc > sc_v[3]:
                    sc_v[3] = lc
                if me > sc_v[4]:
                    sc_v[4] = me
                if mu < sc_v[5]:
                    sc_v[5] = mu
            if is_same_ce:
                sc_map = st["same_ce_scan"]
                prev_sc = sc_map.get(qi)
                if prev_sc is None or pair_sc > prev_sc[0]:
                    sc_map[qi] = (pair_sc, float(sn), float(lc), float(mu), float(lr), int(nu5), float(best_f))
            rr_map = st["ref_rows"]
            prev_rr = rr_map.get(int(ri))
            if prev_rr is None or ref_rank_key > prev_rr:
                rr_map[int(ri)] = ref_rank_key
            if rep_key > st["rep_key"]:
                st["rep_key"] = rep_key
                st["rep_qi"] = qi
                st["rep_ri"] = ri
            if frag_key > st["frag_key"]:
                st["frag_key"] = frag_key
                st["n_frag"] = int(nf)

    agg: dict[str, dict[str, dict]] = {}
    for mid, bucket in per_mol_cand.items():
        mol_out: dict[str, dict] = {}
        for k, st in bucket.items():
            ps = st["per_scan"]
            qi = st["rep_qi"]
            ri = st["rep_ri"]
            qa_rep = _q_add(qi)
            if qa_rep:
                adduct_ps = {qi_s: v for qi_s, v in ps.items() if _q_add(qi_s) == qa_rep}
                if not adduct_ps:
                    adduct_ps = ps
            else:
                adduct_ps = ps
            all_vals = list(ps.values())
            info_vals = [v for qi_s, v in adduct_ps.items() if q_informative.get(qi_s, False)]
            agg_vals = info_vals if info_vals else list(adduct_ps.values())
            n_agg = len(agg_vals)
            s1 = max(v[0] for v in all_vals)
            s1_mean = sum(v[0] for v in agg_vals) / n_agg
            sn_max = max(v[1] for v in all_vals)
            sn_mean = sum(v[1] for v in agg_vals) / n_agg
            mc_max = max(v[2] for v in all_vals)
            mc_mean = sum(v[2] for v in agg_vals) / n_agg
            lc_max = max(v[3] for v in all_vals)
            lc_mean = sum(v[3] for v in agg_vals) / n_agg
            me_agg = max(v[4] for v in all_vals)
            mu_agg = min(v[5] for v in all_vals)
            frac50 = sum(1 for v in agg_vals if max(v[1], v[2]) >= 0.50) / n_agg
            sc_map = st["same_ce_scan"]
            sc_use = [
                v
                for qi_s, v in sc_map.items()
                if q_informative.get(qi_s, False) and (not qa_rep or _q_add(qi_s) == qa_rep)
            ]
            if sc_use:
                n_sc_u = len(sc_use)
                same_ce_match = 1.0
                same_ce_cos = sum(v[1] for v in sc_use) / n_sc_u
                same_ce_logcos = sum(v[2] for v in sc_use) / n_sc_u
                same_ce_max_unm = sum(v[3] for v in sc_use) / n_sc_u
                same_ce_log_ratio = sum(v[4] for v in sc_use) / n_sc_u
                same_ce_n_unm5 = sum(v[5] for v in sc_use) / n_sc_u
                same_ce_best_f = max(v[6] for v in sc_use)
            else:
                same_ce_match = 0.0
                same_ce_cos = 0.0
                same_ce_logcos = 0.0
                same_ce_max_unm = 0.0
                same_ce_log_ratio = 0.0
                same_ce_n_unm5 = 0.0
                same_ce_best_f = 0.0
            qn_vals = [float(q_neutral[qi_s]) for qi_s in ps if np.isfinite(q_neutral[qi_s])]
            qn = float(np.median(qn_vals)) if qn_vals else float(q_neutral[qi])
            rm = float(lib.mass[ri])
            use_m_ion_ppm = False
            if q_pmz is not None and np.isfinite(lib.precursor[ri]):
                if _is_m_ion_alias_pair(_q_add(qi), _r_add(ri)):
                    use_m_ion_ppm = True
                elif (
                    lib.m_ion_flag[ri]
                    and np.isfinite(qn)
                    and np.isfinite(rm)
                    and abs(qn - rm) > 0.5
                    and np.isfinite(q_pmz[qi])
                ):
                    use_m_ion_ppm = abs(float(q_pmz[qi]) - float(lib.precursor[ri])) <= 0.05
            if use_m_ion_ppm and q_pmz is not None:
                rp = float(lib.precursor[ri])
                qp_vals = [
                    float(q_pmz[qi_s])
                    for qi_s in ps
                    if np.isfinite(q_pmz[qi_s]) and abs(float(q_pmz[qi_s]) - rp) <= 0.05
                ]
                qp = float(np.median(qp_vals)) if qp_vals else float(q_pmz[qi])
                ppm_err = float(abs(qp - rp) / max(qp, 1.0) * 1e6) if (np.isfinite(qp) and np.isfinite(rp)) else 50.0
            else:
                ppm_err = float(abs(qn - rm) / max(qn, 1.0) * 1e6) if (np.isfinite(qn) and np.isfinite(rm)) else 50.0
            ppm_exc = (min(max(ppm_err - 5.0, 0.0), 45.0) / 10.0) ** 1.5
            same_add = _same_add(qi, ri)
            base_rk = 0.50 * sn_max + 0.25 * sn_mean + 0.25 * mc_max
            nl_rk = 0.70 * mc_max + 0.30 * mc_mean
            blend_rk = 0.40 * base_rk + 0.60 * nl_rk
            core_rk = blend_rk if same_add >= 0.5 else max(blend_rk, 0.90 * nl_rk)
            rank_score = float(core_rk + 0.03 * same_add - 0.03 * min(ppm_exc, 15.0))
            sorted_refs = [
                int(r)
                for r, _ in sorted(
                    st["ref_rows"].items(),
                    key=lambda kv: (-kv[1][0], -kv[1][1], -kv[1][2], -kv[1][3], kv[0]),
                )[:16]
            ]
            if int(ri) not in sorted_refs:
                sorted_refs = [int(ri)] + sorted_refs[:15]
            mol_out[k] = {
                "qi": qi,
                "ri": ri,
                "ref_rows": sorted_refs,
                "s1": float(s1),
                "s1_mean": float(s1_mean),
                "s_noprec": float(sn_max),
                "s_noprec_mean": float(sn_mean),
                "modcos_nl": float(mc_max),
                "modcos_nl_mean": float(mc_mean),
                "s_logcos": float(lc_max),
                "s_logcos_mean": float(lc_mean),
                "min_expl_int": float(me_agg),
                "max_unm_int": float(mu_agg),
                "same_ce_match": float(same_ce_match),
                "same_ce_cos": float(same_ce_cos),
                "same_ce_logcos": float(same_ce_logcos),
                "same_ce_max_unm": float(same_ce_max_unm),
                "same_ce_log_ratio": float(same_ce_log_ratio),
                "same_ce_n_unm5": float(same_ce_n_unm5),
                "same_ce_best_f": float(same_ce_best_f),
                "frac_scans_ge50": float(frac50),
                "n_frag": int(st["n_frag"]),
                "same_adduct": float(same_add),
                "pmz_err_ppm": float(ppm_err),
                "rank_score": rank_score,
            }
        agg[mid] = mol_out
    return agg


def search_library(
    test_df: pl.DataFrame,
    lib: LibraryIndex,
    *,
    removed_rows: np.ndarray | None = None,
    removed_keys: set[str] | None = None,
    per_mol_removed_keys: dict[str, set[str]] | None = None,
    own_map: dict[str, str] | None = None,
    window_da: float = WINDOW_DA,
    window_ppm: float = WINDOW_PPM,
    top_k: int = 25,
    hidden_electron_shift: bool | str | np.ndarray = "auto",
    peaks_cache: dict[int, tuple[np.ndarray, np.ndarray]] | None = None,
    tol: float | None = None,
    tol_ppm: float | None = None,
    centroid_da: float = 0.0,
    rank_mode: str = "v1",
) -> dict[str, list[dict]]:
    if rank_mode not in ("v1", "v2"):
        raise ValueError(f"unsupported rank_mode: {rank_mode!r}")
    eff_tol = (TOL_V2 if rank_mode == "v2" else entropy.TOL) if tol is None else float(tol)
    eff_tol_ppm = (TOL_PPM_V2 if rank_mode == "v2" else 0.0) if tol_ppm is None else float(tol_ppm)

    eff_removed_keys = removed_keys
    if removed_keys and lib.ik14_to_canon:
        extra_rk = {lib.ik14_to_canon[k] for k in removed_keys if k in lib.ik14_to_canon}
        if extra_rk - removed_keys:
            eff_removed_keys = removed_keys | extra_rk

    eff_per_mol = per_mol_removed_keys
    if per_mol_removed_keys and lib.ik14_to_canon:
        ik_c = lib.ik14_to_canon
        eff_per_mol = {
            m: (ks | {ik_c[k] for k in ks if k in ik_c})
            for m, ks in per_mol_removed_keys.items()
        }

    ok: np.ndarray | None = None
    rem_parts: list[np.ndarray] = []
    if removed_rows is not None and len(removed_rows):
        arr = np.asarray(removed_rows, dtype=np.int64).reshape(-1)
        arr = arr[(arr >= 0) & (arr < lib.n_train)]
        if len(arr):
            rem_parts.append(arr)
    if eff_removed_keys:
        key_idx = lib.indices_for_keys(eff_removed_keys)
        if len(key_idx):
            rem_parts.append(key_idx)
    if rem_parts:
        ok = np.ones(lib.n, dtype=np.bool_)
        ok[np.unique(np.concatenate(rem_parts))] = False

    has_mode = "ionization_mode" in test_df.columns
    mids_col = test_df["molecule_id"].cast(pl.String).to_list()
    pmz_col = test_df["precursor_mz"].to_list()
    add_col = test_df["adduct"].to_list()
    mode_col = test_df["ionization_mode"].to_list() if has_mode else [None] * test_df.height
    mzs_col = test_df["ms2_mzs"].to_list()
    its_col = test_df["ms2_normalized_intensities"].to_list()

    auto_shift = False
    if isinstance(hidden_electron_shift, str):
        low_s = hidden_electron_shift.strip().lower()
        if low_s == "auto":
            auto_shift = True
            shift_mask = np.zeros(test_df.height, dtype=np.bool_)
        elif low_s in ("true", "on"):
            shift_mask = np.ones(test_df.height, dtype=np.bool_)
        elif low_s in ("false", "off"):
            shift_mask = np.zeros(test_df.height, dtype=np.bool_)
        else:
            raise ValueError(f"unsupported hidden_electron_shift: {hidden_electron_shift!r}")
    elif isinstance(hidden_electron_shift, (bool, np.bool_)):
        shift_mask = np.full(test_df.height, bool(hidden_electron_shift), dtype=np.bool_)
    else:
        shift_mask = np.asarray(hidden_electron_shift, dtype=np.bool_).reshape(-1)
        if len(shift_mask) != test_df.height:
            raise ValueError(f"hidden_electron_shift length {len(shift_mask)} != test_df.height {test_df.height}")

    q_pol = np.array([polarity_code(m, a) for m, a in zip(mode_col, add_col, strict=True)], dtype=np.int8)
    q_dimer = np.array([is_dimer_adduct(a) for a in add_col], dtype=np.bool_)
    q_neutral = np.array(
        [
            query_neutral_mass(p, a, hidden_electron_shift=bool(sh), pol=int(pl_))
            for p, a, pl_, sh in zip(pmz_col, add_col, q_pol.tolist(), shift_mask.tolist(), strict=True)
        ],
        dtype=np.float64,
    )

    q_strict_win = np.empty(test_df.height, dtype=np.float64)
    for i in range(test_df.height):
        pmz_v = pmz_col[i]
        pmz_f = float(pmz_v) if pmz_v is not None else float("nan")
        qn_f = float(q_neutral[i])
        ref_m = max(pmz_f if np.isfinite(pmz_f) else 0.0, qn_f if np.isfinite(qn_f) else 0.0)
        q_strict_win[i] = search_window_da(ref_m if ref_m > 0.0 else None, window_da, window_ppm)
    q_fetch_win = q_strict_win + ELECTRON if auto_shift else q_strict_win
    q_refs: list[np.ndarray] = []
    need: set[int] = set()
    for i in range(test_df.height):
        pmz_i = pmz_col[i]
        if pmz_i is not None and bool(shift_mask[i]) and int(q_pol[i]) > 0:
            pmz_i = float(pmz_i) - ELECTRON
        refs = lib.candidates(
            float(q_neutral[i]),
            int(q_pol[i]),
            bool(q_dimer[i]),
            window_da=float(q_fetch_win[i]),
            ok=ok,
            precursor_mz=pmz_i,
            window_ppm=window_ppm,
            include_m_ion=True,
            query_adduct=add_col[i],
        )
        q_refs.append(refs)
        if len(refs):
            need.update(refs.tolist())

    if not need:
        return {}

    shared_peaks = getattr(lib, "_peaks_cache", None)
    peaks = peaks_cache if peaks_cache is not None else (shared_peaks if shared_peaks is not None else {})
    lib.load_peaks(need, peaks)

    mk_cache = lib._smi_mk_cache

    def _smi_mk(smi: str) -> str | None:
        if not smi:
            return None
        if smi not in mk_cache:
            mk = metric_key(smi)
            mk_cache[smi] = mk.decode() if isinstance(mk, bytes) else mk
        return mk_cache[smi]

    def _is_banned(ri: int, mid: str) -> bool:
        mol_ban = eff_per_mol.get(mid) if eff_per_mol else None
        if not eff_removed_keys and not mol_ban:
            return False
        if eff_removed_keys and lib.row_matches_keys(ri, eff_removed_keys):
            return True
        if mol_ban and lib.row_matches_keys(ri, mol_ban):
            return True
        if lib.has_canon_key[ri] and lib.key[ri]:
            return False
        smi_r = lib.smiles[ri]
        if smi_r:
            mk_r = _smi_mk(smi_r)
            if mk_r:
                if eff_removed_keys and mk_r in eff_removed_keys:
                    return True
                if mol_ban and mk_r in mol_ban:
                    return True
        return False

    def _collect_pairs(shift_arr: np.ndarray, neutral_arr: np.ndarray, strict_windows: np.ndarray):
        mzs_l: list[np.ndarray] = []
        its_l: list[np.ndarray] = []
        lens_l: list[int] = []
        pmz_l: list[float] = []
        where: dict[tuple[str, int], int] = {}
        q_informative: dict[int, bool] = {}
        r_informative: dict[int, bool] = {}

        clean_ref_fn = getattr(lib, "clean_ref_peaks", None)

        def slot(tag: tuple[str, int], mz_a: np.ndarray, it_a: np.ndarray, pmz_val: float) -> int:
            got = where.get(tag)
            if got is not None:
                return got
            a, b = entropy.clean(mz_a, it_a, pmz_val, centroid_da=centroid_da)
            idx = len(lens_l)
            where[tag] = idx
            mzs_l.append(a)
            its_l.append(b)
            lens_l.append(len(a))
            pmz_l.append(float(pmz_val))
            if tag[0] == "q":
                cut = pmz_val - 0.5 if np.isfinite(pmz_val) else 1e9
                q_informative[tag[1]] = int(np.sum((a < cut) & (a > 0.0) & (b > 0.0))) >= 2
            return idx

        def ref_slot(r: int) -> int:
            tag = ("r", r)
            got = where.get(tag)
            if got is not None:
                return got
            if callable(clean_ref_fn):
                a, b = clean_ref_fn(r, peaks, centroid_da=centroid_da)
            else:
                mz_r, it_r = peaks[r]
                a, b = entropy.clean(mz_r, it_r, float(lib.precursor[r]), centroid_da=centroid_da)
            idx = len(lens_l)
            where[tag] = idx
            mzs_l.append(a)
            its_l.append(b)
            lens_l.append(len(a))
            r_pmz = float(lib.precursor[r])
            pmz_l.append(r_pmz)
            r_cut = r_pmz - 0.5 if np.isfinite(r_pmz) else 1e9
            r_informative[r] = int(np.sum((a < r_cut) & (a > 0.0) & (b > 0.0))) >= 2
            return idx

        qs: list[int] = []
        rs: list[int] = []
        q_row_idx: list[int] = []
        r_row_idx: list[int] = []
        for i, refs in enumerate(q_refs):
            if not len(refs):
                continue
            pmz_raw = pmz_col[i]
            if pmz_raw is None or not np.isfinite(float(pmz_raw)):
                continue
            qn_i = float(neutral_arr[i])
            if not np.isfinite(qn_i):
                continue
            e_shift = ELECTRON if (bool(shift_arr[i]) and q_pol[i] > 0) else 0.0
            pmz_f = float(pmz_raw) - e_shift
            mass_ok = np.abs(lib.mass[refs] - qn_i) <= float(strict_windows[i])
            if not bool(q_dimer[i]) and _is_m_ion_query_adduct(add_col[i], int(q_pol[i])):
                if len(lib.m_ion_order):
                    m_ion_ok = (
                        lib.m_ion_flag[refs]
                        & np.isfinite(lib.precursor[refs])
                        & (np.abs(lib.precursor[refs] - pmz_f) <= float(strict_windows[i]))
                    )
                    mass_ok = mass_ok | m_ion_ok
                q_add_n = normalize_adduct_alias(str(add_col[i] or ""))
                if q_add_n in ("[M]+", "[M]-"):
                    alt_nm = (pmz_f - PROTON) if q_add_n == "[M]+" else (pmz_f + PROTON)
                    mh_ok = lib.mh_ion_flag[refs] & (
                        (np.abs(lib.mass[refs] - alt_nm) <= float(strict_windows[i]))
                        | (
                            np.isfinite(lib.precursor[refs])
                            & (np.abs(lib.precursor[refs] - pmz_f) <= float(strict_windows[i]))
                        )
                    )
                    mass_ok = mass_ok | mh_ok
            refs_use = refs[mass_ok]
            if not len(refs_use):
                continue
            mid_i = mids_col[i]
            mz_q = np.asarray(mzs_col[i] or [], dtype=np.float64) - e_shift
            it_q = np.asarray(its_col[i] or [], dtype=np.float64)
            q_s: int | None = None
            for r in refs_use.tolist():
                if _is_banned(r, mid_i):
                    continue
                if q_s is None:
                    q_s = slot(("q", i), mz_q, it_q, pmz_f)
                r_s = ref_slot(r)
                qs.append(q_s)
                rs.append(r_s)
                q_row_idx.append(i)
                r_row_idx.append(r)

        if not qs:
            return None
        off_a = np.concatenate([[0], np.cumsum(lens_l)]).astype(np.int64)
        mz_a = np.concatenate(mzs_l) if mzs_l else np.zeros(0, dtype=np.float32)
        it_a = np.concatenate(its_l) if its_l else np.zeros(0, dtype=np.float32)
        pmz_a = np.asarray(pmz_l, dtype=np.float64)
        qs_a = np.asarray(qs, dtype=np.int64)
        rs_a = np.asarray(rs, dtype=np.int64)
        return qs_a, rs_a, q_row_idx, r_row_idx, off_a, mz_a, it_a, pmz_a, q_informative, r_informative

    eff_shift_mask = shift_mask
    if auto_shift:
        probe = _collect_pairs(shift_mask, q_neutral, q_fetch_win)
        if probe is None:
            return {}
        qs_p, rs_p, q_idx_p, r_idx_p, off_p, mz_p, it_p, _, _, _ = probe
        sims_p = entropy.score_pairs(qs_p, rs_p, mz_p, it_p, off_p, eff_tol, eff_tol_ppm)
        if "instrument_type" in test_df.columns:
            inst_vals = test_df["instrument_type"].to_list()
            inst_cache: dict[object, str] = {}
            row_insts: list[str] = []
            for iv in inst_vals:
                dom = inst_cache.get(iv)
                if dom is None:
                    dom = instrument_domain(str(iv) if iv is not None else None)
                    inst_cache[iv] = dom
                row_insts.append(dom)
        else:
            row_insts = ["unknown"] * test_df.height
        best_probe: dict[str, tuple[float, int, int]] = {}
        best_probe_inst: dict[tuple[str, str], tuple[float, int, int]] = {}
        for qi, ri, sim in zip(q_idx_p, r_idx_p, sims_p.tolist(), strict=True):
            if q_pol[qi] <= 0:
                continue
            mid = mids_col[qi]
            prev = best_probe.get(mid)
            if prev is None or sim > prev[0]:
                best_probe[mid] = (float(sim), qi, ri)
            inst_k = (mid, row_insts[qi])
            prev_i = best_probe_inst.get(inst_k)
            if prev_i is None or sim > prev_i[0]:
                best_probe_inst[inst_k] = (float(sim), qi, ri)
        err_raw: list[float] = []
        err_sh: list[float] = []
        for sim_b, qi_b, ri_b in best_probe.values():
            if sim_b < 0.80 or q_pol[qi_b] <= 0:
                continue
            qn_b = float(q_neutral[qi_b])
            qn_sh_b = query_neutral_mass(pmz_col[qi_b], add_col[qi_b], hidden_electron_shift=True, pol=int(q_pol[qi_b]))
            rm_b = float(lib.mass[ri_b])
            is_m_alias_b = lib.m_ion_flag[ri_b] or _is_m_ion_alias_pair(
                normalize_adduct_alias(str(add_col[qi_b] or "")),
                normalize_adduct_alias(str(lib.adduct[ri_b] or "")),
            )
            if is_m_alias_b and np.isfinite(qn_b) and np.isfinite(rm_b) and abs(qn_b - rm_b) > 0.05:
                pmz_b = float(pmz_col[qi_b]) if pmz_col[qi_b] is not None else float("nan")
                rp_b = float(lib.precursor[ri_b])
                if np.isfinite(pmz_b) and np.isfinite(rp_b):
                    err_raw.append(abs(pmz_b - rp_b))
                    err_sh.append(abs((pmz_b - ELECTRON) - rp_b))
            elif np.isfinite(qn_b) and np.isfinite(qn_sh_b) and np.isfinite(rm_b):
                err_raw.append(abs(qn_b - rm_b))
                err_sh.append(abs(qn_sh_b - rm_b))
        global_shift = bool(len(err_raw) >= 5 and float(np.median(err_sh)) < float(np.median(err_raw)) - 1.5e-4)
        inst_raw: dict[str, list[float]] = {}
        inst_sh: dict[str, list[float]] = {}
        for (_, inst_g), (sim_b, qi_b, ri_b) in best_probe_inst.items():
            if sim_b < 0.80 or q_pol[qi_b] <= 0:
                continue
            qn_b = float(q_neutral[qi_b])
            qn_sh_b = query_neutral_mass(pmz_col[qi_b], add_col[qi_b], hidden_electron_shift=True, pol=int(q_pol[qi_b]))
            rm_b = float(lib.mass[ri_b])
            is_m_alias_b = lib.m_ion_flag[ri_b] or _is_m_ion_alias_pair(
                normalize_adduct_alias(str(add_col[qi_b] or "")),
                normalize_adduct_alias(str(lib.adduct[ri_b] or "")),
            )
            if is_m_alias_b and np.isfinite(qn_b) and np.isfinite(rm_b) and abs(qn_b - rm_b) > 0.05:
                pmz_b = float(pmz_col[qi_b]) if pmz_col[qi_b] is not None else float("nan")
                rp_b = float(lib.precursor[ri_b])
                if np.isfinite(pmz_b) and np.isfinite(rp_b):
                    inst_raw.setdefault(inst_g, []).append(abs(pmz_b - rp_b))
                    inst_sh.setdefault(inst_g, []).append(abs((pmz_b - ELECTRON) - rp_b))
            elif np.isfinite(qn_b) and np.isfinite(qn_sh_b) and np.isfinite(rm_b):
                inst_raw.setdefault(inst_g, []).append(abs(qn_b - rm_b))
                inst_sh.setdefault(inst_g, []).append(abs(qn_sh_b - rm_b))
        shift_by_inst: dict[str, bool] = {}
        for inst_g in set(row_insts):
            er_g = inst_raw.get(inst_g, [])
            es_g = inst_sh.get(inst_g, [])
            if len(er_g) >= 5:
                shift_by_inst[inst_g] = bool(float(np.median(es_g)) < float(np.median(er_g)) - 1.5e-4)
            else:
                shift_by_inst[inst_g] = global_shift
        eff_shift_mask = np.array([shift_by_inst[g] for g in row_insts], dtype=np.bool_)
        if eff_shift_mask.any():
            q_neutral = np.array(
                [
                    query_neutral_mass(p, a, hidden_electron_shift=bool(sh), pol=int(pl_))
                    for p, a, pl_, sh in zip(pmz_col, add_col, q_pol.tolist(), eff_shift_mask.tolist(), strict=True)
                ],
                dtype=np.float64,
            )

    q_pmz = np.array(
        [
            (float(p) - (ELECTRON if (bool(sh) and pl_ > 0) else 0.0)) if p is not None else float("nan")
            for p, pl_, sh in zip(pmz_col, q_pol.tolist(), eff_shift_mask.tolist(), strict=True)
        ],
        dtype=np.float64,
    )
    collected = _collect_pairs(eff_shift_mask, q_neutral, q_strict_win)
    if collected is None:
        return {}
    qs_a, rs_a, q_row_idx, r_row_idx, off_a, mz_a, it_a, pmz_a, q_informative, r_informative = collected

    if rank_mode == "v1":
        sims_a = entropy.score_pairs(qs_a, rs_a, mz_a, it_a, off_a, eff_tol, eff_tol_ppm)
        best_v1: dict[str, dict[str, tuple[float, int, int, int, int]]] = {}
        for qi, ri, q_s, r_s, sim in zip(q_row_idx, r_row_idx, qs_a.tolist(), rs_a.tolist(), sims_a.tolist(), strict=True):
            ik = lib.ik14[ri]
            if not ik:
                continue
            mid = mids_col[qi]
            k = own_map.get(ik, ik) if own_map is not None else ik
            bucket = best_v1.setdefault(mid, {})
            prev = bucket.get(k)
            if prev is None or sim > prev[0]:
                bucket[k] = (float(sim), qi, ri, q_s, r_s)
        out_v1: dict[str, list[dict]] = {}
        for mid, bucket in best_v1.items():
            ranked = sorted(bucket.items(), key=lambda kv: -kv[1][0])
            if own_map is None:
                dedup_v1: dict[str, tuple[str, tuple[float, int, int, int, int]]] = {}
                for ik_key, rec in ranked[: max(top_k * 3, 64)]:
                    ri_v1 = rec[2]
                    if lib.has_canon_key[ri_v1] and lib.key[ri_v1]:
                        key_s = lib.key[ri_v1]
                    else:
                        smi = lib.smiles[ri_v1]
                        mk = _smi_mk(smi) if smi else None
                        key_s = mk or lib.key[ri_v1] or ik_key
                    if key_s not in dedup_v1:
                        dedup_v1[key_s] = (ik_key, rec)
                    if len(dedup_v1) >= top_k:
                        break
                items_v1 = [(key_s, ik_key, rec) for key_s, (ik_key, rec) in dedup_v1.items()]
            else:
                items_v1 = [(k, lib.ik14[rec[2]], rec) for k, rec in ranked[:top_k]]
            if not items_v1:
                continue
            scores = [rec[0] for _, _, rec in items_v1]
            n_ge50 = sum(1 for s in scores if s >= 0.50)
            n_ge70 = sum(1 for s in scores if s >= 0.70)
            n_ge80 = sum(1 for s in scores if s >= 0.80)
            best_overall = scores[0]
            second_overall = scores[1] if len(scores) > 1 else 0.0
            hits_out_v1: list[dict] = []
            for idx_h, (key_s, ik_s, (sim, qi, ri, q_s, r_s)) in enumerate(items_v1):
                other_best = second_overall if idx_h == 0 else best_overall
                margin = float(sim - other_best)
                if sim >= 0.30:
                    s_noprec_v, n_frag_v = _noprec_stats(
                        mz_a[off_a[q_s] : off_a[q_s + 1]],
                        it_a[off_a[q_s] : off_a[q_s + 1]],
                        float(pmz_a[q_s]),
                        mz_a[off_a[r_s] : off_a[r_s + 1]],
                        it_a[off_a[r_s] : off_a[r_s + 1]],
                        float(pmz_a[r_s]),
                        eff_tol,
                        eff_tol_ppm,
                    )
                    mc_v = float(
                        entropy.modcos_nl_noprec(
                            mz_a[off_a[q_s] : off_a[q_s + 1]],
                            it_a[off_a[q_s] : off_a[q_s + 1]],
                            float(pmz_a[q_s]),
                            mz_a[off_a[r_s] : off_a[r_s + 1]],
                            it_a[off_a[r_s] : off_a[r_s + 1]],
                            float(pmz_a[r_s]),
                            eff_tol,
                            eff_tol_ppm,
                        )
                    )
                else:
                    s_noprec_v, n_frag_v, mc_v = 0.0, 0, 0.0
                qn = float(q_neutral[qi])
                rm = float(lib.mass[ri])
                q_add_norm = normalize_adduct_alias(str(add_col[qi] or ""))
                r_add_norm = normalize_adduct_alias(str(lib.adduct[ri] or ""))
                m_ion_pair = _is_m_ion_alias_pair(q_add_norm, r_add_norm)
                if m_ion_pair or (
                    lib.m_ion_flag[ri]
                    and np.isfinite(qn)
                    and np.isfinite(rm)
                    and abs(qn - rm) > 0.5
                    and np.isfinite(q_pmz[qi])
                    and np.isfinite(lib.precursor[ri])
                ):
                    qp = float(q_pmz[qi])
                    rp = float(lib.precursor[ri])
                    ppm_err = float(abs(qp - rp) / max(qp, 1.0) * 1e6) if (np.isfinite(qp) and np.isfinite(rp)) else 50.0
                else:
                    ppm_err = float(abs(qn - rm) / max(qn, 1.0) * 1e6) if (np.isfinite(qn) and np.isfinite(rm)) else 50.0
                same_add = 1.0 if ((q_add_norm == r_add_norm and q_add_norm) or m_ion_pair) else 0.0
                hits_out_v1.append({
                    "key": key_s,
                    "ik14": ik_s,
                    "smiles": str(lib.smiles[ri] or ""),
                    "s1": float(sim),
                    "s1_mean": float(sim),
                    "s2": float(other_best),
                    "margin": margin,
                    "s_noprec": float(s_noprec_v),
                    "s_noprec_mean": float(s_noprec_v),
                    "s_noprec_margin": margin,
                    "modcos_nl": mc_v,
                    "modcos_nl_mean": mc_v,
                    "frac_scans_ge50": 1.0 if max(s_noprec_v, mc_v) >= 0.50 else 0.0,
                    "n_matched_frag": int(n_frag_v),
                    "n_frag": int(n_frag_v),
                    "same_adduct": same_add,
                    "pmz_err_ppm": ppm_err,
                    "n_ge50": int(n_ge50),
                    "n_ge70": int(n_ge70),
                    "n_ge80": int(n_ge80),
                    "gap_to_best": float(max(0.0, best_overall - sim)),
                    "ref_rows": [int(ri)],
                })
            out_v1[mid] = hits_out_v1
        return out_v1

    s_all, s_noprec, n_frag_d, s_modcos, n_frag_nl, s_logcos, min_expl_int, max_unm_int, w_log_ratio, n_unm5 = entropy.score_pairs_v4(
        qs_a,
        rs_a,
        mz_a,
        it_a,
        off_a,
        pmz_a,
        eff_tol,
        eff_tol_ppm,
    )
    q_inst_col = "instrument_type" if "instrument_type" in test_df.columns else ("instrument" if "instrument" in test_df.columns else None)
    q_inst_dom = _inst_dom_array(test_df[q_inst_col].to_list()) if q_inst_col is not None else None
    q_ce_col = (
        "collision_energy_ev"
        if "collision_energy_ev" in test_df.columns
        else ("ce" if "ce" in test_df.columns else ("collision_energy" if "collision_energy" in test_df.columns else None))
    )
    if q_ce_col is not None:
        q_ce_mean, q_ce_span, q_ce_kind = _parse_ce_column(test_df[q_ce_col].to_list())
    else:
        q_ce_mean, q_ce_span, q_ce_kind = None, None, None
    agg_by_mol = _score_bag_hits(
        q_row_idx,
        r_row_idx,
        s_all,
        s_noprec,
        n_frag_d,
        s_modcos,
        n_frag_nl,
        q_informative,
        mids_col,
        add_col,
        q_neutral,
        lib,
        own_map,
        s_logcos=s_logcos,
        min_expl_int=min_expl_int,
        max_unm_int=max_unm_int,
        q_pmz=q_pmz,
        w_log_ratio=w_log_ratio,
        n_unm5=n_unm5,
        q_inst_dom=q_inst_dom,
        q_ce_mean=q_ce_mean,
        q_ce_span=q_ce_span,
        q_ce_kind=q_ce_kind,
        r_informative=r_informative,
    )
    if not agg_by_mol:
        return {}

    out: dict[str, list[dict]] = {}
    for mid, bucket in agg_by_mol.items():
        ranked = sorted(bucket.items(), key=lambda kv: (-kv[1]["rank_score"], -max(kv[1]["s_noprec"], kv[1]["modcos_nl"]), -kv[1]["s1"]))

        if own_map is None:
            dedup: dict[str, tuple[str, dict]] = {}
            for ik_key, rec in ranked[: max(top_k * 3, 64)]:
                ri = rec["ri"]
                if lib.has_canon_key[ri] and lib.key[ri]:
                    key_s = lib.key[ri]
                else:
                    smi = lib.smiles[ri]
                    mk = _smi_mk(smi) if smi else None
                    key_s = mk or lib.key[ri] or ik_key
                if key_s not in dedup:
                    dedup[key_s] = (lib.ik14[ri] or ik_key, rec)
                if len(dedup) >= top_k:
                    break
            items = [(key_s, ik_key, rec) for key_s, (ik_key, rec) in dedup.items()]
        else:
            items = [(k, lib.ik14[rec["ri"]], rec) for k, rec in ranked[:top_k]]

        if not items:
            continue
        eff_sims = [max(rec["s_noprec"], rec["modcos_nl"]) for _, _, rec in items]
        rk_scores = [rec["rank_score"] for _, _, rec in items]
        n_ge50 = sum(1 for s in eff_sims if s >= 0.50)
        n_ge70 = sum(1 for s in eff_sims if s >= 0.70)
        n_ge80 = sum(1 for s in eff_sims if s >= 0.80)
        best_rk = rk_scores[0]
        second_rk = rk_scores[1] if len(rk_scores) > 1 else 0.0
        best_eff_idx = int(np.argmax(eff_sims))
        best_eff = eff_sims[best_eff_idx]
        second_eff = max((s for j, s in enumerate(eff_sims) if j != best_eff_idx), default=0.0)

        hits_out: list[dict] = []
        for idx_h, (key_s, ik_s, rec) in enumerate(items):
            other_rk = second_rk if idx_h == 0 else best_rk
            margin = float(rec["rank_score"] - other_rk)
            other_eff = second_eff if idx_h == best_eff_idx else best_eff
            sn_margin = float(max(rec["s_noprec"], rec["modcos_nl"]) - other_eff)
            gap_to_best = float(max(0.0, best_rk - rec["rank_score"]))
            ri = rec["ri"]
            hits_out.append({
                "key": key_s,
                "ik14": ik_s,
                "smiles": str(lib.smiles[ri] or ""),
                "s1": float(rec["s1"]),
                "s1_mean": float(rec["s1_mean"]),
                "s2": float(other_rk),
                "margin": margin,
                "s_noprec": float(rec["s_noprec"]),
                "s_noprec_mean": float(rec["s_noprec_mean"]),
                "s_noprec_margin": sn_margin,
                "modcos_nl": float(rec["modcos_nl"]),
                "modcos_nl_mean": float(rec["modcos_nl_mean"]),
                "s_logcos": float(rec["s_logcos"]),
                "s_logcos_mean": float(rec["s_logcos_mean"]),
                "min_expl_int": float(rec["min_expl_int"]),
                "max_unm_int": float(rec["max_unm_int"]),
                "same_ce_match": float(rec["same_ce_match"]),
                "same_ce_cos": float(rec["same_ce_cos"]),
                "same_ce_logcos": float(rec["same_ce_logcos"]),
                "same_ce_max_unm": float(rec["same_ce_max_unm"]),
                "same_ce_log_ratio": float(rec["same_ce_log_ratio"]),
                "same_ce_n_unm5": float(rec["same_ce_n_unm5"]),
                "same_ce_best_f": float(rec["same_ce_best_f"]),
                "frac_scans_ge50": float(rec["frac_scans_ge50"]),
                "n_matched_frag": int(rec["n_frag"]),
                "n_frag": int(rec["n_frag"]),
                "same_adduct": float(rec["same_adduct"]),
                "pmz_err_ppm": float(rec["pmz_err_ppm"]),
                "n_ge50": int(n_ge50),
                "n_ge70": int(n_ge70),
                "n_ge80": int(n_ge80),
                "gap_to_best": gap_to_best,
                "rank_score": float(rec["rank_score"]),
                "ref_rows": list(rec["ref_rows"]),
            })
        out[mid] = hits_out
    return out


def rebuild_hit_rank_stats(hits: list[dict], *, rank_mode: str = "v2") -> list[dict]:
    if not hits:
        return []
    if rank_mode == "v2":
        eff_sims = [max(float(h.get("s_noprec", 0.0)), float(h.get("modcos_nl", 0.0))) for h in hits]
        rk_scores = [float(h.get("rank_score", h["s1"])) for h in hits]
        n_ge50 = sum(1 for s in eff_sims if s >= 0.50)
        n_ge70 = sum(1 for s in eff_sims if s >= 0.70)
        n_ge80 = sum(1 for s in eff_sims if s >= 0.80)
        best_rk = rk_scores[0]
        second_rk = rk_scores[1] if len(rk_scores) > 1 else 0.0
        best_eff_idx = int(np.argmax(eff_sims))
        best_eff = eff_sims[best_eff_idx]
        second_eff = max((s for j, s in enumerate(eff_sims) if j != best_eff_idx), default=0.0)
        rebuilt: list[dict] = []
        for idx_h, h in enumerate(hits):
            other_rk = second_rk if idx_h == 0 else best_rk
            other_eff = second_eff if idx_h == best_eff_idx else best_eff
            rec = dict(h)
            rec["s2"] = float(other_rk)
            rec["margin"] = float(rk_scores[idx_h] - other_rk)
            rec["s_noprec_margin"] = float(eff_sims[idx_h] - other_eff)
            rec["gap_to_best"] = float(max(0.0, best_rk - rk_scores[idx_h]))
            rec["n_ge50"] = int(n_ge50)
            rec["n_ge70"] = int(n_ge70)
            rec["n_ge80"] = int(n_ge80)
            rebuilt.append(rec)
        return rebuilt
    scores = [float(h["s1"]) for h in hits]
    n_ge50 = sum(1 for s in scores if s >= 0.50)
    n_ge70 = sum(1 for s in scores if s >= 0.70)
    n_ge80 = sum(1 for s in scores if s >= 0.80)
    best_overall = scores[0]
    second_overall = scores[1] if len(scores) > 1 else 0.0
    rebuilt = []
    for idx_h, h in enumerate(hits):
        other_best = second_overall if idx_h == 0 else best_overall
        rec = dict(h)
        rec["s2"] = float(other_best)
        rec["margin"] = float(float(h["s1"]) - other_best)
        rec["gap_to_best"] = float(max(0.0, best_overall - float(h["s1"])))
        rec["n_ge50"] = int(n_ge50)
        rec["n_ge70"] = int(n_ge70)
        rec["n_ge80"] = int(n_ge80)
        rebuilt.append(rec)
    return rebuilt


def _clean_ref_ms2_peaks(
    mzs: np.ndarray,
    intens: np.ndarray,
    pmz: float | None,
    *,
    max_peaks: int = 96,
    above_precursor_da: float = 2.5,
) -> tuple[np.ndarray, np.ndarray]:
    k = min(len(mzs), len(intens))
    if k == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float32)
    m_arr = np.asarray(mzs[:k], dtype=np.float64)
    i_arr = np.asarray(intens[:k], dtype=np.float64)
    valid = np.isfinite(m_arr) & np.isfinite(i_arr) & (m_arr > 0.0) & (i_arr > 0.0)
    if not valid.any():
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float32)
    m_arr, i_arr = m_arr[valid], i_arr[valid]
    pmz_f = float(pmz) if pmz is not None else float("nan")
    has_pmz = math.isfinite(pmz_f) and pmz_f > 0.0
    if has_pmz:
        under = m_arr <= (pmz_f + float(above_precursor_da))
        if under.any():
            m_arr, i_arr = m_arr[under], i_arr[under]
    if len(m_arr) > max_peaks:
        if has_pmz:
            iso_mask = (m_arr >= (pmz_f - 0.05)) & (m_arr <= (pmz_f + float(above_precursor_da)))
            iso_idx = np.flatnonzero(iso_mask)
            if len(iso_idx) > 0:
                max_iso = min(12, max(1, max_peaks // 4))
                iso_keep = (
                    iso_idx
                    if len(iso_idx) <= max_iso
                    else iso_idx[np.argsort(-i_arr[iso_idx], kind="stable")[:max_iso]]
                )
                other_idx = np.flatnonzero(~iso_mask)
                rem = max_peaks - len(iso_keep)
                if len(other_idx) >= rem:
                    other_keep = other_idx[np.argsort(-i_arr[other_idx], kind="stable")[:rem]]
                    keep = np.concatenate([iso_keep, other_keep])
                else:
                    taken = np.zeros(len(m_arr), dtype=np.bool_)
                    taken[iso_keep] = True
                    taken[other_idx] = True
                    extra_idx = np.flatnonzero(~taken)
                    extra_rem = max_peaks - len(iso_keep) - len(other_idx)
                    extra_keep = extra_idx[np.argsort(-i_arr[extra_idx], kind="stable")[:extra_rem]]
                    keep = np.concatenate([iso_keep, other_idx, extra_keep])
            else:
                keep = np.argsort(-i_arr, kind="stable")[:max_peaks]
        else:
            keep = np.argsort(-i_arr, kind="stable")[:max_peaks]
        m_arr, i_arr = m_arr[keep], i_arr[keep]
    order = np.argsort(m_arr, kind="mergesort")
    m_arr, i_arr = m_arr[order], i_arr[order]
    top = float(i_arr.max())
    i_norm = np.clip(i_arr / top, 0.0, 1.0).astype(np.float32)
    return m_arr.astype(np.float64, copy=False), i_norm


def _pack_lib_ref_spectra(
    lib: LibraryIndex,
    uniq_ri: list[int],
    peaks: dict[int, tuple[np.ndarray, np.ndarray]],
    adduct_names: Sequence[str],
    *,
    max_peaks: int = 96,
    above_precursor_da: float = 2.5,
) -> tuple[SimpleNamespace, np.ndarray]:
    from casmi.core.isotopes import DEFAULT_TOL_DA, _extract_scan
    from casmi.core.spectra import AdductVocab
    from casmi.pipeline.crossfit import pack

    names = list(adduct_names)
    n = len(uniq_ri)
    width = pack.PEAKS
    adduct_vocab = {name: i for i, name in enumerate(names)}
    mz = np.zeros((n, width), np.float32)
    inten = np.zeros((n, width), np.float32)
    count = np.zeros(n, np.int64)
    precursor = np.zeros(n, np.float64)
    neutral = np.full(n, np.nan, np.float64)
    adduct = np.zeros(n, np.int64)
    positive = np.ones(n, np.bool_)
    ce = np.zeros((n, 3), np.float32)
    has_ce = np.zeros(n, np.bool_)
    raw_iso_table = np.zeros((n, 6), np.float32)

    vocab = AdductVocab(names)
    charge = np.array([max(1, abs(int(c))) for c in vocab.charge.tolist()], dtype=np.int64)
    deltas = np.stack(
        [
            np.array([c * PROTON, m - c * ELECTRON if np.isfinite(m) else np.nan])
            for c, m in zip(vocab.charge.tolist(), vocab.carrier_mass.tolist(), strict=True)
        ]
    )

    for j, ri in enumerate(uniq_ri):
        pol_r = int(lib.pol[ri])
        default_add = "[M-H]-" if pol_r < 0 else "[M+H]+"
        add_raw = str(lib.adduct[ri] or default_add)
        add_norm = normalize_adduct_alias(add_raw) or default_add
        pa = parse_adduct(add_norm)
        if pa is not None and pa.charge != 0:
            is_pos = pa.charge > 0
        elif add_norm.endswith("-"):
            is_pos = False
        elif add_norm.endswith("+"):
            is_pos = True
        else:
            is_pos = pol_r >= 0
        pmz_f = float(lib.precursor[ri])
        pmz_val = pmz_f if (math.isfinite(pmz_f) and pmz_f > 0.0) else None
        raw_pair = peaks.get(ri)
        raw_m_src = raw_pair[0] if raw_pair is not None else np.zeros(0, dtype=np.float32)
        raw_i_src = raw_pair[1] if raw_pair is not None else np.zeros(0, dtype=np.float32)
        if pmz_val is not None:
            precursor[j] = pmz_val
            fallback_add = "[M+H]+" if is_pos else "[M-H]-"
            aid = adduct_vocab.get(
                add_raw,
                adduct_vocab.get(add_norm, adduct_vocab.get(fallback_add, adduct_vocab.get("[M+H]+", 0))),
            )
            adduct[j] = aid
            positive[j] = bool(is_pos)
            lm = float(lib.mass[ri])
            if math.isfinite(lm) and lm > 0.0:
                neutral[j] = lm
            elif pa is not None:
                nm = float(pa.neutral_mass(pmz_val))
                if math.isfinite(nm) and nm > 0.0:
                    neutral[j] = nm
            else:
                nm_fb = pmz_val + PROTON if not is_pos else pmz_val - PROTON
                if math.isfinite(nm_fb) and nm_fb > 0.0:
                    neutral[j] = nm_fb
            k_raw = min(len(raw_m_src), len(raw_i_src))
            if k_raw > 0:
                rm64 = np.ascontiguousarray(raw_m_src[:k_raw], dtype=np.float64)
                ri64 = np.ascontiguousarray(raw_i_src[:k_raw], dtype=np.float64)
                valid_p = np.isfinite(rm64) & (rm64 > 0.0) & np.isfinite(ri64) & (ri64 > 0.0)
                if valid_p.any():
                    rm64 = np.ascontiguousarray(rm64[valid_p], dtype=np.float64)
                    ri64 = np.ascontiguousarray(ri64[valid_p], dtype=np.float64)
                    raw_iso_table[j] = _extract_scan(
                        pmz_val,
                        rm64,
                        ri64,
                        0,
                        len(rm64),
                        DEFAULT_TOL_DA,
                        int(charge[aid]),
                    )
        cmz, cit = _clean_ref_ms2_peaks(
            raw_m_src,
            raw_i_src,
            pmz_val,
            max_peaks=min(max_peaks, width),
            above_precursor_da=above_precursor_da,
        )
        if len(cmz) > 0:
            mz[j, : len(cmz)] = cmz.astype(np.float32)
            inten[j, : len(cit)] = cit
            count[j] = len(cmz)

    spectra = SimpleNamespace(
        mz=mz,
        inten=inten,
        count=count,
        precursor=precursor,
        neutral=neutral,
        adduct=adduct,
        positive=positive,
        ce=ce,
        has_ce=has_ce,
        names=names,
        deltas=deltas,
        charge=charge,
        raw_iso_table=raw_iso_table,
    )
    return spectra, neutral


def encode_bag_units_bits(
    model: object,
    spectra: object,
    scans: np.ndarray,
    mass: np.ndarray,
    device: object,
    *,
    batch_size: int = 256,
    amp_dtype: object | None = None,
    total_peaks: int = 384,
    row_len: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    import torch

    from casmi.models.inverse.bag.spectra import CROSS_PEAKS, UnitShape, units
    from casmi.nn import batchbuf

    n = len(scans)
    if n == 0 or not bool(getattr(getattr(model, "cfg", None), "bits", False)):
        return np.zeros((n, 0), dtype=np.float32), np.zeros((n, 0), dtype=np.float32)

    dev = torch.device(device) if not isinstance(device, torch.device) else device
    cfg = model.cfg
    multi = bool(getattr(cfg, "multi", True))
    raw_iso = bool(getattr(cfg, "raw_iso", False))
    raw_iso_m2 = bool(getattr(cfg, "raw_iso_m2", False))
    cross_peaks = int(getattr(cfg, "cross_peaks", CROSS_PEAKS))
    eff_amp = amp_dtype
    use_amp = dev.type == "cuda" and eff_amp in (torch.float16, torch.bfloat16)

    eu = min(max(int(batch_size), 1), n)
    er = min(max(eu, 16), 144)
    us = UnitShape(eu, er, row_len, cross_peaks=cross_peaks)
    lay, nbytes = batchbuf.layout(us.fields())
    buf = np.zeros(nbytes, dtype=np.uint8)
    v = batchbuf.views(buf, lay)

    bits_parts: list[np.ndarray] = []
    bitq_parts: list[np.ndarray] = []
    order: list[np.ndarray] = []
    todo = np.arange(n, dtype=np.int64)
    with torch.no_grad():
        while len(todo):
            take = todo[:eu]
            buf.fill(0)
            info = units(
                spectra,
                us,
                v,
                scans[take],
                mass[take],
                multi,
                total_peaks,
                raw_iso=raw_iso,
                raw_iso_m2=raw_iso_m2,
            )
            ok = np.asarray(info["fit"], dtype=np.bool_)
            if not ok.any():
                raise RuntimeError("failed to pack bag unit for C1 neural encoding")
            d = batchbuf.views(torch.from_numpy(buf).to(dev, non_blocking=False), lay)
            with torch.autocast(dev.type, dtype=eff_amp if use_amp else torch.float32, enabled=use_amp):
                u, _ = model.units(d)
            ok_t = torch.from_numpy(ok).to(dev)
            b_t = u["bits"][: len(take)][ok_t].float().cpu().numpy()
            q_t = u.get("bit_query", u["bits"])[: len(take)][ok_t].float().cpu().numpy()
            bits_parts.append(np.ascontiguousarray(b_t, dtype=np.float32))
            bitq_parts.append(np.ascontiguousarray(q_t, dtype=np.float32))
            order.append(take[ok])
            todo = np.r_[take[~ok], todo[eu:]]

    at = np.concatenate(order)
    inv = np.argsort(at)
    bits_all = np.concatenate(bits_parts, axis=0)[inv]
    bitq_all = np.concatenate(bitq_parts, axis=0)[inv]
    return bits_all, bitq_all


def _sigmoid_l2_norm_rows(bits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    arr = np.asarray(bits, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    n = arr.shape[0]
    if n == 0 or arr.shape[1] == 0:
        return np.zeros((n, arr.shape[1]), dtype=np.float32), np.zeros(n, dtype=np.bool_)
    finite = np.isfinite(arr).all(axis=1)
    safe = np.where(finite[:, None], np.clip(arr, -40.0, 40.0), 0.0)
    probs = (1.0 / (1.0 + np.exp(-safe))).astype(np.float32, copy=False)
    norms = np.linalg.norm(probs, axis=1)
    valid = finite & np.isfinite(norms) & (norms > 1e-12)
    out = np.zeros_like(probs, dtype=np.float32)
    if valid.any():
        out[valid] = probs[valid] / norms[valid, None]
    return out, valid


def _pearson_l2_norm_rows(bitq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    arr = np.asarray(bitq, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    n = arr.shape[0]
    if n == 0 or arr.shape[1] == 0:
        return np.zeros((n, arr.shape[1]), dtype=np.float32), np.zeros(n, dtype=np.bool_)
    finite = np.isfinite(arr).all(axis=1)
    safe = np.where(finite[:, None], arr, 0.0)
    centered = safe - safe.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(centered, axis=1)
    valid = finite & np.isfinite(norms) & (norms > 1e-12)
    out = np.zeros_like(centered, dtype=np.float32)
    if valid.any():
        out[valid] = centered[valid] / norms[valid, None]
    return out, valid


def _collect_c1_neural_ref_plan(
    c1_lib: LibraryIndex,
    c1_hits_by_q: dict[str, list[dict]],
    *,
    eligible_mids: set[str] | None,
    max_hits: int,
    min_classical_sim: float,
    max_scans: int = 7,
) -> tuple[list[tuple[int, ...]], list[tuple[str, int, int]], list[int]]:
    uniq_bags: dict[tuple[int, ...], int] = {}
    bag_list: list[tuple[int, ...]] = []
    pairs: list[tuple[str, int, int]] = []
    need_ri_set: set[int] = set()
    for mid, hits in c1_hits_by_q.items():
        for h in hits:
            h.setdefault("bitp_cos", 0.0)
            h.setdefault("bitq_pearson", 0.0)
        if eligible_mids is not None and mid not in eligible_mids:
            continue
        for idx_h, h in enumerate(hits[:max_hits]):
            classical_sim = max(
                float(h.get("s1", 0.0)),
                float(h.get("s_noprec", 0.0)),
                float(h.get("modcos_nl", 0.0)),
            )
            if min_classical_sim > 0.0 and classical_sim < min_classical_sim:
                continue
            raw_refs = h.get("ref_rows")
            if not raw_refs:
                continue
            dedup_r: list[int] = []
            seen_r: set[int] = set()
            for r in raw_refs:
                ri = int(r)
                if 0 <= ri < c1_lib.n and ri not in seen_r:
                    seen_r.add(ri)
                    dedup_r.append(ri)
                    if len(dedup_r) >= max_scans:
                        break
            if not dedup_r:
                continue
            r_tuple = tuple(sorted(dedup_r))
            bag_idx = uniq_bags.get(r_tuple)
            if bag_idx is None:
                bag_idx = len(bag_list)
                uniq_bags[r_tuple] = bag_idx
                bag_list.append(r_tuple)
                need_ri_set.update(dedup_r)
            pairs.append((mid, idx_h, bag_idx))
    return bag_list, pairs, sorted(need_ri_set)


def _apply_c1_neural_results(
    c1_hits_by_q: dict[str, list[dict]],
    sum_bp: dict[tuple[str, int], float],
    sum_bq: dict[tuple[str, int], float],
    cnt_pair: dict[tuple[str, int], int],
    *,
    rerank_w: float,
) -> dict[str, list[dict]]:
    updated_mids: set[str] = set()
    for (mid, idx_h), c in cnt_pair.items():
        if c <= 0:
            continue
        bp = sum_bp[(mid, idx_h)] / c
        bq = sum_bq[(mid, idx_h)] / c
        bp = float(np.clip(bp, -1.0, 1.0)) if np.isfinite(bp) else 0.0
        bq = float(np.clip(bq, -1.0, 1.0)) if np.isfinite(bq) else 0.0
        h = c1_hits_by_q[mid][idx_h]
        h["bitp_cos"] = bp
        h["bitq_pearson"] = bq
        if np.isfinite(bp):
            updated_mids.add(mid)
    if rerank_w > 0.0 and updated_mids:
        for mid in updated_mids:
            hits = c1_hits_by_q[mid]
            for h in hits:
                bp = float(h.get("bitp_cos", 0.0))
                if np.isfinite(bp) and bp != 0.0:
                    base_rk = float(h.get("rank_score", h.get("s1", 0.0)))
                    h["rank_score"] = float(base_rk + rerank_w * bp)
            hits.sort(
                key=lambda h: (
                    -float(h.get("rank_score", h.get("s1", 0.0))),
                    -max(float(h.get("s_noprec", 0.0)), float(h.get("modcos_nl", 0.0))),
                    -float(h.get("s1", 0.0)),
                )
            )
            c1_hits_by_q[mid] = rebuild_hit_rank_stats(hits, rank_mode="v2")
    return c1_hits_by_q


def _build_ref_bag_tensors(
    c1_lib: LibraryIndex,
    bag_list: list[tuple[int, ...]],
    uniq_ri: list[int],
    peaks: dict[int, tuple[np.ndarray, np.ndarray]],
    adduct_names: list[str],
    *,
    max_peaks: int,
    above_precursor_da: float,
    max_scans: int,
) -> tuple[SimpleNamespace, np.ndarray, np.ndarray, np.ndarray, dict[int, int]]:
    ref_spectra, ref_neutral = _pack_lib_ref_spectra(
        c1_lib,
        uniq_ri,
        peaks,
        adduct_names,
        max_peaks=max_peaks,
        above_precursor_da=above_precursor_da,
    )
    ri_to_slot = {ri: idx for idx, ri in enumerate(uniq_ri)}
    n_ref_bags = len(bag_list)
    ref_scans = np.full((n_ref_bags, max_scans), -1, dtype=np.int32)
    ref_mass = np.zeros(n_ref_bags, dtype=np.float64)
    valid_ref_bag = np.zeros(n_ref_bags, dtype=np.bool_)
    for b_idx, r_tuple in enumerate(bag_list):
        slots = [
            ri_to_slot[r]
            for r in r_tuple
            if math.isfinite(float(ref_neutral[ri_to_slot[r]])) and float(ref_neutral[ri_to_slot[r]]) > 0.0
        ]
        if slots:
            ref_scans[b_idx, : len(slots)] = slots
            ms = ref_neutral[np.asarray(slots, dtype=np.int64)]
            ref_mass[b_idx] = float(np.median(ms))
            valid_ref_bag[b_idx] = True
    valid_bag_idx = np.flatnonzero(valid_ref_bag)
    bag_to_valid = {int(b): j for j, b in enumerate(valid_bag_idx.tolist())}
    return ref_spectra, ref_scans, ref_mass, valid_bag_idx, bag_to_valid


def compute_c1_neural_similarities(
    bag_models: Sequence[object] | object,
    query_bits: Mapping[str, np.ndarray] | Sequence[Mapping[str, np.ndarray]] | None,
    query_bitq: Mapping[str, np.ndarray] | Sequence[Mapping[str, np.ndarray]] | None,
    c1_lib: LibraryIndex,
    c1_hits_by_q: dict[str, list[dict]],
    device: object,
    *,
    max_hits: int = 12,
    min_classical_sim: float = 0.0,
    batch_size: int = 256,
    ref_chunk_size: int = 1024,
    adduct_names: Sequence[str] | None = None,
    peaks_cache: dict[int, tuple[np.ndarray, np.ndarray]] | None = None,
    max_peaks: int = 96,
    above_precursor_da: float = 2.5,
    rerank_w: float = 0.0,
    amp_dtype: object | None = None,
    stage_gpu: bool = False,
    ref_encoder: object | None = None,
) -> dict[str, list[dict]]:
    import torch

    from casmi.models.inverse.bag.spectra import MAX_SCANS

    models = list(bag_models) if isinstance(bag_models, (list, tuple)) else ([bag_models] if bag_models is not None else [])
    if not models or not c1_hits_by_q:
        for hits in c1_hits_by_q.values():
            for h in hits:
                h.setdefault("bitp_cos", 0.0)
                h.setdefault("bitq_pearson", 0.0)
        return c1_hits_by_q

    if adduct_names is None or len(adduct_names) == 0:
        raise ValueError("adduct_names must be a non-empty sequence matching the BagModel adduct vocab")
    eff_adducts = list(adduct_names)
    eff_ref_chunk = max(1, int(ref_chunk_size))

    q_bits_list: list[Mapping[str, np.ndarray]] = (
        [query_bits] if isinstance(query_bits, Mapping) else (list(query_bits) if query_bits is not None else [])
    )
    q_bitq_list: list[Mapping[str, np.ndarray]] = (
        [query_bitq] if isinstance(query_bitq, Mapping) else (list(query_bitq) if query_bitq is not None else [])
    )
    eligible_mids: set[str] = set()
    for m_map in q_bits_list:
        eligible_mids.update(m_map.keys())
    for m_map in q_bitq_list:
        eligible_mids.update(m_map.keys())

    bag_list, pairs, uniq_ri = _collect_c1_neural_ref_plan(
        c1_lib,
        c1_hits_by_q,
        eligible_mids=eligible_mids,
        max_hits=max_hits,
        min_classical_sim=min_classical_sim,
        max_scans=MAX_SCANS,
    )
    if not pairs or not bag_list:
        return c1_hits_by_q

    shared_peaks = getattr(c1_lib, "_peaks_cache", None)
    peaks = peaks_cache if peaks_cache is not None else (shared_peaks if shared_peaks is not None else {})
    c1_lib.load_peaks(set(uniq_ri), peaks)

    ref_spectra, ref_scans, ref_mass, valid_bag_idx, bag_to_valid = _build_ref_bag_tensors(
        c1_lib,
        bag_list,
        uniq_ri,
        peaks,
        eff_adducts,
        max_peaks=max_peaks,
        above_precursor_da=above_precursor_da,
        max_scans=MAX_SCANS,
    )
    if len(valid_bag_idx) == 0:
        return c1_hits_by_q

    pairs_by_valid_bag: dict[int, list[tuple[str, int]]] = {}
    for mid, idx_h, b_idx in pairs:
        vb = bag_to_valid.get(b_idx)
        if vb is not None:
            pairs_by_valid_bag.setdefault(vb, []).append((mid, idx_h))

    dev = torch.device(device) if not isinstance(device, torch.device) else device
    sum_bp: dict[tuple[str, int], float] = {}
    sum_bq: dict[tuple[str, int], float] = {}
    cnt_pair: dict[tuple[str, int], int] = {}

    for m_idx, model in enumerate(models):
        qb_map = q_bits_list[m_idx] if m_idx < len(q_bits_list) else None
        qq_map = q_bitq_list[m_idx] if m_idx < len(q_bitq_list) else None
        if qb_map is None and qq_map is None:
            continue
        q_p_cache: dict[str, tuple[np.ndarray, bool]] = {}
        q_q_cache: dict[str, tuple[np.ndarray, bool]] = {}
        moved = False
        if stage_gpu and dev.type == "cuda" and hasattr(model, "to"):
            model.to(dev)
            moved = True
        try:
            for ch_start in range(0, len(valid_bag_idx), eff_ref_chunk):
                ch_end = min(ch_start + eff_ref_chunk, len(valid_bag_idx))
                ch_bags = valid_bag_idx[ch_start:ch_end]
                if ref_encoder is not None:
                    ref_bits, ref_bitq = ref_encoder(
                        model,
                        ref_spectra,
                        ref_scans[ch_bags],
                        ref_mass[ch_bags],
                        dev,
                        batch_size=batch_size,
                        amp_dtype=amp_dtype,
                    )
                else:
                    ref_bits, ref_bitq = encode_bag_units_bits(
                        model,
                        ref_spectra,
                        ref_scans[ch_bags],
                        ref_mass[ch_bags],
                        dev,
                        batch_size=batch_size,
                        amp_dtype=amp_dtype,
                    )
                if ref_bits.shape[0] != len(ch_bags) or ref_bits.shape[1] == 0:
                    del ref_bits, ref_bitq
                    continue
                r_p_norm, r_p_ok = _sigmoid_l2_norm_rows(ref_bits)
                r_q_norm, r_q_ok = _pearson_l2_norm_rows(ref_bitq)
                del ref_bits, ref_bitq
                dim = r_p_norm.shape[1]

                for local_j in range(len(ch_bags)):
                    vb = ch_start + local_j
                    vb_pairs = pairs_by_valid_bag.get(vb)
                    if not vb_pairs:
                        continue
                    for mid, idx_h in vb_pairs:
                        bp_val = 0.0
                        has_any = False
                        if qb_map is not None and mid in qb_map and r_p_ok[local_j]:
                            qc = q_p_cache.get(mid)
                            if qc is None:
                                raw_v = qb_map[mid]
                                vec_np = (
                                    raw_v.detach().float().cpu().numpy()
                                    if isinstance(raw_v, torch.Tensor)
                                    else np.asarray(raw_v, dtype=np.float32)
                                )
                                if vec_np.ndim == 1 and vec_np.shape[0] == dim:
                                    pn, pok = _sigmoid_l2_norm_rows(vec_np)
                                    qc = (pn[0], bool(pok[0]))
                                else:
                                    qc = (np.zeros(0, dtype=np.float32), False)
                                q_p_cache[mid] = qc
                            if qc[1] and qc[0].shape[0] == dim:
                                v_dot = float(np.dot(qc[0], r_p_norm[local_j]))
                                bp_val = float(np.clip(v_dot, -1.0, 1.0)) if np.isfinite(v_dot) else 0.0
                                has_any = True

                        bq_val = 0.0
                        if qq_map is not None and mid in qq_map and r_q_ok[local_j]:
                            qcq = q_q_cache.get(mid)
                            if qcq is None:
                                raw_vq = qq_map[mid]
                                vec_q = (
                                    raw_vq.detach().float().cpu().numpy()
                                    if isinstance(raw_vq, torch.Tensor)
                                    else np.asarray(raw_vq, dtype=np.float32)
                                )
                                if vec_q.ndim == 1 and vec_q.shape[0] == dim:
                                    qn, qok = _pearson_l2_norm_rows(vec_q)
                                    qcq = (qn[0], bool(qok[0]))
                                else:
                                    qcq = (np.zeros(0, dtype=np.float32), False)
                                q_q_cache[mid] = qcq
                            if qcq[1] and qcq[0].shape[0] == dim:
                                v_dot_q = float(np.dot(qcq[0], r_q_norm[local_j]))
                                bq_val = float(np.clip(v_dot_q, -1.0, 1.0)) if np.isfinite(v_dot_q) else 0.0
                                has_any = True

                        if has_any:
                            pk = (mid, idx_h)
                            sum_bp[pk] = sum_bp.get(pk, 0.0) + bp_val
                            sum_bq[pk] = sum_bq.get(pk, 0.0) + bq_val
                            cnt_pair[pk] = cnt_pair.get(pk, 0) + 1
                del r_p_norm, r_p_ok, r_q_norm, r_q_ok
        finally:
            if moved and hasattr(model, "to"):
                model.to(torch.device("cpu"))
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    return _apply_c1_neural_results(c1_hits_by_q, sum_bp, sum_bq, cnt_pair, rerank_w=rerank_w)


def score_c1_neural_from_query_spectra(
    bag_models: Sequence[object] | object,
    query_spectra: object,
    query_scans_by_mid: Mapping[str, np.ndarray],
    query_mass_by_mid: Mapping[str, float],
    c1_lib: LibraryIndex,
    c1_hits_by_q: dict[str, list[dict]],
    device: object,
    *,
    max_hits: int = 12,
    min_classical_sim: float = 0.0,
    batch_size: int = 256,
    ref_chunk_size: int = 1024,
    adduct_names: Sequence[str] | None = None,
    peaks_cache: dict[int, tuple[np.ndarray, np.ndarray]] | None = None,
    max_peaks: int = 96,
    above_precursor_da: float = 2.5,
    rerank_w: float = 0.0,
    amp_dtype: object | None = None,
    stage_gpu: bool = False,
) -> dict[str, list[dict]]:
    import torch

    from casmi.models.inverse.bag.spectra import MAX_SCANS

    models = list(bag_models) if isinstance(bag_models, (list, tuple)) else ([bag_models] if bag_models is not None else [])
    if not models or not c1_hits_by_q:
        for hits in c1_hits_by_q.values():
            for h in hits:
                h.setdefault("bitp_cos", 0.0)
                h.setdefault("bitq_pearson", 0.0)
        return c1_hits_by_q

    raw_adducts = adduct_names if adduct_names is not None else getattr(query_spectra, "names", None)
    if raw_adducts is None or len(raw_adducts) == 0:
        raise ValueError("adduct_names must be a non-empty sequence matching the BagModel adduct vocab")
    eff_adducts = list(raw_adducts)
    eff_ref_chunk = max(1, int(ref_chunk_size))

    eligible_mids = {
        mid
        for mid, m_val in query_mass_by_mid.items()
        if mid in query_scans_by_mid and math.isfinite(float(m_val)) and float(m_val) > 0.0
    }
    bag_list, pairs, uniq_ri = _collect_c1_neural_ref_plan(
        c1_lib,
        c1_hits_by_q,
        eligible_mids=eligible_mids,
        max_hits=max_hits,
        min_classical_sim=min_classical_sim,
        max_scans=MAX_SCANS,
    )
    if not pairs or not bag_list:
        return c1_hits_by_q

    q_mids_need = sorted({mid for mid, _, _ in pairs})
    q_scans = np.stack([query_scans_by_mid[m] for m in q_mids_need], axis=0)
    q_mass = np.array([float(query_mass_by_mid[m]) for m in q_mids_need], dtype=np.float64)
    mid_to_qi = {m: i for i, m in enumerate(q_mids_need)}

    shared_peaks = getattr(c1_lib, "_peaks_cache", None)
    peaks = peaks_cache if peaks_cache is not None else (shared_peaks if shared_peaks is not None else {})
    c1_lib.load_peaks(set(uniq_ri), peaks)
    ref_spectra, ref_scans, ref_mass, valid_bag_idx, bag_to_valid = _build_ref_bag_tensors(
        c1_lib,
        bag_list,
        uniq_ri,
        peaks,
        eff_adducts,
        max_peaks=max_peaks,
        above_precursor_da=above_precursor_da,
        max_scans=MAX_SCANS,
    )
    if len(valid_bag_idx) == 0:
        return c1_hits_by_q

    pairs_by_valid_bag: dict[int, list[tuple[str, int]]] = {}
    for mid, idx_h, b_idx in pairs:
        vb = bag_to_valid.get(b_idx)
        if vb is not None:
            pairs_by_valid_bag.setdefault(vb, []).append((mid, idx_h))

    dev = torch.device(device) if not isinstance(device, torch.device) else device
    sum_bp: dict[tuple[str, int], float] = {}
    sum_bq: dict[tuple[str, int], float] = {}
    cnt_pair: dict[tuple[str, int], int] = {}

    for model in models:
        moved = False
        if stage_gpu and dev.type == "cuda" and hasattr(model, "to"):
            model.to(dev)
            moved = True
        try:
            q_bits, q_bitq = encode_bag_units_bits(
                model,
                query_spectra,
                q_scans,
                q_mass,
                dev,
                batch_size=batch_size,
                amp_dtype=amp_dtype,
            )
            if q_bits.shape[1] == 0:
                del q_bits, q_bitq
                continue
            q_p_norm, q_p_ok = _sigmoid_l2_norm_rows(q_bits)
            q_q_norm, q_q_ok = _pearson_l2_norm_rows(q_bitq)
            del q_bits, q_bitq
            q_dim = q_p_norm.shape[1]

            for ch_start in range(0, len(valid_bag_idx), eff_ref_chunk):
                ch_end = min(ch_start + eff_ref_chunk, len(valid_bag_idx))
                ch_bags = valid_bag_idx[ch_start:ch_end]
                r_bits, r_bitq = encode_bag_units_bits(
                    model,
                    ref_spectra,
                    ref_scans[ch_bags],
                    ref_mass[ch_bags],
                    dev,
                    batch_size=batch_size,
                    amp_dtype=amp_dtype,
                )
                if r_bits.shape[0] != len(ch_bags) or r_bits.shape[1] != q_dim:
                    del r_bits, r_bitq
                    continue
                r_p_norm, r_p_ok = _sigmoid_l2_norm_rows(r_bits)
                r_q_norm, r_q_ok = _pearson_l2_norm_rows(r_bitq)
                del r_bits, r_bitq

                for local_j in range(len(ch_bags)):
                    vb = ch_start + local_j
                    vb_pairs = pairs_by_valid_bag.get(vb)
                    if not vb_pairs:
                        continue
                    for mid, idx_h in vb_pairs:
                        qi = mid_to_qi.get(mid)
                        if qi is None:
                            continue
                        bp_val = 0.0
                        bq_val = 0.0
                        has_any = False
                        if q_p_ok[qi] and r_p_ok[local_j]:
                            v_dot = float(np.dot(q_p_norm[qi], r_p_norm[local_j]))
                            bp_val = float(np.clip(v_dot, -1.0, 1.0)) if np.isfinite(v_dot) else 0.0
                            has_any = True
                        if q_q_ok[qi] and r_q_ok[local_j]:
                            v_dot_q = float(np.dot(q_q_norm[qi], r_q_norm[local_j]))
                            bq_val = float(np.clip(v_dot_q, -1.0, 1.0)) if np.isfinite(v_dot_q) else 0.0
                            has_any = True
                        if has_any:
                            pk = (mid, idx_h)
                            sum_bp[pk] = sum_bp.get(pk, 0.0) + bp_val
                            sum_bq[pk] = sum_bq.get(pk, 0.0) + bq_val
                            cnt_pair[pk] = cnt_pair.get(pk, 0) + 1
                del r_p_norm, r_p_ok, r_q_norm, r_q_ok
            del q_p_norm, q_p_ok, q_q_norm, q_q_ok
        finally:
            if moved and hasattr(model, "to"):
                model.to(torch.device("cpu"))
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    return _apply_c1_neural_results(c1_hits_by_q, sum_bp, sum_bq, cnt_pair, rerank_w=rerank_w)


def _feature_map(hit: dict, *, is_v3: bool | None = None) -> dict[str, float]:
    s1 = float(np.clip(float(hit["s1"]), 0.0, 1.0))
    s1_mean = float(np.clip(float(hit.get("s1_mean", s1)), 0.0, 1.0))
    sn = float(np.clip(float(hit["s_noprec"]), 0.0, 1.0))
    sn_mean = float(np.clip(float(hit.get("s_noprec_mean", sn)), 0.0, 1.0))
    mc = float(np.clip(float(hit.get("modcos_nl", 0.0)), 0.0, 1.0))
    mc_mean = float(np.clip(float(hit.get("modcos_nl_mean", mc)), 0.0, 1.0))
    best_frag = max(sn, mc)
    frac50 = float(np.clip(float(hit.get("frac_scans_ge50", 1.0 if best_frag >= 0.50 else 0.0)), 0.0, 1.0))
    n_frag = max(0, int(hit.get("n_matched_frag", hit.get("n_frag", 0))))
    log_nf = float(np.log1p(n_frag))
    raw_ppm = float(hit["pmz_err_ppm"])
    ppm = min(max(raw_ppm, 0.0), 50.0) if np.isfinite(raw_ppm) else 50.0
    ppm_excess = (min(max(ppm - 5.0, 0.0), 45.0) / 10.0) ** 1.5
    n_ge70 = max(0, int(hit["n_ge70"]))
    use_v3 = ("rank_score" in hit) if is_v3 is None else bool(is_v3)
    self_ge70 = (best_frag >= 0.70) if use_v3 else (s1 >= 0.70)
    n_comp = max(0, n_ge70 - (1 if self_ge70 else 0))
    margin = float(hit["margin"])
    sn_margin = float(hit.get("s_noprec_margin", margin))
    gap = max(0.0, float(hit.get("gap_to_best", max(0.0, -margin))))
    raw_bitp = hit.get("bitp_cos", 0.0)
    bitp_f = float(raw_bitp) if raw_bitp is not None else 0.0
    bitp = float(np.clip(bitp_f, -1.0, 1.0)) if np.isfinite(bitp_f) else 0.0
    raw_bitq = hit.get("bitq_pearson", 0.0)
    bitq_f = float(raw_bitq) if raw_bitq is not None else 0.0
    bitq = float(np.clip(bitq_f, -1.0, 1.0)) if np.isfinite(bitq_f) else 0.0
    raw_lc = hit.get("s_logcos", mc)
    lc_f = float(raw_lc) if raw_lc is not None else mc
    lc = float(np.clip(lc_f, 0.0, 1.0)) if np.isfinite(lc_f) else mc
    raw_lcm = hit.get("s_logcos_mean", lc)
    lcm_f = float(raw_lcm) if raw_lcm is not None else lc
    lcm = float(np.clip(lcm_f, 0.0, 1.0)) if np.isfinite(lcm_f) else lc
    raw_me = hit.get("min_expl_int", sn)
    me_f = float(raw_me) if raw_me is not None else sn
    me = float(np.clip(me_f, 0.0, 1.0)) if np.isfinite(me_f) else sn
    raw_mu = hit.get("max_unm_int", 1.0 - sn)
    mu_f = float(raw_mu) if raw_mu is not None else (1.0 - sn)
    mu = float(np.clip(mu_f, 0.0, 1.0)) if np.isfinite(mu_f) else (1.0 - sn)
    return {
        "s1": s1,
        "s1_mean": s1_mean,
        "s1_logodds": float(np.log((s1 + 0.02) / (1.02 - s1))),
        "margin": margin,
        "s_noprec": sn,
        "s_noprec_mean": sn_mean,
        "s_noprec_margin": sn_margin,
        "s_noprec_logodds": float(np.log((sn + 0.02) / (1.02 - sn))),
        "modcos_nl": mc,
        "modcos_nl_mean": mc_mean,
        "modcos_nl_logodds": float(np.log((mc + 0.02) / (1.02 - mc))),
        "s_logcos": lc,
        "s_logcos_mean": lcm,
        "min_expl_int": me,
        "max_unm_int": mu,
        "frac_scans_ge50": frac50,
        "log1p_n_frag": log_nf,
        "same_adduct": float(hit["same_adduct"]),
        "pmz_err_ppm_scaled": float(ppm / 10.0),
        "pmz_err_ppm_excess": float(ppm_excess),
        "log1p_pmz_err_ppm": float(np.log1p(ppm)),
        "log1p_n_ge70": float(np.log1p(n_ge70)),
        "log1p_n_comp_ge70": float(np.log1p(n_comp)),
        "gap_to_best": gap,
        "best_sim_hinge80": max(0.0, best_frag - 0.80),
        "best_sim_hinge90": max(0.0, best_frag - 0.90),
        "best_sim_x_lognf": best_frag * log_nf,
        "sn_hinge70": max(0.0, sn - 0.70),
        "sn_hinge85": max(0.0, sn - 0.85),
        "mc_hinge70": max(0.0, mc - 0.70),
        "mc_hinge85": max(0.0, mc - 0.85),
        "gap_near_tie": max(0.0, 0.05 - gap),
        "bitp_cos": bitp,
        "bitq_pearson": bitq,
        "bitp_cos_hinge85": max(0.0, bitp - 0.85),
    }


def hit_features(
    hit: dict,
    feature_names: tuple[str, ...] = FEATURE_NAMES,
    *,
    is_v3: bool | None = None,
) -> np.ndarray:
    fm = _feature_map(hit, is_v3=is_v3)
    return np.array([fm[name] for name in feature_names], dtype=np.float64)


@dataclass(frozen=True)
class C1Gate:
    feature_names: tuple[str, ...]
    mean: tuple[float, ...]
    spread: tuple[float, ...]
    weight: tuple[float, ...]
    bias: float
    fold_generation: str = "s2"
    held_fold: int = 0
    min_s1: float = 0.45
    neural_temp: float = 1.0
    prior_odds_scale: float = 1.0
    max_lib_prob: float = 0.98
    absent_floor: float = 0.15
    schema_version: str = C1_GATE_SCHEMA_V1
    rank_aware: bool = False
    cal_scale: float = 1.0
    cal_bias: float = 0.0
    mlp_w1: tuple[tuple[float, ...], ...] = ()
    mlp_b1: tuple[float, ...] = ()
    mlp_w2: tuple[float, ...] = ()
    neural_rerank_w: float = 0.0
    iso_w_pos: float = 0.0
    iso_w_neg: float = 0.0
    iso_w_hit_gap: float = 0.0
    neural_min_bitp: float = 0.85
    same_ce_mean: tuple[float, ...] = ()
    same_ce_spread: tuple[float, ...] = ()
    same_ce_weight: tuple[float, ...] = ()
    same_ce_bias: float = 0.0
    same_ce_scale: float = 0.0
    same_ce_min_cos: float = 0.80

    @property
    def is_v3(self) -> bool:
        return self.schema_version in (C1_GATE_SCHEMA_V3, C1_GATE_SCHEMA_V4, C1_GATE_SCHEMA_V5) or self.rank_aware

    @property
    def is_v4(self) -> bool:
        return self.schema_version in (C1_GATE_SCHEMA_V4, C1_GATE_SCHEMA_V5) or self.needs_neural_c1

    @property
    def is_v5(self) -> bool:
        return self.schema_version == C1_GATE_SCHEMA_V5 or any(
            name in SPECTRAL_V5_FEATURE_NAMES for name in self.feature_names
        )

    @property
    def needs_neural_c1(self) -> bool:
        return any(name in NEURAL_FEATURE_NAMES for name in self.feature_names)

    @property
    def uses_iso_struct(self) -> bool:
        return self.iso_w_pos != 0.0 or self.iso_w_neg != 0.0 or self.iso_w_hit_gap != 0.0

    @property
    def uses_same_ce_physics(self) -> bool:
        return (
            self.same_ce_scale != 0.0
            and len(self.same_ce_weight) == len(SAME_CE_FEATURE_NAMES)
            and len(self.same_ce_mean) == len(SAME_CE_FEATURE_NAMES)
            and len(self.same_ce_spread) == len(SAME_CE_FEATURE_NAMES)
        )

    def feature_vector(self, hit: dict) -> np.ndarray:
        return hit_features(hit, self.feature_names, is_v3=self.is_v3)

    def raw_logit_from_vec(self, x: np.ndarray) -> float:
        mean = np.asarray(self.mean, dtype=np.float64)
        spread = np.maximum(np.asarray(self.spread, dtype=np.float64), 1e-12)
        w = np.asarray(self.weight, dtype=np.float64)
        xv = np.where(np.isfinite(x), x, mean)
        z = (xv - mean) / spread
        logit = float(z @ w + self.bias)
        if self.mlp_w1 and self.mlp_b1 and self.mlp_w2:
            w1 = np.asarray(self.mlp_w1, dtype=np.float64)
            b1 = np.asarray(self.mlp_b1, dtype=np.float64)
            w2 = np.asarray(self.mlp_w2, dtype=np.float64)
            logit += float(np.tanh(w1 @ z + b1) @ w2)
        return logit

    def raw_logit(self, hit: dict) -> float:
        return self.raw_logit_from_vec(self.feature_vector(hit))

    def predict_prob(self, hit: dict) -> float:
        if self.is_v3:
            gate_sim = max(
                float(hit["s1"]),
                float(hit.get("s_noprec", 0.0)),
                float(hit.get("modcos_nl", 0.0)),
            )
            if gate_sim < self.min_s1:
                return 0.0
        elif float(hit["s1"]) < self.min_s1:
            return 0.0
        logit = self.cal_scale * self.raw_logit(hit) + self.cal_bias
        if self.uses_iso_struct and float(hit.get("has_iso_struct", 0.0) or 0.0) >= 0.5:
            im = float(hit.get("iso_margin", 0.0) or 0.0)
            if np.isfinite(im):
                if im >= 0.0 and self.iso_w_pos != 0.0:
                    logit += self.iso_w_pos * min(im, 3.0)
                elif im < 0.0 and self.iso_w_neg != 0.0:
                    logit += self.iso_w_neg * max(im, -3.0)
            ihg = float(hit.get("iso_hit_gap", 0.0) or 0.0)
            if np.isfinite(ihg) and ihg < 0.0 and self.iso_w_hit_gap != 0.0:
                logit += self.iso_w_hit_gap * max(ihg, -4.0)
        if self.uses_same_ce_physics and float(hit.get("same_ce_match", 0.0) or 0.0) >= 0.5:
            sc_bf_raw = hit.get("same_ce_best_f")
            sc_bf = (
                float(sc_bf_raw)
                if sc_bf_raw is not None
                else max(
                    float(hit.get("same_ce_cos", 0.0) or 0.0),
                    float(hit.get("s_noprec", 0.0) or 0.0),
                    float(hit.get("modcos_nl", 0.0) or 0.0),
                )
            )
            if math.isfinite(sc_bf) and sc_bf >= float(self.same_ce_min_cos):
                sc_vec = same_ce_feature_vector(hit)
                sc_m = np.asarray(self.same_ce_mean, dtype=np.float64)
                sc_s = np.maximum(np.asarray(self.same_ce_spread, dtype=np.float64), 1e-12)
                sc_w = np.asarray(self.same_ce_weight, dtype=np.float64)
                sc_xv = np.where(np.isfinite(sc_vec), sc_vec, sc_m)
                sc_llr = float(((sc_xv - sc_m) / sc_s) @ sc_w + self.same_ce_bias)
                if np.isfinite(sc_llr):
                    logit += self.same_ce_scale * float(np.clip(sc_llr, -4.0, 2.0))
        if self.prior_odds_scale != 1.0:
            logit += float(np.log(max(self.prior_odds_scale, 1e-6)))
        p = float(1.0 / (1.0 + np.exp(-np.clip(logit, -30.0, 30.0))))
        if not np.isfinite(p):
            return 0.0
        return float(min(p, self.max_lib_prob))

    def to_dict(self) -> dict:
        d = {
            "feature_names": list(self.feature_names),
            "mean": list(self.mean),
            "spread": list(self.spread),
            "weight": list(self.weight),
            "bias": float(self.bias),
            "fold_generation": self.fold_generation,
            "held_fold": int(self.held_fold),
            "min_s1": float(self.min_s1),
            "neural_temp": float(self.neural_temp),
            "prior_odds_scale": float(self.prior_odds_scale),
            "max_lib_prob": float(self.max_lib_prob),
            "absent_floor": float(self.absent_floor),
        }
        if (
            self.is_v3
            or self.is_v4
            or self.is_v5
            or self.cal_scale != 1.0
            or self.cal_bias != 0.0
            or self.mlp_w1
            or self.neural_rerank_w != 0.0
            or self.uses_iso_struct
            or self.uses_same_ce_physics
        ):
            d["schema_version"] = self.schema_version
            d["rank_aware"] = bool(self.rank_aware)
            d["cal_scale"] = float(self.cal_scale)
            d["cal_bias"] = float(self.cal_bias)
            if self.mlp_w1 and self.mlp_b1 and self.mlp_w2:
                d["mlp_w1"] = [list(row) for row in self.mlp_w1]
                d["mlp_b1"] = list(self.mlp_b1)
                d["mlp_w2"] = list(self.mlp_w2)
            if self.is_v4 or self.neural_rerank_w != 0.0:
                d["neural_rerank_w"] = float(self.neural_rerank_w)
            if self.is_v5 or self.uses_iso_struct:
                d["iso_w_pos"] = float(self.iso_w_pos)
                d["iso_w_neg"] = float(self.iso_w_neg)
                d["iso_w_hit_gap"] = float(self.iso_w_hit_gap)
                d["neural_min_bitp"] = float(self.neural_min_bitp)
            if self.uses_same_ce_physics:
                d["same_ce_mean"] = list(self.same_ce_mean)
                d["same_ce_spread"] = list(self.same_ce_spread)
                d["same_ce_weight"] = list(self.same_ce_weight)
                d["same_ce_bias"] = float(self.same_ce_bias)
                d["same_ce_scale"] = float(self.same_ce_scale)
                d["same_ce_min_cos"] = float(self.same_ce_min_cos)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> C1Gate:
        mlp_w1 = tuple(tuple(float(v) for v in row) for row in d.get("mlp_w1", ()))
        mlp_b1 = tuple(float(v) for v in d.get("mlp_b1", ()))
        mlp_w2 = tuple(float(v) for v in d.get("mlp_w2", ()))
        schema_version = str(d.get("schema_version", C1_GATE_SCHEMA_V1))
        rank_aware = bool(d.get("rank_aware", schema_version in (C1_GATE_SCHEMA_V3, C1_GATE_SCHEMA_V4, C1_GATE_SCHEMA_V5)))
        return cls(
            feature_names=tuple(d["feature_names"]),
            mean=tuple(float(v) for v in d["mean"]),
            spread=tuple(float(v) for v in d["spread"]),
            weight=tuple(float(v) for v in d["weight"]),
            bias=float(d["bias"]),
            fold_generation=str(d.get("fold_generation", "s2")),
            held_fold=int(d.get("held_fold", 0)),
            min_s1=float(d.get("min_s1", 0.45)),
            neural_temp=float(d.get("neural_temp", 1.0)),
            prior_odds_scale=float(d.get("prior_odds_scale", 1.0)),
            max_lib_prob=float(d.get("max_lib_prob", 0.98)),
            absent_floor=float(d.get("absent_floor", 0.15)),
            schema_version=schema_version,
            rank_aware=rank_aware,
            cal_scale=float(d.get("cal_scale", 1.0)),
            cal_bias=float(d.get("cal_bias", 0.0)),
            mlp_w1=mlp_w1,
            mlp_b1=mlp_b1,
            mlp_w2=mlp_w2,
            neural_rerank_w=float(d.get("neural_rerank_w", 0.0)),
            iso_w_pos=float(d.get("iso_w_pos", 0.0)),
            iso_w_neg=float(d.get("iso_w_neg", 0.0)),
            iso_w_hit_gap=float(d.get("iso_w_hit_gap", 0.0)),
            neural_min_bitp=float(d.get("neural_min_bitp", 0.85)),
            same_ce_mean=tuple(float(v) for v in d.get("same_ce_mean", ())),
            same_ce_spread=tuple(float(v) for v in d.get("same_ce_spread", ())),
            same_ce_weight=tuple(float(v) for v in d.get("same_ce_weight", ())),
            same_ce_bias=float(d.get("same_ce_bias", 0.0)),
            same_ce_scale=float(d.get("same_ce_scale", 0.0)),
            same_ce_min_cos=float(d.get("same_ce_min_cos", 0.80)),
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2) + "\n")

    @classmethod
    def load(cls, path: Path) -> C1Gate:
        return cls.from_dict(json.loads(path.read_text()))


def fit_same_ce_physics_llr(
    train_path: Path,
    *,
    excluded_keys: set[str] | None = None,
    own_map: Mapping[str, str] | None = None,
    tol: float = TOL_V2,
    tol_ppm: float = TOL_PPM_V2,
    min_cos: float = 0.80,
    max_pos: int = 2000,
    max_neg: int = 2000,
    l2: float = 1.0,
    seed: int = 42,
) -> tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...], float, dict]:
    ex_keys = excluded_keys or set()
    df = (
        pl.scan_parquet(train_path)
        .with_row_index("_row_id")
        .select(
            [
                "_row_id",
                "inchikey14",
                "molecular_formula",
                "instrument_type",
                "adduct",
                "precursor_mz",
                "collision_energy_ev",
            ]
        )
        .filter(
            pl.col("inchikey14").is_not_null()
            & pl.col("molecular_formula").is_not_null()
            & pl.col("instrument_type").is_not_null()
            & pl.col("adduct").is_not_null()
            & pl.col("precursor_mz").is_not_null()
            & pl.col("precursor_mz").cast(pl.Float64, strict=False).is_finite()
            & pl.col("collision_energy_ev").is_not_null()
        )
        .collect()
    )
    inst_arr = _inst_dom_array(df["instrument_type"].to_list())
    ce_m, ce_s, ce_k = _parse_ce_column(df["collision_energy_ev"].to_list())
    keep_mask = (inst_arr == 1) & (ce_k > 0) & np.isfinite(ce_m) & np.isfinite(ce_s)
    keep_idx = np.flatnonzero(keep_mask)
    if len(keep_idx) < 4:
        raise ValueError("insufficient same-CE timsTOF rows to fit same-CE physics LLR")

    row_ids = df["_row_id"].cast(pl.Int64).to_numpy()
    iks = df["inchikey14"].to_list()
    forms = df["molecular_formula"].to_list()
    adds = [normalize_adduct_alias(str(a or "")) for a in df["adduct"].to_list()]
    pmzs = df["precursor_mz"].cast(pl.Float64).to_numpy()

    rng = np.random.default_rng(seed)
    by_kce: dict[tuple[str, str, int, int, int], list[int]] = {}
    by_fce: dict[tuple[str, str, int, int, int], dict[str, int]] = {}
    pmz_by_rid: dict[int, float] = {}
    for idx_i in keep_idx.tolist():
        ik = str(iks[idx_i])
        mk = own_map.get(ik, ik) if own_map is not None else ik
        if ik in ex_keys or mk in ex_keys:
            continue
        add_s = adds[idx_i]
        if not add_s or is_dimer_adduct(add_s):
            continue
        rid = int(row_ids[idx_i])
        pmz_by_rid[rid] = float(pmzs[idx_i])
        ce_bin = int(round(float(ce_m[idx_i]) / 5.0))
        sp_bin = int(round(float(ce_s[idx_i]) / 5.0))
        ck = int(ce_k[idx_i])
        by_kce.setdefault((mk, add_s, ck, ce_bin, sp_bin), []).append(rid)
        fmap = by_fce.setdefault((str(forms[idx_i]), add_s, ck, ce_bin, sp_bin), {})
        if mk not in fmap:
            fmap[mk] = rid

    pos_pairs: list[tuple[int, int]] = []
    kce_keys = sorted(by_kce.keys())
    rng.shuffle(kce_keys)
    for gkey in kce_keys:
        rlist = by_kce[gkey]
        if len(rlist) < 2:
            continue
        pos_pairs.append((rlist[0], rlist[1]))
        if len(pos_pairs) >= max_pos * 2:
            break

    neg_pairs: list[tuple[int, int]] = []
    fce_keys = sorted(by_fce.keys())
    rng.shuffle(fce_keys)
    for fkey in fce_keys:
        rlist = list(by_fce[fkey].values())
        if len(rlist) < 2:
            continue
        if len(rlist) > 12:
            rlist = [rlist[int(j)] for j in rng.choice(len(rlist), size=12, replace=False)]
        for a_i in range(len(rlist)):
            for b_i in range(a_i + 1, len(rlist)):
                ra, rb = rlist[a_i], rlist[b_i]
                if abs(pmz_by_rid[ra] - pmz_by_rid[rb]) <= 0.02:
                    neg_pairs.append((ra, rb))
            if len(neg_pairs) >= max_neg * 10:
                break
        if len(neg_pairs) >= max_neg * 10:
            break

    all_pairs = pos_pairs + neg_pairs
    pair_y = np.array([1.0] * len(pos_pairs) + [0.0] * len(neg_pairs), dtype=np.float64)
    uniq_rows = np.asarray(sorted({r for p in all_pairs for r in p}), dtype=np.int64)
    peaks_d: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    _read_parquet_rows(
        train_path,
        uniq_rows,
        uniq_rows,
        "ms2_mzs",
        "ms2_normalized_intensities",
        peaks_d,
    )
    r_to_slot: dict[int, int] = {}
    mzs_l: list[np.ndarray] = []
    its_l: list[np.ndarray] = []
    lens_l: list[int] = []
    pmz_l: list[float] = []
    inf_l: list[bool] = []
    for r in uniq_rows.tolist():
        p_v = pmz_by_rid[r]
        mz_r, in_r = peaks_d.get(r, (np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)))
        cm, ci = entropy.clean(mz_r, in_r, p_v)
        r_to_slot[r] = len(lens_l)
        mzs_l.append(cm)
        its_l.append(ci)
        lens_l.append(len(cm))
        pmz_l.append(p_v)
        inf_l.append(int(np.sum((cm < p_v - 0.5) & (cm > 0.0) & (ci > 0.0))) >= 2)
    off_a = np.concatenate([[0], np.cumsum(lens_l)]).astype(np.int64)
    mz_a = np.concatenate(mzs_l) if mzs_l else np.zeros(0, dtype=np.float32)
    it_a = np.concatenate(its_l) if its_l else np.zeros(0, dtype=np.float32)
    pmz_a = np.asarray(pmz_l, dtype=np.float64)
    inf_a = np.asarray(inf_l, dtype=np.bool_)
    qs_a = np.array([r_to_slot[a] for a, _ in all_pairs], dtype=np.int64)
    rs_a = np.array([r_to_slot[b] for _, b in all_pairs], dtype=np.int64)

    _, sn, nfd, mc, _, lc, _, mu, wlr, nu5 = entropy.score_pairs_v4(
        qs_a,
        rs_a,
        mz_a,
        it_a,
        off_a,
        pmz_a,
        tol,
        tol_ppm,
    )
    ok = inf_a[qs_a] & inf_a[rs_a] & (np.maximum(sn, mc) >= float(min_cos)) & (nfd >= 2)
    pos_idx = np.flatnonzero(ok & (pair_y > 0.5))
    neg_idx = np.flatnonzero(ok & (pair_y < 0.5))
    if len(pos_idx) == 0 or len(neg_idx) == 0:
        raise ValueError(
            f"insufficient qualifying same-CE pairs at min_cos={min_cos}: n_pos={len(pos_idx)}, n_neg={len(neg_idx)}"
        )
    if len(pos_idx) > max_pos:
        pos_idx = rng.choice(pos_idx, size=max_pos, replace=False)
    if len(neg_idx) > max_neg:
        neg_idx = rng.choice(neg_idx, size=max_neg, replace=False)
    sel = np.concatenate([pos_idx, neg_idx])
    x = np.column_stack(
        [
            sn[sel],
            lc[sel],
            mu[sel],
            wlr[sel],
            np.log1p(np.maximum(nu5[sel].astype(np.float64), 0.0)),
        ]
    )
    y = pair_y[sel]
    mean = x.mean(axis=0)
    spread = np.maximum(x.std(axis=0), 1e-6)
    z = (x - mean) / spread
    w_pos = 0.5 / max(float(y.sum()), 1.0)
    w_neg = 0.5 / max(float((1.0 - y).sum()), 1.0)
    sw = np.where(y > 0.5, w_pos, w_neg) * len(y)

    def _lg(params: np.ndarray) -> tuple[float, np.ndarray]:
        w_v, b_v = params[:-1], params[-1]
        logits = np.clip(z @ w_v + b_v, -30.0, 30.0)
        probs = 1.0 / (1.0 + np.exp(-logits))
        nll = float(np.sum(sw * (np.logaddexp(0.0, logits) - y * logits)) / len(y))
        reg = 0.5 * float(l2) * float(np.sum(w_v * w_v)) / len(y)
        diff = sw * (probs - y) / len(y)
        gw = z.T @ diff + float(l2) * w_v / len(y)
        gb = float(np.sum(diff))
        return nll + reg, np.append(gw, gb)

    bounds = [(0.0, None), (0.0, None), (None, 0.0), (None, 0.0), (None, 0.0), (None, None)]
    res = minimize(_lg, np.zeros(len(SAME_CE_FEATURE_NAMES) + 1, dtype=np.float64), jac=True, method="L-BFGS-B", bounds=bounds)
    w_f = tuple(float(v) for v in res.x[:-1])
    b_f = float(res.x[-1])
    mean_t = tuple(float(v) for v in mean)
    spread_t = tuple(float(v) for v in spread)
    fit_llr = z @ np.asarray(w_f, dtype=np.float64) + b_f
    diag = {
        "n_pos": int(len(pos_idx)),
        "n_neg": int(len(neg_idx)),
        "min_cos": float(min_cos),
        "weights": dict(zip(SAME_CE_FEATURE_NAMES, [round(v, 4) for v in w_f], strict=True)),
        "bias": round(b_f, 4),
        "tp_llr_med": round(float(np.median(fit_llr[y > 0.5])), 3),
        "fp_llr_med": round(float(np.median(fit_llr[y < 0.5])), 3),
    }
    return mean_t, spread_t, w_f, b_f, diag


def _fit_platt_calibration(logits: np.ndarray, y: np.ndarray, sw: np.ndarray) -> tuple[float, float]:
    lg = np.asarray(logits, dtype=np.float64)
    yv = np.asarray(y, dtype=np.float64)
    wv = np.asarray(sw, dtype=np.float64)
    wv = wv / max(float(wv.sum()), 1e-12) * len(yv)

    def loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        a, b = params[0], params[1]
        z = np.clip(a * lg + b, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        nll = float(np.sum(wv * (np.logaddexp(0.0, z) - yv * z)) / len(yv))
        reg = 1e-4 * ((a - 1.0) ** 2 + b * b)
        diff = wv * (p - yv) / len(yv)
        ga = float(np.sum(diff * lg)) + 2e-4 * (a - 1.0)
        gb = float(np.sum(diff)) + 2e-4 * b
        return nll + reg, np.array([ga, gb], dtype=np.float64)

    res = minimize(
        loss_and_grad,
        np.array([1.0, 0.0], dtype=np.float64),
        jac=True,
        method="L-BFGS-B",
        bounds=[(0.1, 10.0), (-5.0, 5.0)],
    )
    return float(res.x[0]), float(res.x[1])


def _fit_base_params(
    z: np.ndarray,
    y: np.ndarray,
    sw: np.ndarray,
    feature_names: tuple[str, ...],
    *,
    l2: float,
    nonneg_features: tuple[str, ...],
    nonpos_features: tuple[str, ...],
    hidden_dim: int,
    seed: int,
) -> tuple[np.ndarray, float, tuple[tuple[float, ...], ...], tuple[float, ...], tuple[float, ...]]:
    n, d = z.shape
    nonneg_set = set(nonneg_features)
    nonpos_set = set(nonpos_features)
    lin_bounds: list[tuple[float | None, float | None]] = []
    for name in feature_names:
        if name in nonneg_set:
            lin_bounds.append((0.0, None))
        elif name in nonpos_set:
            lin_bounds.append((None, 0.0))
        else:
            lin_bounds.append((None, None))
    lin_bounds.append((None, None))

    pos_rate = float(np.clip(np.sum(sw * y) / max(float(sw.sum()), 1e-12), 1e-4, 1.0 - 1e-4))
    init_b = float(np.log(pos_rate / (1.0 - pos_rate)))

    def lin_loss_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        w = params[:d]
        b = params[d]
        logits = np.clip(z @ w + b, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-logits))
        nll = float(np.sum(sw * (np.logaddexp(0.0, logits) - y * logits)) / n)
        reg = float(0.5 * l2 * np.sum(w * w) / n)
        diff = sw * (p - y) / n
        gw = z.T @ diff + (l2 / n) * w
        gb = float(diff.sum())
        return nll + reg, np.concatenate([gw, [gb]])

    x0 = np.zeros(d + 1, dtype=np.float64)
    x0[d] = init_b
    res_lin = minimize(lin_loss_grad, x0, jac=True, method="L-BFGS-B", bounds=lin_bounds)
    w_lin = res_lin.x[:d].copy()
    b_lin = float(res_lin.x[d])

    if hidden_dim <= 0:
        return w_lin, b_lin, (), (), ()

    h = int(hidden_dim)
    constrained_mask = np.array([name in nonneg_set or name in nonpos_set for name in feature_names], dtype=np.bool_)
    col_mask = (~constrained_mask).astype(np.float64)
    if int(col_mask.sum()) <= 1:
        raise ValueError(f"hidden_dim={h} requires at least 2 unconstrained features, got {int(col_mask.sum())}")
    rng = np.random.default_rng(seed)
    best_res = None
    n_w1 = h * d
    bounds_mlp = list(lin_bounds) + [(None, None)] * (n_w1 + h + h)

    def mlp_loss_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        w = params[:d]
        b = params[d]
        w1 = params[d + 1 : d + 1 + n_w1].reshape(h, d) * col_mask[None, :]
        b1 = params[d + 1 + n_w1 : d + 1 + n_w1 + h]
        w2 = params[d + 1 + n_w1 + h :]
        pre = z @ w1.T + b1[None, :]
        act = np.tanh(pre)
        logits = np.clip(z @ w + b + act @ w2, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-logits))
        nll = float(np.sum(sw * (np.logaddexp(0.0, logits) - y * logits)) / n)
        reg = float(0.5 * l2 * (np.sum(w * w) + np.sum(w1 * w1) + np.sum(w2 * w2)) / n)
        diff = sw * (p - y) / n
        gw = z.T @ diff + (l2 / n) * w
        gb = float(diff.sum())
        gw2 = act.T @ diff + (l2 / n) * w2
        d_pre = (diff[:, None] * w2[None, :]) * (1.0 - act * act)
        gw1 = (d_pre.T @ z) * col_mask[None, :] + (l2 / n) * w1
        gb1 = d_pre.sum(axis=0)
        return nll + reg, np.concatenate([gw, [gb], gw1.reshape(-1), gb1, gw2])

    for _ in range(3):
        p0 = np.zeros(d + 1 + n_w1 + h + h, dtype=np.float64)
        p0[:d] = w_lin
        p0[d] = b_lin
        w1_init = rng.normal(0.0, 0.25 / np.sqrt(max(d, 1)), size=(h, d)) * col_mask[None, :]
        b1_init = rng.normal(0.0, 0.1, size=h)
        w2_init = rng.normal(0.0, 0.1 / np.sqrt(max(h, 1)), size=h)
        p0[d + 1 : d + 1 + n_w1] = w1_init.reshape(-1)
        p0[d + 1 + n_w1 : d + 1 + n_w1 + h] = b1_init
        p0[d + 1 + n_w1 + h :] = w2_init
        r = minimize(mlp_loss_grad, p0, jac=True, method="L-BFGS-B", bounds=bounds_mlp, options={"maxiter": 400})
        if best_res is None or r.fun < best_res.fun:
            best_res = r

    px = best_res.x
    w_f = px[:d]
    b_f = float(px[d])
    w1_f = px[d + 1 : d + 1 + n_w1].reshape(h, d) * col_mask[None, :]
    b1_f = px[d + 1 + n_w1 : d + 1 + n_w1 + h]
    w2_f = px[d + 1 + n_w1 + h :]
    return (
        w_f,
        b_f,
        tuple(tuple(float(v) for v in row) for row in w1_f.tolist()),
        tuple(float(v) for v in b1_f.tolist()),
        tuple(float(v) for v in w2_f.tolist()),
    )


def fit_c1_gate(
    x: np.ndarray,
    y: np.ndarray,
    *,
    sample_weights: np.ndarray | None = None,
    l2: float = 1.0,
    held_fold: int = 0,
    fold_generation: str = "s2",
    min_s1: float = 0.45,
    feature_names: tuple[str, ...] = FEATURE_NAMES,
    schema_version: str = C1_GATE_SCHEMA_V1,
    rank_aware: bool = False,
    nonneg_features: tuple[str, ...] = ("same_adduct",),
    nonpos_features: tuple[str, ...] = (),
    hidden_dim: int = 0,
    calibrate: bool = False,
    cv_groups: np.ndarray | None = None,
    seed: int = 0,
) -> C1Gate:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.shape[1] != len(feature_names):
        raise ValueError(f"x has {x.shape[1]} columns but feature_names has {len(feature_names)}")
    sw = np.ones(len(y), dtype=np.float64) if sample_weights is None else np.asarray(sample_weights, dtype=np.float64)
    sw = sw / max(float(sw.sum()), 1e-12) * len(y)
    mean = x.mean(axis=0)
    spread = np.maximum(x.std(axis=0), 1e-6)
    z = (x - mean) / spread

    w_f, b_f, mlp_w1, mlp_b1, mlp_w2 = _fit_base_params(
        z,
        y,
        sw,
        feature_names,
        l2=l2,
        nonneg_features=nonneg_features,
        nonpos_features=nonpos_features,
        hidden_dim=hidden_dim,
        seed=seed,
    )
    gate = C1Gate(
        feature_names=tuple(feature_names),
        mean=tuple(float(v) for v in mean),
        spread=tuple(float(v) for v in spread),
        weight=tuple(float(v) for v in w_f),
        bias=float(b_f),
        fold_generation=fold_generation,
        held_fold=held_fold,
        min_s1=min_s1,
        schema_version=schema_version,
        rank_aware=rank_aware,
        mlp_w1=mlp_w1,
        mlp_b1=mlp_b1,
        mlp_w2=mlp_w2,
    )

    if calibrate:
        oof_logits = np.empty(len(y), dtype=np.float64)
        uniq_g = np.unique(cv_groups) if cv_groups is not None else np.array([], dtype=np.int64)
        if len(uniq_g) >= 2:
            for g in uniq_g.tolist():
                val_m = cv_groups == g
                tr_m = ~val_m
                if tr_m.sum() < 10 or y[tr_m].sum() < 1 or (1.0 - y[tr_m]).sum() < 1:
                    oof_logits[val_m] = np.array([gate.raw_logit_from_vec(row) for row in x[val_m]], dtype=np.float64)
                    continue
                m_tr = x[tr_m].mean(axis=0)
                s_tr = np.maximum(x[tr_m].std(axis=0), 1e-6)
                z_tr = (x[tr_m] - m_tr) / s_tr
                sw_tr = sw[tr_m]
                sw_tr = sw_tr / max(float(sw_tr.sum()), 1e-12) * len(sw_tr)
                wf_g, bf_g, mw1_g, mb1_g, mw2_g = _fit_base_params(
                    z_tr,
                    y[tr_m],
                    sw_tr,
                    feature_names,
                    l2=l2,
                    nonneg_features=nonneg_features,
                    nonpos_features=nonpos_features,
                    hidden_dim=hidden_dim,
                    seed=seed,
                )
                sub_g = C1Gate(
                    feature_names=tuple(feature_names),
                    mean=tuple(float(v) for v in m_tr),
                    spread=tuple(float(v) for v in s_tr),
                    weight=tuple(float(v) for v in wf_g),
                    bias=float(bf_g),
                    mlp_w1=mw1_g,
                    mlp_b1=mb1_g,
                    mlp_w2=mw2_g,
                )
                oof_logits[val_m] = np.array([sub_g.raw_logit_from_vec(row) for row in x[val_m]], dtype=np.float64)
        else:
            oof_logits = np.array([gate.raw_logit_from_vec(row) for row in x], dtype=np.float64)
        cal_scale, cal_bias = _fit_platt_calibration(oof_logits, y, sw)
        gate = replace(gate, cal_scale=cal_scale, cal_bias=cal_bias)

    return gate


def attach_iso_struct_features(
    hits: Sequence[dict] | None,
    cat_keys: Sequence[str],
    cat_iso: np.ndarray | Sequence[float],
    cat_iso_valid: np.ndarray | Sequence[bool] | None = None,
) -> list[dict]:
    if not hits:
        return []
    iso_arr = np.asarray(cat_iso, dtype=np.float64)
    val_arr = (
        np.asarray(cat_iso_valid, dtype=np.bool_)
        if cat_iso_valid is not None and len(cat_iso_valid) == len(iso_arr)
        else np.isfinite(iso_arr)
    )
    iso_by_k: dict[str, float] = {}
    for k, iv, ok in zip(cat_keys, iso_arr.tolist(), val_arr.tolist(), strict=True):
        if k and ok and np.isfinite(iv):
            prev = iso_by_k.get(k)
            if prev is None or iv > prev:
                iso_by_k[k] = float(iv)
    if not iso_by_k:
        return [dict(h) for h in hits]
    vals_sorted = np.sort(np.fromiter(iso_by_k.values(), dtype=np.float64))[::-1]
    top_vs = vals_sorted[: min(32, len(vals_sorted))]
    iso_scale = max(float(np.std(top_vs)) if len(top_vs) >= 4 else 1.0, 1.0)
    best_iso = float(vals_sorted[0])
    has_other_iso = len(vals_sorted) > 1
    second_iso = float(vals_sorted[1]) if has_other_iso else best_iso
    hit_isos = [iso_by_k[str(h["key"])] for h in hits if str(h.get("key") or "") in iso_by_k]
    best_hit_iso = max(hit_isos) if len(hit_isos) >= 2 else None
    out: list[dict] = []
    for h in hits:
        rec = dict(h)
        k = str(h.get("key") or "")
        iv = iso_by_k.get(k)
        if iv is not None:
            if has_other_iso:
                other_iso = second_iso if abs(iv - best_iso) < 1e-12 else best_iso
                rec["iso_margin"] = float((iv - other_iso) / iso_scale)
            else:
                rec["iso_margin"] = 0.0
            rec["iso_hit_gap"] = float((iv - best_hit_iso) / iso_scale) if best_hit_iso is not None else 0.0
            rec["has_iso_struct"] = 1.0
        else:
            rec["iso_margin"] = 0.0
            rec["iso_hit_gap"] = 0.0
            rec["has_iso_struct"] = 0.0
        out.append(rec)
    return out


def fuse_bayes(
    cat_keys: list[str],
    cat_scores: np.ndarray,
    lib_hits: list[dict] | None,
    gate: C1Gate,
    *,
    max_rank: int = 25,
    cat_smiles: list[str] | None = None,
    top_lib_hits: int | None = None,
    mode: str = "mixture",
    eps_cat: float = 1.0,
    scored_in_slate: bool = False,
    c1_only_keys: set[str] | frozenset[str] | None = None,
    log_odds_weight: float = 1.5,
    log_odds_bias: float = 0.0,
    log_odds_gap_scale: float = 1.5,
    log_odds_cap: float = 12.0,
) -> list[tuple[str, str | None, float]]:
    eff_top_lib = (8 if gate.is_v3 else 3) if top_lib_hits is None else int(top_lib_hits)
    c1_only_set = c1_only_keys if c1_only_keys else None
    best_cat: dict[str, tuple[float, str | None]] = {}
    for i, (k, sc) in enumerate(zip(cat_keys, np.asarray(cat_scores, dtype=np.float64).tolist(), strict=True)):
        if not k or not np.isfinite(sc):
            continue
        smi = cat_smiles[i] if cat_smiles is not None else None
        prev = best_cat.get(k)
        if prev is None or sc > prev[0]:
            best_cat[k] = (sc, smi)

    if mode == "bayes_log_odds":
        log_s: dict[str, float] = {}
        smi_map: dict[str, str | None] = {}
        sc_max = max(v[0] for v in best_cat.values()) if best_cat else 0.0
        gs = float(log_odds_gap_scale)
        nt = max(float(gate.neural_temp), 1e-12)
        for k, (sc, smi) in best_cat.items():
            log_s[k] = -max(0.0, (sc_max - sc) * nt)
            smi_map[k] = smi
        present_boost: dict[str, float] = {}
        abs_raw: dict[str, tuple[float, str | None]] = {}
        if lib_hits and eff_top_lib > 0:
            w_lo = float(log_odds_weight)
            b_lo = float(log_odds_bias)
            cap_lo = float(log_odds_cap)
            for idx_h, h in enumerate(lib_hits[:eff_top_lib]):
                p = gate.predict_prob(h)
                if not np.isfinite(p) or p <= 0.0:
                    continue
                if not gate.is_v3 and idx_h > 0:
                    p *= 0.5
                k = str(h["key"])
                smi_h = h.get("smiles") or None
                is_cat_absent = (k not in best_cat) or (c1_only_set is not None and k in c1_only_set)
                if is_cat_absent:
                    if p >= gate.absent_floor:
                        prev_a = abs_raw.get(k)
                        if prev_a is None or p > prev_a[0]:
                            abs_raw[k] = (p, smi_h or (prev_a[1] if prev_a else None))
                else:
                    if smi_h and not smi_map.get(k):
                        smi_map[k] = smi_h
                    p_cl = min(max(p, 1e-6), 1.0 - 1e-6)
                    lo = math.log(p_cl / (1.0 - p_cl)) - b_lo
                    if lo > 0.0 and w_lo > 0.0 and cap_lo > 0.0:
                        boost = min(cap_lo, w_lo * lo)
                        if boost > present_boost.get(k, 0.0):
                            present_boost[k] = boost
        for k, boost in present_boost.items():
            gap = max(0.0, (sc_max - best_cat[k][0]) * nt)
            eff_gap = gs * math.log1p(gap / gs) if gs > 0.0 else gap
            log_s[k] = max(log_s[k], -eff_gap + boost)
        combined_lo: dict[str, tuple[float, str | None]] = {}
        p_abs_tot = min(gate.max_lib_prob, max(p for p, _ in abs_raw.values())) if abs_raw else 0.0
        rem_lo = max(0.0, 1.0 - p_abs_tot)
        if log_s:
            ks_lo = list(log_s.keys())
            vs_lo = np.array([log_s[k] for k in ks_lo], dtype=np.float64)
            vs_lo = vs_lo - float(vs_lo.max())
            ex_lo = np.exp(np.clip(vs_lo, -60.0, 0.0))
            ex_lo = ex_lo / max(float(ex_lo.sum()), 1e-12)
            for k, q in zip(ks_lo, ex_lo.tolist(), strict=True):
                combined_lo[k] = (rem_lo * q, smi_map.get(k))
        if abs_raw:
            odds_a = {k: p / max(1.0 - min(p, 1.0 - 1e-6), 1e-6) for k, (p, _) in abs_raw.items()}
            tot_a = sum(odds_a.values())
            if tot_a > 0.0:
                for k, (_, smi_a) in abs_raw.items():
                    pa = p_abs_tot * (odds_a[k] / tot_a)
                    if k in combined_lo:
                        combined_lo[k] = (combined_lo[k][0] + pa, combined_lo[k][1] or smi_a)
                    else:
                        combined_lo[k] = (pa, smi_a)
        ordered_lo = sorted(combined_lo.items(), key=lambda kv: -kv[1][0])[:max_rank]
        return [(k, smi, float(sc)) for k, (sc, smi) in ordered_lo]

    q_probs: dict[str, float] = {}
    if best_cat:
        ks = list(best_cat.keys())
        vals = np.array([best_cat[k][0] for k in ks], dtype=np.float64) * gate.neural_temp
        vals = vals - float(vals.max())
        ex = np.exp(np.clip(vals, -60.0, 0.0))
        ex = ex / max(float(ex.sum()), 1e-12)
        for k, p in zip(ks, ex.tolist(), strict=True):
            q_probs[k] = p

    u = 1.0 / max(len(q_probs), 1)
    lib_p: dict[str, tuple[float, str | None]] = {}
    if lib_hits and eff_top_lib > 0:
        raw_best: dict[str, tuple[float, str | None]] = {}
        for idx_h, h in enumerate(lib_hits[:eff_top_lib]):
            p = gate.predict_prob(h)
            if p <= 0.0:
                continue
            if not gate.is_v3 and idx_h > 0:
                p *= 0.5
            k = str(h["key"])
            is_cat_absent = (k not in best_cat) or (c1_only_set is not None and k in c1_only_set)
            if is_cat_absent and p < gate.absent_floor:
                continue
            if mode == "bayes_odds" and k in q_probs and not is_cat_absent:
                p *= (q_probs[k] + eps_cat * u) / (q_probs[k] + u)
            prev_l = raw_best.get(k)
            smi_h = h.get("smiles") or None
            if prev_l is None or p > prev_l[0]:
                raw_best[k] = (p, smi_h or (prev_l[1] if prev_l else None))
        if raw_best:
            max_p = max(p for p, _ in raw_best.values())
            p_bag = min(gate.max_lib_prob, max_p)
            odds = {k: p / max(1.0 - min(p, 1.0 - 1e-6), 1e-6) for k, (p, _) in raw_best.items()}
            tot_odds = sum(odds.values())
            if tot_odds > 0.0:
                for k, (_, smi) in raw_best.items():
                    lib_p[k] = (p_bag * (odds[k] / tot_odds), smi)

    p_lib_tot = sum(p for p, _ in lib_p.values())
    rem = max(0.0, 1.0 - p_lib_tot)

    combined: dict[str, tuple[float, str | None]] = {}
    for k, q in q_probs.items():
        smi = best_cat[k][1]
        if k in lib_p:
            pl_k, smi_l = lib_p[k]
            if not smi and smi_l:
                smi = smi_l
            score = pl_k * max(q, 1e-3) + rem * q if mode == "bayes_product" else pl_k + rem * q
        else:
            score = rem * q
        combined[k] = (score, smi)

    for k, (pl_k, smi) in lib_p.items():
        if k not in combined:
            combined[k] = (pl_k, smi)

    ordered = sorted(combined.items(), key=lambda kv: -kv[1][0])[:max_rank]
    return [(k, smi, float(sc)) for k, (sc, smi) in ordered]
