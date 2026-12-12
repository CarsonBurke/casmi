"""Stage-1 retrieval, CuratedCatalogue, WholeDBRetriever, Reflib adapter, and ppm calibration for v32-full."""

from __future__ import annotations

import logging
import math
from bisect import bisect_left, bisect_right
from collections.abc import Sequence
from copy import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

try:
    from numba import njit as _numba_njit
except Exception:  # pragma: no cover - optional fallback when numba is absent
    _numba_njit = None

from casmi.c3.analog_delta_m import BIOSYNTHETIC_OPS
from casmi.chem import parse_adduct
from casmi.physics.precursor_iso_ppm import estimate_ppm_offset, log_p_ppm_bag
from casmi.physics.sirius_formula_dp import (
    FormulaPosteriorConfig,
    SiriusDPConfig,
    score_candidate_formulas,
)
from casmi.retrieval import a1_context as a1
from casmi.retrieval.precursor_hypotheses import (
    PrecursorHypConfig,
    generate_precursor_hypotheses,
    retrieve_alt_hypothesis_rows,
    tag_declared_candidate,
)
from casmi.retrieval.spec2fp_window import (
    QuerySpec2FPEncoding,
    Spec2FPv4WindowScorer,
    stage1_window_select,
)
from casmi.v32.input import CachedMetricKeys, CleanQueryBag, elem16_to_hill

logger = logging.getLogger(__name__)

PROTON_MASS: float = 1.007276466621
ADM_SIGNED_OP_MASS_DELTAS: tuple[float, ...] = tuple(
    sorted({float(op.mass_delta) for op in BIOSYNTHETIC_OPS} | {-float(op.mass_delta) for op in BIOSYNTHETIC_OPS})
)
DEFAULT_SPEC2FP_OP_MASS_TOL_DA: float = 0.03
DEFAULT_SPEC2FP_OP_K: int = 32
DEFAULT_SPEC2FP_BRICS_K: int = 8
DEFAULT_SPEC2FP_BRICS_DM_DA: float = 260.0


def recalibrate_mass(mass: float, ppm_offset: float) -> float:
    """Adjust an observed neutral mass for systematic instrument ``ppm_offset``."""
    if not math.isfinite(mass) or not math.isfinite(ppm_offset) or ppm_offset == 0.0:
        return mass
    return mass / (1.0 + ppm_offset * 1e-6)


def pack_fp2048(smiles_list: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    """Compute Morgan-2 2048-bit fingerprints packed as ``(N, 32) uint64`` + popcount ``(N,) int32``."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    n = len(smiles_list)
    fp_u64 = np.zeros((n, 32), dtype=np.uint64)
    pop = np.zeros(n, dtype=np.int32)
    for i, smi in enumerate(smiles_list):
        if not smi:
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        arr = gen.GetFingerprintAsNumPy(mol)
        packed = np.packbits(arr, bitorder="big").view(np.uint64)
        fp_u64[i] = packed
        pop[i] = int(arr.sum())
    return fp_u64, pop


def tanimoto_sim_weighted_and_max(
    cand_fp: np.ndarray,
    cand_pop: np.ndarray,
    ref_fp: np.ndarray,
    ref_pop: np.ndarray,
    weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(weighted_mean_tanimoto, max_tanimoto)`` over ``(K, R)`` packed uint64 fingerprints."""
    k = cand_fp.shape[0]
    r = ref_fp.shape[0]
    if k == 0 or r == 0:
        return np.full(k, np.nan, dtype=np.float64), np.full(k, np.nan, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    w_sum = float(np.sum(np.maximum(w, 0.0)))
    if w_sum <= 0.0:
        return np.full(k, np.nan, dtype=np.float64), np.full(k, np.nan, dtype=np.float64)
    w_norm = np.maximum(w, 0.0) / w_sum
    inter = np.bitwise_count(cand_fp[:, None, :] & ref_fp[None, :, :]).sum(axis=2, dtype=np.int32)
    union = cand_pop[:, None] + ref_pop[None, :] - inter
    tani = np.where(union > 0, inter.astype(np.float64) / np.maximum(union, 1), 0.0)
    return (tani @ w_norm).astype(np.float64), tani.max(axis=1).astype(np.float64)


if _numba_njit is not None:

    @_numba_njit(cache=True, nogil=True)
    def _popcnt64_numba(x: np.uint64) -> np.uint64:
        x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
        x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
        x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
        return (x * np.uint64(0x0101010101010101)) >> np.uint64(56)

    @_numba_njit(cache=True, nogil=True)
    def _max_tanimoto_u64_numba(fp_slice: np.ndarray, ref_fp: np.ndarray, ref_pop: np.ndarray) -> np.ndarray:
        n = fp_slice.shape[0]
        r = ref_fp.shape[0]
        n_words = fp_slice.shape[1]
        out = np.empty(n, dtype=np.float32)
        for i in range(n):
            c_pop = np.uint64(0)
            for w in range(n_words):
                c_pop += _popcnt64_numba(fp_slice[i, w])
            best = np.float32(0.0)
            if c_pop > np.uint64(0):
                for j in range(r):
                    inter = np.uint64(0)
                    for w in range(n_words):
                        inter += _popcnt64_numba(fp_slice[i, w] & ref_fp[j, w])
                    union = c_pop + ref_pop[j] - inter
                    if union > np.uint64(0):
                        sim = np.float32(inter) / np.float32(union)
                        if sim > best:
                            best = sim
            out[i] = best
        return out

else:  # pragma: no cover
    _max_tanimoto_u64_numba = None


def max_tanimoto_u64(fp_slice: np.ndarray, ref_fp: np.ndarray, ref_pop: np.ndarray) -> np.ndarray:
    """Compute exact max Morgan-2 2048-bit Tanimoto of each row in ``fp_slice (N, 32)`` against ``ref_fp (R, 32)``."""
    n = int(fp_slice.shape[0])
    r = int(ref_fp.shape[0])
    if n == 0 or r == 0:
        return np.zeros(n, dtype=np.float32)
    ref_fp_c = np.ascontiguousarray(ref_fp, dtype=np.uint64)
    ref_pop_u64 = np.ascontiguousarray(ref_pop, dtype=np.uint64).reshape(-1)
    if _max_tanimoto_u64_numba is not None:
        return _max_tanimoto_u64_numba(fp_slice, ref_fp_c, ref_pop_u64)
    fp_arr = np.asarray(fp_slice, dtype=np.uint64)
    c_pop = np.bitwise_count(fp_arr).sum(axis=1, dtype=np.int32)
    best = np.zeros(n, dtype=np.float32)
    for j in range(r):
        rp = int(ref_pop_u64[j])
        if rp <= 0:
            continue
        inter = np.bitwise_count(fp_arr & ref_fp_c[j]).sum(axis=1, dtype=np.int32)
        union = c_pop + rp - inter
        sim = np.where(union > 0, inter.astype(np.float32) / np.maximum(union, 1), np.float32(0.0))
        np.maximum(best, sim, out=best)
    return best


def query_tanimoto_guided_op_mass_seeds_for_retriever(
    retriever: Any,
    ref_smiles: Sequence[str],
    target_neutral_mass: float,
    deltas: Sequence[float],
    *,
    top_k_per_delta: int = 12,
    ppm_tol: float = 12.0,
    exclude_mks: set[str] | None = None,
    mk_fn: Any = None,
    max_rows_per_delta: int = 150_000,
    ref_fp_u64: np.ndarray | None = None,
    ref_fp_pop: np.ndarray | None = None,
) -> dict[float, list[tuple[str, str, float]]]:
    """Search ``target_neutral_mass - delta ± ppm_tol`` windows in ``WholeDBRetriever`` and rank by exact max Morgan Tanimoto.

    Shared by ``casmi.v32.retrieval.WholeDBRetriever``, ``run_v32_serve.py``, ``run_v27_bayesian_serve.py``,
    and ``eval_serving_matched_k256.py`` for 100% Serve == Eval parity.
    """
    uniq_deltas = tuple(sorted({round(float(d), 6) for d in deltas if math.isfinite(float(d))}))
    out: dict[float, list[tuple[str, str, float]]] = {d: [] for d in uniq_deltas}
    if (
        retriever is None
        or getattr(retriever, "fp_u64", None) is None
        or top_k_per_delta <= 0
        or not uniq_deltas
        or not math.isfinite(float(target_neutral_mass))
        or float(target_neutral_mass) <= 10.0
    ):
        return out

    if ref_fp_u64 is None or ref_fp_pop is None:
        clean_refs = [str(s).strip() for s in ref_smiles if s and str(s).strip()]
        if not clean_refs:
            return out
        ref_fp_u64, ref_fp_pop = pack_fp2048(clean_refs)
    else:
        ref_fp_u64 = np.asarray(ref_fp_u64, dtype=np.uint64)
        ref_fp_pop = np.asarray(ref_fp_pop, dtype=np.int32).reshape(-1)
    valid_ref = ref_fp_pop > 0
    if not np.any(valid_ref):
        return out
    ref_fp_c = np.ascontiguousarray(ref_fp_u64[valid_ref], dtype=np.uint64)
    ref_pop_c = np.ascontiguousarray(ref_fp_pop[valid_ref], dtype=np.uint64)

    excl_set: set[str] = {str(x).strip()[:14] for x in (exclude_mks or ()) if x and str(x).strip()}
    lazy_mk_fn = mk_fn
    if excl_set and lazy_mk_fn is None:
        from casmi.chem import metric_key as _chem_mk

        lazy_mk_fn = _chem_mk

    tm = float(target_neutral_mass)
    ppm = max(0.5, float(ppm_tol))
    k_target = int(top_k_per_delta)
    k_spare = k_target + 16
    cap_rows = max(k_spare, int(max_rows_per_delta))

    group_mass = retriever.group_mass
    group_off = retriever.group_off
    fp_u64 = retriever.fp_u64
    ik14_arr = retriever.ik14
    flags_arr = retriever.flags
    a1_u8 = getattr(retriever, "a1_u8", None)
    key_rows = getattr(retriever, "key_rows", None)
    key_vals = getattr(retriever, "key_vals", None)
    has_key_map = key_rows is not None and key_vals is not None and key_rows.size > 0

    for d_key in uniq_deltas:
        center = tm - d_key
        if center <= 10.0:
            continue
        tol = max(1e-4, center * ppm * 1e-6)
        g_lo = int(np.searchsorted(group_mass, center - tol, side="left"))
        g_hi = int(np.searchsorted(group_mass, center + tol, side="right"))
        if g_hi <= g_lo:
            continue
        r0 = int(group_off[g_lo])
        r1 = int(group_off[g_hi])
        n_slice = r1 - r0
        if n_slice <= 0:
            continue

        abs_rows_sub: np.ndarray | None = None
        if n_slice <= cap_rows:
            sims = max_tanimoto_u64(fp_u64[r0:r1], ref_fp_c, ref_pop_c)
        else:
            fl = np.asarray(flags_arr[r0:r1], dtype=np.uint8)
            pri = retriever.compute_a1_prior_slice(r0, r1) + np.where((fl & 6) != 0, 10.0, 0.0)
            top_p = np.argpartition(pri, -cap_rows)[-cap_rows:]
            abs_rows_sub = np.sort(r0 + top_p.astype(np.int64))
            sims = max_tanimoto_u64(np.ascontiguousarray(fp_u64[abs_rows_sub], dtype=np.uint64), ref_fp_c, ref_pop_c)

        n_sc = int(sims.size)
        if n_sc == 0:
            continue
        k_fetch = min(n_sc, k_spare)
        top_loc = np.argpartition(sims, -k_fetch)[-k_fetch:] if n_sc > k_fetch else np.arange(n_sc, dtype=np.int64)
        top_loc = top_loc[sims[top_loc] > 0.0]
        if top_loc.size == 0:
            continue

        ranked: list[tuple[float, int, int, int]] = []
        for loc in top_loc.tolist():
            r_abs = int(abs_rows_sub[loc]) if abs_rows_sub is not None else (r0 + int(loc))
            lit_b = int(a1_u8[r_abs, 0]) if (a1_u8 is not None and r_abs < a1_u8.shape[0]) else 0
            np_b = 1 if (int(flags_arr[r_abs]) & 6) != 0 else 0
            ranked.append((float(sims[loc]), lit_b, np_b, r_abs))
        ranked.sort(key=lambda t: (-t[0], -t[1], -t[2], t[3]))

        need_rdkit_mk = bool(excl_set) and (abs(d_key) <= 1e-4) and (lazy_mk_fn is not None)
        picked: list[tuple[str, str, float]] = []
        seen_mk_d: set[str] = set()
        seen_smi_d: set[str] = set()
        for sim_v, _lit_b, _np_b, r_abs in ranked:
            if len(picked) >= k_target:
                break
            ik_str = bytes(ik14_arr[r_abs]).decode("ascii", errors="ignore").rstrip("\x00 ")[:14]
            if excl_set and ik_str and ik_str in excl_set:
                continue
            mk_hint = ""
            if has_key_map:
                pos = int(np.searchsorted(key_rows, r_abs))
                if pos < key_rows.size and int(key_rows[pos]) == r_abs:
                    mk_hint = bytes(key_vals[pos]).decode("ascii", errors="ignore").rstrip("\x00 ")[:14]
                    if excl_set and mk_hint and mk_hint in excl_set:
                        continue
            smi = retriever._read_smiles(r_abs)
            if not smi or smi in seen_smi_d:
                continue
            mk = (mk_hint or ik_str)[:14]
            if need_rdkit_mk or not mk:
                mk_rd = (lazy_mk_fn(smi) if lazy_mk_fn is not None else "") or ""
                if mk_rd:
                    mk = str(mk_rd)[:14]
            if not mk:
                continue
            if excl_set and (mk in excl_set or (ik_str and ik_str in excl_set)):
                continue
            if mk in seen_mk_d:
                continue
            seen_mk_d.add(mk)
            seen_smi_d.add(smi)
            picked.append((smi, mk, float(sim_v)))
        out[d_key] = picked
    return out


def bipartite_modcos_entropy_sim(
    q_mz: np.ndarray,
    q_int: np.ndarray,
    q_pmz: float,
    r_mz: np.ndarray,
    r_int: np.ndarray,
    r_pmz: float,
    *,
    tol_da: float = 0.015,
    tol_ppm: float = 20.0,
) -> float:
    """Fast greedy bipartite modified-cosine + spectral-entropy hybrid similarity in ``[0, 1]``."""
    if q_mz.size == 0 or r_mz.size == 0:
        return 0.0
    q_w = np.sqrt(np.maximum(q_int, 0.0))
    r_w = np.sqrt(np.maximum(r_int, 0.0))
    qn = float(np.linalg.norm(q_w))
    rn = float(np.linalg.norm(r_w))
    if qn <= 0.0 or rn <= 0.0:
        return 0.0
    q_w = q_w / qn
    r_w = r_w / rn

    q_p = np.maximum(q_int, 0.0)
    r_p = np.maximum(r_int, 0.0)
    qs = float(q_p.sum())
    rs = float(r_p.sum())
    if qs <= 0.0 or rs <= 0.0:
        return 0.0
    q_p = q_p / qs
    r_p = r_p / rs

    shift = float(q_pmz - r_pmz) if (math.isfinite(q_pmz) and math.isfinite(r_pmz)) else 0.0
    pairs: list[tuple[float, int, int]] = []
    shifts = (0.0,) if abs(shift) < 1e-4 else (0.0, shift)
    for sh in shifts:
        r_shifted = r_mz + sh
        for qi in range(q_mz.size):
            qm = float(q_mz[qi])
            tol = max(tol_da, qm * tol_ppm * 1e-6)
            lo = int(np.searchsorted(r_shifted, qm - tol, side="left"))
            hi = int(np.searchsorted(r_shifted, qm + tol, side="right"))
            for ri in range(lo, hi):
                prod = float(q_w[qi] * r_w[ri])
                if prod > 0.0:
                    pairs.append((prod, qi, ri))
    if not pairs:
        return 0.0
    pairs.sort(key=lambda t: t[0], reverse=True)
    used_q: set[int] = set()
    used_r: set[int] = set()
    modcos = 0.0
    ent = 0.0
    log4 = math.log(4.0)
    for prod, qi, ri in pairs:
        if qi in used_q or ri in used_r:
            continue
        used_q.add(qi)
        used_r.add(ri)
        modcos += prod
        pa = float(q_p[qi])
        pb = float(r_p[ri])
        s = pa + pb
        if s > 0.0 and pa > 0.0 and pb > 0.0:
            ent += (s * math.log(s) - pa * math.log(pa) - pb * math.log(pb)) / log4
    return float(max(0.0, min(1.0, 0.5 * modcos + 0.5 * ent)))


# ---------------------------------------------------------------------------
# Reflib v2 Scan Adapter (works with casmi.retrieval.reflib_v2.Reflib)
# ---------------------------------------------------------------------------


@dataclass
class _DuckScan:
    """Fallback Scan dataclass matching ``casmi.retrieval.reflib_v2.Scan``."""

    mz: np.ndarray
    intensity: np.ndarray
    precursor_mz: float
    is_neg: bool


def bag_to_reflib_scans(bag: CleanQueryBag) -> list[Any]:
    """Convert ``CleanQueryBag`` scans to ``reflib_v2.Scan`` instances."""
    try:
        from casmi.retrieval.reflib_v2 import Scan as _ScanCls
    except Exception:
        _ScanCls = _DuckScan  # type: ignore[assignment]
    out: list[Any] = []
    for s in bag.scans:
        if s.precursor_mz is None or s.raw_mzs.size == 0:
            continue
        out.append(
            _ScanCls(
                mz=np.asarray(s.raw_mzs, dtype=np.float64),
                intensity=np.asarray(s.raw_ints, dtype=np.float64),
                precursor_mz=float(s.precursor_mz),
                is_neg=bool(s.adduct.strip().endswith("-")),
            )
        )
    return out


# ---------------------------------------------------------------------------
# Compact DualSourceAnalogStore Fallback (when --reflib-v2 is omitted)
# ---------------------------------------------------------------------------


class _FastPeakBinIndex:
    """CSR inverted index over 0.05 Da m/z & neutral-loss bins for analog prefiltering."""

    def __init__(
        self,
        n_refs: int,
        n_bins: int,
        mz_off: np.ndarray,
        mz_ref: np.ndarray,
        mz_w: np.ndarray,
        nl_off: np.ndarray,
        nl_ref: np.ndarray,
        nl_w: np.ndarray,
        bin_width: float = 0.05,
    ) -> None:
        self.n_refs = n_refs
        self.n_bins = n_bins
        self.mz_off = mz_off
        self.mz_ref = mz_ref
        self.mz_w = mz_w
        self.nl_off = nl_off
        self.nl_ref = nl_ref
        self.nl_w = nl_w
        self.bin_width = bin_width

    @classmethod
    def build(
        cls,
        peak_off: np.ndarray,
        peak_mz: np.ndarray,
        peak_w: np.ndarray,
        ref_pmz: np.ndarray,
        *,
        max_peaks_per_ref: int = 16,
        bin_width: float = 0.05,
        max_mz: float = 1600.0,
    ) -> _FastPeakBinIndex:
        n_refs = int(ref_pmz.shape[0])
        n_bins = int(max_mz / bin_width) + 2
        inv_bw = 1.0 / bin_width
        mz_b_list: list[np.ndarray] = []
        mz_r_list: list[np.ndarray] = []
        mz_w_list: list[np.ndarray] = []
        nl_b_list: list[np.ndarray] = []
        nl_r_list: list[np.ndarray] = []
        nl_w_list: list[np.ndarray] = []
        for i in range(n_refs):
            s = int(peak_off[i])
            e = int(peak_off[i + 1])
            if e <= s:
                continue
            m = peak_mz[s:e]
            w = peak_w[s:e]
            if e - s > max_peaks_per_ref:
                top = np.argpartition(w, -max_peaks_per_ref)[-max_peaks_per_ref:]
                m = m[top]
                w = w[top]
            bm = np.clip((m * inv_bw).astype(np.int32), 0, n_bins - 1)
            r_arr = np.full(bm.size, i, dtype=np.int32)
            wf = w.astype(np.float32)
            mz_b_list.append(bm)
            mz_r_list.append(r_arr)
            mz_w_list.append(wf)
            nl = float(ref_pmz[i]) - m
            ok_nl = nl > 1.0
            if np.any(ok_nl):
                bn = np.clip((nl[ok_nl] * inv_bw).astype(np.int32), 0, n_bins - 1)
                nl_b_list.append(bn)
                nl_r_list.append(np.full(bn.size, i, dtype=np.int32))
                nl_w_list.append(wf[ok_nl])

        def _csr(bl: list[np.ndarray], rl: list[np.ndarray], wl: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            if not bl:
                return np.zeros(n_bins + 1, dtype=np.int32), np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.float32)
            b = np.concatenate(bl)
            r = np.concatenate(rl)
            w_all = np.concatenate(wl)
            order = np.argsort(b, kind="mergesort")
            b, r, w_all = b[order], r[order], w_all[order]
            counts = np.bincount(b, minlength=n_bins).astype(np.int32)
            off = np.zeros(n_bins + 1, dtype=np.int32)
            np.cumsum(counts, out=off[1:])
            return off, r, w_all

        m_off, m_r, m_w = _csr(mz_b_list, mz_r_list, mz_w_list)
        n_off, n_r, n_w = _csr(nl_b_list, nl_r_list, nl_w_list)
        return cls(n_refs, n_bins, m_off, m_r, m_w, n_off, n_r, n_w, bin_width=bin_width)

    def score_query(self, q_mz: np.ndarray, q_w: np.ndarray, q_pmz: float) -> np.ndarray:
        scores = np.zeros(self.n_refs, dtype=np.float32)
        if q_mz.size == 0:
            return scores
        if q_mz.size > 24:
            top = np.argpartition(q_w, -24)[-24:]
            q_mz = q_mz[top]
            q_w = q_w[top]
        inv_bw = 1.0 / self.bin_width
        for m, w in zip(q_mz.tolist(), q_w.tolist(), strict=True):
            b0 = int(m * inv_bw)
            for b in (b0 - 1, b0, b0 + 1):
                if 0 <= b < self.n_bins:
                    s = int(self.mz_off[b])
                    e = int(self.mz_off[b + 1])
                    if e > s:
                        np.add.at(scores, self.mz_ref[s:e], float(w) * self.mz_w[s:e])
            if math.isfinite(q_pmz):
                nl = q_pmz - m
                if nl > 1.0:
                    b1 = int(nl * inv_bw)
                    for b in (b1 - 1, b1, b1 + 1):
                        if 0 <= b < self.n_bins:
                            s = int(self.nl_off[b])
                            e = int(self.nl_off[b + 1])
                            if e > s:
                                np.add.at(scores, self.nl_ref[s:e], float(w) * self.nl_w[s:e])
        return scores


class DualSourceAnalogStore:
    """Clean dual-source (pub / e180) spectral analog store fallback when ``--reflib-v2`` is omitted."""

    def __init__(
        self,
        ref_mzs: list[np.ndarray] | None,
        ref_ints: list[np.ndarray] | None,
        ref_pmz: np.ndarray,
        ref_fp_u64: np.ndarray,
        ref_fp_pop: np.ndarray,
        ref_smiles: list[str],
        ref_is_e180: np.ndarray,
        *,
        ref_is_neg: np.ndarray | None = None,
        peak_off: np.ndarray | None = None,
        peak_mz: np.ndarray | None = None,
        peak_w: np.ndarray | None = None,
        bin_index: _FastPeakBinIndex | None = None,
        pos_end: int | None = None,
    ) -> None:
        self.ref_mzs = ref_mzs
        self.ref_ints = ref_ints
        self.ref_pmz = ref_pmz
        self.ref_fp_u64 = ref_fp_u64
        self.ref_fp_pop = ref_fp_pop
        self.ref_smiles = ref_smiles
        self.ref_is_e180 = ref_is_e180.astype(bool)
        self.ref_is_neg = ref_is_neg.astype(bool) if ref_is_neg is not None else np.zeros(len(ref_pmz), dtype=bool)
        self.peak_off = peak_off
        self.peak_mz = peak_mz
        self.peak_w = peak_w
        self.bin_index = bin_index
        self.pos_end = pos_end
        self._uniq_idx: np.ndarray | None = None
        self._uniq_mass: np.ndarray | None = None
        self._uniq_fp_u8: np.ndarray | None = None
        self._spec2fp_z_mol_key: int | None = None
        self._spec2fp_z_mol: np.ndarray | None = None
        self._smi_exact_mass: dict[str, float] = {}

    def _exact_neutral_mass_for_smiles(self, smi: str, fallback_mass: float) -> float:
        cached = self._smi_exact_mass.get(smi)
        if cached is not None:
            return cached
        val = float(fallback_mass)
        if smi:
            try:
                from rdkit import Chem, RDLogger
                from rdkit.Chem import rdMolDescriptors

                RDLogger.DisableLog("rdApp.*")
                mol = Chem.MolFromSmiles(smi)
                if mol is not None:
                    m_exact = float(rdMolDescriptors.CalcExactMolWt(mol))
                    if math.isfinite(m_exact) and m_exact > 0.0:
                        val = m_exact
            except Exception:
                pass
        self._smi_exact_mass[smi] = val
        return val

    def _get_ref_peaks(self, idx: int) -> tuple[np.ndarray, np.ndarray]:
        if self.peak_off is not None and self.peak_mz is not None and self.peak_w is not None:
            s = int(self.peak_off[idx])
            e = int(self.peak_off[idx + 1])
            mz = self.peak_mz[s:e].astype(np.float64, copy=False)
            w = self.peak_w[s:e].astype(np.float64, copy=False)
            return mz, w * w
        assert self.ref_mzs is not None and self.ref_ints is not None
        return self.ref_mzs[idx], self.ref_ints[idx]

    @classmethod
    def load(cls, path: Path | None) -> DualSourceAnalogStore | None:
        if path is None or not path.is_file():
            return None
        if path.suffix == ".npz":
            z = np.load(path, allow_pickle=True)
            ref_pmz = np.asarray(z["ref_pmz"], dtype=np.float64)
            ref_fp_u64 = np.asarray(z["ref_fp_u64"], dtype=np.uint64)
            ref_fp_pop = np.asarray(z["ref_fp_pop"], dtype=np.int32)
            ref_smiles = [str(s) for s in z["ref_smiles"].tolist()]
            ref_is_e180 = np.asarray(z["ref_is_e180"], dtype=bool)
            ref_is_neg = np.asarray(z["ref_is_neg"], dtype=bool) if "ref_is_neg" in z.files else np.zeros(len(ref_pmz), dtype=bool)
            peak_off = np.asarray(z["peak_off"], dtype=np.int64)
            peak_mz = np.asarray(z["peak_mz"], dtype=np.float32)
            peak_w = np.asarray(z["peak_w"], dtype=np.float32)
            pos_end = int(z["pos_end"]) if "pos_end" in z.files else None
            bin_index = _FastPeakBinIndex.build(peak_off, peak_mz, peak_w, ref_pmz)
            return cls(
                None,
                None,
                ref_pmz,
                ref_fp_u64,
                ref_fp_pop,
                ref_smiles,
                ref_is_e180,
                ref_is_neg=ref_is_neg,
                peak_off=peak_off,
                peak_mz=peak_mz,
                peak_w=peak_w,
                bin_index=bin_index,
                pos_end=pos_end,
            )
        return None

    def query_balanced_analogs(
        self,
        bag: CleanQueryBag,
        *,
        top_k_pub: int = 8,
        top_k_e180: int = 8,
        prefilter_k: int = 128,
    ) -> tuple[list[tuple[int, float]], list[tuple[int, float]]]:
        n = len(self.ref_pmz)
        if n == 0 or not bag.scans:
            return [], []
        best_sim = np.zeros(n, dtype=np.float64)
        for sc in bag.scans:
            if sc.clean_mzs.size == 0 or sc.precursor_mz is None:
                continue
            pmz = float(sc.precursor_mz)
            is_neg = sc.adduct.strip().endswith("-")
            if self.bin_index is not None:
                qw = np.sqrt(np.maximum(sc.clean_ints, 0.0))
                qn = float(np.linalg.norm(qw))
                if qn > 0.0:
                    qw = qw / qn
                approx = self.bin_index.score_query(sc.clean_mzs, qw, pmz)
                approx = np.where(self.ref_is_neg == is_neg, approx, -1.0)
                k = min(prefilter_k, n)
                cand_idx = np.argpartition(approx, -k)[-k:] if n > k else np.arange(n)
                cand_idx = cand_idx[approx[cand_idx] > 0.0]
            else:
                cand_idx = np.flatnonzero(self.ref_is_neg == is_neg)
            for ri in cand_idx.tolist():
                rmz, rint = self._get_ref_peaks(ri)
                sim = bipartite_modcos_entropy_sim(sc.clean_mzs, sc.clean_ints, pmz, rmz, rint, float(self.ref_pmz[ri]))
                if sim > best_sim[ri]:
                    best_sim[ri] = sim

        pub_idx = np.flatnonzero((~self.ref_is_e180) & (best_sim > 0.0))
        e180_idx = np.flatnonzero(self.ref_is_e180 & (best_sim > 0.0))
        pub_hits = sorted(((int(i), float(best_sim[i])) for i in pub_idx.tolist()), key=lambda t: (-t[1], t[0]))[:top_k_pub]
        e180_hits = sorted(((int(i), float(best_sim[i])) for i in e180_idx.tolist()), key=lambda t: (-t[1], t[0]))[:top_k_e180]
        return pub_hits, e180_hits

    def _ensure_unique_mass_index(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self._uniq_idx is not None and self._uniq_mass is not None and self._uniq_fp_u8 is not None:
            return self._uniq_idx, self._uniq_mass, self._uniq_fp_u8
        n = len(self.ref_pmz)
        if n == 0:
            self._uniq_idx = np.zeros(0, dtype=np.int32)
            self._uniq_mass = np.zeros(0, dtype=np.float64)
            self._uniq_fp_u8 = np.zeros((0, 256), dtype=np.uint8)
            return self._uniq_idx, self._uniq_mass, self._uniq_fp_u8
        fallback_mass = np.where(self.ref_is_neg, self.ref_pmz + PROTON_MASS, self.ref_pmz - PROTON_MASS)
        best_idx_by_smi: dict[str, int] = {}
        for i in range(n):
            smi = self.ref_smiles[i]
            if not smi:
                continue
            prev = best_idx_by_smi.get(smi)
            if prev is None or (self.ref_is_e180[prev] and not self.ref_is_e180[i]):
                best_idx_by_smi[smi] = i
        if not best_idx_by_smi:
            self._uniq_idx = np.zeros(0, dtype=np.int32)
            self._uniq_mass = np.zeros(0, dtype=np.float64)
            self._uniq_fp_u8 = np.zeros((0, 256), dtype=np.uint8)
            return self._uniq_idx, self._uniq_mass, self._uniq_fp_u8
        raw_idx = np.fromiter(best_idx_by_smi.values(), dtype=np.int32, count=len(best_idx_by_smi))
        raw_mass = np.fromiter(
            (self._exact_neutral_mass_for_smiles(self.ref_smiles[int(i)], float(fallback_mass[int(i)])) for i in raw_idx),
            dtype=np.float64,
            count=raw_idx.size,
        )
        order = np.argsort(raw_mass, kind="mergesort")
        self._uniq_idx = np.ascontiguousarray(raw_idx[order], dtype=np.int32)
        self._uniq_mass = np.ascontiguousarray(raw_mass[order], dtype=np.float64)
        fp_u8_all = np.ascontiguousarray(self.ref_fp_u64, dtype=np.uint64).view(np.uint8).reshape(n, 256)
        self._uniq_fp_u8 = np.ascontiguousarray(fp_u8_all[self._uniq_idx], dtype=np.uint8)
        return self._uniq_idx, self._uniq_mass, self._uniq_fp_u8

    def prepare_spec2fp_index(self, spec2fp_scorer: Spec2FPv4WindowScorer) -> None:
        key = id(spec2fp_scorer)
        if self._spec2fp_z_mol is not None and self._spec2fp_z_mol_key == key:
            return
        _, _, uniq_fp_u8 = self._ensure_unique_mass_index()
        self._spec2fp_z_mol = spec2fp_scorer.compute_z_mol_u8(uniq_fp_u8)
        self._spec2fp_z_mol_key = key

    def query_spec2fp_op_mass_donors(
        self,
        target_mass: float,
        spec2fp_scorer: Spec2FPv4WindowScorer,
        spec2fp_enc: QuerySpec2FPEncoding,
        *,
        op_deltas: Sequence[float] | None = None,
        tol_da: float = DEFAULT_SPEC2FP_OP_MASS_TOL_DA,
        top_k: int = DEFAULT_SPEC2FP_OP_K,
    ) -> list[tuple[int, float]]:
        if top_k <= 0 or not math.isfinite(float(target_mass)):
            return []
        uniq_idx, uniq_mass, uniq_fp_u8 = self._ensure_unique_mass_index()
        if uniq_idx.size == 0:
            return []
        deltas = ADM_SIGNED_OP_MASS_DELTAS if op_deltas is None else tuple(float(d) for d in op_deltas)
        tm = float(target_mass)
        tol = float(tol_da)
        slices: list[np.ndarray] = []
        for dm in deltas:
            center = tm - dm
            if center <= 0.0:
                continue
            lo = int(np.searchsorted(uniq_mass, center - tol, side="left"))
            hi = int(np.searchsorted(uniq_mass, center + tol, side="right"))
            if hi > lo:
                slices.append(np.arange(lo, hi, dtype=np.int32))
        if not slices:
            return []
        u_cands = np.unique(np.concatenate(slices))
        if self._spec2fp_z_mol is not None and self._spec2fp_z_mol_key == id(spec2fp_scorer):
            scores = spec2fp_scorer.score_with_precomputed_z_mol(
                spec2fp_enc, self._spec2fp_z_mol[u_cands], uniq_fp_u8[u_cands]
            )
        else:
            scores = spec2fp_scorer.score_fp_u8(spec2fp_enc, uniq_fp_u8[u_cands])
        n_c = int(u_cands.size)
        k = min(int(top_k), n_c)
        top_loc = np.argpartition(scores, -k)[-k:] if n_c > k else np.arange(n_c, dtype=np.int64)
        pairs = [(int(uniq_idx[int(u_cands[int(loc)])]), float(scores[int(loc)])) for loc in top_loc]
        pairs.sort(key=lambda t: (-t[1], t[0]))
        return pairs

    def query_spec2fp_mass_window_donors(
        self,
        target_mass: float,
        spec2fp_scorer: Spec2FPv4WindowScorer,
        spec2fp_enc: QuerySpec2FPEncoding,
        *,
        max_dm_da: float = DEFAULT_SPEC2FP_BRICS_DM_DA,
        top_k: int = DEFAULT_SPEC2FP_BRICS_K,
    ) -> list[tuple[int, float]]:
        if top_k <= 0 or not math.isfinite(float(target_mass)):
            return []
        uniq_idx, uniq_mass, uniq_fp_u8 = self._ensure_unique_mass_index()
        if uniq_idx.size == 0:
            return []
        tm = float(target_mass)
        lo = int(np.searchsorted(uniq_mass, max(0.0, tm - float(max_dm_da)), side="left"))
        hi = int(np.searchsorted(uniq_mass, tm + float(max_dm_da), side="right"))
        if hi <= lo:
            return []
        if self._spec2fp_z_mol is not None and self._spec2fp_z_mol_key == id(spec2fp_scorer):
            scores = spec2fp_scorer.score_with_precomputed_z_mol(
                spec2fp_enc, self._spec2fp_z_mol[lo:hi], uniq_fp_u8[lo:hi]
            )
        else:
            scores = spec2fp_scorer.score_fp_u8(spec2fp_enc, uniq_fp_u8[lo:hi])
        n_c = hi - lo
        k = min(int(top_k), n_c)
        top_loc = np.argpartition(scores, -k)[-k:] if n_c > k else np.arange(n_c, dtype=np.int64)
        pairs = [(int(uniq_idx[lo + int(loc)]), float(scores[int(loc)])) for loc in top_loc]
        pairs.sort(key=lambda t: (-t[1], t[0]))
        return pairs


# ---------------------------------------------------------------------------
# Matched-sigma_ppm Batch Precursor Calibration
# ---------------------------------------------------------------------------


def estimate_batch_ppm_offset(
    bags: Sequence[CleanQueryBag],
    *,
    reflib: Any = None,
    analog_store: DualSourceAnalogStore | None = None,
    min_modcos: float = 0.85,
    max_abs_ppm: float = 20.0,
    min_matches: int = 10,
    clip_ppm: float = 8.0,
    sigma_floor: float = 2.0,
    pin_ppm_cal: bool = False,
) -> tuple[float, int, float]:
    """Self-calibrate ``(ppm_offset, n_matches, sigma_ppm)`` with matched ``sigma_floor`` and ``pin_ppm_cal``.

    Never allows ``sigma_ppm`` to drift below ``sigma_floor`` (default ``2.0`` ppm) so serve
    matches the training ``sigma_ppm`` calibration and never suffers 16x steeper Student-t drift.
    """
    eff_floor = max(0.5, float(sigma_floor))
    if pin_ppm_cal or not bags:
        return 0.0, 0, eff_floor

    obs_list: list[float] = []
    theo_list: list[float] = []

    if reflib is not None:
        for bag in bags:
            r_scans = bag_to_reflib_scans(bag)
            if not r_scans:
                continue
            try:
                refs = reflib.refs(r_scans, R=4, exclude=None)
            except Exception:
                continue
            best_c1 = [r for r in refs if r.get("route") == "c1" and float(r.get("sim", 0.0)) >= float(min_modcos)]
            if not best_c1:
                continue
            top_r = max(best_c1, key=lambda r: float(r.get("sim", 0.0)))
            ref_mass = float(top_r.get("neutral_mass", 0.0))
            if not math.isfinite(ref_mass) or ref_mass <= 0.0:
                continue
            # Match against the bag's primary scan precursor m/z
            pmz = bag.precursor_mz
            if pmz is None or not math.isfinite(pmz) or pmz <= 0.0:
                continue
            parsed_ad = parse_adduct(bag.adduct)
            if parsed_ad is None:
                continue
            theo_mz = float(parsed_ad.ion_mz(ref_mass))
            if math.isfinite(theo_mz) and theo_mz > 0.0:
                ppm_diff = abs(pmz - theo_mz) / max(theo_mz, 1.0) * 1e6
                if ppm_diff <= float(max_abs_ppm):
                    obs_list.append(float(pmz))
                    theo_list.append(theo_mz)
    elif analog_store is not None and len(analog_store.ref_pmz) > 0:
        ref_pmz = analog_store.ref_pmz
        ref_is_neg = analog_store.ref_is_neg
        for bag in bags:
            best_sim = -1.0
            best_obs = 0.0
            best_theo = 0.0
            for sc in bag.scans:
                if sc.clean_mzs.size == 0 or sc.precursor_mz is None:
                    continue
                pmz = float(sc.precursor_mz)
                is_neg = sc.adduct.strip().endswith("-")
                parsed_ad = parse_adduct(sc.adduct)
                tol_da = pmz * float(max_abs_ppm) * 1e-6
                cand_arr = np.flatnonzero((ref_is_neg == is_neg) & (np.abs(ref_pmz - pmz) <= tol_da))
                if cand_arr.size == 0:
                    continue
                if cand_arr.size > 64:
                    diffs = np.abs(ref_pmz[cand_arr] - pmz)
                    cand_arr = cand_arr[np.argpartition(diffs, 63)[:64]]
                for idx in cand_arr.tolist():
                    r_pmz = float(ref_pmz[idx])
                    r_mz, r_int = analog_store._get_ref_peaks(idx)
                    sim = bipartite_modcos_entropy_sim(sc.clean_mzs, sc.clean_ints, pmz, r_mz, r_int, r_pmz)
                    if sim > best_sim:
                        best_sim = sim
                        best_obs = pmz
                        theo_mz = r_pmz
                        if parsed_ad is not None and idx < len(analog_store.ref_smiles) and analog_store.ref_smiles[idx]:
                            rm = analog_store._exact_neutral_mass_for_smiles(analog_store.ref_smiles[idx], 0.0)
                            if rm > 0.0:
                                cand_theo = float(parsed_ad.ion_mz(rm))
                                if math.isfinite(cand_theo) and abs(cand_theo - r_pmz) / max(r_pmz, 1.0) * 1e6 <= 200.0:
                                    theo_mz = cand_theo
                        best_theo = theo_mz
            if best_sim >= float(min_modcos):
                obs_list.append(best_obs)
                theo_list.append(best_theo)

    n_matches = len(obs_list)
    if n_matches < int(min_matches):
        return 0.0, n_matches, eff_floor

    center, sigma = estimate_ppm_offset(
        np.asarray(obs_list, dtype=np.float64),
        np.asarray(theo_list, dtype=np.float64),
        min_samples=int(min_matches),
        max_abs_ppm=float(max_abs_ppm),
    )
    sigma_clean = float(np.clip(float(sigma), eff_floor, 10.0)) if math.isfinite(float(sigma)) else eff_floor
    if not math.isfinite(float(center)):
        return 0.0, n_matches, sigma_clean
    cap = abs(float(clip_ppm))
    off_clean = float(np.clip(float(center), -cap, cap))
    return off_clean, n_matches, sigma_clean


# ---------------------------------------------------------------------------
# Curated Prior & Missing-Structures Index
# ---------------------------------------------------------------------------


def _excluded_ordinals(rows: Sequence[int] | np.ndarray, size: int) -> np.ndarray:
    """Validate positions in an original source file, before any sorting or filtering."""
    if not isinstance(rows, np.ndarray):
        if not isinstance(rows, Sequence) or any(
            isinstance(r, bool) or not isinstance(r, (int, np.integer)) for r in rows
        ):
            raise ValueError("Expected integer row ordinals")
        if not rows:
            return np.empty(0, dtype=np.int64)
    ids = np.asarray(rows)
    if ids.ndim != 1 or ids.dtype.kind not in "iu":
        raise ValueError("Expected one-dimensional integer row ordinals")
    if ids.size and (ids.min() < 0 or ids.max() >= size):
        raise ValueError("Row ordinals out of bounds")
    ordered = np.sort(ids.astype(np.int64, copy=False))
    if np.any(ordered[1:] == ordered[:-1]):
        raise ValueError("Duplicate row ordinals")
    return ordered


def _drop_curated_rows(df: pl.DataFrame, rows: Sequence[int] | np.ndarray | None) -> pl.DataFrame:
    if rows is None:
        return df
    ids = _excluded_ordinals(rows, df.height)
    if not ids.size:
        return df
    keep = np.ones(df.height, dtype=np.bool_)
    keep[ids] = False
    return df.filter(keep)


class CuratedCatalogue:
    """In-memory index over ``curated_prior_v2`` (or ``v1``) + ``curated_missing_structures_v2`` (or ``v1``)."""

    def __init__(
        self,
        prior_by_mk: dict[str, tuple[bool, float]],
        prior_by_ik14: dict[str, tuple[bool, float]],
        missing_masses: np.ndarray,
        missing_rows: list[dict[str, Any]],
        *,
        ik14_to_mk: dict[str, str] | None = None,
        missing_charge_adj_masses: np.ndarray | None = None,
        missing_charge_adj_indices: np.ndarray | None = None,
    ) -> None:
        self.prior_by_mk = prior_by_mk
        self.prior_by_ik14 = prior_by_ik14
        self.prior_by_ik14_bytes: dict[bytes, tuple[bool, float]] = {
            k.encode("ascii", errors="ignore"): v for k, v in prior_by_ik14.items() if k
        }
        self.ik14_to_mk: dict[str, str] = dict(ik14_to_mk) if ik14_to_mk is not None else {}
        self.missing_masses = missing_masses
        self.missing_rows = missing_rows
        self.missing_charge_adj_masses = (
            np.asarray(missing_charge_adj_masses, dtype=np.float64)
            if missing_charge_adj_masses is not None
            else np.zeros(0, dtype=np.float64)
        )
        self.missing_charge_adj_indices = (
            np.asarray(missing_charge_adj_indices, dtype=np.int64)
            if missing_charge_adj_indices is not None
            else np.zeros(0, dtype=np.int64)
        )

    @classmethod
    def load(
        cls,
        curated_prior_path: Path | None,
        curated_missing_path: Path | None = None,
        *,
        exclude_prior_rows: Sequence[int] | np.ndarray | None = None,
        exclude_missing_rows: Sequence[int] | np.ndarray | None = None,
    ) -> CuratedCatalogue:
        """Masked replay binds ordinals to both explicit, unsorted source parquets."""
        if exclude_prior_rows is not None or exclude_missing_rows is not None:
            if exclude_prior_rows is None or exclude_missing_rows is None:
                raise ValueError("Masked catalogue requires both curated row masks")
            if not all(p is not None and p.is_file() for p in (curated_prior_path, curated_missing_path)):
                raise ValueError("Masked catalogue requires both explicit curated files")
        prior_by_mk: dict[str, tuple[bool, float]] = {}
        prior_by_ik14: dict[str, tuple[bool, float]] = {}
        ik14_to_mk: dict[str, str] = {}

        if (
            curated_prior_path is not None
            and not curated_prior_path.is_file()
            and curated_prior_path.name == "curated_prior_v2.parquet"
        ):
            v1_prior = curated_prior_path.parent / "curated_prior_v1.parquet"
            if v1_prior.is_file():
                curated_prior_path = v1_prior

        if curated_prior_path is not None and curated_prior_path.is_file():
            df = pl.read_parquet(
                curated_prior_path,
                columns=["metric_key", "ik14", "in_coconut", "in_lotus", "n_curated_dbs"],
            )
            df = _drop_curated_rows(df, exclude_prior_rows)
            for mk_v, ik_v, inc, inl, ncur in zip(
                df["metric_key"].to_list(),
                df["ik14"].to_list(),
                df["in_coconut"].to_list(),
                df["in_lotus"].to_list(),
                df["n_curated_dbs"].to_list(),
                strict=True,
            ):
                is_np = bool(inc) or bool(inl)
                nc = float(ncur or 0)
                if mk_v:
                    prev = prior_by_mk.get(mk_v)
                    if prev is None or nc > prev[1]:
                        prior_by_mk[mk_v] = (is_np or (prev[0] if prev else False), nc)
                if ik_v:
                    prev = prior_by_ik14.get(ik_v)
                    if prev is None or nc > prev[1]:
                        prior_by_ik14[ik_v] = (is_np or (prev[0] if prev else False), nc)
                    if mk_v:
                        ik14_s = str(ik_v)[:14]
                        mk14_s = str(mk_v)[:14]
                        if len(ik14_s) == 14 and len(mk14_s) == 14 and (ik14_s not in ik14_to_mk or (prev is not None and nc > prev[1])):
                            ik14_to_mk[ik14_s] = mk14_s

        if curated_missing_path is None and curated_prior_path is not None:
            for cand_name in ("curated_missing_structures_v2.parquet", "curated_missing_structures_v1.parquet"):
                auto_miss = curated_prior_path.parent / cand_name
                if auto_miss.is_file():
                    curated_missing_path = auto_miss
                    break
        elif (
            curated_missing_path is not None
            and not curated_missing_path.is_file()
            and curated_missing_path.name == "curated_missing_structures_v2.parquet"
        ):
            v1_miss = curated_missing_path.parent / "curated_missing_structures_v1.parquet"
            if v1_miss.is_file():
                curated_missing_path = v1_miss

        missing_masses = np.zeros(0, dtype=np.float64)
        missing_rows: list[dict[str, Any]] = []
        missing_charge_adj_masses = np.zeros(0, dtype=np.float64)
        missing_charge_adj_indices = np.zeros(0, dtype=np.int64)
        if curated_missing_path is not None and curated_missing_path.is_file():
            mdf = _drop_curated_rows(pl.read_parquet(curated_missing_path), exclude_missing_rows).sort("exact_mass")
            missing_masses = mdf["exact_mass"].to_numpy().astype(np.float64)
            has_cam_col = "charge_adj_mass" in mdf.columns
            has_charge_col = "charge" in mdf.columns
            cam_pairs: list[tuple[float, int]] = []
            for row_idx, r in enumerate(mdf.iter_rows(named=True)):
                em_v = float(r.get("exact_mass") or 0.0)
                ch_v = int(r.get("charge") or 0) if has_charge_col else 0
                if has_cam_col and r.get("charge_adj_mass") is not None:
                    cam_v = float(r["charge_adj_mass"])
                elif ch_v != 0:
                    cam_v = em_v - float(ch_v) * PROTON_MASS
                else:
                    cam_v = em_v
                missing_rows.append(
                    {
                        "smiles": str(r.get("smiles") or ""),
                        "metric_key": str(r.get("metric_key") or ""),
                        "ik14": str(r.get("ik14") or ""),
                        "formula": str(r.get("formula") or ""),
                        "exact_mass": em_v,
                        "charge": ch_v,
                        "charge_adj_mass": cam_v,
                        "in_coconut_or_lotus": 1.0 if (bool(r.get("in_coconut")) or bool(r.get("in_lotus"))) else 0.0,
                        "in_coconut": 1.0 if bool(r.get("in_coconut")) else 0.0,
                        "in_lotus": 1.0 if bool(r.get("in_lotus")) else 0.0,
                        "n_curated_dbs": float(r.get("n_curated_dbs") or 1.0),
                        "pc_lit": 0.0,
                        "synonyms": 0.0,
                        "n_cids": 0.0,
                        "is_c3": 0.0,
                    }
                )
                if ch_v != 0 and math.isfinite(cam_v) and cam_v > 0.0 and abs(cam_v - em_v) > 1e-9:
                    cam_pairs.append((cam_v, row_idx))
            if cam_pairs:
                cam_pairs.sort(key=lambda t: (t[0], t[1]))
                missing_charge_adj_masses = np.array([t[0] for t in cam_pairs], dtype=np.float64)
                missing_charge_adj_indices = np.array([t[1] for t in cam_pairs], dtype=np.int64)

        return cls(
            prior_by_mk,
            prior_by_ik14,
            missing_masses,
            missing_rows,
            ik14_to_mk=ik14_to_mk,
            missing_charge_adj_masses=missing_charge_adj_masses,
            missing_charge_adj_indices=missing_charge_adj_indices,
        )

    def query_missing_by_mass(
        self,
        neutral_mass: float,
        *,
        ppm_tol: float = 20.0,
        ppm_offset: float = 0.0,
    ) -> list[dict[str, Any]]:
        if self.missing_masses.size == 0 or not math.isfinite(neutral_mass):
            return []
        cal_mass = recalibrate_mass(neutral_mass, ppm_offset)
        dm = max(0.005, cal_mass * ppm_tol * 1e-6)
        lo = int(np.searchsorted(self.missing_masses, cal_mass - dm, side="left"))
        hi = int(np.searchsorted(self.missing_masses, cal_mass + dm, side="right"))
        if self.missing_charge_adj_masses.size == 0:
            return [dict(self.missing_rows[i]) for i in range(lo, hi)]
        lo2 = int(np.searchsorted(self.missing_charge_adj_masses, cal_mass - dm, side="left"))
        hi2 = int(np.searchsorted(self.missing_charge_adj_masses, cal_mass + dm, side="right"))
        if hi2 <= lo2:
            return [dict(self.missing_rows[i]) for i in range(lo, hi)]
        seen_idx: set[int] = set(range(lo, hi))
        out = [dict(self.missing_rows[i]) for i in range(lo, hi)]
        for pos in range(lo2, hi2):
            idx = int(self.missing_charge_adj_indices[pos])
            if idx not in seen_idx:
                seen_idx.add(idx)
                out.append(dict(self.missing_rows[idx]))
        return out

    def lookup_prior(self, mk: str, ik14: str) -> tuple[bool, float]:
        hit = self.prior_by_mk.get(mk) or self.prior_by_ik14.get(ik14)
        return hit if hit is not None else (False, 0.0)


# ---------------------------------------------------------------------------
# Whole-DB Stage-1 Retriever with Precursor-Hypothesis Union
# ---------------------------------------------------------------------------


class _RowDeletion:
    """Sparse coordinate transform for a stable deletion from a sorted table."""

    def __init__(self, removed: np.ndarray):
        self.removed = removed
        # Adjacent deletions have the same insertion point in the compact view.
        self.breaks = removed - np.arange(removed.size, dtype=np.int64)

    def source(self, index):
        if np.isscalar(index):
            return int(index) + bisect_right(self.breaks, index)
        return np.asarray(index, dtype=np.int64) + self.breaks.searchsorted(index, side="right")

    def compact(self, index):
        if np.isscalar(index):
            return int(index) - bisect_left(self.removed, index)
        return np.asarray(index, dtype=np.int64) - self.removed.searchsorted(index)


class _CompactColumn:
    """Subset of ndarray indexing used by retrieval, including sorted index lookups.

    Read untouched ranges directly from mmap. Materialize only the requested
    window if it crosses a deletion. Offset and sparse-key columns also store
    row *values*, which need the inverse coordinate transform.
    """

    def __init__(self, array: np.ndarray, rows: _RowDeletion, values: _RowDeletion | None = None):
        self._array = array
        self._rows = rows
        self._values = values
        self.shape = (len(array) - len(rows.removed), *array.shape[1:])
        self.size = math.prod(self.shape)

    def __len__(self) -> int:
        return self.shape[0]

    def __array__(self, *args, **kwargs):
        raise TypeError("Slice the compact catalogue before array conversion")

    def __getitem__(self, index):
        if isinstance(index, tuple):
            index, *rest = index
        else:
            rest = []
        if isinstance(index, slice):
            start, stop, step = index.indices(len(self))
            first = self._rows.source(start)
            if step == 1 and (stop <= start or self._rows.source(stop - 1) == first + stop - start - 1):
                pos = slice(first, first + max(0, stop - start))
            else:
                pos = self._rows.source(np.arange(start, stop, step, dtype=np.int64))
        elif isinstance(index, (int, np.integer)):
            if index < 0:
                index += len(self)
            if not 0 <= index < len(self):
                raise IndexError("Compact catalogue row out of bounds")
            pos = self._rows.source(index)
        else:
            ids = np.asarray(index)
            if ids.dtype.kind not in "iu" or (ids.size and (ids.min() < 0 or ids.max() >= len(self))):
                raise IndexError("Invalid compact catalogue ordinals")
            pos = self._rows.source(ids.astype(np.int64, copy=False))
        result = self._array[(pos, *rest)]
        return result if self._values is None else self._values.compact(result)

    def searchsorted(self, value, side="left", sorter=None):
        if sorter is not None:
            raise ValueError("Compact catalogue only supports presorted indexes")
        raw = value if self._values is None else self._values.source(value)
        return self._rows.compact(self._array.searchsorted(raw, side=side))


class WholeDBRetriever:
    """Memory-mapped retriever over ``casmi-isomers-index`` + ``casmi-isomers-morgan2`` + ``a1_priors_u8``."""

    def __init__(
        self,
        *,
        group_mass: np.ndarray,
        group_off: np.ndarray,
        group_formula: np.ndarray,
        smiles_off: np.ndarray,
        smiles_heap: np.ndarray,
        ik14: np.ndarray,
        flags: np.ndarray,
        fp_u64: np.ndarray | None = None,
        a1_u8: np.ndarray | None = None,
        key_rows: np.ndarray | None = None,
        key_vals: np.ndarray | None = None,
    ) -> None:
        self.group_mass = group_mass
        self.group_off = group_off
        self.group_formula = group_formula
        self.smiles_off = smiles_off
        self.smiles_heap = smiles_heap
        self.ik14 = ik14
        self.flags = flags
        self.fp_u64 = fp_u64
        self.a1_u8 = a1_u8
        self.a1_context: str | None = None
        self.np_likeness: np.ndarray | None = None
        self.key_rows = key_rows
        self.key_vals = key_vals
        self._deletion: _RowDeletion | None = None
        self._u8_to_count = np.expm1(np.arange(256, dtype=np.float64) / 255.0 * 15.0)
        self._u8_to_count[0] = 0.0

    @classmethod
    def load(
        cls,
        isomers_index_dir: Path | None,
        *,
        isomers_morgan2_dir: Path | None = None,
        a1_priors_path: Path | None = None,
        a1_context: str | None = None,
    ) -> WholeDBRetriever | None:
        a1.check_context(a1_context)
        if a1_context and (isomers_index_dir is None or not isomers_index_dir.is_dir()):
            raise ValueError("A1 context requires the complete isomer index")
        if isomers_index_dir is None or not isomers_index_dir.is_dir():
            return None
        req = (
            "group_mass.npy",
            "group_off.npy",
            "group_formula.npy",
            "smiles_off.npy",
            "smiles_heap.npy",
            "ik14.npy",
            "flags.npy",
        )
        if not all((isomers_index_dir / f).is_file() for f in req):
            if a1_context:
                raise ValueError("A1 context requires the complete isomer index")
            return None
        fp_u64 = None
        if isomers_morgan2_dir is not None and (isomers_morgan2_dir / "fp.npy").is_file():
            fp_u64 = np.load(isomers_morgan2_dir / "fp.npy", mmap_mode="r")
        elif (isomers_index_dir / "fp.npy").is_file():
            fp_u64 = np.load(isomers_index_dir / "fp.npy", mmap_mode="r")
        a1_u8 = np.load(a1_priors_path, mmap_mode="r") if (a1_priors_path is not None and a1_priors_path.is_file()) else None
        key_rows = None
        key_vals = None
        if (isomers_index_dir / "key_rows.npy").is_file() and (isomers_index_dir / "key.npy").is_file():
            key_rows = np.load(isomers_index_dir / "key_rows.npy", mmap_mode="r")
            key_vals = np.load(isomers_index_dir / "key.npy", mmap_mode="r")
        result = cls(
            group_mass=np.load(isomers_index_dir / "group_mass.npy", mmap_mode="r"),
            group_off=np.load(isomers_index_dir / "group_off.npy", mmap_mode="r"),
            group_formula=np.load(isomers_index_dir / "group_formula.npy", mmap_mode="r"),
            smiles_off=np.load(isomers_index_dir / "smiles_off.npy", mmap_mode="r"),
            smiles_heap=np.load(isomers_index_dir / "smiles_heap.npy", mmap_mode="r"),
            ik14=np.load(isomers_index_dir / "ik14.npy", mmap_mode="r"),
            flags=np.load(isomers_index_dir / "flags.npy", mmap_mode="r"),
            fp_u64=fp_u64,
            a1_u8=a1_u8,
            key_rows=key_rows,
            key_vals=key_vals,
        )
        if a1_context:
            result.np_likeness = a1.load_np_likeness(isomers_index_dir, a1_priors_path)
            result.a1_context = a1_context
        return result

    def without_rows(self, rows: Sequence[int] | np.ndarray) -> WholeDBRetriever:
        """Remove original isomer rows before formula, candidate and donor selection.

        The caller owns alias closure and binding the row mask to this index.
        Returned rows (including _isomer_row) address the compact view, exactly
        as after rebuilding the catalogue. Use physical_row for source audits.
        """
        if self._deletion is not None:
            raise ValueError("Apply all row exclusions once to the original retriever")
        removed = _excluded_ordinals(rows, len(self.ik14))
        if not removed.size:
            return self
        if int(self.group_off[-1]) != len(self.ik14) or len(self.smiles_off) != len(self.ik14) + 1:
            raise ValueError("Inconsistent isomer offsets")
        view = copy(self)
        deletion = _RowDeletion(removed)
        view._deletion = deletion
        for name in ("flags", "ik14", "fp_u64", "a1_u8", "np_likeness"):
            column = getattr(self, name)
            if column is not None:
                if len(column) != len(self.ik14):
                    raise ValueError(f"Wrong catalogue row count for {name}")
                setattr(view, name, _CompactColumn(column, deletion))

        # Drop empty formula groups as well. Even an empty group would alter the
        # formula posterior, top formula budget and the normalization of ppm.
        groups, counts = np.unique(self.group_off.searchsorted(removed, side="right") - 1, return_counts=True)
        empty = groups[self.group_off[groups + 1] - self.group_off[groups] == counts]
        group_deletion = _RowDeletion(empty)
        if empty.size:
            view.group_mass = _CompactColumn(self.group_mass, group_deletion)
            view.group_formula = _CompactColumn(self.group_formula, group_deletion)
        view.group_off = _CompactColumn(self.group_off, group_deletion, deletion)

        # key_rows is a sparse sorted map of *original* row ordinals to keys.
        if (self.key_rows is None) != (self.key_vals is None):
            raise ValueError("Incomplete isomer key index")
        if self.key_rows is not None:
            if len(self.key_rows) != len(self.key_vals):
                raise ValueError("Mismatched isomer key index")
            positions = self.key_rows.searchsorted(removed)
            in_range = positions < len(self.key_rows)
            hits = positions[in_range]
            key_deletion = _RowDeletion(hits[self.key_rows[hits] == removed[in_range]])
            view.key_rows = _CompactColumn(self.key_rows, key_deletion, deletion)
            view.key_vals = _CompactColumn(self.key_vals, key_deletion)
        return view

    def physical_row(self, row: int) -> int:
        """Return the original source ordinal for a selected row."""
        if not 0 <= row < len(self.ik14):
            raise IndexError("Isomer row out of bounds")
        return row if self._deletion is None else self._deletion.source(row)

    def _read_smiles(self, row: int) -> str:
        if self._deletion is not None:
            row = self.physical_row(row)
        a = int(self.smiles_off[row])
        b = int(self.smiles_off[row + 1])
        return bytes(self.smiles_heap[a:b]).decode("ascii", errors="ignore")

    def compute_a1_prior_slice(self, r_start: int, r_end: int) -> np.ndarray:
        m = max(0, int(r_end) - int(r_start))
        if m == 0 or self.a1_u8 is None:
            return np.zeros(m, dtype=np.float64)
        u = np.asarray(self.a1_u8[r_start:r_end], dtype=np.uint8)
        lit = np.log1p(np.minimum(self._u8_to_count[u[:, 0]], 10000.0))
        syn = np.log1p(np.minimum(self._u8_to_count[u[:, 1]], 50.0))
        cid = np.log1p(np.minimum(self._u8_to_count[u[:, 3]], 50.0))
        return 0.06 * lit + 0.65 * syn + 0.51 * cid

    def query_spec2fp_op_mass_seeds(
        self,
        target_mass: float,
        spec2fp_scorer: Spec2FPv4WindowScorer,
        spec2fp_enc: QuerySpec2FPEncoding,
        *,
        op_deltas: Sequence[float] | None = None,
        tol_da: float = 0.015,
        top_k: int = 16,
        max_rows_per_delta: int = 256,
        max_total_rows: int = 4096,
    ) -> list[tuple[str, float]]:
        """Equal per-delta whole-DB Spec2FP-v4 op-mass-locked ADM seed query."""
        if self.fp_u64 is None or top_k <= 0 or not math.isfinite(float(target_mass)):
            return []
        deltas = ADM_SIGNED_OP_MASS_DELTAS if op_deltas is None else tuple(float(d) for d in op_deltas)
        tm = float(target_mass)
        tol = float(tol_da)
        per_delta = min(int(max_rows_per_delta), max(32, int(max_total_rows) // max(1, len(deltas))))
        row_chunks: list[np.ndarray] = []
        for dm in deltas:
            center = tm - dm
            if center <= 10.0:
                continue
            g_lo = int(np.searchsorted(self.group_mass, center - tol, side="left"))
            g_hi = int(np.searchsorted(self.group_mass, center + tol, side="right"))
            if g_hi <= g_lo:
                continue
            r0 = int(self.group_off[g_lo])
            r1 = int(self.group_off[g_hi])
            if r1 <= r0:
                continue
            n_slice = r1 - r0
            if n_slice <= per_delta:
                cand_r = np.arange(r0, r1, dtype=np.int64)
            else:
                fl = np.asarray(self.flags[r0:r1], dtype=np.uint8)
                np_loc = np.flatnonzero((fl & 6) != 0)
                if np_loc.size >= per_delta:
                    pri = self.compute_a1_prior_slice(r0, r1)[np_loc]
                    top_p = np.argpartition(pri, -per_delta)[-per_delta:]
                    cand_r = r0 + np_loc[top_p].astype(np.int64)
                else:
                    pri = self.compute_a1_prior_slice(r0, r1) + np.where((fl & 6) != 0, 10.0, 0.0)
                    top_p = np.argpartition(pri, -per_delta)[-per_delta:]
                    cand_r = r0 + top_p.astype(np.int64)
            row_chunks.append(cand_r)
        if not row_chunks:
            return []
        all_rows = np.unique(np.concatenate(row_chunks))
        if all_rows.size > int(max_total_rows):
            pick = np.linspace(0, all_rows.size - 1, int(max_total_rows), dtype=np.int64)
            all_rows = all_rows[pick]
        fp_slice = np.asarray(self.fp_u64[all_rows], dtype=np.uint64)
        scores = spec2fp_scorer.score_fp_u64(spec2fp_enc, fp_slice).astype(np.float64)
        k = min(int(top_k), int(all_rows.size))
        top_loc = np.argpartition(scores, -k)[-k:] if all_rows.size > k else np.arange(all_rows.size, dtype=np.int64)
        pairs: list[tuple[str, float]] = []
        seen_s: set[str] = set()
        for loc in sorted(top_loc.tolist(), key=lambda i: (-float(scores[i]), int(all_rows[i]))):
            smi = self._read_smiles(int(all_rows[loc]))
            if smi and smi not in seen_s:
                seen_s.add(smi)
                pairs.append((smi, float(scores[loc])))
        return pairs

    def query_tanimoto_guided_op_mass_seeds(
        self,
        ref_smiles: Sequence[str],
        target_neutral_mass: float,
        deltas: Sequence[float],
        *,
        top_k_per_delta: int = 12,
        ppm_tol: float = 12.0,
        exclude_mks: set[str] | None = None,
        mk_fn: Any = None,
        max_rows_per_delta: int = 150_000,
        ref_fp_u64: np.ndarray | None = None,
        ref_fp_pop: np.ndarray | None = None,
    ) -> dict[float, list[tuple[str, str, float]]]:
        """Search ``target_neutral_mass - delta ± ppm_tol`` windows and rank by exact max Morgan Tanimoto to ``ref_smiles``."""
        return query_tanimoto_guided_op_mass_seeds_for_retriever(
            self,
            ref_smiles,
            target_neutral_mass,
            deltas,
            top_k_per_delta=top_k_per_delta,
            ppm_tol=ppm_tol,
            exclude_mks=exclude_mks,
            mk_fn=mk_fn,
            max_rows_per_delta=max_rows_per_delta,
            ref_fp_u64=ref_fp_u64,
            ref_fp_pop=ref_fp_pop,
        )

    def retrieve(
        self,
        bag: CleanQueryBag,
        *,
        curated: CuratedCatalogue,
        ppm_tol: float = 20.0,
        ppm_offset: float = 0.0,
        sigma_ppm: float = 2.0,
        max_db_candidates: int = 256,
        formula_mass_cov: float = 0.995,
        min_formulas: int = 15,
        nb_fp_u64: np.ndarray | None = None,
        nb_fp_pop: np.ndarray | None = None,
        nb_sims: np.ndarray | None = None,
        iso_obs: Any = None,
        top_formulas_out: list[str] | None = None,
        spec2fp_scorer: Spec2FPv4WindowScorer | None = None,
        spec2fp_enc: QuerySpec2FPEncoding | None = None,
        mk_fn: Any = None,
        dynamic_k: bool = True,
        dynamic_k_max: int = 384,
        precursor_hyp_cfg: PrecursorHypConfig | None = None,
    ) -> list[dict[str, Any]]:
        """Stage-1 Precursor-Hypothesis Union (``{declared, [M]+, Na<->H, M-1, M-2}``)."""
        hyp_cfg = precursor_hyp_cfg if precursor_hyp_cfg is not None else PrecursorHypConfig(enable_alt_hypotheses=True)
        hyps = generate_precursor_hypotheses(
            neutral_mass=bag.neutral_mass,
            precursor_mz=bag.precursor_mz,
            adduct=bag.adduct,
            neutral_mass_clusters=bag.neutral_mass_clusters if bag.neutral_mass_clusters else (),
            cfg=hyp_cfg,
        )
        decl_hyps = [h for h in hyps if not h.is_alt]
        alt_hyps = [h for h in hyps if h.is_alt]
        if not decl_hyps:
            return []

        out_all: list[dict[str, Any]] = []
        seen_rows: set[int] = set()
        decl_sret_stats_list: list[tuple[float, float, float]] = []

        for dh in decl_hyps:
            sub = self._retrieve_single_mass(
                bag,
                dh.neutral_mass,
                curated=curated,
                ppm_tol=ppm_tol,
                ppm_offset=ppm_offset,
                sigma_ppm=sigma_ppm,
                max_db_candidates=max_db_candidates,
                formula_mass_cov=formula_mass_cov,
                min_formulas=min_formulas,
                nb_fp_u64=nb_fp_u64,
                nb_fp_pop=nb_fp_pop,
                nb_sims=nb_sims,
                iso_obs=iso_obs,
                top_formulas_out=top_formulas_out,
                spec2fp_scorer=spec2fp_scorer,
                spec2fp_enc=spec2fp_enc,
                mk_fn=mk_fn,
                dynamic_k=dynamic_k,
                dynamic_k_max=dynamic_k_max,
                decl_sret_stats_out=decl_sret_stats_list,
            )
            for row in sub:
                r_id = int(row.get("_isomer_row", -1))
                if r_id >= 0 and r_id in seen_rows:
                    continue
                if r_id >= 0:
                    seen_rows.add(r_id)
                out_all.append(row)

        if alt_hyps:
            decl_stats = decl_sret_stats_list[0] if decl_sret_stats_list else None
            for ah in alt_hyps:
                alt_sub = retrieve_alt_hypothesis_rows(
                    self,
                    ah,
                    curated=curated,
                    ppm_tol=ppm_tol,
                    ppm_offset=ppm_offset,
                    sigma_ppm=sigma_ppm,
                    spec2fp_scorer=spec2fp_scorer,
                    spec2fp_enc=spec2fp_enc,
                    decl_sret_stats=decl_stats,
                    mk_fn=mk_fn,
                    seen_rows=seen_rows,
                )
                out_all.extend(alt_sub)

        # Assembly canonicalizes every selected drawing after proposal selection.
        # Prime only the exact lookup. Custom resolvers and row hints stay untouched.
        if type(mk_fn) is CachedMetricKeys:
            mk_fn.prefetch(row["smiles"] for row in out_all)
        return out_all

    def _retrieve_single_mass(
        self,
        bag: CleanQueryBag,
        nm_raw: float,
        *,
        curated: CuratedCatalogue,
        ppm_tol: float = 20.0,
        ppm_offset: float = 0.0,
        sigma_ppm: float = 2.0,
        max_db_candidates: int = 256,
        formula_mass_cov: float = 0.995,
        min_formulas: int = 15,
        nb_fp_u64: np.ndarray | None = None,
        nb_fp_pop: np.ndarray | None = None,
        nb_sims: np.ndarray | None = None,
        iso_obs: Any = None,
        top_formulas_out: list[str] | None = None,
        spec2fp_scorer: Spec2FPv4WindowScorer | None = None,
        spec2fp_enc: QuerySpec2FPEncoding | None = None,
        mk_fn: Any = None,
        dynamic_k: bool = True,
        dynamic_k_max: int = 384,
        decl_sret_stats_out: list[tuple[float, float, float]] | None = None,
    ) -> list[dict[str, Any]]:
        nm = recalibrate_mass(float(nm_raw), ppm_offset)
        dm = max(0.004, nm * ppm_tol * 1e-6)
        g_lo = int(np.searchsorted(self.group_mass, nm - dm, side="left"))
        g_hi = int(np.searchsorted(self.group_mass, nm + dm, side="right"))
        n_groups = g_hi - g_lo
        if n_groups <= 0:
            return []

        gf_slice = np.asarray(self.group_formula[g_lo:g_hi], dtype=np.int16)
        n_iso = (self.group_off[g_lo + 1 : g_hi + 1] - self.group_off[g_lo:g_hi]).astype(np.int64)
        formulas_str = [elem16_to_hill(gf_slice[i]) for i in range(n_groups)]
        g_masses = np.asarray(self.group_mass[g_lo:g_hi], dtype=np.float64)

        log_p_dp_group = np.zeros(n_groups, dtype=np.float64)
        ad_scans = [sc for sc in bag.scans if sc.adduct == bag.adduct and sc.clean_mzs.size > 0]
        if not ad_scans:
            ad_scans = [sc for sc in bag.scans if sc.clean_mzs.size > 0]
        mzs_cat: list[np.ndarray] = []
        ints_cat: list[np.ndarray] = []
        ces_cat: list[np.ndarray] = []
        ad_pmzs: list[float] = []
        for sc in ad_scans:
            mzs_cat.append(sc.clean_mzs)
            ints_cat.append(sc.clean_ints)
            ce_val = float(np.mean(sc.ce_ev)) if sc.ce_ev else float("nan")
            ces_cat.append(np.full(sc.clean_mzs.size, ce_val, dtype=np.float64))
            if sc.precursor_mz is not None:
                ad_pmzs.append(float(sc.precursor_mz))
        dp_pmz = float(np.median(ad_pmzs)) if ad_pmzs else bag.precursor_mz

        if mzs_cat and dp_pmz is not None and n_groups > 1:
            p_mzs = np.concatenate(mzs_cat)
            p_ints = np.concatenate(ints_cat)
            p_ces = np.concatenate(ces_cat)
            dp_res = score_candidate_formulas(
                p_mzs,
                p_ints,
                float(dp_pmz),
                formulas_str,
                peak_ces=p_ces if np.isfinite(p_ces).any() else None,
                adduct=bag.adduct,
                iso_obs=iso_obs,
                n_iso=n_iso,
                delta_ppm_offset=ppm_offset,
                dp_cfg=SiriusDPConfig(max_peaks=32),
                post_cfg=FormulaPosteriorConfig(eps=max(1e-5, 1.0 - formula_mass_cov)),
                cand_elem16=gf_slice,
            )
            dp_post = np.asarray(dp_res.allocation.all_posteriors, dtype=np.float64)
            log_p_dp_group = np.log(np.clip(dp_post, 1e-6, 1.0))
            order = np.argsort(-dp_post)
            cum = np.cumsum(dp_post[order])
            cut = int(np.searchsorted(cum, formula_mass_cov, side="left")) + 1
            selected_g_local = order[: min(n_groups, max(min_formulas, cut))]
        else:
            order = np.argsort(np.abs(g_masses - nm))
            selected_g_local = order[: min(n_groups, max(min_formulas, 32))]

        if top_formulas_out is not None:
            for gl in selected_g_local.tolist():
                f_s = formulas_str[int(gl)]
                if f_s and f_s not in top_formulas_out:
                    top_formulas_out.append(f_s)

        pmz_scans = [(float(s.precursor_mz), s.adduct) for s in bag.scans if s.precursor_mz is not None]
        if pmz_scans:
            log_p_ppm_group = np.asarray(
                log_p_ppm_bag(
                    [p for p, _ in pmz_scans],
                    g_masses,
                    [a for _, a in pmz_scans],
                    delta_ppm_offset=ppm_offset,
                    sigma_ppm=sigma_ppm,
                ),
                dtype=np.float64,
            )
        else:
            ppm_err = (g_masses - nm) / max(nm, 1.0) * 1e6
            log_p_ppm_group = -0.5 * (ppm_err / max(float(sigma_ppm), 0.5)) ** 2

        curated_meta_by_row: dict[int, tuple[bool, float]] = {}
        ik_map = curated.prior_by_ik14_bytes
        for gl in range(n_groups):
            r0 = int(self.group_off[g_lo + gl])
            r1 = int(self.group_off[g_lo + gl + 1])
            if r1 <= r0:
                continue
            fl = np.asarray(self.flags[r0:r1], dtype=np.uint8)
            iks = self.ik14[r0:r1]
            if ik_map:
                for off_i in range(r1 - r0):
                    hit = ik_map.get(bytes(iks[off_i]))
                    is_np_flag = (int(fl[off_i]) & 6) != 0
                    if hit is not None or is_np_flag:
                        curated_meta_by_row[r0 + off_i] = (
                            (hit[0] if hit is not None else False) or is_np_flag,
                            max(hit[1] if hit is not None else 0.0, 1.0 if is_np_flag else 0.0),
                        )
            else:
                for off_i in np.flatnonzero((fl & 6) != 0).tolist():
                    curated_meta_by_row[r0 + off_i] = (True, 1.0)

        r_start = int(self.group_off[g_lo])
        r_end = int(self.group_off[g_hi])
        m_win = r_end - r_start
        if m_win <= 0:
            return []

        s_ret_window: np.ndarray | None = None
        if spec2fp_scorer is not None and spec2fp_enc is not None and self.fp_u64 is not None:
            s_ret_window = spec2fp_scorer.score_fp_u64(spec2fp_enc, self.fp_u64[r_start:r_end])
            if decl_sret_stats_out is not None and s_ret_window.size > 0:
                sr_f = np.where(np.isfinite(s_ret_window), np.asarray(s_ret_window, dtype=np.float64), 0.0)
                decl_sret_stats_out.append((float(np.mean(sr_f)), max(float(np.std(sr_f)), 0.5), float(np.max(sr_f))))
        a1_prior_window = self.compute_a1_prior_slice(r_start, r_end)

        s_ana_window: np.ndarray | None = None
        if (
            self.fp_u64 is not None
            and nb_fp_u64 is not None
            and nb_fp_pop is not None
            and nb_sims is not None
            and nb_fp_u64.shape[0] > 0
        ):
            s_ana_window = np.zeros(m_win, dtype=np.float64)
            if m_win <= 4096:
                cand_fp = np.asarray(self.fp_u64[r_start:r_end], dtype=np.uint64)
                cand_pop = np.bitwise_count(cand_fp).sum(axis=1).astype(np.int32)
                s_ana_m, s_ana_x = tanimoto_sim_weighted_and_max(cand_fp, cand_pop, nb_fp_u64, nb_fp_pop, nb_sims)
                s_ana_window = 0.5 * np.where(np.isfinite(s_ana_m), s_ana_m, 0.0) + 0.5 * np.where(np.isfinite(s_ana_x), s_ana_x, 0.0)
            else:
                g_lens = np.maximum(0, np.diff(np.asarray(self.group_off[g_lo : g_hi + 1], dtype=np.int64)))
                pre_sc = (
                    (np.asarray(s_ret_window, dtype=np.float64) if s_ret_window is not None else 0.0)
                    + 0.6 * np.repeat(np.clip(log_p_dp_group, -14.0, 0.0), g_lens)
                    + 0.5 * np.repeat(np.clip(log_p_ppm_group, -12.0, 0.0), g_lens)
                    + 0.8 * np.clip(a1_prior_window / 5.0, 0.0, 1.0)
                )
                top_loc = np.argpartition(pre_sc, -4096)[-4096:]
                cand_fp = np.asarray(self.fp_u64[r_start + top_loc], dtype=np.uint64)
                cand_pop = np.bitwise_count(cand_fp).sum(axis=1).astype(np.int32)
                s_ana_m, s_ana_x = tanimoto_sim_weighted_and_max(cand_fp, cand_pop, nb_fp_u64, nb_fp_pop, nb_sims)
                s_ana_window[top_loc] = 0.5 * np.where(np.isfinite(s_ana_m), s_ana_m, 0.0) + 0.5 * np.where(np.isfinite(s_ana_x), s_ana_x, 0.0)

        all_items = stage1_window_select(
            r_start=r_start,
            r_end=r_end,
            group_off_window=np.asarray(self.group_off[g_lo : g_hi + 1], dtype=np.int64),
            a1_prior_window=a1_prior_window,
            curated_meta_by_row=curated_meta_by_row,
            s_ret_window=s_ret_window,
            log_p_dp_group=log_p_dp_group,
            log_p_ppm_group=log_p_ppm_group,
            s_ana_window=s_ana_window,
            ik14_window=self.ik14[r_start:r_end],
            ik14_to_mk=curated.ik14_to_mk,
            read_smiles_fn=self._read_smiles,
            mk_fn=mk_fn,
            excluded_row_set=None,
            max_db_candidates=max_db_candidates,
            dynamic_k=dynamic_k,
            dynamic_k_max=dynamic_k_max,
        )

        out: list[dict[str, Any]] = []
        for r_abs, gl, is_np_v, nc_v, s_ret_v in all_items:
            smi = self._read_smiles(r_abs)
            if not smi:
                continue
            ik_str = bytes(self.ik14[r_abs]).decode("ascii", errors="ignore")
            mk_hint = ""
            if self.key_rows is not None and self.key_vals is not None and self.key_rows.size > 0:
                pos = int(np.searchsorted(self.key_rows, r_abs))
                if pos < self.key_rows.size and int(self.key_rows[pos]) == r_abs:
                    mk_hint = bytes(self.key_vals[pos]).decode("ascii", errors="ignore")
            mk_resolved = (mk_hint or curated.ik14_to_mk.get(ik_str, "") or ik_str)[:14]
            pc_lit = 0.0
            syn = 0.0
            n_cids = 0.0
            patents = 0.0
            org_cnt = 0.0
            in_coco = 0.0
            in_lot = 0.0
            if self.a1_context is None and self.a1_u8 is not None and r_abs < self.a1_u8.shape[0]:
                u = self.a1_u8[r_abs]
                pc_lit = float(self._u8_to_count[int(u[0])])
                syn = float(self._u8_to_count[int(u[1])])
                patents = float(self._u8_to_count[int(u[2])]) if len(u) > 2 else 0.0
                n_cids = float(self._u8_to_count[int(u[3])]) if len(u) > 3 else 0.0
                in_coco = 1.0 if (len(u) > 4 and int(u[4]) > 0) else 0.0
                in_lot = 1.0 if (len(u) > 5 and int(u[5]) > 0) else 0.0
                org_cnt = float(self._u8_to_count[int(u[6])]) if len(u) > 6 else 0.0
                if in_coco > 0.5 or in_lot > 0.5:
                    is_np_v = True
            cand_dict: dict[str, Any] = {
                "smiles": smi,
                "metric_key": mk_resolved,
                "ik14": ik_str,
                "formula": formulas_str[gl],
                "exact_mass": float(self.group_mass[g_lo + gl]),
                "in_coconut_or_lotus": 1.0 if is_np_v else 0.0,
                "in_coconut": in_coco,
                "in_lotus": in_lot,
                "n_curated_dbs": float(nc_v),
                "pc_lit": pc_lit,
                "synonyms": syn,
                "n_cids": n_cids,
                "patents": patents,
                "organism_count": org_cnt,
                "is_c3": 0.0,
                "_isomer_row": r_abs,
            }
            if s_ret_v is not None:
                cand_dict["s_ret"] = float(s_ret_v)
            tag_declared_candidate(cand_dict, adduct=bag.adduct, neutral_mass=nm_raw)
            out.append(cand_dict)
        if self.a1_context and out:
            a1.populate(out, self)
        return out
