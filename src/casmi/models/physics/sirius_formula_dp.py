"""SIRIUS-style Soft-Tree DAG DP formula posterior & candidate budget allocator.

Scores candidate molecular formulas within ``±20 ppm`` of a query precursor m/z
at millisecond CPU cost by combining:

1. **Single-pass subformula decomposition:** Computes the union of candidate-dominated
   heteroatom sub-vectors ``(N, O, P, S, F, Cl, Br, I)``, solves ``(C, H)`` in closed
   form via exact mass-defect arithmetic (``m_C = 12.0`` exact, ``m_H = 1 + δ_H``),
   enforces Senior/RDBE valence validity (``RDBE >= -0.5``), and tests subset inclusion
   ``sub <= F_ion`` vectorized across all candidate formulas at once.
2. **Descending-mass Soft-Tree DAG DP:** Orders matched ``(peak, subformula)`` nodes in
   descending mass order (guaranteed DAG) and evaluates the soft fragmentation tree
   recurrence vectorized across all candidate formulas simultaneously:

       V(f) = node_score(f) + logsumexp_{g ⊃ f} [ edge_score(g -> f) + log_sigmoid(V(g)) ]
       S_frag(F) = sum_{peaks p} softplus(logsumexp_{f explaining p} V(f))

   with Gaussian/erfc mass-error scoring, Pareto noise log-odds per peak, fragment
   mass/size term, log-normal neutral-loss size, common-loss bonus table (H2O, CO, CO2,
   NH3, CH3, CH2O, C2H2O, HCOOH, SO3, hexose, pentose, deoxyhexose), per-edge penalty,
   and collision-energy (CE) monotonicity penalty.
3. **Null-shift bias correction:** Subtracts the expected ``S_frag(F)`` on mass-shifted
   decoy peak lists (``mz + 1.37 Da``, ``mz - 1.37 Da``) so element-rich or larger
   formulas cannot win merely by accumulating random subformula matches.
4. **Posterior budget allocation (`allocate_formula_budget`):** Combines corrected
   fragmentation evidence with precursor ``log_p_ppm``, ``log_p_iso``, and isomer-count
   prior ``log1p(n_iso(F))`` via softmax, returning the minimal formula set covering
   ``>= 1 - eps`` (default ``99.9%``) posterior mass together with per-formula budgets.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from scipy.special import log_ndtr

from casmi.chem import ELECTRON, MONOISOTOPIC, Adduct, formula_mass, parse_adduct, parse_formula
from casmi.physics.precursor_iso_ppm import (
    ELEM11_NAMES,
    IsotopeLikelihoodConfig,
    PrecursorIsotopeObs,
    log_p_iso_batch,
    log_p_ppm,
)

# Canonical 10-element order matching ELEM11[:10].
ELEM10_NAMES: tuple[str, ...] = ELEM11_NAMES[:10]
ELEM10_INDEX: dict[str, int] = {e: i for i, e in enumerate(ELEM10_NAMES)}
ELEM10_MASSES: np.ndarray = np.array([MONOISOTOPIC[e] for e in ELEM10_NAMES], dtype=np.float64)
ELEM16_NAMES: tuple[str, ...] = (
    "C", "H", "N", "O", "P", "S", "F", "Cl", "Br", "I", "Si", "B", "Se", "Na", "K", "As",
)
ELEM16_MASSES: np.ndarray = np.array([MONOISOTOPIC[e] for e in ELEM16_NAMES], dtype=np.float64)

_HET8_NAMES: tuple[str, ...] = ELEM10_NAMES[2:]
_HET8_MASSES: np.ndarray = ELEM10_MASSES[2:].copy()
_M_C: float = MONOISOTOPIC["C"]  # 12.0 exact
_M_H: float = MONOISOTOPIC["H"]  # 1.00782503223
_DELTA_H: float = _M_H - 1.0  # 0.00782503223

# Exact bit-packing strides for fast O(1) neutral-loss table lookup (valid when counts <= 15).
_LOSS_PACK_MAX: int = 15
_LOSS_PACK_SHIFTS: np.ndarray = np.arange(10, dtype=np.int64) * 4

# Default common neutral-loss bonus table (nats).
DEFAULT_COMMON_LOSS_BONUSES: dict[str, float] = {
    "H2O": 2.2,
    "CO": 2.0,
    "CO2": 2.0,
    "NH3": 1.8,
    "CH3": 1.4,
    "CH2O": 1.5,
    "C2H2O": 1.6,
    "CH2O2": 1.7,      # HCOOH (formic acid)
    "SO3": 2.0,
    "C6H10O5": 2.8,    # hexose (anhydroglucose)
    "C5H8O4": 2.5,     # pentose
    "C6H10O4": 2.6,    # deoxyhexose (rhamnose)
}


def _formula_to_elem10_vec(formula: str | Mapping[str, int] | np.ndarray) -> np.ndarray:
    """Convert a Hill formula string, count dict, or array to int16 ``(10,)`` ELEM10 counts."""
    if isinstance(formula, np.ndarray):
        arr = np.asarray(formula, dtype=np.int16)
        if arr.shape[-1] == 11:
            return arr[..., :10].copy()
        if arr.shape[-1] == 10:
            return arr.copy()
        raise ValueError(f"Expected trailing dim 10 or 11, got {arr.shape}")
    counts = parse_formula(formula) if isinstance(formula, str) else dict(formula)
    vec = np.zeros(10, dtype=np.int16)
    for elem, n in counts.items():
        idx = ELEM10_INDEX.get(elem)
        if idx is not None:
            vec[idx] = int(n)
    return vec


def _pack_loss_keys(vecs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pack ``(..., 10)`` non-negative element vectors into int64 keys for common-loss lookup."""
    in_range = np.all((vecs >= 0) & (vecs <= _LOSS_PACK_MAX), axis=-1)
    clamped = np.clip(vecs, 0, _LOSS_PACK_MAX).astype(np.int64, copy=False)
    keys = np.sum(clamped << _LOSS_PACK_SHIFTS, axis=-1, dtype=np.int64)
    return keys, in_range


def _compile_common_loss_table(
    bonuses: Mapping[str, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Compile a mapping of neutral-loss formula -> bonus into sorted ``(keys, values)``."""
    if not bonuses:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
    vecs = np.stack([_formula_to_elem10_vec(f) for f in bonuses], axis=0)
    keys, in_range = _pack_loss_keys(vecs)
    if not np.all(in_range):
        raise ValueError(f"Common loss counts exceed packing limit {_LOSS_PACK_MAX}")
    vals = np.array([float(v) for v in bonuses.values()], dtype=np.float64)
    order = np.argsort(keys)
    return keys[order], vals[order]


@dataclass(frozen=True)
class SiriusDPConfig:
    """Physical and algorithmic parameters for the SIRIUS-style Soft-Tree DAG DP."""

    # Peak filtering & subformula decomposition
    max_peaks: int = 40
    min_peak_mz: float = 30.0
    frag_ppm_tol: float = 10.0
    frag_min_da_tol: float = 0.001
    max_subformulas_per_peak: int = 32
    max_het_vectors: int = 20_000
    min_rdbe: float = -0.5

    # Node score terms
    sigma_ppm: float = 3.0
    min_sigma_da: float = 0.0005
    pareto_x_min: float = 0.005
    pareto_alpha: float = 0.60
    frag_mass_weight: float = 0.45
    frag_mass_scale: float = 100.0
    node_offset: float = 0.0

    # Edge score terms
    loss_lognorm_mu: float = math.log(60.0)
    loss_lognorm_sigma: float = 1.0
    loss_size_weight: float = 0.50
    edge_penalty: float = 1.10
    ce_mono_weight: float = 1.50
    ce_scale: float = 10.0
    common_loss_bonuses: Mapping[str, float] | None = None

    # Null-shift bias correction (Da)
    null_shifts: tuple[float, ...] = (1.37, -1.37)


@dataclass(frozen=True)
class FormulaPosteriorConfig:
    """Weights and truncation parameters for ``allocate_formula_budget``."""

    w_frag: float = 1.0
    w_ppm: float = 1.0
    w_iso: float = 1.0
    w_prior: float = 0.5
    ppm_sigma: float = 3.0
    ppm_df: float = 4.0
    eps: float = 1e-3
    total_budget: int = 200
    min_per_formula: int = 1
    cap_by_n_iso: bool = True
    max_formulas: int | None = None


@dataclass(frozen=True)
class SubformulaDecomposition:
    """Result of single-pass subformula decomposition across a peak list."""

    # All arrays are sorted by descending exact fragment neutral mass.
    peak_idx: np.ndarray        # (N,) int32 index into the filtered peak list
    elem10: np.ndarray          # (N, 10) int16 subformula element counts
    exact_mass: np.ndarray      # (N,) float64 exact neutral mass of subformula
    mass_err_da: np.ndarray     # (N,) float64 |peak_neutral_mass - exact_mass|
    rdbe: np.ndarray            # (N,) float64 ring & double-bond equivalents
    sub_in_cand: np.ndarray     # (N, K) bool subset inclusion mask (sub <= F_ion[k])


@dataclass(frozen=True)
class FormulaBudgetAllocation:
    """Minimal posterior-mass formula set and per-formula candidate budgets."""

    selected_indices: np.ndarray       # (M,) int64 candidate indices in descending posterior order
    selected_formulas: tuple[str, ...] # (M,) selected formula strings
    selected_posteriors: np.ndarray    # (M,) float64 posterior probabilities
    selected_budgets: np.ndarray       # (M,) int64 allocated candidate budgets
    cumulative_mass: float             # sum(selected_posteriors)
    all_log_posteriors: np.ndarray     # (K,) float64 log P(F | Bag) in original candidate order
    all_posteriors: np.ndarray         # (K,) float64 P(F | Bag) in original candidate order
    all_logits: np.ndarray             # (K,) float64 unnormalized log-scores in original order


@dataclass(frozen=True)
class FormulaDPResult:
    """End-to-end formula scoring and budget allocation result for a query bag."""

    formulas: tuple[str, ...]
    s_frag_raw: np.ndarray       # (K,) float64 raw soft-tree DP fragmentation score
    s_frag_null: np.ndarray      # (K,) float64 mean decoy-shifted DP score
    s_frag_corr: np.ndarray      # (K,) float64 null-corrected fragmentation score
    log_p_ppm: np.ndarray        # (K,) float64 precursor mass accuracy log-likelihood
    log_p_iso: np.ndarray        # (K,) float64 precursor isotope log-likelihood
    allocation: FormulaBudgetAllocation
    n_peaks_used: int
    n_subformulas_real: int
    n_subformulas_null: int


def compute_rdbe(elem10: np.ndarray) -> np.ndarray:
    """Compute RDBE = C - 0.5*(H + F + Cl + Br + I) + 0.5*(N + P) + 1.0."""
    e = np.asarray(elem10, dtype=np.float64)
    return (
        e[..., 0]
        - 0.5 * (e[..., 1] + e[..., 6] + e[..., 7] + e[..., 8] + e[..., 9])
        + 0.5 * (e[..., 2] + e[..., 4])
        + 1.0
    )


def _adduct_ion_transform(
    cand_elem10: np.ndarray,
    adduct: str | None,
) -> tuple[np.ndarray, int, float, Adduct | None]:
    """Map neutral candidate formulas ``(K, 10)`` to precursor ion formulas and mass offset.

    Returns ``(ion_elem10, charge, extra_carrier_mass, parsed_adduct)`` where
    ``extra_carrier_mass`` is the mass of any adduct atoms outside ``ELEM10`` (e.g. Na, K).
    """
    parsed = parse_adduct(adduct) if adduct else parse_adduct("[M+H]+")
    if parsed is None:
        return cand_elem10.astype(np.int16, copy=True), 1, 0.0, None

    ion = cand_elem10.astype(np.int16, copy=True)
    if parsed.n_mol != 1:
        ion = ion * np.int16(parsed.n_mol)

    extra_mass = 0.0
    for elem, delta in parsed.delta:
        idx = ELEM10_INDEX.get(elem)
        if idx is not None:
            ion[:, idx] = np.maximum(0, ion[:, idx] + np.int16(delta))
        else:
            extra_mass += MONOISOTOPIC[elem] * float(delta)
    return ion, int(parsed.charge), float(extra_mass), parsed


def _pareto_maximal_rows(arr: np.ndarray) -> np.ndarray:
    """Return unique rows of ``arr`` (int16, shape ``(K, D)``) not dominated by any other row."""
    if arr.shape[0] <= 1:
        return arr.copy()
    uniq = np.unique(arr, axis=0)
    if uniq.shape[0] <= 1:
        return uniq
    # Sort descending by L1 sum so potential dominators always appear earlier.
    order = np.argsort(-uniq.sum(axis=1), kind="mergesort")
    uniq = uniq[order]
    kept: list[np.ndarray] = []
    for row in uniq:
        if not kept:
            kept.append(row)
            continue
        kept_arr = np.asarray(kept, dtype=np.int16)
        if not np.any(np.all(row <= kept_arr, axis=1)):
            kept.append(row)
    return np.asarray(kept, dtype=np.int16)


def _enumerate_dominated_heteroatoms(
    ion_elem10: np.ndarray,
    max_mass: float,
    max_het_vectors: int = 20_000,
) -> np.ndarray:
    """Enumerate all unique heteroatom vectors ``h <= F_ion[k, 2:10]`` with ``mass(h) <= max_mass``.

    Uses Pareto-maximal candidate heteroatom upper bounds so sparse heteroatoms (P, S, F,
    Cl, Br, I) never cause a Cartesian explosion across unrelated candidate formulas.
    """
    if ion_elem10.shape[0] == 0 or max_mass < 0.0:
        return np.zeros((1, 8), dtype=np.int16)

    het_maxima = _pareto_maximal_rows(ion_elem10[:, 2:10])
    # Collect unique heteroatom vectors using a set of tuples (fast for <= 20k vectors).
    # For each Pareto-maximal bound, expand element-by-element with mass pruning.
    all_chunks: list[np.ndarray] = []
    total_seen = 0
    for bound in het_maxima:
        cur = np.zeros((1, 8), dtype=np.int16)
        cur_mass = np.zeros(1, dtype=np.float64)
        for j in range(8):
            ub = int(bound[j])
            if ub <= 0:
                continue
            mj = float(_HET8_MASSES[j])
            # Max count that can still fit under max_mass
            max_c = min(ub, int(math.floor((max_mass + 1e-9) / mj)))
            if max_c <= 0:
                continue
            counts = np.arange(max_c + 1, dtype=np.int16)
            new_masses = cur_mass[:, None] + counts[None, :] * mj
            keep_i, keep_c = np.nonzero(new_masses <= max_mass + 1e-9)
            if keep_i.size == 0:
                cur = np.empty((0, 8), dtype=np.int16)
                cur_mass = np.empty(0, dtype=np.float64)
                break
            nxt = cur[keep_i].copy()
            nxt[:, j] = counts[keep_c]
            cur = nxt
            cur_mass = new_masses[keep_i, keep_c]
            if cur.shape[0] > max_het_vectors:
                # Guardrail: keep lightest vectors if a pathological bound explodes.
                sel = np.argpartition(cur_mass, max_het_vectors)[:max_het_vectors]
                cur = cur[sel]
                cur_mass = cur_mass[sel]
        if cur.shape[0] > 0:
            all_chunks.append(cur)
            total_seen += cur.shape[0]

    if not all_chunks:
        return np.zeros((1, 8), dtype=np.int16)
    combined = np.concatenate(all_chunks, axis=0) if len(all_chunks) > 1 else all_chunks[0]
    uniq = np.unique(combined, axis=0)
    if uniq.shape[0] > max_het_vectors:
        masses = uniq.astype(np.float64) @ _HET8_MASSES
        sel = np.argpartition(masses, max_het_vectors)[:max_het_vectors]
        uniq = uniq[sel]
    return uniq


def decompose_peaks_single_pass(
    peak_neutral_masses: np.ndarray,
    ion_elem10: np.ndarray,
    *,
    ppm_tol: float = 10.0,
    min_da_tol: float = 0.001,
    min_rdbe: float = -0.5,
    max_subformulas_per_peak: int = 32,
    max_het_vectors: int = 20_000,
    het_vectors: np.ndarray | None = None,
) -> SubformulaDecomposition:
    """Single-pass vectorized subformula decomposition + candidate subset inclusion test.

    Given ``P`` target fragment neutral masses and ``K`` candidate precursor ion formulas
    ``ion_elem10`` of shape ``(K, 10)``, solves all valid ``ELEM10`` subformulas within
    ``max(mass * ppm_tol * 1e-6, min_da_tol)`` and ``RDBE >= min_rdbe`` in one pass, then
    computes the exact ``(N, K)`` boolean inclusion matrix ``sub <= ion_elem10[k]``.
    """
    masses = np.asarray(peak_neutral_masses, dtype=np.float64)
    ions = np.asarray(ion_elem10, dtype=np.int16)
    P = masses.shape[0]
    K = ions.shape[0]

    if P == 0 or K == 0:
        return SubformulaDecomposition(
            peak_idx=np.empty(0, dtype=np.int32),
            elem10=np.empty((0, 10), dtype=np.int16),
            exact_mass=np.empty(0, dtype=np.float64),
            mass_err_da=np.empty(0, dtype=np.float64),
            rdbe=np.empty(0, dtype=np.float64),
            sub_in_cand=np.empty((0, K), dtype=np.bool_),
        )

    tol_da = np.maximum(masses * (float(ppm_tol) * 1e-6), float(min_da_tol))
    max_target_mass = float(np.max(masses + tol_da))

    if het_vectors is None:
        het_vecs = _enumerate_dominated_heteroatoms(
            ions, max_target_mass, max_het_vectors=max_het_vectors
        )
    else:
        het_vecs = het_vectors
    het_masses = het_vecs.astype(np.float64) @ _HET8_MASSES

    # Filter heteroatom vectors that exceed max_target_mass (when reused across shifted lists)
    if het_vecs.shape[0] > 0:
        h_keep = het_masses <= max_target_mass + 1e-9
        if not np.all(h_keep):
            het_vecs = het_vecs[h_keep]
            het_masses = het_masses[h_keep]

    if het_vecs.shape[0] == 0:
        return SubformulaDecomposition(
            peak_idx=np.empty(0, dtype=np.int32),
            elem10=np.empty((0, 10), dtype=np.int16),
            exact_mass=np.empty(0, dtype=np.float64),
            mass_err_da=np.empty(0, dtype=np.float64),
            rdbe=np.empty(0, dtype=np.float64),
            sub_in_cand=np.empty((0, K), dtype=np.bool_),
        )

    u_c = int(np.max(ions[:, 0]))
    u_h = int(np.max(ions[:, 1]))

    # Closed-form (C, H) solver using m_C = 12.0 (exact) and m_H = 1.0 + _DELTA_H:
    #   12*C + H + _DELTA_H * H = K_int + _DELTA_H * H = rem ± tol_da
    # where K_int = 12*C + H is an integer in [ceil(rem - _DELTA_H*u_h - tol_da), floor(rem + tol_da)].
    rem = masses[:, None] - het_masses[None, :]  # (P, M_het)
    tol_2d = tol_da[:, None]

    # Upper bound on number of integer K_int offsets (typically 2 for u_h <= 127).
    max_dk = int(math.floor(_DELTA_H * u_h + 2.0 * float(np.max(tol_da)))) + 1
    k_hi_all = np.floor(rem + tol_2d).astype(np.int32)

    # Pre-check feasibility: rem >= -tol_da and rem <= 12*u_c + _M_H*u_h + tol_da
    max_ch_mass = _M_C * u_c + _M_H * u_h
    feasible = (rem >= -tol_2d) & (rem <= max_ch_mass + tol_2d)

    out_p: list[np.ndarray] = []
    out_e: list[np.ndarray] = []

    for dk in range(max_dk + 1):
        k_val = k_hi_all - dk
        # Only consider non-negative integer nominal masses K = 12*C + H
        diff = rem - k_val
        # Solve _DELTA_H * H in [diff - tol_2d, diff + tol_2d]
        h_lo = np.ceil((diff - tol_2d) / _DELTA_H).astype(np.int32)
        h_hi = np.floor((diff + tol_2d) / _DELTA_H).astype(np.int32)
        h_lo = np.maximum(h_lo, 0)
        h_hi = np.minimum(h_hi, u_h)

        hit_mask = feasible & (k_val >= 0) & (h_lo <= h_hi)
        pi, hi = np.nonzero(hit_mask)
        if pi.size == 0:
            continue

        kv = k_val[pi, hi]
        hl = h_lo[pi, hi]
        hh = h_hi[pi, hi]
        max_span = int(np.max(hh - hl))

        for dh in range(max_span + 1):
            hv = hl + dh
            in_span = hv <= hh
            if not np.any(in_span):
                continue
            rem_c = kv[in_span] - hv[in_span]
            div12 = (rem_c >= 0) & ((rem_c % 12) == 0)
            if not np.any(div12):
                continue
            cv = rem_c[div12] // 12
            c_ok = cv <= u_c
            if not np.any(c_ok):
                continue

            sel_p = pi[in_span][div12][c_ok]
            sel_h_idx = hi[in_span][div12][c_ok]
            sel_c = cv[c_ok].astype(np.int16)
            sel_h = hv[in_span][div12][c_ok].astype(np.int16)

            cand_e = np.empty((sel_p.size, 10), dtype=np.int16)
            cand_e[:, 0] = sel_c
            cand_e[:, 1] = sel_h
            cand_e[:, 2:10] = het_vecs[sel_h_idx]

            out_p.append(sel_p.astype(np.int32, copy=False))
            out_e.append(cand_e)

    if not out_p:
        return SubformulaDecomposition(
            peak_idx=np.empty(0, dtype=np.int32),
            elem10=np.empty((0, 10), dtype=np.int16),
            exact_mass=np.empty(0, dtype=np.float64),
            mass_err_da=np.empty(0, dtype=np.float64),
            rdbe=np.empty(0, dtype=np.float64),
            sub_in_cand=np.empty((0, K), dtype=np.bool_),
        )

    peak_idx = np.concatenate(out_p, axis=0)
    elem10 = np.concatenate(out_e, axis=0)

    # Filter non-empty, Senior/RDBE validity, and exact float64 mass tolerance.
    non_empty = np.sum(elem10, axis=1) > 0
    rdbe = compute_rdbe(elem10)
    exact_mass = elem10.astype(np.float64) @ ELEM10_MASSES
    mass_err_da = np.abs(masses[peak_idx] - exact_mass)
    valid = non_empty & (rdbe >= float(min_rdbe) - 1e-9) & (mass_err_da <= tol_da[peak_idx] + 1e-12)

    if not np.any(valid):
        return SubformulaDecomposition(
            peak_idx=np.empty(0, dtype=np.int32),
            elem10=np.empty((0, 10), dtype=np.int16),
            exact_mass=np.empty(0, dtype=np.float64),
            mass_err_da=np.empty(0, dtype=np.float64),
            rdbe=np.empty(0, dtype=np.float64),
            sub_in_cand=np.empty((0, K), dtype=np.bool_),
        )

    peak_idx = peak_idx[valid]
    elem10 = elem10[valid]
    exact_mass = exact_mass[valid]
    mass_err_da = mass_err_da[valid]
    rdbe = rdbe[valid]

    # Vectorized subset inclusion test across ALL K candidate formulas at once!
    # sub_in_cand[n, k] = all(elem10[n, :] <= ions[k, :])
    sub_in_cand = np.all(elem10[:, None, :] <= ions[None, :, :], axis=2)
    any_cand = np.any(sub_in_cand, axis=1)
    if not np.any(any_cand):
        return SubformulaDecomposition(
            peak_idx=np.empty(0, dtype=np.int32),
            elem10=np.empty((0, 10), dtype=np.int16),
            exact_mass=np.empty(0, dtype=np.float64),
            mass_err_da=np.empty(0, dtype=np.float64),
            rdbe=np.empty(0, dtype=np.float64),
            sub_in_cand=np.empty((0, K), dtype=np.bool_),
        )

    peak_idx = peak_idx[any_cand]
    elem10 = elem10[any_cand]
    exact_mass = exact_mass[any_cand]
    mass_err_da = mass_err_da[any_cand]
    rdbe = rdbe[any_cand]
    sub_in_cand = sub_in_cand[any_cand]

    # Cap subformulas per peak (keeping smallest mass error) to bound worst-case DP cost.
    if max_subformulas_per_peak > 0 and peak_idx.size > max_subformulas_per_peak:
        # Sort by (peak_idx, mass_err_da) to cheaply slice per peak if any peak exceeds cap.
        counts_per_peak = np.bincount(peak_idx, minlength=P)
        if np.any(counts_per_peak > max_subformulas_per_peak):
            keep_indices: list[np.ndarray] = []
            for p in np.flatnonzero(counts_per_peak > 0):
                idx_p = np.flatnonzero(peak_idx == p)
                if idx_p.size > max_subformulas_per_peak:
                    top = np.argpartition(mass_err_da[idx_p], max_subformulas_per_peak)[
                        :max_subformulas_per_peak
                    ]
                    idx_p = idx_p[top]
                keep_indices.append(idx_p)
            sel = np.concatenate(keep_indices, axis=0)
            peak_idx = peak_idx[sel]
            elem10 = elem10[sel]
            exact_mass = exact_mass[sel]
            mass_err_da = mass_err_da[sel]
            rdbe = rdbe[sel]
            sub_in_cand = sub_in_cand[sel]

    # Sort all nodes in descending exact_mass order (guaranteed DAG for g ⊃ f!).
    order = np.argsort(-exact_mass, kind="mergesort")
    return SubformulaDecomposition(
        peak_idx=peak_idx[order],
        elem10=elem10[order],
        exact_mass=exact_mass[order],
        mass_err_da=mass_err_da[order],
        rdbe=rdbe[order],
        sub_in_cand=sub_in_cand[order],
    )


def _lookup_common_loss_bonus(
    loss_vecs: np.ndarray,
    table_keys: np.ndarray,
    table_vals: np.ndarray,
) -> np.ndarray:
    """Vectorized O(log |table|) common neutral-loss bonus lookup."""
    if table_keys.size == 0 or loss_vecs.shape[0] == 0:
        return np.zeros(loss_vecs.shape[0], dtype=np.float64)
    keys, in_range = _pack_loss_keys(loss_vecs)
    out = np.zeros(loss_vecs.shape[0], dtype=np.float64)
    if not np.any(in_range):
        return out
    valid_keys = keys[in_range]
    pos = np.searchsorted(table_keys, valid_keys)
    matched = (pos < table_keys.size) & (table_keys[np.minimum(pos, table_keys.size - 1)] == valid_keys)
    if np.any(matched):
        idx_in_range = np.flatnonzero(in_range)[matched]
        out[idx_in_range] = table_vals[pos[matched]]
    return out


def _compute_edge_scores(
    loss_vecs: np.ndarray,
    loss_masses: np.ndarray,
    parent_ce: np.ndarray,
    child_ce: np.ndarray,
    cfg: SiriusDPConfig,
    table_keys: np.ndarray,
    table_vals: np.ndarray,
) -> np.ndarray:
    """Compute edge_score(g -> f) vectorized over a batch of edges."""
    # Log-normal neutral-loss size term
    log_m = np.log(np.maximum(loss_masses, 1.0))
    z_loss = (log_m - cfg.loss_lognorm_mu) / max(cfg.loss_lognorm_sigma, 1e-6)
    s_loss_size = -0.5 * cfg.loss_size_weight * (z_loss * z_loss)

    # Common neutral-loss bonus
    s_common = _lookup_common_loss_bonus(loss_vecs, table_keys, table_vals)

    # CE-monotonicity penalty: penalize child appearing at strictly lower CE than parent.
    # parent_ce == 0.0 (virtual precursor root) or non-finite CEs incur no penalty.
    valid_ce = (
        np.isfinite(parent_ce)
        & np.isfinite(child_ce)
        & (parent_ce > 0.0)
        & (child_ce > 0.0)
    )
    ce_deficit = np.where(valid_ce, np.maximum(0.0, parent_ce - child_ce), 0.0)
    s_ce = -cfg.ce_mono_weight * (ce_deficit / max(cfg.ce_scale, 1e-6))

    return s_loss_size + s_common - cfg.edge_penalty + s_ce


def _log_sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable log(sigmoid(x)) = -logaddexp(0, -x), mapping -inf -> -inf."""
    return -np.logaddexp(0.0, -x)


def _logsumexp_axis0(x: np.ndarray) -> np.ndarray:
    """Numerically stable logsumexp along axis 0, preserving -inf columns."""
    m = np.max(x, axis=0)
    finite = np.isfinite(m)
    out = np.full(m.shape, -np.inf, dtype=np.float64)
    if np.any(finite):
        mf = m[finite]
        out[finite] = mf + np.log(np.sum(np.exp(x[:, finite] - mf[None, :]), axis=0))
    return out


def score_soft_tree_dp(
    peak_mzs: np.ndarray,
    peak_rel_intens: np.ndarray,
    peak_ces: np.ndarray,
    ion_elem10: np.ndarray,
    decomp: SubformulaDecomposition,
    *,
    cfg: SiriusDPConfig | None = None,
) -> np.ndarray:
    """Evaluate descending-mass Soft-Tree DAG DP ``S_frag(F)`` for all ``K`` candidates at once.

    Args:
        peak_mzs: ``(P,)`` filtered MS2 peak m/z values.
        peak_rel_intens: ``(P,)`` peak intensities normalized to ``(0, 1]``.
        peak_ces: ``(P,)`` collision energy per peak (``0.0`` or ``nan`` if unknown).
        ion_elem10: ``(K, 10)`` int16 candidate precursor ion element counts.
        decomp: Output of :func:`decompose_peaks_single_pass` for these peaks.
        cfg: Optional :class:`SiriusDPConfig`.

    Returns:
        ``(K,)`` float64 array of raw soft-tree fragmentation scores ``S_frag(F)``.
    """
    c = cfg or SiriusDPConfig()
    K = ion_elem10.shape[0]
    N = decomp.peak_idx.shape[0]
    if K == 0 or N == 0:
        return np.zeros(K, dtype=np.float64)

    table_keys, table_vals = _compile_common_loss_table(
        c.common_loss_bonuses if c.common_loss_bonuses is not None else DEFAULT_COMMON_LOSS_BONUSES
    )

    # 1. Node scores (shared across all K candidates!)
    p_idx = decomp.peak_idx
    p_mz = peak_mzs[p_idx]
    p_rel = peak_rel_intens[p_idx]
    p_ce = peak_ces[p_idx]

    # Gaussian / erfc mass error: log(erfc(|err| / (sqrt(2)*sigma))) = log(2 * Phi(-z))
    sigma_da = np.maximum(p_mz * (c.sigma_ppm * 1e-6), c.min_sigma_da)
    z_err = decomp.mass_err_da / sigma_da
    s_mass = log_ndtr(-z_err) + math.log(2.0)

    # Pareto noise log-odds per peak (peaks <= x_min score 0)
    s_inten = np.where(
        p_rel > c.pareto_x_min,
        c.pareto_alpha * np.log(np.maximum(p_rel, c.pareto_x_min) / c.pareto_x_min),
        0.0,
    )

    # Fragment mass / size term
    s_size = c.frag_mass_weight * np.log1p(np.maximum(decomp.exact_mass, 0.0) / c.frag_mass_scale)
    node_score = s_mass + s_inten + s_size + c.node_offset

    # 2. Precompute strict fragment-to-fragment DAG edges (j -> i with j < i and f_j ⊃ f_i)
    # Since decomp is sorted by descending exact_mass, any strict superset has j < i.
    elem = decomp.elem10  # (N, 10)
    masses = decomp.exact_mass  # (N,)
    ion_masses = ion_elem10.astype(np.float64) @ ELEM10_MASSES  # (K,)
    active = decomp.sub_in_cand  # (N, K)

    # Pairwise strict subset test: parent j > child i in mass and elem[i] <= elem[j]
    # Because N is small (typically 10..250), vectorized upper-triangle check takes <0.2 ms.
    mass_gt = masses[:, None] > (masses[None, :] + 1e-6)  # (N, N), strictly upper triangular
    pj_all, pi_all = np.nonzero(mass_gt)
    if pj_all.size > 0:
        is_super = np.all(elem[pi_all] <= elem[pj_all], axis=1)
        pj = pj_all[is_super]
        pi = pi_all[is_super]
    else:
        pj = np.empty(0, dtype=np.intp)
        pi = np.empty(0, dtype=np.intp)

    # Group incoming parent indices & precomputed edge scores by child node i
    parents_by_child: list[np.ndarray] = [np.empty(0, dtype=np.intp) for _ in range(N)]
    edge_scores_by_child: list[np.ndarray] = [np.empty(0, dtype=np.float64) for _ in range(N)]
    if pi.size > 0:
        loss_vecs = elem[pj] - elem[pi]
        loss_masses = masses[pj] - masses[pi]
        e_scores = _compute_edge_scores(
            loss_vecs, loss_masses, p_ce[pj], p_ce[pi], c, table_keys, table_vals
        )
        # Group by child index pi
        order_i = np.argsort(pi, kind="mergesort")
        pi_s = pi[order_i]
        pj_s = pj[order_i]
        es_s = e_scores[order_i]
        uniq_i, starts, counts = np.unique(pi_s, return_index=True, return_counts=True)
        for u_i, st, cnt in zip(uniq_i, starts, counts):
            parents_by_child[int(u_i)] = pj_s[st : st + cnt]
            edge_scores_by_child[int(u_i)] = es_s[st : st + cnt]

    # 3. Precompute per-(node, candidate) log multiplicity of subformulas sharing the same peak.
    # Under Bayesian probability conservation, a candidate F with M_p(F) valid subformulas
    # explaining peak p assigns prior 1 / M_p(F) to each subformula (-log M_p(F)), preventing
    # element-rich formulas from inflating logsumexp via redundant subformula multiplicity.
    uniq_peaks = np.unique(p_idx)
    nodes_by_peak: list[np.ndarray] = [np.flatnonzero(p_idx == p) for p in uniq_peaks]
    log_peak_mult = np.zeros((N, K), dtype=np.float64)
    for nodes_p in nodes_by_peak:
        if nodes_p.size > 1:
            cnt_p = np.sum(active[nodes_p], axis=0, dtype=np.float64)  # (K,)
            log_m = np.log(np.maximum(cnt_p, 1.0))
            log_peak_mult[nodes_p, :] = log_m[None, :]

    # 4. Precompute ALL active root-to-fragment edges in ONE vectorized call!
    act_i, act_k = np.nonzero(active)
    root_edge_mat = np.full((N, K), -np.inf, dtype=np.float64)
    is_exact_root_mat = np.zeros((N, K), dtype=np.bool_)
    if act_i.size > 0:
        loss_from_root = ion_elem10[act_k] - elem[act_i]  # (E_root, 10), all >= 0
        loss_mass_root = ion_masses[act_k] - masses[act_i]  # (E_root,)
        exact_root = loss_mass_root <= 1e-6
        is_exact_root_mat[act_i, act_k] = exact_root

        re_vals = np.zeros(act_i.size, dtype=np.float64)
        proper = ~exact_root
        if np.any(proper):
            n_prop = int(np.sum(proper))
            re_vals[proper] = _compute_edge_scores(
                loss_from_root[proper],
                loss_mass_root[proper],
                np.zeros(n_prop, dtype=np.float64),
                p_ce[act_i[proper]],
                c,
                table_keys,
                table_vals,
            )
        root_edge_mat[act_i, act_k] = re_vals

    # 5. Single forward pass i = 0..N-1 vectorized across ALL K candidates!
    # Cache ls_V[i, k] = log_sigmoid(V[i, k]) - log_peak_mult[i, k] once per node i
    # so children never recompute log_sigmoid or subtract log_peak_mult repeatedly.
    V = np.full((N, K), -np.inf, dtype=np.float64)
    ls_V = np.full((N, K), -np.inf, dtype=np.float64)

    for i in range(N):
        cand_idx = np.flatnonzero(active[i])
        if cand_idx.size == 0:
            continue

        root_edge = root_edge_mat[i, cand_idx]
        p_list = parents_by_child[i]
        if p_list.size > 0:
            # Parents j < i with f_j ⊃ f_i; inactive parents have ls_V[j, k] = -inf.
            parent_terms = edge_scores_by_child[i][:, None] + ls_V[p_list][:, cand_idx]
            all_terms = np.empty((p_list.size + 1, cand_idx.size), dtype=np.float64)
            all_terms[0] = root_edge
            all_terms[1:] = parent_terms
            best_parent = _logsumexp_axis0(all_terms)
            exact_r = is_exact_root_mat[i, cand_idx]
            if np.any(exact_r):
                best_parent[exact_r] = 0.0
            vi = node_score[i] + best_parent
        else:
            vi = node_score[i] + root_edge

        V[i, cand_idx] = vi
        ls_V[i, cand_idx] = _log_sigmoid(vi) - log_peak_mult[i, cand_idx]

    # 6. Peak-level aggregation:
    # S_frag(F) = sum_{peaks p} softplus(logsumexp_{f explaining p} [V(f) - log M_p(F)])
    s_frag = np.zeros(K, dtype=np.float64)
    for nodes_p in nodes_by_peak:
        if nodes_p.size == 1:
            peak_v = V[nodes_p[0]]
        else:
            peak_v = _logsumexp_axis0(V[nodes_p] - log_peak_mult[nodes_p])
        # softplus(x) = log(1 + exp(x)) = logaddexp(0, x); maps -inf -> 0.0
        s_frag += np.logaddexp(0.0, peak_v)

    return s_frag


def _filter_top_peaks(
    peak_mzs: Sequence[float] | np.ndarray,
    peak_intens: Sequence[float] | np.ndarray,
    peak_ces: Sequence[float] | np.ndarray | None,
    precursor_mz: float,
    cfg: SiriusDPConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Filter, normalize, and retain up to ``cfg.max_peaks`` brightest MS2 peaks."""
    mzs = np.asarray(peak_mzs, dtype=np.float64)
    intens = np.asarray(peak_intens, dtype=np.float64)
    if mzs.shape != intens.shape:
        raise ValueError(f"peak_mzs shape {mzs.shape} != peak_intens shape {intens.shape}")
    if peak_ces is None:
        ces = np.zeros_like(mzs, dtype=np.float64)
    else:
        ces = np.asarray(peak_ces, dtype=np.float64)
        if ces.shape != mzs.shape:
            raise ValueError(f"peak_ces shape {ces.shape} != peak_mzs shape {mzs.shape}")

    if mzs.size == 0:
        empty = np.empty(0, dtype=np.float64)
        return empty, empty, empty

    mask = (
        np.isfinite(mzs)
        & np.isfinite(intens)
        & (intens > 0.0)
        & (mzs >= cfg.min_peak_mz)
        & (mzs <= float(precursor_mz) + 0.05)
    )
    if not np.any(mask):
        empty = np.empty(0, dtype=np.float64)
        return empty, empty, empty

    mzs = mzs[mask]
    intens = intens[mask]
    ces = ces[mask]

    if mzs.size > cfg.max_peaks:
        top = np.argpartition(-intens, cfg.max_peaks)[: cfg.max_peaks]
        mzs = mzs[top]
        intens = intens[top]
        ces = ces[top]

    max_int = float(np.max(intens))
    rel_intens = intens / max_int if max_int > 0.0 else np.zeros_like(intens)

    order = np.argsort(-mzs, kind="mergesort")
    return mzs[order], rel_intens[order], ces[order]


def allocate_formula_budget(
    formulas: Sequence[str],
    s_frag_corr: Sequence[float] | np.ndarray,
    log_p_ppm_vals: Sequence[float] | np.ndarray,
    log_p_iso_vals: Sequence[float] | np.ndarray,
    n_iso: Sequence[int] | np.ndarray | None = None,
    *,
    cfg: FormulaPosteriorConfig | None = None,
    eps: float | None = None,
    total_budget: int | None = None,
) -> FormulaBudgetAllocation:
    """Compute formula posterior and allocate candidate budgets covering ``>= 1 - eps`` mass.

    Combines::

        logit(F) = w_frag * S_frag_corr(F)
                 + w_ppm  * log_p_ppm(F)
                 + w_iso  * log_p_iso(F)
                 + w_prior * log1p(n_iso(F))
        P(F | Bag) = softmax(logit(F))

    Returns the minimal prefix of formulas (in descending posterior order) whose cumulative
    posterior mass reaches ``>= 1 - eps`` (default ``eps = 1e-3``, i.e. ``99.9%``), together
    with integer per-formula candidate budgets.
    """
    c = cfg or FormulaPosteriorConfig()
    eff_eps = c.eps if eps is None else float(eps)
    eff_budget = c.total_budget if total_budget is None else int(total_budget)

    f_tuple = tuple(formulas)
    K = len(f_tuple)
    if K == 0:
        empty_i = np.empty(0, dtype=np.int64)
        empty_f = np.empty(0, dtype=np.float64)
        return FormulaBudgetAllocation(
            selected_indices=empty_i,
            selected_formulas=(),
            selected_posteriors=empty_f,
            selected_budgets=empty_i,
            cumulative_mass=0.0,
            all_log_posteriors=empty_f,
            all_posteriors=empty_f,
            all_logits=empty_f,
        )

    sf = np.asarray(s_frag_corr, dtype=np.float64)
    lp_ppm = np.asarray(log_p_ppm_vals, dtype=np.float64)
    lp_iso = np.asarray(log_p_iso_vals, dtype=np.float64)
    if n_iso is None:
        n_iso_arr = np.ones(K, dtype=np.int64)
    else:
        n_iso_arr = np.maximum(np.asarray(n_iso, dtype=np.int64), 0)

    logits = (
        c.w_frag * sf
        + c.w_ppm * lp_ppm
        + c.w_iso * lp_iso
        + c.w_prior * np.log1p(n_iso_arr.astype(np.float64))
    )
    max_logit = float(np.max(logits))
    log_z = max_logit + float(np.log(np.sum(np.exp(logits - max_logit))))
    log_post = logits - log_z
    post = np.exp(log_post)

    order = np.argsort(-post, kind="mergesort")
    sorted_post = post[order]
    cum = np.cumsum(sorted_post)

    target_mass = 1.0 - eff_eps
    hit = np.flatnonzero(cum >= target_mass - 1e-15)
    m = int(hit[0]) + 1 if hit.size > 0 else K
    if c.max_formulas is not None:
        m = min(m, max(1, int(c.max_formulas)))

    sel_idx = order[:m].astype(np.int64, copy=False)
    sel_post = post[sel_idx]
    cum_mass = float(np.sum(sel_post))

    # Proportional integer budget allocation with min_per_formula floor & optional n_iso cap.
    budgets = _apportion_budgets(
        sel_post,
        n_iso_arr[sel_idx] if c.cap_by_n_iso and n_iso is not None else None,
        total_budget=max(0, eff_budget),
        min_per_formula=max(0, c.min_per_formula),
    )

    return FormulaBudgetAllocation(
        selected_indices=sel_idx,
        selected_formulas=tuple(f_tuple[int(i)] for i in sel_idx),
        selected_posteriors=sel_post,
        selected_budgets=budgets,
        cumulative_mass=cum_mass,
        all_log_posteriors=log_post,
        all_posteriors=post,
        all_logits=logits,
    )


def _apportion_budgets(
    weights: np.ndarray,
    caps: np.ndarray | None,
    *,
    total_budget: int,
    min_per_formula: int = 1,
) -> np.ndarray:
    """Water-filling + largest-remainder integer budget apportionment."""
    m = weights.shape[0]
    if m == 0 or total_budget <= 0:
        return np.zeros(m, dtype=np.int64)

    eff_caps = (
        np.maximum(caps.astype(np.int64, copy=False), 0)
        if caps is not None
        else np.full(m, total_budget, dtype=np.int64)
    )
    max_total = int(np.sum(eff_caps))
    target = min(total_budget, max_total)
    if target <= 0:
        return np.zeros(m, dtype=np.int64)

    # Start with min_per_formula (respecting caps) if budget allows
    budgets = np.minimum(eff_caps, min_per_formula)
    if int(np.sum(budgets)) > target:
        budgets = np.zeros(m, dtype=np.int64)
        budgets[:target] = 1
        return budgets

    rem = target - int(np.sum(budgets))
    w = np.maximum(weights.astype(np.float64, copy=False), 0.0)

    # Iterative water-filling to handle capped formulas cleanly
    while rem > 0:
        free = budgets < eff_caps
        if not np.any(free):
            break
        w_free = w[free]
        w_sum = float(np.sum(w_free))
        if w_sum <= 0.0:
            w_free = np.ones_like(w_free)
            w_sum = float(w_free.size)

        exact_add = (w_free / w_sum) * float(rem)
        floor_add = np.floor(exact_add).astype(np.int64)
        room = eff_caps[free] - budgets[free]
        clipped = np.minimum(floor_add, room)

        if np.any(clipped > 0):
            budgets[free] += clipped
            rem -= int(np.sum(clipped))
            # If any formula hit its cap, loop again so excess redistributes proportionally
            if np.any(floor_add > room):
                continue

        # Distribute leftover remainder (< #free) by largest fractional remainder
        free = budgets < eff_caps
        if rem <= 0 or not np.any(free):
            break
        free_idx = np.flatnonzero(free)
        w_f = w[free_idx]
        w_s = float(np.sum(w_f))
        frac = (w_f / w_s) * float(rem) if w_s > 0.0 else np.ones(free_idx.size)
        frac = frac - np.floor(frac)
        # Tie-break by higher weight (earlier index)
        pick = np.argsort(-frac, kind="mergesort")[:rem]
        budgets[free_idx[pick]] += 1
        rem -= pick.size

    return budgets


def score_candidate_formulas(
    peak_mzs: Sequence[float] | np.ndarray,
    peak_intens: Sequence[float] | np.ndarray,
    precursor_mz: float,
    candidate_formulas: Sequence[str],
    *,
    peak_ces: Sequence[float] | np.ndarray | None = None,
    adduct: str = "[M+H]+",
    iso_obs: PrecursorIsotopeObs | None = None,
    n_iso: Sequence[int] | np.ndarray | None = None,
    delta_ppm_offset: float = 0.0,
    dp_cfg: SiriusDPConfig | None = None,
    post_cfg: FormulaPosteriorConfig | None = None,
    iso_cfg: IsotopeLikelihoodConfig | None = None,
    cand_elem10: np.ndarray | None = None,
    cand_elem16: np.ndarray | None = None,
) -> FormulaDPResult:
    """End-to-end SIRIUS-style Soft-Tree DP formula posterior & budget allocator.

    Args:
        peak_mzs: Merged MS2 peak m/z array.
        peak_intens: Merged MS2 peak intensity array.
        precursor_mz: Observed precursor m/z.
        candidate_formulas: Candidate neutral molecular formulas (Hill strings).
        peak_ces: Optional per-peak collision energy array (e.g. eV).
        adduct: Precursor adduct string (e.g. ``"[M+H]+"``, ``"[M-H]-"``).
        iso_obs: Optional :class:`PrecursorIsotopeObs` for ``log_p_iso``.
        n_iso: Optional isomer count per candidate formula for ``log1p(n_iso)`` prior.
        delta_ppm_offset: Optional systematic precursor ppm offset.
        dp_cfg: Optional :class:`SiriusDPConfig`.
        post_cfg: Optional :class:`FormulaPosteriorConfig`.
        iso_cfg: Optional :class:`IsotopeLikelihoodConfig`.
        cand_elem10: Optional pre-parsed ``(K, 10)`` int16 array for ``candidate_formulas``.

    Returns:
        :class:`FormulaDPResult` with raw/null/corrected DP scores, precursor likelihoods,
        and minimal ``99.9%`` posterior-mass formula budget allocation.
    """
    d_cfg = dp_cfg or SiriusDPConfig()
    p_cfg = post_cfg or FormulaPosteriorConfig()

    f_tuple = tuple(candidate_formulas)
    K = len(f_tuple)
    if K == 0:
        empty = np.empty(0, dtype=np.float64)
        alloc = allocate_formula_budget((), empty, empty, empty, cfg=p_cfg)
        return FormulaDPResult(
            formulas=(),
            s_frag_raw=empty,
            s_frag_null=empty,
            s_frag_corr=empty,
            log_p_ppm=empty,
            log_p_iso=empty,
            allocation=alloc,
            n_peaks_used=0,
            n_subformulas_real=0,
            n_subformulas_null=0,
        )

    # 1. Parse candidate formulas into ELEM10/ELEM11 + exact neutral masses (supporting all 16 elements)
    e11: np.ndarray | None = None
    if cand_elem16 is not None:
        e16 = np.asarray(cand_elem16, dtype=np.int16)
        if e16.shape != (K, 16):
            raise ValueError(f"cand_elem16 shape {e16.shape} != ({K}, 16)")
        e10 = np.ascontiguousarray(e16[:, :10], dtype=np.int16)
        e11 = np.ascontiguousarray(e16[:, :11], dtype=np.int16)
        neutral_masses = e16.astype(np.float64) @ ELEM16_MASSES
    elif cand_elem10 is not None:
        e10 = np.asarray(cand_elem10, dtype=np.int16)
        if e10.shape != (K, 10):
            raise ValueError(f"cand_elem10 shape {e10.shape} != ({K}, 10)")
        neutral_masses = e10.astype(np.float64) @ ELEM10_MASSES
    else:
        e10 = np.zeros((K, 10), dtype=np.int16)
        e11 = np.zeros((K, 11), dtype=np.int16)
        neutral_masses = np.zeros(K, dtype=np.float64)
        for k, f in enumerate(f_tuple):
            counts = parse_formula(f)
            neutral_masses[k] = formula_mass(counts)
            for elem, cnt in counts.items():
                idx = ELEM10_INDEX.get(elem)
                if idx is not None:
                    e10[k, idx] = int(cnt)
                    e11[k, idx] = int(cnt)
                elif elem == "Si":
                    e11[k, 10] = int(cnt)

    ion_elem10, charge, extra_carrier_mass, parsed_adduct = _adduct_ion_transform(e10, adduct)
    abs_charge = abs(charge)

    # 2. Precursor ppm and isotope log-likelihoods
    if parsed_adduct is not None:
        pmz_cand = (
            parsed_adduct.n_mol * neutral_masses
            + parsed_adduct.delta_mass
            - parsed_adduct.charge * ELECTRON
        ) / float(abs_charge)
    else:
        pmz_cand = neutral_masses + MONOISOTOPIC["H"] - ELECTRON

    lp_ppm = np.asarray(
        log_p_ppm(
            float(precursor_mz),
            pmz_cand,
            delta_ppm_offset=float(delta_ppm_offset),
            sigma_ppm=p_cfg.ppm_sigma,
            df=p_cfg.ppm_df,
        ),
        dtype=np.float64,
    )

    if iso_obs is not None and iso_obs.m0_present:
        iso_elem = e11 if e11 is not None else e10
        lp_iso = log_p_iso_batch(iso_obs, iso_elem.astype(np.float64), adduct=adduct, cfg=iso_cfg)
    else:
        lp_iso = np.zeros(K, dtype=np.float64)

    # 3. Filter top MS2 peaks & precompute shared dominated heteroatom vectors ONCE
    mzs, rel_intens, ces = _filter_top_peaks(peak_mzs, peak_intens, peak_ces, precursor_mz, d_cfg)
    n_peaks = int(mzs.size)

    if n_peaks == 0:
        zeros = np.zeros(K, dtype=np.float64)
        alloc = allocate_formula_budget(f_tuple, zeros, lp_ppm, lp_iso, n_iso=n_iso, cfg=p_cfg)
        return FormulaDPResult(
            formulas=f_tuple,
            s_frag_raw=zeros,
            s_frag_null=zeros,
            s_frag_corr=zeros,
            log_p_ppm=lp_ppm,
            log_p_iso=lp_iso,
            allocation=alloc,
            n_peaks_used=0,
            n_subformulas_real=0,
            n_subformulas_null=0,
        )

    def _to_frag_neutral_mass(mz_arr: np.ndarray) -> np.ndarray:
        return mz_arr * float(abs_charge) + float(charge) * ELECTRON - extra_carrier_mass

    real_neutral = _to_frag_neutral_mass(mzs)
    max_shift = max((abs(s) for s in d_cfg.null_shifts), default=0.0)
    max_tol = max(float(np.max(real_neutral) + max_shift) * d_cfg.frag_ppm_tol * 1e-6, d_cfg.frag_min_da_tol)
    shared_het = _enumerate_dominated_heteroatoms(
        ion_elem10,
        float(np.max(real_neutral)) + max_shift + max_tol,
        max_het_vectors=d_cfg.max_het_vectors,
    )

    # 4. Real-spectrum single-pass decomposition + Soft-Tree DAG DP
    decomp_real = decompose_peaks_single_pass(
        real_neutral,
        ion_elem10,
        ppm_tol=d_cfg.frag_ppm_tol,
        min_da_tol=d_cfg.frag_min_da_tol,
        min_rdbe=d_cfg.min_rdbe,
        max_subformulas_per_peak=d_cfg.max_subformulas_per_peak,
        het_vectors=shared_het,
    )
    s_frag_raw = score_soft_tree_dp(mzs, rel_intens, ces, ion_elem10, decomp_real, cfg=d_cfg)

    # 5. Null-shift decoy correction (e.g. +1.37 Da / -1.37 Da)
    n_sub_null = 0
    if d_cfg.null_shifts:
        s_null_acc = np.zeros(K, dtype=np.float64)
        n_valid_shifts = 0
        for shift in d_cfg.null_shifts:
            shifted_mzs = mzs + float(shift)
            keep = (shifted_mzs >= d_cfg.min_peak_mz) & (shifted_mzs <= float(precursor_mz) + 0.05)
            if not np.any(keep):
                n_valid_shifts += 1
                continue
            smz = shifted_mzs[keep]
            srel = rel_intens[keep]
            sce = ces[keep]
            decomp_null = decompose_peaks_single_pass(
                _to_frag_neutral_mass(smz),
                ion_elem10,
                ppm_tol=d_cfg.frag_ppm_tol,
                min_da_tol=d_cfg.frag_min_da_tol,
                min_rdbe=d_cfg.min_rdbe,
                max_subformulas_per_peak=d_cfg.max_subformulas_per_peak,
                het_vectors=shared_het,
            )
            n_sub_null += int(decomp_null.peak_idx.size)
            s_null_acc += score_soft_tree_dp(smz, srel, sce, ion_elem10, decomp_null, cfg=d_cfg)
            n_valid_shifts += 1
        s_frag_null = s_null_acc / float(max(n_valid_shifts, 1))
    else:
        s_frag_null = np.zeros(K, dtype=np.float64)

    s_frag_corr = s_frag_raw - s_frag_null

    # 6. Posterior & budget allocation
    alloc = allocate_formula_budget(
        f_tuple,
        s_frag_corr,
        lp_ppm,
        lp_iso,
        n_iso=n_iso,
        cfg=p_cfg,
    )

    return FormulaDPResult(
        formulas=f_tuple,
        s_frag_raw=s_frag_raw,
        s_frag_null=s_frag_null,
        s_frag_corr=s_frag_corr,
        log_p_ppm=lp_ppm,
        log_p_iso=lp_iso,
        allocation=alloc,
        n_peaks_used=n_peaks,
        n_subformulas_real=int(decomp_real.peak_idx.size),
        n_subformulas_null=n_sub_null,
    )
