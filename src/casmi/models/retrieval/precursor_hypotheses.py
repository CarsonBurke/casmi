"""Stage-1 precursor-hypothesis union for whole-DB and curated-missing retrieval.

Generates physically grounded alternative precursor hypotheses beyond the declared
``(precursor_mz, adduct)`` so Stage-1 candidate slates recover:
- permanent cations / radical ions (``[M]+`` / ``[M]-`` mislabeled as ``[M+H]+`` / ``[M-H]-``),
- ``[M+H]+`` <-> ``[M+Na]+`` adduct swaps,
- ``M-1`` (``13C``) and ``M-2`` (``37Cl`` / ``81Br`` or ``13C_2``) isotope-peak picks.

Shared by both serving (``scripts/kaggle/run_v27_bayesian_serve.py``) and evaluation
(``scripts/eval/eval_serving_matched_k256.py``) to preserve Rule 4 ``Serve == Eval`` parity.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from casmi.chem import parse_adduct
from casmi.physics.precursor_iso_ppm import log_p_ppm_bag
from casmi.retrieval.spec2fp_window import (
    STAGE1_MONOTONE_WEIGHTS,
    QuerySpec2FPEncoding,
    Spec2FPv4WindowScorer,
)

# Exact IUPAC monoisotopic masses (Da)
PROTON_MASS: float = 1.007276466621
ELECTRON_MASS: float = 0.000548579909065
NA_ION_MASS: float = 22.989220702  # 22.989769282 - m_e
ISO_C13_SHIFT: float = 1.003354835  # 13C - 12C
ISO_2C13_SHIFT: float = 2.006709670  # 2 * (13C - 12C)
# Midpoint of (37Cl - 35Cl = 1.997050) and (81Br - 79Br = 1.997954): within 0.45 mDa (<1.5 ppm) of both
ISO_HAL_SHIFT: float = 1.997502

# Standard 16-element column order in isomers-index group_formula.npy
ISOMER_ELEMENTS_16: tuple[str, ...] = (
    "C",
    "H",
    "N",
    "O",
    "P",
    "S",
    "F",
    "Cl",
    "Br",
    "I",
    "Si",
    "B",
    "Se",
    "Na",
    "K",
    "As",
)
_IDX_C: int = ISOMER_ELEMENTS_16.index("C")
_IDX_CL: int = ISOMER_ELEMENTS_16.index("Cl")
_IDX_BR: int = ISOMER_ELEMENTS_16.index("Br")

PRECURSOR_HYP_TYPES: tuple[str, ...] = (
    "declared",
    "radical_M",
    "na_h_swap",
    "iso_m2_hal",
    "iso_m1",
    "iso_m2_c13",
)

_ISOTOPE_SHIFT = {"iso_m1": ISO_C13_SHIFT, "iso_m2_hal": ISO_HAL_SHIFT, "iso_m2_c13": ISO_2C13_SHIFT}
ISOTOPE_SHIFT_HYP_TYPES: frozenset[str] = frozenset(_ISOTOPE_SHIFT)
OBSERVED_ION_POLICY = "observed-ion-v1"

# Per-hypothesis default Stage-1 slot caps and physical log-priors
DEFAULT_ALT_HYP_BUDGETS: dict[str, int] = {
    "radical_M": 8,
    "na_h_swap": 20,
    "iso_m2_hal": 8,
    "iso_m1": 6,
    "iso_m2_c13": 4,
}

DEFAULT_ALT_HYP_LOG_PRIORS: dict[str, float] = {
    "declared": 0.0,
    "radical_M": -6.0,
    "na_h_swap": -6.0,
    "iso_m2_hal": -6.0,
    "iso_m1": -7.5,
    "iso_m2_c13": -8.25,
}


@dataclass(frozen=True)
class PrecursorHypothesis:
    """One precursor-mass / adduct hypothesis for Stage-1 retrieval."""

    hyp_type: str
    is_alt: bool
    neutral_mass: float
    adduct: str
    mass_shift_da: float
    elem_filter: str | None
    log_prior: float
    max_candidates: int


@dataclass(frozen=True)
class PrecursorHypConfig:
    """Configuration for Stage-1 precursor-hypothesis union."""

    enable_alt_hypotheses: bool = True
    k_radical_m: int = DEFAULT_ALT_HYP_BUDGETS["radical_M"]
    k_na_h_swap: int = DEFAULT_ALT_HYP_BUDGETS["na_h_swap"]
    k_iso_m2_hal: int = DEFAULT_ALT_HYP_BUDGETS["iso_m2_hal"]
    k_iso_m1: int = DEFAULT_ALT_HYP_BUDGETS["iso_m1"]
    k_iso_m2_c13: int = DEFAULT_ALT_HYP_BUDGETS["iso_m2_c13"]
    min_mass_iso_m1: float = 180.0
    min_mass_iso_m2_c13: float = 300.0
    log_prior_radical_m: float = DEFAULT_ALT_HYP_LOG_PRIORS["radical_M"]
    log_prior_na_h_swap: float = DEFAULT_ALT_HYP_LOG_PRIORS["na_h_swap"]
    log_prior_iso_m2_hal: float = DEFAULT_ALT_HYP_LOG_PRIORS["iso_m2_hal"]
    log_prior_iso_m1: float = DEFAULT_ALT_HYP_LOG_PRIORS["iso_m1"]
    log_prior_iso_m2_c13: float = DEFAULT_ALT_HYP_LOG_PRIORS["iso_m2_c13"]
    # Opt-in only. Omitted in historical checkpoints, slates and submissions.
    precursor_physics: str | None = None

    def __post_init__(self):
        if self.precursor_physics not in (None, OBSERVED_ION_POLICY):
            raise ValueError("Unknown precursor physics policy")


def observed_ion_log_ppm(
    bag: Any,
    masses: np.ndarray,
    hyp_type: str,
    hyp_adduct: str,
    *,
    ppm_offset: float,
    sigma_ppm: float,
) -> np.ndarray:
    """Use the declared ion observation model for alternative explanations too.

    Reassign the primary carrier only. A second carrier is independent evidence
    about the same molecule, not another instance of the hypothesized mistake.
    A heavy isotope shifts the whole ion by Δ, hence Δ/n for an n-mer before
    the existing neutral-to-ion conversion. Never shift the measured m/z.
    """
    if hyp_type not in PRECURSOR_HYP_TYPES or hyp_type == "declared":
        raise ValueError(f"Unknown alternative precursor type {hyp_type!r}")
    carrier = parse_adduct(hyp_adduct)
    if carrier is None or carrier.n_mol <= 0 or carrier.charge == 0:
        raise ValueError(f"Invalid alternative adduct {hyp_adduct!r}")
    shift = _ISOTOPE_SHIFT.get(hyp_type, 0.0) / carrier.n_mol
    groups: dict[float, list[tuple[float, str]]] = {}
    for scan in bag.scans:
        if scan.precursor_mz is None:
            continue
        primary = scan.adduct == bag.adduct
        adduct = hyp_adduct if primary else scan.adduct
        if parse_adduct(adduct) is not None:
            groups.setdefault(shift if primary else 0.0, []).append((float(scan.precursor_mz), adduct))

    total = np.zeros_like(masses, dtype=np.float64)
    count = 0
    for mass_delta, observations in groups.items():
        pmzs, adducts = zip(*observations, strict=True)
        total += log_p_ppm_bag(
            pmzs,
            masses + mass_delta if mass_delta else masses,
            adducts,
            delta_ppm_offset=ppm_offset,
            sigma_ppm=sigma_ppm,
            reduce="sum",
        )
        count += len(observations)
    return total / count if count else total


def generate_precursor_hypotheses(
    *,
    neutral_mass: float | None,
    precursor_mz: float | None,
    adduct: str,
    neutral_mass_clusters: Sequence[float] = (),
    cfg: PrecursorHypConfig | None = None,
) -> list[PrecursorHypothesis]:
    """Generate ordered list of declared + plausible alternative precursor hypotheses.

    Always emits one ``declared`` hypothesis per valid cluster in ``neutral_mass_clusters``
    (falling back to ``neutral_mass``). When ``cfg.enable_alt_hypotheses`` is True, also
    emits alternatives deduplicated against already-emitted masses. The
    observed-ion policy preserves distinct channels at overlapping masses.
    """
    c = cfg or PrecursorHypConfig()
    ad = str(adduct or "[M+H]+").strip()

    clusters = [
        float(m)
        for m in neutral_mass_clusters
        if m is not None and math.isfinite(float(m)) and float(m) > 1.0
    ]
    if not clusters and neutral_mass is not None and math.isfinite(float(neutral_mass)) and float(neutral_mass) > 1.0:
        clusters = [float(neutral_mass)]

    hyps: list[PrecursorHypothesis] = []

    def _is_dup_mass(m: float, kind: str = "declared") -> bool:
        if not math.isfinite(m) or m <= 1.0:
            return True
        tol = max(0.004, m * 20.0 * 1e-6)
        # A nearby alternative can have a different element constraint and
        # slot budget (e.g. 37Cl/81Br vs two 13C). Deduplicate concrete rows
        # after selection, never eliminate a distinct physical channel here.
        return any(
            abs(m - prev.neutral_mass) <= tol
            and (c.precursor_physics is None or not prev.is_alt or prev.hyp_type == kind)
            for prev in hyps
        )

    for cl_m in clusters:
        if not _is_dup_mass(cl_m):
            hyps.append(
                PrecursorHypothesis(
                    hyp_type="declared",
                    is_alt=False,
                    neutral_mass=cl_m,
                    adduct=ad,
                    mass_shift_da=0.0,
                    elem_filter=None,
                    log_prior=0.0,
                    max_candidates=0,  # declared uses dynamic_k / max_db_candidates
                )
            )

    if not c.enable_alt_hypotheses or not clusters:
        return hyps

    nm_base = clusters[0]
    pmz = float(precursor_mz) if (precursor_mz is not None and math.isfinite(float(precursor_mz)) and float(precursor_mz) > 1.0) else None
    ad_compact = ad.replace(" ", "").lower()

    def _maybe_add(
        hyp_type: str,
        m_val: float | None,
        eff_adduct: str,
        elem_filter: str | None,
        log_prior: float,
        k_cap: int,
    ) -> None:
        if k_cap <= 0 or m_val is None or _is_dup_mass(m_val, hyp_type):
            return
        hyps.append(
            PrecursorHypothesis(
                hyp_type=hyp_type,
                is_alt=True,
                neutral_mass=float(m_val),
                adduct=eff_adduct,
                mass_shift_da=float(m_val - nm_base),
                elem_filter=elem_filter,
                log_prior=float(log_prior),
                max_candidates=int(k_cap),
            )
        )

    # 1. Radical / permanent ion [M]+ (pos) or [M]- (neg)
    if pmz is not None and ad_compact not in {"[m]+", "[m]-", "[m+e]-"}:
        if ad.endswith("+"):
            _maybe_add(
                "radical_M",
                pmz + ELECTRON_MASS,
                "[M]+",
                None,
                c.log_prior_radical_m,
                c.k_radical_m,
            )
        elif ad.endswith("-"):
            _maybe_add(
                "radical_M",
                pmz - ELECTRON_MASS,
                "[M]-",
                None,
                c.log_prior_radical_m,
                c.k_radical_m,
            )

    # 2. [M+H]+ <-> [M+Na]+ adduct swap
    if pmz is not None:
        if ad == "[M+H]+":
            _maybe_add(
                "na_h_swap",
                pmz - NA_ION_MASS,
                "[M+Na]+",
                None,
                c.log_prior_na_h_swap,
                c.k_na_h_swap,
            )
        elif ad == "[M+Na]+":
            _maybe_add(
                "na_h_swap",
                pmz - PROTON_MASS,
                "[M+H]+",
                None,
                c.log_prior_na_h_swap,
                c.k_na_h_swap,
            )

    multiplicity = 1
    if c.precursor_physics == OBSERVED_ION_POLICY:
        carrier = parse_adduct(ad)
        if carrier is None or carrier.n_mol <= 0 or carrier.charge == 0:
            raise ValueError(f"Invalid primary adduct {ad!r}")
        multiplicity = carrier.n_mol

    # 3. M-2 halogen (37Cl / 81Br isotope peak picked instead of M0)
    _maybe_add(
        "iso_m2_hal",
        nm_base - ISO_HAL_SHIFT / multiplicity,
        ad,
        "hal",
        c.log_prior_iso_m2_hal,
        c.k_iso_m2_hal,
    )

    # 4. M-1 13C isotope peak picked instead of M0 (only plausible for C >= 10)
    if nm_base >= c.min_mass_iso_m1:
        _maybe_add(
            "iso_m1",
            nm_base - ISO_C13_SHIFT / multiplicity,
            ad,
            "c10",
            c.log_prior_iso_m1,
            c.k_iso_m1,
        )

    # 5. M-2 13C2 isotope peak picked instead of M0 (only plausible for C >= 20)
    if nm_base >= c.min_mass_iso_m2_c13:
        _maybe_add(
            "iso_m2_c13",
            nm_base - ISO_2C13_SHIFT / multiplicity,
            ad,
            "c20",
            c.log_prior_iso_m2_c13,
            c.k_iso_m2_c13,
        )

    return hyps


def _elem_filter_mask(gf_slice: np.ndarray, elem_filter: str | None) -> np.ndarray:
    """Return boolean mask over formula groups satisfying the physical element constraint."""
    n = gf_slice.shape[0]
    if elem_filter is None:
        return np.ones(n, dtype=np.bool_)
    if elem_filter == "hal":
        return (gf_slice[:, _IDX_CL].astype(np.int32) + gf_slice[:, _IDX_BR].astype(np.int32)) >= 1
    if elem_filter == "c10":
        return gf_slice[:, _IDX_C] >= 10
    if elem_filter == "c20":
        return gf_slice[:, _IDX_C] >= 20
    return np.ones(n, dtype=np.bool_)


def _elem16_to_hill(counts: np.ndarray) -> str:
    parts: list[str] = []
    c = int(counts[0])
    h = int(counts[1])
    if c > 0:
        parts.append(f"C{c}" if c > 1 else "C")
        if h > 0:
            parts.append(f"H{h}" if h > 1 else "H")
        rest = [(ISOMER_ELEMENTS_16[i], int(counts[i])) for i in range(2, len(ISOMER_ELEMENTS_16)) if int(counts[i]) > 0]
    else:
        rest = [(ISOMER_ELEMENTS_16[i], int(counts[i])) for i in range(len(ISOMER_ELEMENTS_16)) if int(counts[i]) > 0]
    for el, n in sorted(rest, key=lambda t: t[0]):
        parts.append(f"{el}{n}" if n > 1 else el)
    return "".join(parts)


class CuratedPriors(Mapping[bytes, tuple[bool, float]]):
    """Immutable full-key lookup with a compact prefilter for entire mass windows.

    Build only from visible priors. A zero bit rules out all keys with that
    eight-byte prefix. A set bit never determines a hit, even for collisions.
    At 24 bits the ~690k-key host catalogue needs 2 MiB of flags.
    """

    _HEAD = np.dtype([("prefix", "<u8"), ("rest", "V6")])

    def __init__(self, priors: Mapping[str, tuple[bool, float]]):
        self._lookup = {k.encode("ascii", errors="ignore"): v for k, v in priors.items() if k}
        # Scale the bitmap for tiny or alternate catalogues. All construction
        # and reads use unsigned operations, including the wraparound product.
        self._shift = 64 - min(24, max(8, (len(self._lookup) * 24).bit_length()))
        self._bits = np.zeros(1 << (61 - self._shift), dtype=np.uint8)
        head = np.fromiter(self._lookup, "S8", count=len(self._lookup)).view("<u8")
        byte, mask = self._positions(head)
        np.bitwise_or.at(self._bits, byte, mask)

    def __len__(self):
        return len(self._lookup)

    def __getitem__(self, key):
        return self._lookup[key]

    def __iter__(self):
        return iter(self._lookup)

    def get(self, key, default=None):
        return self._lookup.get(key, default)

    def _positions(self, head):
        h = (head * np.uint64(0x9E3779B97F4A7C15)) >> self._shift
        return h >> 3, np.left_shift(np.uint8(1), (h & 7).astype(np.uint8))

    def possible(self, iks: np.ndarray) -> np.ndarray:
        byte, mask = self._positions(iks.view(self._HEAD)["prefix"])
        return (self._bits[byte] & mask) != 0


def curated_window(ik_map, iks, flags, rows):
    """Return the sparse prior/NP union using the original compact row ordinals."""
    iks = np.asarray(iks)
    np_mask = (flags & 6) != 0
    if not ik_map:
        locs = np.flatnonzero(np_mask)
        return dict.fromkeys(rows[locs].tolist(), (True, 1.0))
    if isinstance(ik_map, CuratedPriors) and iks.dtype == np.dtype("S14"):
        locs = np.flatnonzero(np_mask | ik_map.possible(iks))
    else:
        locs = np.arange(len(iks))
    out = {}
    for row, ik, is_np in zip(rows[locs].tolist(), iks[locs].tolist(), np_mask[locs].tolist(), strict=True):
        hit = ik_map.get(bytes(ik))
        if hit is not None:
            out[row] = (hit[0] or is_np, max(hit[1], 1.0 if is_np else 0.0))
        elif is_np:
            out[row] = (True, 1.0)
    return out


def window_key_hints(rows: np.ndarray, kr, kv):
    """One sparse-index search for all selected rows, including compacted catalogues."""
    if kr is None or kv is None or not kr.size:
        return {}
    positions = np.searchsorted(kr, rows)
    valid = positions < kr.size
    rows, positions = rows[valid], positions[valid]
    hit = kr[positions] == rows
    return {
        r: bytes(k).decode("ascii", errors="ignore")
        for r, k in zip(rows[hit].tolist(), kv[positions[hit]].tolist(), strict=True)
    }


def retrieve_alt_hypothesis_rows(
    wholedb: Any,
    hyp: PrecursorHypothesis,
    *,
    curated: Any,
    ppm_tol: float = 20.0,
    ppm_offset: float = 0.0,
    sigma_ppm: float = 2.0,
    spec2fp_scorer: Spec2FPv4WindowScorer | None = None,
    spec2fp_enc: QuerySpec2FPEncoding | None = None,
    decl_sret_stats: tuple[float, float, float] | None = None,
    exclude_row_fn: Callable[[int, bytes], bool] | None = None,
    key_rows: np.ndarray | None = None,
    key_vals: np.ndarray | None = None,
    mk_fn: Any = None,
    seen_rows: set[int] | None = None,
    observed_bag: Any = None,
) -> list[dict[str, Any]]:
    """Retrieve top ``hyp.max_candidates`` DB candidates for one alternative precursor hypothesis.

    Uses declared-window-referenced ``s_ret`` statistics ``(mu, sd, max)`` when available
    so weak alternative windows do not receive artificial z-score inflation, applies
    element constraints before ``Spec2FP-v4`` scoring, and tags every returned candidate
    with explicit hypothesis metadata.
    """
    k_cap = int(hyp.max_candidates)
    if k_cap <= 0 or not math.isfinite(hyp.neutral_mass) or hyp.neutral_mass <= 1.0:
        return []

    nm = float(hyp.neutral_mass) * (1.0 - float(ppm_offset) * 1e-6)
    dm = max(0.004, nm * float(ppm_tol) * 1e-6)
    g_lo = int(np.searchsorted(wholedb.group_mass, nm - dm, side="left"))
    g_hi = int(np.searchsorted(wholedb.group_mass, nm + dm, side="right"))
    n_groups = g_hi - g_lo
    if n_groups <= 0:
        return []

    gf_slice = np.asarray(wholedb.group_formula[g_lo:g_hi], dtype=np.int16)
    g_keep = _elem_filter_mask(gf_slice, hyp.elem_filter)
    if not g_keep.any():
        return []

    r_start = int(wholedb.group_off[g_lo])
    r_end = int(wholedb.group_off[g_hi])
    m_win = r_end - r_start
    if m_win <= 0:
        return []

    g_off_win = np.asarray(wholedb.group_off[g_lo : g_hi + 1], dtype=np.int64)
    g_lens = np.maximum(0, np.diff(g_off_win))
    if hyp.elem_filter is not None:
        kept_locs = np.flatnonzero(np.repeat(g_keep, g_lens))
    else:
        kept_locs = np.arange(m_win, dtype=np.int64)
    if kept_locs.size == 0:
        return []

    kept_abs = r_start + kept_locs
    m_kept = int(kept_abs.size)

    # 1. Spec2FP-v4 score over kept rows (referenced to declared window stats when provided)
    w = STAGE1_MONOTONE_WEIGHTS
    score = np.zeros(m_kept, dtype=np.float64)
    s_ret_f64: np.ndarray | None = None
    if spec2fp_scorer is not None and spec2fp_enc is not None and wholedb.fp_u64 is not None:
        if hyp.elem_filter is None:
            s_ret_raw = spec2fp_scorer.score_fp_u64(spec2fp_enc, wholedb.fp_u64[r_start:r_end])
        else:
            s_ret_raw = spec2fp_scorer.score_fp_u64(spec2fp_enc, wholedb.fp_u64[kept_abs])
        s_ret_f64 = np.where(np.isfinite(s_ret_raw), np.asarray(s_ret_raw, dtype=np.float64), 0.0)
        if decl_sret_stats is not None:
            sr_mu, sr_sd, sr_mx = decl_sret_stats
            sr_sd = max(float(sr_sd), 0.5)
        else:
            sr_mu = float(np.mean(s_ret_f64))
            sr_sd = max(float(np.std(s_ret_f64)), 0.5)
            sr_mx = float(np.max(s_ret_f64))
        score += (
            w["s_ret"] * s_ret_f64
            + w["s_ret_z"] * ((s_ret_f64 - sr_mu) / sr_sd)
            + w["s_ret_gap"] * np.clip(s_ret_f64 - sr_mx, -12.0, 0.0)
        )

    # 2. Mass-error log_p_ppm under this hypothesis's neutral_mass
    g_masses = np.asarray(wholedb.group_mass[g_lo:g_hi], dtype=np.float64)
    if observed_bag is not None:
        log_ppm_g = observed_ion_log_ppm(
            observed_bag, g_masses, hyp.hyp_type, hyp.adduct, ppm_offset=ppm_offset, sigma_ppm=sigma_ppm
        )
    else:
        ppm_err = (g_masses - nm) / max(nm, 1.0) * 1e6
        sig = max(float(sigma_ppm), 0.5)
        log_ppm_g = -2.5 * np.log1p((ppm_err / sig) ** 2 / 4.0)
    log_ppm_row = np.repeat(log_ppm_g, g_lens)[kept_locs]
    ppm_max = float(np.max(log_ppm_row)) if log_ppm_row.size > 0 else 0.0
    score += w["log_p_ppm"] * np.clip(log_ppm_row - ppm_max, -10.0, 0.0)

    # 3. A1 literature/DB prior + curated/NP prior
    a1_win = wholedb.compute_a1_prior_slice(r_start, r_end)
    a1_kept = a1_win[kept_locs] if hyp.elem_filter is not None else a1_win
    score += w["a1_norm"] * np.clip(np.asarray(a1_kept, dtype=np.float64) / 5.0, 0.0, 1.0)

    ik_map = curated.prior_by_ik14_bytes if curated is not None else {}
    iks_kept = wholedb.ik14[r_start:r_end] if hyp.elem_filter is None else wholedb.ik14[kept_abs]
    fl_kept = np.asarray(
        wholedb.flags[r_start:r_end] if hyp.elem_filter is None else wholedb.flags[kept_abs],
        dtype=np.uint8,
    )
    w_cur = w["in_curated"]
    w_np = w["in_np_db"]
    w_nc = w["log1p_n_curated"]

    if exclude_row_fn is not None:
        for i, (row, key) in enumerate(zip(kept_abs.tolist(), iks_kept.tolist(), strict=True)):
            if exclude_row_fn(row, bytes(key)):
                score[i] = -np.inf
    if seen_rows:
        # Element filters may introduce holes. Only actual matches are excluded.
        seen = np.fromiter((r for r in seen_rows if r_start <= r < r_end), dtype=np.int64)
        idx = np.searchsorted(kept_abs, seen)
        valid = idx < m_kept
        idx, seen = idx[valid], seen[valid]
        score[idx[kept_abs[idx] == seen]] = -np.inf
    curated_meta = curated_window(ik_map, iks_kept, fl_kept, kept_abs)
    if curated_meta:
        selected = np.fromiter(curated_meta, dtype=np.int64)
        locs = np.searchsorted(kept_abs, selected) if hyp.elem_filter is not None else selected - r_start
        for i, (is_np_v, nc_v) in zip(locs.tolist(), curated_meta.values(), strict=True):
            score[i] += w_cur + (w_np if is_np_v else 0.0) + w_nc * math.log1p(max(0.0, float(nc_v)))

    # 4. Select top k_cap deduplicated by metric_key
    k_fetch = min(m_kept, max(k_cap * 3, k_cap + 32))
    if m_kept > k_fetch:
        top_i = np.argpartition(score, -k_fetch)[-k_fetch:]
        top_i = top_i[np.argsort(-score[top_i], kind="mergesort")]
    else:
        top_i = np.argsort(-score, kind="mergesort")

    top_i = top_i[np.isfinite(score[top_i])]
    if top_i.size == 0:
        return []

    ik_to_mk = curated.ik14_to_mk if curated is not None else {}
    kr = key_rows if key_rows is not None else getattr(wholedb, "key_rows", None)
    kv = key_vals if key_vals is not None else getattr(wholedb, "key_vals", None)
    hints = window_key_hints(kept_abs[top_i], kr, kv)
    formulas_cache: dict[int, str] = {}

    out: list[dict[str, Any]] = []
    seen_mk: set[str] = set()
    versioned = getattr(wholedb, "a1_context", None) is not None
    for i_val in top_i.tolist():
        if len(out) >= k_cap:
            break
        r_abs = int(kept_abs[i_val])
        if seen_rows is not None and r_abs in seen_rows:
            continue
        smi = wholedb._read_smiles(r_abs)
        if not smi:
            continue
        ik_str = bytes(iks_kept[i_val]).decode("ascii", errors="ignore").strip()
        mk_hint = hints.get(r_abs, "").strip()
        mk_resolved = (mk_hint or ik_to_mk.get(ik_str, "") or ik_str)[:14]
        if not mk_resolved and mk_fn is not None:
            mk_resolved = (mk_fn(smi) or "")[:14]
        if mk_resolved:
            if mk_resolved in seen_mk:
                continue
            seen_mk.add(mk_resolved)

        gl = int(np.searchsorted(g_off_win, r_abs, side="right") - 1)
        if gl not in formulas_cache:
            formulas_cache[gl] = _elem16_to_hill(gf_slice[gl])
        is_np_v, nc_v = curated_meta.get(r_abs, (False, 0.0))

        pc_lit = 0.0
        syn = 0.0
        n_cids = 0.0
        if not versioned and wholedb.a1_u8 is not None and r_abs < wholedb.a1_u8.shape[0]:
            u = wholedb.a1_u8[r_abs]
            pc_lit = float(wholedb._u8_to_count[int(u[0])])
            syn = float(wholedb._u8_to_count[int(u[1])])
            n_cids = float(wholedb._u8_to_count[int(u[3])])
            if int(u[4]) > 0 or int(u[5]) > 0:
                is_np_v = True

        cand: dict[str, Any] = {
            "smiles": smi,
            "metric_key": mk_resolved,
            "ik14": ik_str,
            "formula": formulas_cache[gl],
            "exact_mass": float(wholedb.group_mass[g_lo + gl]),
            "in_coconut_or_lotus": 1.0 if is_np_v else 0.0,
            "n_curated_dbs": float(nc_v),
            "pc_lit": pc_lit,
            "synonyms": syn,
            "n_cids": n_cids,
            "is_c3": 0.0,
            "_isomer_row": r_abs,
            "precursor_hyp_type": hyp.hyp_type,
            "is_alt_precursor_hyp": 1,
            "hyp_adduct": hyp.adduct,
            "hyp_neutral_mass": float(hyp.neutral_mass),
            "hyp_mass_shift_da": float(hyp.mass_shift_da),
            "hyp_log_prior": float(hyp.log_prior),
            "_stage1_alt_score": float(score[i_val] + hyp.log_prior),
        }
        if s_ret_f64 is not None:
            cand["s_ret"] = float(s_ret_f64[i_val])
        out.append(cand)
        if seen_rows is not None:
            seen_rows.add(r_abs)

    if versioned and out:
        from casmi.retrieval.a1_context import populate

        populate(out, wholedb)
    return out


def tag_declared_candidate(cand: dict[str, Any], *, adduct: str, neutral_mass: float | None) -> dict[str, Any]:
    """Attach default declared-hypothesis metadata if not already present."""
    if "precursor_hyp_type" not in cand:
        cand["precursor_hyp_type"] = "declared"
    if "is_alt_precursor_hyp" not in cand:
        cand["is_alt_precursor_hyp"] = 0
    if "hyp_adduct" not in cand:
        cand["hyp_adduct"] = str(adduct)
    if "hyp_neutral_mass" not in cand:
        cand["hyp_neutral_mass"] = float(neutral_mass) if (neutral_mass is not None and math.isfinite(float(neutral_mass))) else float(cand.get("exact_mass") or 0.0)
    if "hyp_mass_shift_da" not in cand:
        cand["hyp_mass_shift_da"] = 0.0
    if "hyp_log_prior" not in cand:
        cand["hyp_log_prior"] = 0.0
    return cand
