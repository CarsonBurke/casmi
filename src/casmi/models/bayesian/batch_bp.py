"""ZODIAC-style Soft Loopy-BP / Damped Mean-Field Joint Batch Posterior.

Vectorized, 0-GPU CPU message-passing layer over an N-bag MS/MS batch (N <= 500,
<0.5s CPU). Softly couples per-bag candidate posteriors across spectrally linked
bags (same-polarity shifted modified cosine) using structural Tanimoto similarity
and optional exact-delta-m consistency and soft uniqueness penalties.

Mathematical formulation (synchronous damped mean-field, T iterations, eta in (0, 1]):

    u_i(m_i) = log_p0_i(m_i)
             + sum_{j in N(i)} w_batch * sim_ij * sum_{m_j} q_j^{(t-1)}(m_j) * K_ij(m_i, m_j)
             - w_uniq * sum_{j != i} q_j^{(t-1)}(key_i)

    K_ij(m_i, m_j) = Tan(m_i, m_j) * (1 + w_dm * I(|(mass(m_i) - mass(m_j)) - (pmz_i - pmz_j)| <= dm_tol_da))

    log_q_target_i = log_softmax(u_i)
    log_q_i^{(t)}  = log_softmax((1 - eta) * log_q_i^{(t-1)} + eta * log_q_target_i)

Properties:
  - Strictly soft (never hard greedy ID propagation).
  - Synchronous Jacobi updates: strictly invariant to bag ordering and candidate ordering.
  - Exact identity (returns normalized log_p0) when w_batch == 0 and w_uniq == 0, or when
    no edges exist and w_uniq == 0.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numba import njit


@dataclass(frozen=True)
class BatchBPConfig:
    """Hyperparameters for damped mean-field / soft loopy-BP over an N-bag batch."""

    w_batch: float = 1.0
    w_dm: float = 0.0
    dm_tol_da: float = 0.01
    w_uniq: float = 0.0
    n_iters: int = 10
    damping: float = 0.5
    tol: float = 1e-6
    normalize_degree: bool = False

    def __post_init__(self) -> None:
        if not (0.0 < self.damping <= 1.0):
            raise ValueError(f"damping must be in (0, 1], got {self.damping}")
        if self.n_iters < 0:
            raise ValueError(f"n_iters must be >= 0, got {self.n_iters}")
        if self.dm_tol_da <= 0.0:
            raise ValueError(f"dm_tol_da must be > 0, got {self.dm_tol_da}")
        if self.w_batch < 0.0:
            raise ValueError(f"w_batch must be >= 0, got {self.w_batch}")
        if self.w_dm < 0.0:
            raise ValueError(f"w_dm must be >= 0, got {self.w_dm}")
        if self.w_uniq < 0.0:
            raise ValueError(f"w_uniq must be >= 0, got {self.w_uniq}")


@dataclass(frozen=True)
class BatchEdgeGraph:
    """Directed spectral-similarity edges (src -> dst) over an N-bag batch.

    For edge e: bag ``src[e]`` sends a message to bag ``dst[e]`` with spectral
    similarity ``sim[e]`` and optional signed precursor difference
    ``delta_pmz[e] = pmz(dst[e]) - pmz(src[e])``.
    """

    src: np.ndarray
    dst: np.ndarray
    sim: np.ndarray
    delta_pmz: np.ndarray | None = None
    matched_peaks: np.ndarray | None = None

    def __len__(self) -> int:
        return int(len(self.src))

    def validate(self, n_bags: int) -> None:
        n_e = len(self.src)
        if len(self.dst) != n_e or len(self.sim) != n_e:
            raise ValueError("src, dst, and sim must have the same length")
        if self.delta_pmz is not None and len(self.delta_pmz) != n_e:
            raise ValueError("delta_pmz must match edge count")
        if self.matched_peaks is not None and len(self.matched_peaks) != n_e:
            raise ValueError("matched_peaks must match edge count")
        if n_e > 0:
            if int(self.src.min()) < 0 or int(self.src.max()) >= n_bags:
                raise ValueError(f"src indices out of range [0, {n_bags})")
            if int(self.dst.min()) < 0 or int(self.dst.max()) >= n_bags:
                raise ValueError(f"dst indices out of range [0, {n_bags})")
            if np.any(self.src == self.dst):
                raise ValueError("Self-loop edges (src == dst) are not allowed")


@dataclass(frozen=True)
class BatchBPResult:
    """Output of damped mean-field joint batch posterior inference."""

    log_posteriors: list[np.ndarray]
    posteriors: list[np.ndarray]
    p_absent: np.ndarray | None
    n_iters: int
    max_delta: float
    converged: bool
    wall_s: float


# ---------------------------------------------------------------------------
# Numba kernels: exact shifted modified cosine & fast uint64 Tanimoto / BP
# ---------------------------------------------------------------------------


@njit(cache=True, nogil=True)
def _popcnt64(x: np.uint64) -> np.int32:
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + (
        (x >> np.uint64(2)) & np.uint64(0x3333333333333333)
    )
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return np.int32((x * np.uint64(0x0101010101010101)) >> np.uint64(56))


@njit(cache=True, nogil=True)
def _compute_edge_kernels_numba(
    fp_u64: np.ndarray,
    pop: np.ndarray,
    offsets: np.ndarray,
    u_a: np.ndarray,
    u_b: np.ndarray,
    out_off: np.ndarray,
    out_k: np.ndarray,
    use_dm: bool,
    cand_masses: np.ndarray,
    u_delta_pmz: np.ndarray,
    w_dm: float,
    dm_tol_da: float,
) -> None:
    """Compute pairwise Tanimoto (optionally * (1 + w_dm * I(|dm_err| <= dm_tol_da)))
    for each unique undirected bag pair (u_a[e], u_b[e]).

    Stored in row-major order (K_a, K_b) at out_k[out_off[e] : out_off[e+1]].
    u_delta_pmz[e] is pmz(u_a[e]) - pmz(u_b[e]).
    """
    n_words = fp_u64.shape[1]
    n_edges = len(u_a)
    for e in range(n_edges):
        a = u_a[e]
        b = u_b[e]
        a0 = offsets[a]
        a1 = offsets[a + 1]
        b0 = offsets[b]
        b1 = offsets[b + 1]
        ka = a1 - a0
        kb = b1 - b0
        base = out_off[e]
        d_pmz = u_delta_pmz[e] if use_dm else 0.0
        for i in range(ka):
            idx_a = a0 + i
            pa = pop[idx_a]
            ma = cand_masses[idx_a] if use_dm else 0.0
            row_base = base + i * kb
            for j in range(kb):
                idx_b = b0 + j
                inter = np.int32(0)
                for w in range(n_words):
                    v = fp_u64[idx_a, w] & fp_u64[idx_b, w]
                    if v != np.uint64(0):
                        inter += _popcnt64(v)
                denom = pa + pop[idx_b] - inter
                val = np.float64(inter) / np.float64(denom) if denom > 0 else 0.0
                if use_dm and val > 0.0:
                    mb = cand_masses[idx_b]
                    if abs((ma - mb) - d_pmz) <= dm_tol_da:
                        val *= 1.0 + w_dm
                out_k[row_base + j] = np.float32(val)


@njit(cache=True, nogil=True)
def _log_softmax_slice(
    src: np.ndarray,
    dst: np.ndarray,
    start: int,
    end: int,
    has_absent: bool,
    log_p_abs_val: float,
) -> float:
    """Normalize src[start:end] (and optional absent mass) into dst[start:end].

    Returns p_absent if has_absent else 0.0.
    """
    if end <= start:
        return 1.0 if has_absent else 0.0
    m = src[start]
    for i in range(start + 1, end):
        if src[i] > m:
            m = src[i]
    if has_absent and log_p_abs_val > m:
        m = log_p_abs_val
    s = 0.0
    for i in range(start, end):
        s += np.exp(src[i] - m)
    if has_absent:
        s += np.exp(log_p_abs_val - m)
    lse = m + np.log(s)
    for i in range(start, end):
        dst[i] = src[i] - lse
    if has_absent:
        return np.exp(log_p_abs_val - lse)
    return 0.0


@njit(cache=True, nogil=True)
def _bp_iterate_numba(
    log_p0: np.ndarray,
    offsets: np.ndarray,
    e_src: np.ndarray,
    e_dst: np.ndarray,
    e_weight: np.ndarray,
    e_pair_idx: np.ndarray,
    e_transpose: np.ndarray,
    pair_off: np.ndarray,
    pair_k: np.ndarray,
    use_uniq: bool,
    w_uniq: float,
    key_ids: np.ndarray,
    n_unique_keys: int,
    has_absent: bool,
    log_p_absent: np.ndarray,
    n_iters: int,
    damping: float,
    tol: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, float, bool]:
    """Run synchronous damped mean-field BP iterations in float64."""
    n_bags = len(offsets) - 1
    total_cands = len(log_p0)
    log_q = np.empty(total_cands, dtype=np.float64)
    q = np.empty(total_cands, dtype=np.float64)
    p_abs = np.zeros(n_bags, dtype=np.float64)

    # Initial normalization q^{(0)} = softmax(log_p0)
    for b in range(n_bags):
        s0 = offsets[b]
        s1 = offsets[b + 1]
        pa = log_p_absent[b] if has_absent else -1e30
        p_abs[b] = _log_softmax_slice(log_p0, log_q, s0, s1, has_absent, pa)
        for i in range(s0, s1):
            q[i] = np.exp(log_q[i])

    u = np.empty(total_cands, dtype=np.float64)
    log_q_target = np.empty(total_cands, dtype=np.float64)
    log_q_next = np.empty(total_cands, dtype=np.float64)
    q_next = np.empty(total_cands, dtype=np.float64)
    key_sum = np.zeros(max(n_unique_keys, 1), dtype=np.float64)

    n_edges = len(e_src)
    iters_done = 0
    max_delta = 0.0
    converged = False

    for _it in range(n_iters):
        # Reset u to log_p0
        for i in range(total_cands):
            u[i] = log_p0[i]

        # Accumulate messages from all directed edges (src -> dst) synchronously from q
        for e in range(n_edges):
            w = e_weight[e]
            if w == 0.0:
                continue
            j = e_src[e]
            i = e_dst[e]
            j0 = offsets[j]
            j1 = offsets[j + 1]
            i0 = offsets[i]
            i1 = offsets[i + 1]
            ki = i1 - i0
            kj = j1 - j0
            if ki == 0 or kj == 0:
                continue
            p_idx = e_pair_idx[e]
            base = pair_off[p_idx]
            if not e_transpose[e]:
                # Stored as (ki, kj)
                for ci in range(ki):
                    row_base = base + ci * kj
                    acc = 0.0
                    for cj in range(kj):
                        acc += q[j0 + cj] * np.float64(pair_k[row_base + cj])
                    u[i0 + ci] += w * acc
            else:
                # Stored as (kj, ki)
                for cj in range(kj):
                    qj = q[j0 + cj]
                    if qj == 0.0:
                        continue
                    w_qj = w * qj
                    row_base = base + cj * ki
                    for ci in range(ki):
                        u[i0 + ci] += w_qj * np.float64(pair_k[row_base + ci])

        # Optional soft uniqueness penalty: -w_uniq * sum_{j != i} q_j(key_i)
        if use_uniq and w_uniq > 0.0:
            for k in range(n_unique_keys):
                key_sum[k] = 0.0
            for idx in range(total_cands):
                kid = key_ids[idx]
                if kid >= 0:
                    key_sum[kid] += q[idx]
            for b in range(n_bags):
                s0 = offsets[b]
                s1 = offsets[b + 1]
                for idx in range(s0, s1):
                    kid = key_ids[idx]
                    if kid >= 0:
                        other_mass = key_sum[kid] - q[idx]
                        if other_mass > 0.0:
                            u[idx] -= w_uniq * other_mass

        # Damped update in log-space + re-normalize
        max_delta = 0.0
        one_minus_eta = 1.0 - damping
        for b in range(n_bags):
            s0 = offsets[b]
            s1 = offsets[b + 1]
            if s1 <= s0:
                continue
            pa = log_p_absent[b] if has_absent else -1e30
            _log_softmax_slice(u, log_q_target, s0, s1, has_absent, pa)
            for idx in range(s0, s1):
                log_q_next[idx] = one_minus_eta * log_q[idx] + damping * log_q_target[idx]
            p_abs[b] = _log_softmax_slice(log_q_next, log_q_next, s0, s1, has_absent, pa)
            for idx in range(s0, s1):
                qn = np.exp(log_q_next[idx])
                q_next[idx] = qn
                diff = abs(qn - q[idx])
                if diff > max_delta:
                    max_delta = diff

        # Swap buffers
        for idx in range(total_cands):
            log_q[idx] = log_q_next[idx]
            q[idx] = q_next[idx]

        iters_done += 1
        if max_delta <= tol:
            converged = True
            break

    return log_q, q, p_abs, iters_done, max_delta, converged


@njit(cache=True, nogil=True)
def _match_pairs_numba(
    mz_a: np.ndarray,
    mz_b: np.ndarray,
    shift: float,
    tol: float,
    out_a: np.ndarray,
    out_b: np.ndarray,
    n: int,
) -> int:
    lo = 0
    na = len(mz_a)
    nb = len(mz_b)
    for i in range(na):
        target = mz_a[i] - shift
        while lo < nb and mz_b[lo] < target - tol:
            lo += 1
        j = lo
        while j < nb and mz_b[j] <= target + tol:
            if n < len(out_a):
                out_a[n] = i
                out_b[n] = j
            n += 1
            j += 1
    return n


@njit(cache=True, nogil=True)
def _modified_cosine_pair(
    mz_a: np.ndarray,
    w_a: np.ndarray,
    mz_b: np.ndarray,
    w_b: np.ndarray,
    shift: float,
    tol: float,
) -> tuple[float, int]:
    """Exact greedy shifted modified cosine (GNPS / matchms / casmi.studies.netseed)."""
    na = len(mz_a)
    nb = len(mz_b)
    if na == 0 or nb == 0:
        return 0.0, 0
    size = 2 * (na + nb) + 1
    while True:
        ia = np.empty(size, np.int64)
        ib = np.empty(size, np.int64)
        n = _match_pairs_numba(mz_a, mz_b, 0.0, tol, ia, ib, 0)
        if abs(shift) > tol:
            n = _match_pairs_numba(mz_a, mz_b, shift, tol, ia, ib, n)
        if n <= size:
            break
        size = n
    if n == 0:
        return 0.0, 0
    prod = np.empty(n, np.float64)
    for k in range(n):
        prod[k] = np.float64(w_a[ia[k]]) * np.float64(w_b[ib[k]])
    used_a = np.zeros(na, np.bool_)
    used_b = np.zeros(nb, np.bool_)
    score = 0.0
    matched = 0
    order = np.argsort(-prod)
    for idx in range(n):
        k = order[idx]
        a_i = ia[k]
        b_i = ib[k]
        if not used_a[a_i] and not used_b[b_i]:
            used_a[a_i] = True
            used_b[b_i] = True
            score += prod[k]
            matched += 1
    return score, matched


@njit(cache=True, nogil=True)
def _pairwise_bag_modcos_numba(
    n_bags: int,
    spec_bag: np.ndarray,
    spec_pol: np.ndarray,
    spec_pmz: np.ndarray,
    peak_off: np.ndarray,
    peak_mz: np.ndarray,
    peak_w: np.ndarray,
    tol_da: float,
    min_matched: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact best same-polarity shifted modified cosine for all bag pairs (i, j).

    Returns symmetric (N, N) arrays:
      - best_sim[i, j]     : max shifted modcos over same-polarity spectrum pairs (0 if < min_matched)
      - best_dpmz[i, j]    : pmz(i) - pmz(j) of the winning spectrum pair
      - best_matched[i, j] : matched peak count of the winning spectrum pair
    """
    best_sim = np.zeros((n_bags, n_bags), dtype=np.float64)
    best_dpmz = np.zeros((n_bags, n_bags), dtype=np.float64)
    best_matched = np.zeros((n_bags, n_bags), dtype=np.int32)

    n_spec = len(spec_bag)
    for sa in range(n_spec):
        ba = spec_bag[sa]
        pa = spec_pol[sa]
        a0 = peak_off[sa]
        a1 = peak_off[sa + 1]
        if a1 <= a0:
            continue
        mz_a = peak_mz[a0:a1]
        w_a = peak_w[a0:a1]
        pmz_a = spec_pmz[sa]
        for sb in range(sa + 1, n_spec):
            if spec_pol[sb] != pa:
                continue
            bb = spec_bag[sb]
            if bb == ba:
                continue
            b0 = peak_off[sb]
            b1 = peak_off[sb + 1]
            if b1 <= b0:
                continue
            mz_b = peak_mz[b0:b1]
            w_b = peak_w[b0:b1]
            pmz_b = spec_pmz[sb]
            shift = pmz_a - pmz_b
            sc, m_cnt = _modified_cosine_pair(mz_a, w_a, mz_b, w_b, shift, tol_da)
            if m_cnt >= min_matched and sc > best_sim[ba, bb]:
                best_sim[ba, bb] = sc
                best_sim[bb, ba] = sc
                best_dpmz[ba, bb] = shift
                best_dpmz[bb, ba] = -shift
                best_matched[ba, bb] = m_cnt
                best_matched[bb, ba] = m_cnt

    return best_sim, best_dpmz, best_matched


# ---------------------------------------------------------------------------
# Public helpers: spectrum cleaning, edge graph construction, FP packing
# ---------------------------------------------------------------------------


def clean_spectrum_for_modcos(
    mz: np.ndarray,
    intensity: np.ndarray,
    precursor_mz: float,
    *,
    noise_threshold: float = 0.01,
    precursor_window_da: float = 1.6,
    min_ms2_diff_da: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """Clean one MS/MS spectrum and return ascending (mz_f64, unit_sqrt_w_f64).

    Removes peaks >= precursor_mz - precursor_window_da (preventing trivial
    precursor-ion alignment on shifted modified cosine), denoises below
    ``noise_threshold`` of base peak, greedily centroids peaks within
    ``min_ms2_diff_da``, and applies sqrt-intensity unit L2 normalization.
    """
    mz_arr = np.asarray(mz, dtype=np.float64)
    int_arr = np.asarray(intensity, dtype=np.float64)
    if mz_arr.size == 0 or int_arr.size == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)

    mask = np.isfinite(mz_arr) & np.isfinite(int_arr) & (int_arr > 0.0)
    if np.isfinite(precursor_mz) and precursor_window_da > 0.0:
        mask &= mz_arr < (float(precursor_mz) - precursor_window_da)
    mz_arr = mz_arr[mask]
    int_arr = int_arr[mask]
    if mz_arr.size == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)

    max_int = float(int_arr.max())
    if max_int <= 0.0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    keep = int_arr >= (noise_threshold * max_int)
    mz_arr = mz_arr[keep]
    int_arr = int_arr[keep]
    if mz_arr.size == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)

    # Sort descending by intensity to centroid within min_ms2_diff_da
    if min_ms2_diff_da > 0.0 and mz_arr.size > 1:
        order_desc = np.argsort(-int_arr, kind="mergesort")
        mz_s = mz_arr[order_desc]
        int_s = int_arr[order_desc]
        used = np.zeros(mz_s.size, dtype=bool)
        kept_mz: list[float] = []
        kept_int: list[float] = []
        for idx in range(mz_s.size):
            if used[idx]:
                continue
            m0 = mz_s[idx]
            close = (~used) & (np.abs(mz_s - m0) <= min_ms2_diff_da)
            used |= close
            w_c = int_s[close]
            tot = float(w_c.sum())
            kept_mz.append(float(np.dot(mz_s[close], w_c) / tot))
            kept_int.append(tot)
        mz_arr = np.asarray(kept_mz, dtype=np.float64)
        int_arr = np.asarray(kept_int, dtype=np.float64)

    order_mz = np.argsort(mz_arr, kind="mergesort")
    mz_arr = mz_arr[order_mz]
    w = np.sqrt(int_arr[order_mz])
    norm = float(np.linalg.norm(w))
    if norm <= 0.0 or not np.isfinite(norm):
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    return mz_arr, w / norm


def _canonicalize_polarity(pol: Any) -> int:
    s = str(pol).strip().lower()
    if s in ("pos", "positive", "+", "1", "+1"):
        return 1
    if s in ("neg", "negative", "-", "-1"):
        return -1
    return 0


def build_spectral_edges(
    bag_indices: Sequence[int] | np.ndarray,
    polarities: Sequence[Any] | np.ndarray,
    precursor_mzs: Sequence[float] | np.ndarray,
    mzs_list: Sequence[np.ndarray],
    intensities_list: Sequence[np.ndarray],
    *,
    n_bags: int | None = None,
    min_sim: float = 0.50,
    min_matched: int = 4,
    top_k_nb: int = 10,
    tol_da: float = 0.02,
    noise_threshold: float = 0.01,
    precursor_window_da: float = 1.6,
    min_ms2_diff_da: float = 0.05,
    symmetrize: bool = False,
) -> tuple[BatchEdgeGraph, np.ndarray]:
    """Build directed spectral-similarity edges (src -> dst) via exact shifted modcos.

    Each bag may have 1 or more spectra; the similarity between two bags i != j is
    the maximum exact shifted modified cosine over all same-polarity spectrum pairs
    with at least ``min_matched`` matched peaks. For each target bag ``dst = i``,
    keeps up to ``top_k_nb`` neighbors ``src = j`` with ``sim_ij >= min_sim``.

    Returns:
        ``(edge_graph, max_sim_per_bag)`` where ``max_sim_per_bag`` has shape ``(N,)``.
    """
    bag_arr = np.asarray(bag_indices, dtype=np.int64)
    n_spec = len(bag_arr)
    if n_bags is None:
        n_bags = int(bag_arr.max()) + 1 if n_spec > 0 else 0
    if n_bags == 0 or n_spec == 0:
        empty = BatchEdgeGraph(
            src=np.zeros(0, dtype=np.int64),
            dst=np.zeros(0, dtype=np.int64),
            sim=np.zeros(0, dtype=np.float64),
            delta_pmz=np.zeros(0, dtype=np.float64),
            matched_peaks=np.zeros(0, dtype=np.int32),
        )
        return empty, np.zeros(n_bags, dtype=np.float64)

    pol_arr = np.asarray([_canonicalize_polarity(p) for p in polarities], dtype=np.int8)
    pmz_arr = np.asarray(precursor_mzs, dtype=np.float64)

    cleaned_mzs: list[np.ndarray] = []
    cleaned_ws: list[np.ndarray] = []
    lens = np.empty(n_spec, dtype=np.int64)
    for k in range(n_spec):
        cmz, cw = clean_spectrum_for_modcos(
            mzs_list[k],
            intensities_list[k],
            float(pmz_arr[k]),
            noise_threshold=noise_threshold,
            precursor_window_da=precursor_window_da,
            min_ms2_diff_da=min_ms2_diff_da,
        )
        cleaned_mzs.append(cmz)
        cleaned_ws.append(cw)
        lens[k] = cmz.size

    peak_off = np.zeros(n_spec + 1, dtype=np.int64)
    np.cumsum(lens, out=peak_off[1:])
    total_peaks = int(peak_off[-1])
    if total_peaks == 0:
        empty = BatchEdgeGraph(
            src=np.zeros(0, dtype=np.int64),
            dst=np.zeros(0, dtype=np.int64),
            sim=np.zeros(0, dtype=np.float64),
            delta_pmz=np.zeros(0, dtype=np.float64),
            matched_peaks=np.zeros(0, dtype=np.int32),
        )
        return empty, np.zeros(n_bags, dtype=np.float64)

    peak_mz = np.concatenate(cleaned_mzs)
    peak_w = np.concatenate(cleaned_ws)

    best_sim, best_dpmz, best_matched = _pairwise_bag_modcos_numba(
        n_bags,
        bag_arr,
        pol_arr,
        pmz_arr,
        peak_off,
        peak_mz,
        peak_w,
        float(tol_da),
        int(min_matched),
    )

    max_sim_per_bag = best_sim.max(axis=1) if n_bags > 0 else np.zeros(0, dtype=np.float64)

    # Select top_k_nb incoming neighbors j -> i with sim_ij >= min_sim
    selected_edges: dict[tuple[int, int], tuple[float, float, int]] = {}
    for i in range(n_bags):
        row = best_sim[i]
        cand_js = np.flatnonzero(row >= min_sim)
        if cand_js.size == 0:
            continue
        if cand_js.size > top_k_nb:
            # Sort descending by sim; deterministic tie-break on matched_peaks
            scores = row[cand_js]
            m_cnts = best_matched[i, cand_js]
            order = np.lexsort((-m_cnts, -scores))[:top_k_nb]
            cand_js = cand_js[order]
        for j_val in cand_js.tolist():
            j = int(j_val)
            if j == i:
                continue
            sc = float(best_sim[i, j])
            dp = float(best_dpmz[i, j])
            mc = int(best_matched[i, j])
            selected_edges[(j, i)] = (sc, dp, mc)
            if symmetrize and (i, j) not in selected_edges:
                selected_edges[(i, j)] = (sc, -dp, mc)

    if not selected_edges:
        empty = BatchEdgeGraph(
            src=np.zeros(0, dtype=np.int64),
            dst=np.zeros(0, dtype=np.int64),
            sim=np.zeros(0, dtype=np.float64),
            delta_pmz=np.zeros(0, dtype=np.float64),
            matched_peaks=np.zeros(0, dtype=np.int32),
        )
        return empty, max_sim_per_bag

    keys_sorted = sorted(selected_edges.keys())
    n_e = len(keys_sorted)
    src = np.empty(n_e, dtype=np.int64)
    dst = np.empty(n_e, dtype=np.int64)
    sim = np.empty(n_e, dtype=np.float64)
    dpmz = np.empty(n_e, dtype=np.float64)
    mpks = np.empty(n_e, dtype=np.int32)
    for idx, (j, i) in enumerate(keys_sorted):
        sc, dp, mc = selected_edges[(j, i)]
        src[idx] = j
        dst[idx] = i
        sim[idx] = sc
        dpmz[idx] = dp
        mpks[idx] = mc

    return BatchEdgeGraph(
        src=src,
        dst=dst,
        sim=sim,
        delta_pmz=dpmz,
        matched_peaks=mpks,
    ), max_sim_per_bag


def _pack_fp_to_u64(fp: np.ndarray) -> np.ndarray:
    """Canonicalize candidate FP2048 array to contiguous uint64 shape (K, 32)."""
    arr = np.asarray(fp)
    if arr.ndim == 1 and arr.size == 0:
        return np.zeros((0, 32), dtype=np.uint64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D fingerprint array, got shape {arr.shape}")
    k, d = arr.shape
    if arr.dtype == np.uint64 and d == 32:
        return np.ascontiguousarray(arr)
    if arr.dtype == np.uint8 and d == 256:
        return np.ascontiguousarray(arr).view(np.uint64)
    if d == 2048:
        bits = (arr != 0).astype(np.uint8, copy=False)
        packed_u8 = np.packbits(bits, axis=1, bitorder="big")
        return np.ascontiguousarray(packed_u8).view(np.uint64)
    raise ValueError(
        f"Unsupported FP2048 format: shape={arr.shape}, dtype={arr.dtype}. "
        "Expected (K, 32) uint64, (K, 256) uint8, or (K, 2048) bits."
    )


def _normalize_edges(
    edges: BatchEdgeGraph | Sequence[tuple[int, int, float]] | Sequence[tuple[int, int, float, float]],
    n_bags: int,
) -> BatchEdgeGraph:
    if isinstance(edges, BatchEdgeGraph):
        edges.validate(n_bags)
        return edges
    edge_list = list(edges)
    if not edge_list:
        return BatchEdgeGraph(
            src=np.zeros(0, dtype=np.int64),
            dst=np.zeros(0, dtype=np.int64),
            sim=np.zeros(0, dtype=np.float64),
        )
    has_dpmz = len(edge_list[0]) >= 4
    src = np.empty(len(edge_list), dtype=np.int64)
    dst = np.empty(len(edge_list), dtype=np.int64)
    sim = np.empty(len(edge_list), dtype=np.float64)
    dpmz = np.empty(len(edge_list), dtype=np.float64) if has_dpmz else None
    for idx, tup in enumerate(edge_list):
        src[idx] = int(tup[0])
        dst[idx] = int(tup[1])
        sim[idx] = float(tup[2])
        if dpmz is not None:
            dpmz[idx] = float(tup[3])
    g = BatchEdgeGraph(src=src, dst=dst, sim=sim, delta_pmz=dpmz)
    g.validate(n_bags)
    return g


def _log_softmax_1d(x: np.ndarray, log_p_abs: float | None = None) -> tuple[np.ndarray, float | None]:
    if x.size == 0:
        return np.zeros(0, dtype=np.float64), (1.0 if log_p_abs is not None else None)
    m = float(np.max(x))
    if log_p_abs is not None and log_p_abs > m:
        m = float(log_p_abs)
    s = float(np.sum(np.exp(x - m)))
    if log_p_abs is not None:
        s += float(np.exp(log_p_abs - m))
    lse = m + float(np.log(s))
    out = x - lse
    p_abs = float(np.exp(log_p_abs - lse)) if log_p_abs is not None else None
    return out, p_abs


def run_batch_bp(
    log_p0: Sequence[np.ndarray],
    fps: Sequence[np.ndarray],
    edges: BatchEdgeGraph | Sequence[tuple[int, int, float]] | Sequence[tuple[int, int, float, float]],
    *,
    config: BatchBPConfig | None = None,
    fp_pops: Sequence[np.ndarray] | None = None,
    cand_masses: Sequence[np.ndarray] | None = None,
    cand_keys: Sequence[Sequence[str]] | None = None,
    log_p_absent: np.ndarray | None = None,
) -> BatchBPResult:
    """Run damped mean-field / soft loopy-BP over an N-bag batch.

    Args:
        log_p0: Length-N sequence of 1D arrays of initial log-posteriors over
            ``metric_key``-aggregated candidates per bag.
        fps: Length-N sequence of candidate FP2048 fingerprints per bag
            (each ``(K_i, 32) uint64``, ``(K_i, 256) uint8``, or ``(K_i, 2048)`` bits).
        edges: Directed spectral-similarity edges ``(src_j, dst_i, sim_ij)`` (or
            ``BatchEdgeGraph`` with optional ``delta_pmz = pmz_dst - pmz_src``).
        config: ``BatchBPConfig`` hyperparameters.
        fp_pops: Optional precomputed popcounts ``(K_i,)`` per bag.
        cand_masses: Optional exact neutral masses ``(K_i,)`` per bag for exact-``Δm``
            consistency when ``config.w_dm > 0`` and ``edges.delta_pmz`` is set.
        cand_keys: Optional ``metric_key`` strings ``(K_i,)`` per bag for soft
            uniqueness penalty when ``config.w_uniq > 0``.
        log_p_absent: Optional ``(N,)`` array of absent-class log scores per bag.

    Returns:
        ``BatchBPResult`` with updated per-bag ``log_posteriors`` and ``posteriors``.
    """
    t0 = time.perf_counter()
    cfg = config if config is not None else BatchBPConfig()
    n_bags = len(log_p0)
    if len(fps) != n_bags:
        raise ValueError(f"len(fps)={len(fps)} != len(log_p0)={n_bags}")
    if fp_pops is not None and len(fp_pops) != n_bags:
        raise ValueError(f"len(fp_pops)={len(fp_pops)} != len(log_p0)={n_bags}")
    if cand_masses is not None and len(cand_masses) != n_bags:
        raise ValueError(f"len(cand_masses)={len(cand_masses)} != len(log_p0)={n_bags}")
    if cand_keys is not None and len(cand_keys) != n_bags:
        raise ValueError(f"len(cand_keys)={len(cand_keys)} != len(log_p0)={n_bags}")

    has_absent = log_p_absent is not None
    log_p_abs_arr = (
        np.asarray(log_p_absent, dtype=np.float64)
        if has_absent
        else np.zeros(n_bags, dtype=np.float64)
    )
    if has_absent and len(log_p_abs_arr) != n_bags:
        raise ValueError(f"len(log_p_absent)={len(log_p_abs_arr)} != n_bags={n_bags}")

    if n_bags == 0:
        return BatchBPResult(
            log_posteriors=[],
            posteriors=[],
            p_absent=np.zeros(0, dtype=np.float64) if has_absent else None,
            n_iters=0,
            max_delta=0.0,
            converged=True,
            wall_s=time.perf_counter() - t0,
        )

    edge_graph = _normalize_edges(edges, n_bags)
    lp0_list = [np.asarray(x, dtype=np.float64) for x in log_p0]

    # Fast exact-identity path: w_batch == 0 and w_uniq == 0, or no edges and w_uniq == 0, or n_iters == 0
    no_message_effect = (cfg.w_batch == 0.0 or len(edge_graph) == 0)
    no_uniq_effect = (cfg.w_uniq == 0.0 or cand_keys is None)
    if cfg.n_iters == 0 or (no_message_effect and no_uniq_effect):
        out_lp: list[np.ndarray] = []
        out_p: list[np.ndarray] = []
        out_pabs = np.zeros(n_bags, dtype=np.float64) if has_absent else None
        for i in range(n_bags):
            lp_norm, pa = _log_softmax_1d(
                lp0_list[i], float(log_p_abs_arr[i]) if has_absent else None
            )
            out_lp.append(lp_norm)
            out_p.append(np.exp(lp_norm))
            if out_pabs is not None and pa is not None:
                out_pabs[i] = pa
        return BatchBPResult(
            log_posteriors=out_lp,
            posteriors=out_p,
            p_absent=out_pabs,
            n_iters=0,
            max_delta=0.0,
            converged=True,
            wall_s=time.perf_counter() - t0,
        )

    # Flatten per-bag arrays
    counts = np.asarray([len(x) for x in lp0_list], dtype=np.int64)
    offsets = np.zeros(n_bags + 1, dtype=np.int64)
    np.cumsum(counts, out=offsets[1:])
    total_cands = int(offsets[-1])

    lp0_flat = np.concatenate(lp0_list) if total_cands > 0 else np.zeros(0, dtype=np.float64)

    # Pack fingerprints into contiguous (total_cands, 32) uint64
    fp_parts = [_pack_fp_to_u64(f) for f in fps]
    for i, fp_i in enumerate(fp_parts):
        if fp_i.shape[0] != counts[i]:
            raise ValueError(f"Bag {i}: fps has {fp_i.shape[0]} rows, log_p0 has {counts[i]}")
    fp_flat = np.concatenate(fp_parts, axis=0) if total_cands > 0 else np.zeros((0, 32), dtype=np.uint64)

    if fp_pops is not None:
        pop_parts = [np.asarray(p, dtype=np.int32) for p in fp_pops]
        pop_flat = np.concatenate(pop_parts) if total_cands > 0 else np.zeros(0, dtype=np.int32)
    else:
        pop_flat = (
            np.bitwise_count(fp_flat).sum(axis=1).astype(np.int32)
            if total_cands > 0
            else np.zeros(0, dtype=np.int32)
        )

    # Optional exact-delta-m arrays
    use_dm = (
        cfg.w_dm > 0.0
        and cand_masses is not None
        and edge_graph.delta_pmz is not None
        and len(edge_graph) > 0
    )
    if use_dm:
        assert cand_masses is not None
        mass_parts = [np.asarray(m, dtype=np.float64) for m in cand_masses]
        for i, m_i in enumerate(mass_parts):
            if m_i.shape[0] != counts[i]:
                raise ValueError(f"Bag {i}: cand_masses has {m_i.shape[0]} rows, log_p0 has {counts[i]}")
        mass_flat = np.concatenate(mass_parts) if total_cands > 0 else np.zeros(0, dtype=np.float64)
    else:
        mass_flat = np.zeros(max(total_cands, 1), dtype=np.float64)

    # Optional soft uniqueness key mapping
    use_uniq = cfg.w_uniq > 0.0 and cand_keys is not None
    if use_uniq:
        assert cand_keys is not None
        key_to_id: dict[str, int] = {}
        key_ids = np.full(total_cands, -1, dtype=np.int64)
        for i in range(n_bags):
            ks = cand_keys[i]
            if len(ks) != counts[i]:
                raise ValueError(f"Bag {i}: cand_keys has {len(ks)} items, log_p0 has {counts[i]}")
            base = int(offsets[i])
            for c_idx, k_str in enumerate(ks):
                if not k_str:
                    continue
                kid = key_to_id.get(k_str)
                if kid is None:
                    kid = len(key_to_id)
                    key_to_id[k_str] = kid
                key_ids[base + c_idx] = kid
        n_unique_keys = len(key_to_id)
    else:
        key_ids = np.zeros(max(total_cands, 1), dtype=np.int64)
        n_unique_keys = 0

    # Prepare directed edge weights and deduplicate undirected bag pairs for kernel computation
    n_e = len(edge_graph) if cfg.w_batch > 0.0 else 0
    if n_e > 0:
        e_src = np.asarray(edge_graph.src, dtype=np.int64)
        e_dst = np.asarray(edge_graph.dst, dtype=np.int64)
        e_sim = np.asarray(edge_graph.sim, dtype=np.float64)
        e_weight = cfg.w_batch * e_sim
        if cfg.normalize_degree:
            deg_sum = np.zeros(n_bags, dtype=np.float64)
            np.add.at(deg_sum, e_dst, e_sim)
            denom = deg_sum[e_dst]
            e_weight = np.where(denom > 0.0, e_weight / np.maximum(denom, 1e-12), 0.0)

        # Deduplicate undirected pairs (a, b) with a < b (or exact (dst, src) if asymmetric delta_pmz)
        pair_map: dict[tuple[int, int, float], int] = {}
        u_a_list: list[int] = []
        u_b_list: list[int] = []
        u_dpmz_list: list[float] = []
        e_pair_idx = np.empty(n_e, dtype=np.int64)
        e_transpose = np.empty(n_e, dtype=np.bool_)

        dpmz_arr = edge_graph.delta_pmz
        for idx in range(n_e):
            j = int(e_src[idx])
            i = int(e_dst[idx])
            # Stored kernel has rows = u_a, cols = u_b, and u_dpmz = pmz(u_a) - pmz(u_b).
            # Directed edge needs rows = i (dst), cols = j (src), with dpmz = pmz(i) - pmz(j).
            if i < j:
                a, b = i, j
                tr = False
                dp = float(dpmz_arr[idx]) if (use_dm and dpmz_arr is not None) else 0.0
            else:
                a, b = j, i
                tr = True
                dp = -float(dpmz_arr[idx]) if (use_dm and dpmz_arr is not None) else 0.0
            dp_key = round(dp, 6) if use_dm else 0.0
            pkey = (a, b, dp_key)
            p_idx = pair_map.get(pkey)
            if p_idx is None:
                p_idx = len(u_a_list)
                pair_map[pkey] = p_idx
                u_a_list.append(a)
                u_b_list.append(b)
                u_dpmz_list.append(dp)
            e_pair_idx[idx] = p_idx
            e_transpose[idx] = tr

        u_a = np.asarray(u_a_list, dtype=np.int64)
        u_b = np.asarray(u_b_list, dtype=np.int64)
        u_dpmz = np.asarray(u_dpmz_list, dtype=np.float64)
        pair_sizes = counts[u_a] * counts[u_b]
        pair_off = np.zeros(len(u_a) + 1, dtype=np.int64)
        np.cumsum(pair_sizes, out=pair_off[1:])
        pair_k = np.empty(int(pair_off[-1]), dtype=np.float32)

        _compute_edge_kernels_numba(
            fp_flat,
            pop_flat,
            offsets,
            u_a,
            u_b,
            pair_off,
            pair_k,
            use_dm,
            mass_flat,
            u_dpmz,
            float(cfg.w_dm),
            float(cfg.dm_tol_da),
        )
    else:
        e_src = np.zeros(0, dtype=np.int64)
        e_dst = np.zeros(0, dtype=np.int64)
        e_weight = np.zeros(0, dtype=np.float64)
        e_pair_idx = np.zeros(0, dtype=np.int64)
        e_transpose = np.zeros(0, dtype=np.bool_)
        pair_off = np.zeros(1, dtype=np.int64)
        pair_k = np.zeros(0, dtype=np.float32)

    log_q_flat, q_flat, p_abs_out, n_iters_done, max_delta, converged = _bp_iterate_numba(
        lp0_flat,
        offsets,
        e_src,
        e_dst,
        e_weight,
        e_pair_idx,
        e_transpose,
        pair_off,
        pair_k,
        use_uniq,
        float(cfg.w_uniq),
        key_ids,
        n_unique_keys,
        has_absent,
        log_p_abs_arr,
        int(cfg.n_iters),
        float(cfg.damping),
        float(cfg.tol),
    )

    out_lp = [log_q_flat[int(offsets[i]) : int(offsets[i + 1])].copy() for i in range(n_bags)]
    out_p = [q_flat[int(offsets[i]) : int(offsets[i + 1])].copy() for i in range(n_bags)]

    return BatchBPResult(
        log_posteriors=out_lp,
        posteriors=out_p,
        p_absent=p_abs_out if has_absent else None,
        n_iters=int(n_iters_done),
        max_delta=float(max_delta),
        converged=bool(converged),
        wall_s=time.perf_counter() - t0,
    )
