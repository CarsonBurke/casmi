"""All-positive Forward discovery for a single slate, with bounded workspaces.

Logits are normalized before summing ion lanes. GPU tiles collapse duplicate
(instance, mass-bin) entries before transfer. Only sorted, occupied bins survive
a Forward chunk, using eight bytes per entry. No discovery state is reusable
between slates, parameter updates or acquisition policies.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from casmi.v33.bilateral_packer import (
    PEAK_STATIC_DIM,
    _exact_perm_invariant_disagreement,
    _has_match_within_tol,
)
from casmi.v33.ion_index import IonIndex

# Scratch budgets, independent of the selection policy. These never limit the
# number of candidates, ions or bins considered for the result.
LANES_PER_TILE = 262_144
CELLS_PER_TILE = 131_072
_MAX_BIN = np.iinfo(np.int32).max
_Row = tuple[np.ndarray, np.ndarray]


@dataclass(frozen=True)
class PositiveBins:
    """One sorted (int32 bin, float32 probability) row per global scan instance."""

    by_instance: dict[int, _Row]

    @classmethod
    def merge(cls, chunks: Sequence[PositiveBins]) -> PositiveBins:
        merged = {}
        for chunk in chunks:
            if not isinstance(chunk, cls) or merged.keys() & chunk.by_instance.keys():
                raise ValueError("Inconsistent or overlapping Forward discovery chunks")
            merged.update(chunk.by_instance)
        return cls(merged)


@torch.no_grad()
def positive_ion_bins(
    out: Mapping[str, Any],
    offset: int,
    width: float,
    *,
    lanes_per_tile: int = LANES_PER_TILE,
) -> PositiveBins:
    """Sum every finite positive lane per candidate and scan, including coincidences.

    Normalize in the same FP32 arithmetic as the live Forward. Use double
    precision in the stable segmented sum, then round to the packer's FP32
    probability once after merging tile boundaries. No clipping up to a
    synthetic lower bound. Underflowed FP32 bins are not positive predictions.
    """
    logits = out["row_log_p_det"]
    valid = out["row_item_valid"]
    ion_mz = out["row_ion_mz"]
    row_spec = out["row_spec"]
    z = out.get("z_s_safe")
    rows_per_tile = max(1, lanes_per_tile // logits.shape[1])
    rows: dict[int, _Row] = {}
    for start in range(0, logits.shape[0], rows_per_tile):
        block = slice(start, start + rows_per_tile)
        lp = logits[block].float()
        if z is not None:
            lp = lp - z.float()[row_spec[block].long(), None]
        r, c = torch.nonzero(valid[block] & torch.isfinite(lp), as_tuple=True)
        if not r.numel():
            continue
        p = torch.exp(lp[r, c].clamp_max(0.0))
        r = r + start
        inst = row_spec[r].long()
        mz = ion_mz.at(r, c, inst) if isinstance(ion_mz, IonIndex) else ion_mz[r, c]
        # Key zero within an instance is outside every physical window.
        # Reserve the upper int32 sentinel to fail closed on invalid grid sizes.
        bins = torch.round(mz.double() / width).nan_to_num(nan=0.0).clamp(0, _MAX_BIN).long()
        keys = (inst << 32) | bins
        ordered, perm = torch.sort(keys, stable=True)
        unique, lengths = torch.unique_consecutive(ordered, return_counts=True)
        sums = torch.segment_reduce(p[perm].double(), "sum", lengths=lengths)
        # Transfer once per tile after aggregating all duplicate masses.
        packed = torch.stack((unique, sums.view(torch.int64))).cpu().numpy()
        spec = packed[0] >> 32
        ids = (packed[0] & 0xFFFFFFFF).astype(np.int32)
        vals = packed[1].view(np.float64)
        if np.any((spec < 0) | (ids < 0) | (ids == _MAX_BIN)):
            raise ValueError("Invalid mass or bin width during all-positive discovery")
        ends = np.r_[np.flatnonzero(spec[1:] != spec[:-1]) + 1, spec.size]
        lo = 0
        for hi in ends:
            keep = (ids[lo:hi] > 0) & (vals[lo:hi] > 0.0)
            if keep.any():
                index = int(spec[lo]) + offset
                bins_i, p_i = ids[lo:hi][keep], vals[lo:hi][keep]
                if index in rows:
                    # One spectrum can straddle any number of tiles. Merge
                    # immediately, keeping one double per occupied mass bin.
                    prev_ids, prev_p = rows[index]
                    bins_i, inv = np.unique(np.concatenate((prev_ids, bins_i)), return_inverse=True)
                    p_i = np.bincount(inv, weights=np.concatenate((prev_p, p_i)))
                rows[index] = bins_i, p_i
            lo = hi

    for inst, (ids, values) in rows.items():
        rows[inst] = ids, np.minimum(values, 1.0).astype(np.float32)
    return PositiveBins(rows)


def _gather(rows: list[tuple[int, _Row]], ids: np.ndarray, n: int) -> np.ndarray:
    """Only materialize a candidate-by-bin tile or the requested final columns."""
    matrix = np.zeros((n, ids.size), dtype=np.float32)
    for i, (bins, probs) in rows:
        pos = np.minimum(np.searchsorted(bins, ids), bins.size - 1)
        matrix[i] = np.where(bins[pos] == ids, probs[pos], 0.0)
    return matrix


def _union_max(rows: list[tuple[int, _Row]]) -> tuple[np.ndarray, np.ndarray]:
    """One maximum per occupied bin, never a candidate-by-union matrix."""
    if not rows:
        return np.empty(0, np.int32), np.empty(0, np.float32)
    length = 1 + max(int(bins[-1]) for _, (bins, _) in rows)
    if length <= 1 << 20:
        maxima = np.zeros(length, np.float32)
        for _, (bins, values) in rows:
            maxima[bins] = np.maximum(maxima[bins], values)
        ids = np.flatnonzero(maxima).astype(np.int32)
        return ids, maxima[ids]
    # Avoid a huge array for an unusually fine user-specified mass grid.
    ids = np.unique(np.concatenate([bins for _, (bins, _) in rows]))
    maxima = np.zeros(ids.size, np.float32)
    for _, (bins, values) in rows:
        j = np.searchsorted(ids, bins)
        maxima[j] = np.maximum(maxima[j], values)
    return ids, maxima


def _scan_population(
    pool: PositiveBins,
    instances: np.ndarray,
    valid: np.ndarray,
    present: np.ndarray,
    pmz: float,
    cfg: Any,
) -> tuple[list[tuple[int, _Row]], np.ndarray, np.ndarray]:
    rows = [
        (i, pool.by_instance[int(instances[i])])
        for i in np.flatnonzero(valid)
        if int(instances[i]) in pool.by_instance
    ]
    ids, maxima = _union_max(rows)
    mz = ids.astype(np.float64) * cfg.absent_bin_width_da
    eligible = (mz > 0.0) & (mz <= pmz + cfg.absent_max_above_pmz_da)
    eligible &= ~_has_match_within_tol(present, mz, cfg.absent_tol_da, cfg.absent_ppm_tol)
    return rows, ids[eligible], maxima[eligible]


def select_positive_bins(
    pool: PositiveBins,
    instances: np.ndarray,
    valid: np.ndarray,
    formula_ids: np.ndarray,
    present: np.ndarray,
    pmz: float,
    cfg: Any,
    *,
    cells_per_tile: int = CELLS_PER_TILE,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the exact top disagreement bins of this scan, in canonical order.

    For any group of candidates, every probability, median and standard
    deviation lies in [0, p_max]. Thus every disagreement (including a
    within-formula maximum) is bounded by p_max * (1 + abs(tiebreak)).
    Traverse bins in descending p_max. Once the next upper bound is strictly
    below the kth score, all remaining bins lose, even after tie breaking.
    Per-scan top K contains every possible global top K winner. No lower
    intensity cut or probabilistic subsampling participates in the decision.
    """
    n = len(valid)
    rows, ids, maxima = _scan_population(pool, instances, valid, present, pmz, cfg)
    order = np.argsort(-maxima, kind="stable")
    k = int(cfg.max_absent_peaks)
    if k <= 0 or not order.size:
        return ids[:0], np.empty((n, 0), dtype=np.float32)

    scale = 1.0 + abs(float(cfg.absent_std_tiebreak))
    if not math.isfinite(scale):
        raise ValueError("Invalid disagreement tiebreak")
    step = max(2, min(cells_per_tile // max(n, 1), max(2 * k, 256)))
    best = np.empty(0, np.int64)
    best_score = best_std = np.empty(0, np.float64)
    for lo in range(0, len(order), step):
        if len(best) == k and float(maxima[order[lo]]) * scale < best_score[-1]:
            break
        pos = order[lo : lo + step]
        query = ids[pos]
        # Keep reductions strided if just one column remains. NumPy can
        # otherwise change summation order at a tile boundary.
        if pos.size == 1:
            query = np.repeat(query, 2)
        score, _, std = _exact_perm_invariant_disagreement(
            _gather(rows, query, n),
            valid,
            formula_ids=formula_ids,
            mode=cfg.absent_rank_mode,
            use_sf_disagreement=True,
            std_tiebreak=cfg.absent_std_tiebreak,
        )
        candidates = np.concatenate((best, pos))
        scores = np.concatenate((best_score, score[: len(pos)]))
        stds = np.concatenate((best_std, std[: len(pos)]))
        take = np.lexsort((ids[candidates], -maxima[candidates], -stds, -scores))[:k]
        best, best_score, best_std = candidates[take], scores[take], stds[take]
    selected = np.sort(ids[best])
    return selected, _gather(rows, selected, n)


@dataclass(frozen=True)
class AbsenceContext:
    """Acquisition features shared by selection and final absent-edge scoring."""

    pmz: float
    ce: float
    has_ce: float
    instrument: int
    scan_fraction: float
    survival: float
    min_observed: float

    def features(self, mz: np.ndarray, suppressed: np.ndarray) -> np.ndarray:
        out = np.zeros((mz.size, PEAK_STATIC_DIM), dtype=np.float32)
        out[:, 0] = np.clip(mz / self.pmz, 0.0, 2.0)
        out[:, 1] = np.clip((self.pmz - mz) / self.pmz, -1.0, 2.0)
        out[:, 4] = self.ce
        out[:, 5] = self.has_ce
        out[:, 6] = 1.0
        out[:, 7] = self.scan_fraction
        out[:, 8] = self.pmz / 1000.0
        out[:, 9] = math.log(self.pmz / 300.0)
        out[:, 10] = self.survival
        out[:, 11] = np.log1p(np.abs(mz - self.pmz) / max(self.pmz, 1.0) * 1e4) / 10.0
        out[:, 12] = np.clip((mz - self.min_observed) / self.pmz, -2.0, 2.0)
        out[:, 14] = suppressed
        return out


@torch.no_grad()
def _absence_ranges(
    head: torch.nn.Module,
    features: np.ndarray,
    instrument: int,
    ids: np.ndarray,
    rows: list[tuple[int, _Row]],
    n_valid: int,
    *,
    cells_per_tile: int = 65_536,
) -> np.ndarray:
    """Exact pairwise span in estimated log P(no observed ion | candidate).

    The detection MLP need not be monotone. Read every positive candidate
    probability and one zero iff any valid candidate has no ion at this bin.
    No fitting, no gradient through the discrete decision, and no candidate
    identity, target, priors or global cross-slate state enter this calculation.
    """
    device = next(head.parameters()).device
    count = ids.size
    features_t = torch.as_tensor(features, device=device)
    lower = torch.full((count,), torch.inf, dtype=torch.float32, device=device)
    upper = torch.full_like(lower, -torch.inf)
    # Batch by mass, independently of candidate order. Evaluate each
    # (bin, FP32 intensity) exactly once. Equal signals otherwise acquire
    # tiny artificial ranges from GEMM row positions and tail reductions.
    # Peak scratch is one sparse tile or one column if K exceeds its size.
    last = max(int(b[-1]) for _, (b, _) in rows)
    lookup = None
    if last < 1 << 20:
        lookup = np.full(last + 1, -1, dtype=np.int32)
        lookup[ids] = np.arange(count, dtype=np.int32)

    def columns(bins: np.ndarray) -> np.ndarray:
        if lookup is not None:
            return lookup[bins]
        pos = np.minimum(np.searchsorted(ids, bins), count - 1)
        return np.where(ids[pos] == bins, pos, -1)

    hits = np.zeros(count, np.int32)
    for _, (bins, _) in rows:
        pos = columns(bins)
        hits[pos[pos >= 0]] += 1  # sorted column indices are unique within a candidate
    if np.any((hits == 0) | (hits > n_valid)):
        raise ValueError("Inconsistent candidate support for occupancy selection")
    missing = hits < n_valid
    offsets = np.r_[0, np.cumsum(hits + missing)]
    lo = 0
    while lo < count:
        bound = offsets[lo] + max(cells_per_tile, n_valid)
        hi = int(np.searchsorted(offsets, bound, side="right")) - 1
        # All probabilities are non-negative FP32, so the low 32 bits are
        # a lossless intensity key. A zero represents all missing rivals.
        events = np.empty(offsets[hi] - offsets[lo], dtype=np.int64)
        zeros = np.flatnonzero(missing[lo:hi]) + lo
        used = len(zeros)
        events[:used] = zeros << 32
        for _, (bins, probs) in rows:
            a, b = np.searchsorted(bins, [ids[lo], int(ids[hi - 1]) + 1])
            pos = columns(bins[a:b])
            keep = pos >= 0
            keys = (pos[keep].astype(np.int64) << 32) | probs[a:b][keep].view(np.uint32)
            events[used : used + keys.size] = keys
            used += keys.size
        if used != len(events):
            raise ValueError("Misaligned sparse occupancy bins")
        keys_t = torch.from_numpy(np.unique(events)).to(device)
        idx = keys_t >> 32
        pp = (keys_t & 0xFFFFFFFF).int().view(torch.float32)[None, None, :]
        valid_t = torch.ones_like(pp, dtype=torch.bool)
        instrument_t = torch.full_like(idx[None], instrument)
        _, _, _, ll = head.forward_with_logits(features_t[idx][None], instrument_t, pp, valid_t)
        values = ll.reshape(-1)
        lower.scatter_reduce_(0, idx, values, reduce="amin")
        upper.scatter_reduce_(0, idx, values, reduce="amax")
        lo = hi
    span = (upper - lower).cpu().numpy()
    if not np.isfinite(span).all():
        raise FloatingPointError("Missing or nonfinite learned absence contrast")
    return span


def select_occupancy_bins(
    pool: PositiveBins,
    instances: np.ndarray,
    valid: np.ndarray,
    present: np.ndarray,
    suppressed: np.ndarray,
    cfg: Any,
    context: AbsenceContext,
    head: torch.nn.Module,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Contrast the same learned absence evidence across all actual rivals.

    This ranks preliminary ion bins. Selected edges are still rematched to
    the full Forward using the original higher-resolution mass tolerance.
    """
    rows, ids, maxima = _scan_population(pool, instances, valid, present, context.pmz, cfg)
    if not len(ids):
        return ids, np.empty((len(valid), 0), dtype=np.float32), maxima
    mz = ids.astype(np.float64) * cfg.absent_bin_width_da
    was_sup = _has_match_within_tol(suppressed, mz, cfg.absent_tol_da, cfg.absent_ppm_tol)
    features = context.features(mz, was_sup)
    span = _absence_ranges(head, features, context.instrument, ids, rows, int(valid.sum()))
    order = np.lexsort((ids, -maxima, -span))
    keep = np.sort(order[: cfg.max_absent_peaks])
    return ids[keep], _gather(rows, ids[keep], len(valid)), span[keep]
