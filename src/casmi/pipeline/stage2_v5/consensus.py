"""Candidate-set structural evidence from the Morgan slice of CountFP CSR."""

from __future__ import annotations

import numpy as np
from numba import njit

from casmi.fingerprint_bits import _bits, _popcount
from casmi.inverse.fingerprint import FP_MORGAN

TOP_NEIGHBORS = 5


def consensus_names(engine_names: tuple[str, ...]) -> tuple[str, ...]:
    return (
        *(f"cons_delta_{name}" for name in engine_names),
        *(f"cons_loo_{name}" for name in engine_names),
        "cons_mean", "cons_entropy_deficit", "cons_top5_agreement",
    )


@njit(cache=True, nogil=True)
def _similarities(indices, offsets, rows):
    packed = np.zeros((len(rows), FP_MORGAN // 64), np.uint64)
    counts = np.empty(len(rows), np.int32)
    for i, row in enumerate(rows):
        for pos in range(offsets[row], offsets[row + 1]):
            bit = indices[pos]
            if bit < FP_MORGAN:
                packed[i, bit // 64] |= np.uint64(1) << np.uint64(bit % 64)
        counts[i] = _bits(packed[i])

    sim = np.zeros((len(rows), len(rows)), np.float32)
    for i in range(1, len(rows)):
        if counts[i] == 0:
            continue
        for j in range(i):
            if counts[j] == 0:
                continue
            common = np.uint64(0)
            for word in range(packed.shape[1]):
                common += _popcount(packed[i, word] & packed[j, word])
            value = common / (counts[i] + counts[j] - common)
            sim[i, j] = value
            sim[j, i] = value
    return sim, counts != 0


@njit(cache=True, nogil=True)
def _weight_log_weights(weights):
    out = np.zeros(len(weights), np.float64)
    for j, weight in enumerate(weights):
        if weight > 0.:
            out[j] = weight * np.log(weight)
    return out


@njit(cache=True, nogil=True)
def _project(logits, rows, sim, valid_fp, out):
    n = len(rows)
    n_engines = logits.shape[1]
    active_count = np.zeros(n, np.int32)
    active = np.zeros((n, n_engines), np.bool_)
    for e in range(n_engines):
        # Sort scored neighbors for the numerical anchor and tie-inclusive top-k boundary.
        scores = np.empty(n, np.float64)
        for j, row in enumerate(rows):
            value = logits[row, e]
            scores[j] = value if valid_fp[j] and np.isfinite(value) else -np.inf
        ranked = np.argsort(scores)[::-1]
        if n < 2 or not np.isfinite(scores[ranked[0]]):
            continue

        best = ranked[0]
        weights = np.exp(scores - scores[best])
        # After excluding the maximum, reuse the same softmax with the next maximum as anchor.
        # This keeps a sharply peaked engine informative even when its best candidate is excluded.
        second = scores[ranked[1]]
        weights_without_best = np.zeros(n, np.float64)
        if np.isfinite(second):
            for j in range(n):
                if j != best:
                    weights_without_best[j] = np.exp(scores[j] - second)
        wlw = _weight_log_weights(weights)
        wlw_without_best = _weight_log_weights(weights_without_best)
        cutoff = scores[ranked[min(TOP_NEIGHBORS - 1, n - 1)]]
        cutoff_without_top = scores[ranked[min(TOP_NEIGHBORS, n - 1)]]

        for i, row in enumerate(rows):
            if not valid_fp[i]:
                continue
            w = weights_without_best if i == best else weights
            weighted_logs = wlw_without_best if i == best else wlw
            threshold = cutoff_without_top if scores[i] >= cutoff else cutoff
            mass, weighted_similarity, sum_similarity, mass_log_mass, sum_top_similarity = 0., 0., 0., 0., 0.
            count, n_top = 0, 0
            for j in range(n):
                if i == j or scores[j] == -np.inf:
                    continue
                similarity = np.float64(sim[i, j])
                weight = w[j]
                count += 1
                sum_similarity += similarity
                mass += weight
                weighted_similarity += weight * similarity
                mass_log_mass += weighted_logs[j]
                if scores[j] >= threshold:
                    sum_top_similarity += similarity
                    n_top += 1

            if count > 0:
                uniform = sum_similarity / count
                delta = weighted_similarity / mass - uniform
                active[i, e] = True
                active_count[i] += 1
                out[row, e] = delta
                out[row, 2 * n_engines] += delta
                if count > 1:
                    log_n = np.log(count)
                    out[row, 2 * n_engines + 1] += max(0., (log_n - np.log(mass) + mass_log_mass / mass) / log_n)
                out[row, 2 * n_engines + 2] += sum_top_similarity / n_top - uniform

    for i, row in enumerate(rows):
        count = active_count[i]
        if count == 0:
            continue
        total = out[row, 2 * n_engines]
        for e in range(n_engines):
            n_other = count - int(active[i, e])
            if n_other:
                out[row, n_engines + e] = (total - out[row, e]) / n_other
        for col in range(2 * n_engines, 2 * n_engines + 3):
            out[row, col] /= count


@njit(cache=True, nogil=True)
def _panel(logits, indices, offsets, groups, formulas):
    out = np.zeros((len(logits), 2 * logits.shape[1] + 3), np.float32)
    for group in range(len(groups) - 1):
        start, stop = groups[group], groups[group + 1]
        rows = np.arange(start, stop)
        if len(rows) < 2:
            continue
        if formulas is None:
            sim, valid = _similarities(indices, offsets, rows)
            _project(logits, rows, sim, valid, out)
        else:
            group_formulas = formulas[start:stop]
            order = np.argsort(group_formulas)
            lo = 0
            while lo < len(order):
                formula = group_formulas[order[lo]]
                hi = lo + 1
                while hi < len(order) and group_formulas[order[hi]] == formula:
                    hi += 1
                if hi - lo > 1 and formula >= 0:
                    same_formula = rows[order[lo:hi]]
                    sim, valid = _similarities(indices, offsets, same_formula)
                    _project(logits, same_formula, sim, valid, out)
                lo = hi
    return out


def panel_consensus(
    logits: np.ndarray,
    fp_idx: np.ndarray,
    fp_off: np.ndarray,
    group_offsets: np.ndarray,
    *,
    formula_ids: np.ndarray | None = None,
) -> np.ndarray:
    """Project each engine's posterior onto other candidates in the query.

    ``logits`` is [candidate, engine] (higher is better). Fingerprint arrays
    are CountFP CSR in candidate order. ``group_offsets`` partitions rows by
    query. Formula IDs restrict neighbors to the candidate's formula, with
    negative IDs denoting unknown formula. Empty Morgan fingerprints and
    nonfinite engine scores are excluded from that engine's neighbor support.

    The kernel normalizes each softmax on the eligible neighbors of the target
    row, excluding the row itself. Each delta is the expected neighbor Tanimoto
    under this posterior minus its expectation under the uniform distribution
    on the same neighbors. Leave-one-engine-out and aggregate deltas average
    over available engines. The remaining columns average normalized entropy
    deficits and centered top-five neighbor Tanimoto across available engines.
    Ties at the top-five boundary enter together. Empty supports return zero.
    """
    logits = np.ascontiguousarray(logits, dtype=np.float64)
    n = len(logits)
    fp_idx = np.ascontiguousarray(fp_idx, dtype=np.uint16)
    fp_off = np.ascontiguousarray(fp_off, dtype=np.int64)
    groups = np.ascontiguousarray(group_offsets, dtype=np.int64)
    if logits.ndim != 2 or logits.shape[1] == 0:
        raise ValueError("consensus logits must have shape [candidates, engines]")
    if (fp_idx.ndim != 1 or fp_off.shape != (n + 1,) or fp_off[0] != 0
            or fp_off[-1] != len(fp_idx) or np.any(fp_off[1:] < fp_off[:-1])):
        raise ValueError("invalid consensus fingerprint CSR")
    if (groups.ndim != 1 or not len(groups) or groups[0] != 0
            or groups[-1] != n or np.any(groups[1:] < groups[:-1])):
        raise ValueError("consensus query offsets must partition the candidate rows")
    if formula_ids is not None:
        formula_ids = np.ascontiguousarray(formula_ids, dtype=np.int64)
        if formula_ids.shape != (n,):
            raise ValueError("consensus formula IDs must align with the candidate rows")
    return _panel(logits, fp_idx, fp_off, groups, formula_ids)


def centered_consensus(
    logits: np.ndarray,
    fp_idx: np.ndarray,
    fp_off: np.ndarray,
    *,
    formula_ids: np.ndarray | None = None,
) -> np.ndarray:
    """Compute structural consensus for one query."""
    offsets = np.array([0, len(logits)], dtype=np.int64)
    return panel_consensus(logits, fp_idx, fp_off, offsets, formula_ids=formula_ids)
