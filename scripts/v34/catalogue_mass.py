"""Pool fixed slate scores without giving a source credit for candidate count."""

import numpy as np


def peak_mass(start, generated, logits):
    """Return source log masses and slot logits whose source logsumexp equals those masses.

    Use slate_prior starts (no terminal offset), one boolean per slot and finite
    higher-is-better scores. Columns are catalogue, generated. Absent sources
    have log mass -inf, including both columns for an empty owner.

    For each source, use its best score as log mass and distribute that mass
    by the original conditional softmax. Only the source odds are invariant
    to arbitrary replicas at fixed scores. Use one slot per metric key before
    ranking. Deleting a unique leader lowers mass to the next best score.
    """
    start = np.asarray(start)
    generated = np.asarray(generated)
    logits = np.asarray(logits, dtype=np.float64)
    if logits.ndim != 1 or not np.isfinite(logits).all():
        raise ValueError("expected finite slot logits")
    if generated.shape != logits.shape or generated.dtype != np.bool_:
        raise ValueError("expected one boolean generated flag per slot")
    if start.ndim != 1 or start.dtype.kind not in "iu" or (start > logits.size).any():
        raise ValueError("invalid slate starts")
    offsets = np.r_[start.astype(np.intp, copy=False), logits.size]
    widths = np.diff(offsets)
    if offsets[0] != 0 or (widths < 0).any():
        raise ValueError("invalid slate starts")

    group = np.repeat(2 * np.arange(start.size), widths) + generated
    peak = np.full(2 * start.size, -np.inf)
    np.maximum.at(peak, group, logits)
    # Center before summing so even a large common score offset cancels.
    total = np.bincount(group, weights=np.exp(logits - peak[group]))
    return peak.reshape(-1, 2), logits - np.log(total[group])
