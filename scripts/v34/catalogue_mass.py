import numpy as np


def peak_mass(start, generated, logits):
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
    total = np.bincount(group, weights=np.exp(logits - peak[group]))
    return peak.reshape(-1, 2), logits - np.log(total[group])
