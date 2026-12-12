"""Conditional identity and availability competition after a physical evidence update."""

import numpy as np
from scipy.special import logsumexp

MODES = ("preserve", "free")


def distinct(score, alias):
    """Keep the leading drawing per identity. -1 entries are unavailable to the writer."""
    if alias.shape != score.shape or alias.ndim != 1:
        raise ValueError("unmatched identity list")
    valid = np.flatnonzero((alias >= 0) & np.isfinite(score))
    ordered = valid[np.argsort(-score[valid], kind="stable")]
    _, first = np.unique(alias[ordered], return_index=True)
    keep = ordered[first]
    out = np.full(len(alias), -np.inf)
    out[keep] = score[keep]
    return out


def compete(db, prior_db, writer, correction, alias):
    """Produce new logits on the exact scale of the corrected database ruler.

    writer is log probability relative to the whole catalogue event before
    applying either side's physical increment. Missing exposure, unissued
    entries and invalid aliases consume their original probability.
    """
    if (
        db.ndim != 1
        or db.shape != prior_db.shape
        or writer.shape != correction.shape
        or not np.isfinite(db).all()
        or not np.isfinite(prior_db).all()
        or not np.isfinite(correction).all()
        or np.isnan(writer).any()
        or np.isposinf(writer).any()
    ):
        raise ValueError("invalid physical evidence")
    before = distinct(writer, alias)
    if not np.isfinite(before).any():
        return np.stack([before, before])
    if not len(db):
        raise ValueError("unanchored generated exposure")
    after = distinct(writer + correction, alias)
    return np.stack(
        [after + (logsumexp(db) + logsumexp(before) - logsumexp(after)), after + logsumexp(prior_db)]
    )
