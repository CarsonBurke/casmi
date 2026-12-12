"""Optional measured evidence after the calibrated v13 decision and before metric deduplication."""

from __future__ import annotations

import numpy as np
import polars as pl


def apply(slots, scores, provider, **context):
    """Keep original row order. New candidates already include their source prior."""
    values = np.asarray(scores, dtype=np.float64)
    if values.shape != (slots.height,) or not np.isfinite(values).all():
        raise ValueError("invalid v13 scores")
    if provider is None:
        return slots, scores, dict(active=False, changed=0, added=0)
    snapshot = values.copy()
    snapshot.flags.writeable = False
    delta, extra = provider(slots.clone(), snapshot, **context)
    changed = added = 0
    if delta is not None:
        if (
            not isinstance(delta, np.ndarray)
            or delta.shape != values.shape
            or delta.dtype != np.float64
            or not np.isfinite(delta).all()
        ):
            raise ValueError("invalid evidence delta")
        changed = int(np.count_nonzero(delta))
        if changed:
            values = values + delta
    if extra is not None:
        schema = {"qid": pl.Int64, "ik14": pl.String, "smiles": pl.String, "score": pl.Float64}
        if not isinstance(extra, pl.DataFrame) or dict(extra.schema) != schema:
            raise ValueError("invalid offer schema")
        added = extra.height
        if added:
            if (
                any(extra.null_count().row(0))
                or not extra["score"].is_finite().all()
                or not set(extra["qid"]).issubset(slots["qid"])
                or extra["ik14"].eq("").any()
                or extra["smiles"].str.contains(r"[;\r\n]|^\s*$").any()
            ):
                raise ValueError("invalid writer offer")
            keys = ["qid", "ik14", "smiles"]
            slots = pl.concat([slots.select(keys), extra.select(keys)], rechunk=False)
            values = np.concatenate([values, extra["score"].to_numpy()])
    return slots, values, dict(active=True, changed=changed, added=added)
