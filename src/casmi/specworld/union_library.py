"""Matched-acquisition reference features for exact-key candidate slates."""

from __future__ import annotations

import numpy as np
import polars as pl
from numba import njit, prange

from casmi.spectral import entropy_similarity
from casmi.studies.netseed import modified_cosine

KEY = ("qid", "metric_key")
EXACT_FEATURES = ("ref_entropy_max", "ref_entropy_mean", "ref_cosine_max", "ref_cosine_mean", "ref_count")
CE_GAP = 5.


def acquisition_conditions(meta: pl.DataFrame, rows: pl.DataFrame, index: str, energy: tuple[np.ndarray, ...]) -> pl.DataFrame:
    """Attach cached collision-energy range midpoints and measurement units."""
    source = meta.select("spec_row", "adduct", "mode", "precursor_mz")
    unique = rows[index].unique().sort()
    unit, low, high = energy
    if (min(len(unit), len(low), len(high)) != len(meta)
            or len(unique) and (unique.min() < 0 or unique.max() >= len(meta))):
        raise ValueError("collision energy or acquisition address is outside the shared physical store")
    ids = unique.to_numpy()
    lo, hi = low[ids], high[ids]
    valid = np.isfinite(lo) & np.isfinite(hi)
    midpoint = np.full(len(ids), np.nan, dtype=np.float32)
    midpoint[valid] = (lo[valid] + hi[valid]) * .5
    context = (source[ids].rename({"spec_row": index}).with_columns(
        unit=pl.Series(unit[ids]), energy=pl.Series(midpoint),
    ))
    return rows.join(context, on=index, how="inner", validate="m:1", maintain_order="left")


def matched_pairs(candidates: pl.DataFrame, queries: pl.DataFrame, references: pl.DataFrame) -> pl.DataFrame:
    """Pair by exact key, the same recorded adduct and comparable collision energy.

    Query rows name both acquisition conditions and the actual peak row. A
    reference's optional qid is the scope of a separately acquired C1 witness.
    Use the complete required copy veto before this sparse join.
    """
    key = [*KEY, "condition_scan", "peak_scan", "ref_scan", "ref_copy"]
    if candidates.select(KEY).is_duplicated().any():
        raise ValueError("reference evidence requires one row per exact candidate key")
    cols = ["metric_key", "adduct", "mode", "unit"]
    scope = ["qid"] if "qid" in references.columns else []
    indexed = references.select(*cols, *scope,
                                "ref_scan", "ref_copy", ref_energy="energy", ref_mz="precursor_mz")
    on = [*cols, *scope]
    issued = candidates.select(KEY).join(indexed.select(on[0]).unique(), on="metric_key", how="semi")
    return (issued.join(queries, on="qid").join(indexed, on=on)
            .filter((pl.col("unit") > 0) & (pl.col("energy") - pl.col("ref_energy")).abs().le(CE_GAP)
                    & (pl.col("precursor_mz") - pl.col("ref_mz")).abs().le(.02)
                    & pl.col("ref_copy").ne(pl.col("condition_copy")).fill_null(True)
                    & pl.col("ref_copy").ne(pl.col("peak_copy")).fill_null(True))
            .select(key).unique().sort(key))


@njit(cache=True, parallel=True)
def _similarities(qscan, dscan, qprec, dprec, qmz, qint, qoff, dmz, dint, doff):
    result = np.empty((len(qscan), 2), dtype=np.float32)
    for i in prange(len(qscan)):
        qa, da = qscan[i], dscan[i]
        q0, d0 = qoff[qa], doff[da]
        qm, dm = qmz[q0:qoff[qa + 1]], dmz[d0:doff[da + 1]]
        qi, di = qint[q0:qoff[qa + 1]], dint[d0:doff[da + 1]]
        result[i, 0] = entropy_similarity(qm, qi, dm, di, .01, 10., 1e9)
        qn, dn = np.searchsorted(qm, qprec[i] - 1.6), np.searchsorted(dm, dprec[i] - 1.6)
        qw, dw = np.sqrt(qi[:qn]), np.sqrt(di[:dn])
        qnorm, dnorm = np.linalg.norm(qw), np.linalg.norm(dw)
        cosine = 0.
        if qnorm > 0 and dnorm > 0:
            cosine, _ = modified_cosine(qm[:qn], qw / qnorm, dm[:dn], dw / dnorm, 0., .01)
        result[i, 1] = min(cosine, 1.)
    return result


def reference_scores(candidates: pl.DataFrame, pairs: pl.DataFrame, query_store, reference_store) -> pl.DataFrame:
    """Return a full candidate tape with no invented similarities for missing references."""
    base = candidates.select(KEY)
    if pairs.is_empty():
        return base.with_columns(*(pl.lit(None, pl.Float32).alias(name) for name in EXACT_FEATURES[:-1]),
                                 ref_count=pl.lit(0, pl.UInt32))
    actual, conditions, refs = (pairs[name].to_numpy() for name in ("peak_scan", "condition_scan", "ref_scan"))
    values = _similarities(
        actual, refs, query_store.precursor_mz[conditions], reference_store.precursor_mz[refs],
        query_store.mz, query_store.intensity, query_store.peak_off,
        reference_store.mz, reference_store.intensity, reference_store.peak_off,
    )
    if not np.isfinite(values).all() or ((values < 0) | (values > 1.00001)).any():
        raise ValueError("invalid native entropy or cosine reference evidence")
    pairs = pairs.with_columns(pl.Series("entropy", values[:, 0]), pl.Series("cosine", values[:, 1]))
    acquisitions = pairs.group_by(*KEY, "condition_scan").agg(pl.col("entropy", "cosine").max())
    pooling = acquisitions.group_by(KEY).agg(
        ref_entropy_max=pl.col("entropy").max(), ref_entropy_mean=pl.col("entropy").mean(),
        ref_cosine_max=pl.col("cosine").max(), ref_cosine_mean=pl.col("cosine").mean(),
    )
    support = pairs.group_by(KEY).agg(ref_count=pl.col("ref_copy").n_unique())
    return (base.join(pooling, on=KEY, how="left", validate="1:1", maintain_order="left")
            .join(support, on=KEY, how="left", validate="1:1", maintain_order="left")
            .with_columns(pl.col("ref_count").fill_null(0)))
