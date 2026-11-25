"""Bind exact-library evidence to independently acquired physical reference rows."""
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal

import numpy as np
import polars as pl

from casmi.chem import parse_adduct
from casmi.data.mirrors import groups
from casmi.spectra import LIB_ALIASES

Lane = Literal["fit", "selection", "w1"]
ACQUISITION = ("spec_row", "lib", "high_res", "mode", "adduct", "precursor_mz")
PAIR = ("bag_id", "row", "key", "query_row", "lib_row")


def eligible_reference_rows(
    references: pl.DataFrame, role_rows: Sequence[int] | np.ndarray | pl.Series, held_keys: Sequence[str] | pl.Series,
    *, lane: Lane, blocked_rows: Sequence[int] | np.ndarray | pl.Series = (), w1_held_keys: Sequence[str] | pl.Series = (),
) -> pl.DataFrame:
    """Apply one signed acquisition role before scoring or joining candidate keys.

    The caller supplies the measured physical rows for exactly this role and
    the complete held-key union. W1 inference can explicitly permit members
    of that union after separate qualification. Physical vetoes still apply.
    """
    if lane not in ("fit", "selection", "w1"):
        raise ValueError("reference lane must be fit, selection or w1")
    if len(w1_held_keys) and lane != "w1":
        raise ValueError("held-key reference exceptions require W1 inference")
    held = pl.Series(held_keys, dtype=pl.String)
    exceptions = pl.Series(w1_held_keys, dtype=pl.String)
    if len(exceptions) and not exceptions.is_in(held.implode()).all():
        raise ValueError("a W1 exception is outside the held-key union")
    rows = pl.Series(role_rows, dtype=pl.Int64)
    blocked = pl.Series(blocked_rows, dtype=pl.Int64)
    physical = pl.col("spec_row").cast(pl.Int64)
    key = pl.col("key")
    return references.filter(
        physical.is_in(rows.implode()) & ~physical.is_in(blocked.implode())
        & (key.str.len_bytes() == 14)
        & (~key.is_in(held.implode()) | key.is_in(exceptions.implode()))
    )


def copy_components(exact_groups: np.ndarray, processed_pairs: np.ndarray) -> np.ndarray:
    """Close processed-copy witnesses over the registered exact-copy components.

    Witnesses are ordered pairs of physical rows in the same store as the
    exact-copy map. Connected-components work only on their incident roots.
    """
    exact = np.asarray(exact_groups)
    pairs = np.asarray(processed_pairs)
    if exact.ndim != 1 or exact.dtype.kind not in "iu":
        raise ValueError("exact copy groups must be a vector of physical root rows")
    if len(exact) and (exact.min() < 0 or exact.max() >= len(exact)):
        raise ValueError("an exact copy root points outside the spectrum store")
    if not pairs.size:
        return exact
    if pairs.ndim != 2 or pairs.shape[1] != 2 or pairs.dtype.kind not in "iu":
        raise ValueError("processed copies must be pairs of physical rows")
    if pairs.min() < 0 or pairs.max() >= len(exact):
        raise ValueError("a processed copy witness points outside the spectrum store")
    roots, endpoints = np.unique(exact[pairs].ravel(), return_inverse=True)
    a, b = endpoints.reshape(-1, 2).T
    replacement = np.arange(len(exact), dtype=exact.dtype)
    replacement[roots] = roots[groups(len(roots), a, b)]
    return replacement[exact]


def _check_physical(rows: pl.Series, n: int) -> None:
    lo, hi = rows.min(), rows.max()
    if rows.null_count() or (len(rows) and (lo < 0 or hi >= n)):
        raise ValueError("an acquisition points outside the signed spectrum store")


def c1_pairs(
    bags: pl.DataFrame, candidates: pl.DataFrame, acquisitions: pl.DataFrame, references: pl.DataFrame,
    components: np.ndarray, *, precursor_da: float = .02, cross_adduct: bool = False,
) -> pl.DataFrame:
    """Return candidate-key matches to admitted independent, high-res references.

    The native acquisitions and qualified references address the same store.
    Keep all compatible acquisitions, with the full bag used for copy
    exclusion. Candidate and bag truth metadata play no role in pairing.
    """
    if not (math.isfinite(precursor_da) and precursor_da > 0):
        raise ValueError("precursor tolerance must be positive and finite")
    queries = (bags.select("bag_id", "spectra").explode("spectra", empty_as_null=False)
               .rename({"spectra": "query_row"}).cast({"query_row": pl.Int64}))
    _check_physical(queries["query_row"], len(components))
    ref = references.select("key", *ACQUISITION).cast({"spec_row": pl.Int64})
    _check_physical(ref["spec_row"], len(components))

    # Entire active acquisition bags are held out, including copies carried by
    # a different library or a different molecule label.
    qgroups = np.unique(components[queries["query_row"].to_numpy()])
    independent = ~np.isin(components[ref["spec_row"].to_numpy()], qgroups)
    ref = (ref.filter(pl.Series(independent) & pl.col("high_res"))
           .select("key", "mode", "adduct", lib_row="spec_row",
                   ref_lib=pl.col("lib").replace(LIB_ALIASES), ref_precursor="precursor_mz"))

    query_rows = queries["query_row"].unique()
    meta = acquisitions.filter(pl.col("spec_row").cast(pl.Int64).is_in(query_rows.implode())).select(
        query_row=pl.col("spec_row").cast(pl.Int64), query_lib=pl.col("lib").replace(LIB_ALIASES),
        query_precursor="precursor_mz", mode="mode", adduct="adduct",
    )
    q = queries.join(meta, on="query_row", how="left", validate="m:1")
    if q["query_lib"].null_count():
        raise ValueError("a native bag acquisition has no signed metadata")
    rows = candidates.select("bag_id", "row", "key").filter(
        (pl.col("key").str.len_bytes() == 14) & pl.col("key").is_in(ref["key"].unique().implode()),
    )
    column_keys = ["key", "mode", "adduct"]
    if cross_adduct:
        masses = {}
        for name in pl.concat([q["adduct"], ref["adduct"]]).drop_nulls().unique():
            ion = parse_adduct(name)
            if ion is not None and ion.n_mol == 1 and abs(ion.charge) == 1:
                masses[name] = ion.neutral_mass(0)
        q = q.with_columns(query_neutral=pl.col("query_precursor")
                           + pl.col("adduct").replace_strict(masses, default=None, return_dtype=pl.Float64))
        ref = ref.with_columns(ref_neutral=pl.col("ref_precursor")
                               + pl.col("adduct").replace_strict(masses, default=None, return_dtype=pl.Float64))
        column_keys = column_keys[:-1]
        precursor_ok = (
            ((pl.col("adduct") == pl.col("adduct_right"))
             & ((pl.col("query_precursor") - pl.col("ref_precursor")).abs() <= precursor_da))
            | ((pl.col("query_neutral") - pl.col("ref_neutral")).abs() <= precursor_da)
        )
    else:
        precursor_ok = (pl.col("query_precursor") - pl.col("ref_precursor")).abs() <= precursor_da
    return (rows.join(q, on="bag_id")
            .join(ref, on=column_keys)
            .filter((pl.col("query_lib") != pl.col("ref_lib"))
                    & pl.col("query_precursor").is_finite() & pl.col("ref_precursor").is_finite()
                    & precursor_ok)
            .select(*PAIR).unique().sort(*PAIR))
