"""Query-relative, drawing-witnessed evidence for incumbent-plus Stage 2."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import polars as pl

from casmi.stage2_v5.features import FeatureSpec

FEATURE_VERSION = "incumbent-plus-native-v1"
NATIVE_NUMERIC = ("physics_v5", "substructure_ll", "substructure_rank", "formula_logp", "formula_rank")
SOURCE_FLAGS = ("from_incumbent", "from_v7", "from_legacy_formula")
UNION_FEATURE_NAMES = (
    "union_physics_v5_z", "union_physics_v5_pct", "union_v7_ll_z", "union_v7_ll_pct",
    "union_v7_rank", "union_formula_logp", "union_formula_rank", *(f"union_{name}" for name in SOURCE_FLAGS),
)
UNION_MONOTONE = (1, 1, 1, 1, -1, 1, -1, 0, 0, 0)


def _query_z_and_pct(name: str) -> tuple[pl.Expr, pl.Expr]:
    score = pl.col(name)
    count = score.count().over("qid")
    spread = score.std(ddof=0).over("qid")
    z = pl.when(score.is_not_null()).then(
        pl.when(spread > 0).then((score - score.mean().over("qid")) / spread).otherwise(0.0),
    )
    return z, score.rank("average").over("qid") / count


def augment_features(rows: pl.DataFrame, X: np.ndarray, spec: FeatureSpec) -> tuple[np.ndarray, FeatureSpec]:
    """Append the same fixed-slate feature suffix for training and serving.

    Formula log-posterior differences retain the issued full-denominator
    probability ratios. Source flags give query-relative route membership.
    An unwitnessed numeric score remains missing.
    """
    if X.shape != (rows.height, len(spec.names)) or set(spec.names).intersection(UNION_FEATURE_NAMES):
        raise ValueError("the incumbent feature matrix cannot accept the native suffix")
    if any(rows.schema[name] != pl.Boolean or rows[name].null_count() for name in SOURCE_FLAGS):
        raise ValueError("every candidate needs explicit binary source flags")
    raw = rows.select(
        "qid", *SOURCE_FLAGS,
        *(pl.when(pl.col(name).is_finite()).then(pl.col(name).cast(pl.Float64)).alias(name)
          for name in NATIVE_NUMERIC),
    )
    if raw.select(pl.any_horizontal(pl.col("substructure_rank") < 1, pl.col("formula_rank") < 1).any()).item():
        raise ValueError("issued V7 and formula ranks must be positive")
    suffix = raw.select(*(expr.cast(pl.Float32).alias(name) for name, expr in zip(
        UNION_FEATURE_NAMES,
        (
            *_query_z_and_pct("physics_v5"), *_query_z_and_pct("substructure_ll"),
            pl.col("substructure_rank") - pl.col("substructure_rank").min().over("qid"),
            pl.col("formula_logp") - pl.col("formula_logp").max().over("qid"),
            pl.col("formula_rank") - pl.col("formula_rank").min().over("qid"),
            *(pl.col(name).cast(pl.Float32) - pl.col(name).mean().over("qid") for name in SOURCE_FLAGS),
        ),
        strict=True,
    ))).to_numpy()
    extended = np.concatenate((X, suffix), axis=1, dtype=np.float32)
    return extended, replace(
        spec, names=(*spec.names, *UNION_FEATURE_NAMES), monotone=(*spec.monotone, *UNION_MONOTONE),
    )
