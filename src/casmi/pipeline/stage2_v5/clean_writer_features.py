"""The four clean Writer V5 channels added to the frozen Stage2-v5.3 recipe."""

from dataclasses import replace

import numpy as np
import polars as pl

from casmi.stage2_v5.features import FeatureSpec
from casmi.stage2_v5.union_features import _query_z_and_pct

FEATURE_VERSION = "clean-writer-k16-v1"
FEATURE_NAMES = tuple(f"writer_clean_{name}" for name in ("canon_z", "pmi_z", "issued_z", "log_rank"))
MONOTONE = (1, 1, 1, -1)
RAW_SCORES = ("writer_clean_canon", "writer_clean_pmi", "writer_clean_issued")
RAW_RANK = "writer_clean_source_rank"


def clean_features(rows: pl.DataFrame, matrix: np.ndarray, spec: FeatureSpec) -> tuple[np.ndarray, FeatureSpec]:
    scores = rows.select(
        "qid", pl.col(RAW_RANK).cast(pl.Float32),
        *(pl.when(pl.col(name).is_finite()).then(pl.col(name)).alias(name) for name in RAW_SCORES),
    )
    features = scores.select(
        *(_query_z_and_pct(name)[0].cast(pl.Float32).alias(label)
          for name, label in zip(RAW_SCORES, FEATURE_NAMES[:-1], strict=True)),
        pl.col(RAW_RANK).log1p().alias(FEATURE_NAMES[-1]),
    )
    return np.concatenate((matrix, features.to_numpy()), axis=1, dtype=np.float32), replace(
        spec, names=(*spec.names, *FEATURE_NAMES), monotone=(*spec.monotone, *MONOTONE),
    )
