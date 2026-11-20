"""Raw and fixed-background f0 evidence in the shared PairTable judge."""

from pathlib import Path

import polars as pl

from casmi.aligned.head import TableChannel

KEY = ("qid", "drawing_id")
F0_FIELDS = (
    "f0_raw", "f0_centre", "f0_direct_support", "f0_background_reads", "f0_centre_views", "f0_frontier",
)


def f0_channel(features: Path, pairs: pl.DataFrame, *, centred: bool = True,
               frontier_only: bool = False) -> TableChannel:
    """Keep the same explicit frontier indicator in all judge arms."""
    data = pl.read_parquet(features, columns=[*KEY, *F0_FIELDS])
    if data.select(KEY).is_duplicated().any():
        raise ValueError("the f0 feature table must have one record per PairTable key")
    data = data.with_columns(f0_raw_available=pl.col("f0_raw").is_finite().fill_null(False).cast(pl.Float32))
    data = data.with_columns(pl.exclude(KEY).cast(pl.Float32).fill_nan(None).fill_null(0.0))
    if frontier_only:
        data = data.with_columns(*(pl.lit(0.0).alias(name)
                                   for name in (*F0_FIELDS[:-1], "f0_raw_available")))
    elif not centred:
        data = data.with_columns(f0_centre=pl.lit(0.0))
    return TableChannel.of_frame(data, pairs)
