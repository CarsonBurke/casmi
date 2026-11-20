"""Raw and fixed-background f0 evidence in the shared PairTable judge."""

from pathlib import Path

import polars as pl

from casmi.aligned.head import TableChannel

KEY = ("qid", "drawing_id")
F0_FIELDS = (
    "f0_raw", "f0_centre", "f0_direct_support", "f0_background_reads", "f0_centre_views",
)


def f0_channel(features: Path, pairs: pl.DataFrame, *, centred: bool = True) -> TableChannel:
    """Match physical PairTable rows and keep the same dimensions for the raw-only control."""
    data = pl.read_parquet(features, columns=[*KEY, *F0_FIELDS])
    if data.select(KEY).is_duplicated().any():
        raise ValueError("the f0 feature table must have one record per PairTable key")
    if not centred:
        data = data.with_columns(f0_centre=pl.lit(0.0))
    return TableChannel.of_frame(data, pairs)
