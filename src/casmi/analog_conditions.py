"""Observable acquisition differences for each indexed query/donor alignment."""

from pathlib import Path

import numpy as np
import polars as pl

CONDITION_FIELDS = (
    "library_known", "same_library", "domain_known", "same_domain",
    "instrument_known", "same_instrument", "adduct_known", "same_adduct",
    "ce_comparable", "ce_mean_delta", "ce_span_delta", "ce_step_delta",
)


def condition_features(query: pl.DataFrame, donor: pl.DataFrame) -> np.ndarray:
    def agreement(name: str) -> list[np.ndarray]:
        q, d = (f[name].fill_null("").str.strip_chars().str.to_lowercase().to_numpy() for f in (query, donor))
        known = ~np.isin(q, ["", "unknown", "other", "na", "n/a", "nan", "none"]) & ~np.isin(
            d, ["", "unknown", "other", "na", "n/a", "nan", "none"])
        return [known, known & (q == d)]

    def energy(f: pl.DataFrame) -> tuple[np.ndarray, ...]:
        ce = pl.col("ce").list.eval(pl.element().filter(pl.element().is_finite() & (pl.element() >= 0)))
        return tuple(f.select(ce.list.mean(), (ce.list.max() - ce.list.min()).alias("span"),
                              ce.list.len().cast(pl.Float32).alias("n")).fill_null(0).to_numpy().T)

    unit_q, unit_d = (f["ce_units"].fill_null("").str.to_lowercase().str.strip_chars().to_numpy() for f in (query, donor))
    qm, qs, qn = energy(query)
    dm, ds, dn = energy(donor)
    comparable = (qn > 0) & (dn > 0) & (unit_q == unit_d) & np.isin(unit_q, ["ev", "nce", "v"])
    return np.column_stack([
        *agreement("lib"), *agreement("domain"), *agreement("instrument"), *agreement("adduct"),
        comparable, np.where(comparable, (qm - dm) / 50, 0), np.where(comparable, (qs - ds) / 50, 0),
        np.where(comparable, (qn - dn) / 5, 0),
    ]).astype(np.float32)


def measure(alignments: pl.DataFrame, store_meta: Path, spectra_files: list[Path]) -> np.ndarray:
    """Join the exact acquisitions by their physical row and source spectrum ID."""
    q, d = (alignments[c].to_numpy() for c in ("query_row", "lib_row"))
    rows, inverse = np.unique(np.r_[q, d], return_inverse=True)
    meta = pl.read_parquet(store_meta, columns=["spec_id", "lib", "domain", "adduct"])[rows]
    ids = meta["spec_id"].unique().implode()
    detailed = pl.concat([
        pl.scan_parquet(path).select("spec_id", "instrument", "ce", "ce_units")
        .filter(pl.col("spec_id").is_in(ids)).collect()
        for path in spectra_files
    ])
    joined = meta.join(detailed, on="spec_id", how="left", validate="1:1", maintain_order="left")
    n = len(q)
    return condition_features(joined[inverse[:n]], joined[inverse[n:]])
