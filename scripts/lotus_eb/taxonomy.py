"""Build the rank-wise taxonomic index on standard InChIKey14."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl

from casmi import receipt

RANKS = ("domain", "kingdom", "phylum", "class", "order", "family", "tribe", "genus", "species", "varietas")
POOLED = ("family", "genus", "species")
RAW_LOTUS = Path("raw/lotus/260413_frozen_metadata.csv.gz")
COLLECTION_PRIOR = Path("tmp/aligned_20261116/agents/collection-prior/taxa.parquet")
LOTUS_COLUMNS = {rank: f"organism_taxonomy_{i:02d}{rank}" for i, rank in enumerate(RANKS, 1)}
KEY = "ik14"
MISSING = ("", "na", "nan", "none", "null", "unknown", "unclassified")
LIST = pl.List(pl.String)


def _taxon(value: pl.Expr) -> pl.Expr:
    normalized = value.str.strip_chars().str.replace_all(r"\s+", " ").str.to_lowercase()
    return pl.when(~normalized.is_in(MISSING)).then(normalized)


def _raw_lotus(path: Path) -> pl.DataFrame:
    return (
        pl.read_csv(path, columns=["structure_inchikey", *LOTUS_COLUMNS.values()], infer_schema_length=0)
        .select(
            pl.col("structure_inchikey").str.strip_chars().str.slice(0, 14).alias(KEY),
            *(_taxon(pl.col(column)).alias(rank) for rank, column in LOTUS_COLUMNS.items()),
        )
        .filter(pl.col(KEY).str.contains(r"^[A-Z]{14}$"))
    )


def _pooled_taxa(path: Path) -> pl.DataFrame:
    prior = pl.read_parquet(path, columns=[KEY, *POOLED, "coll"]).filter(pl.col(KEY).str.contains(r"^[A-Z]{14}$"))
    return prior.select(
        KEY,
        *(
            pl.col(rank).list.eval(_taxon(pl.element())).list.drop_nulls().list.unique().list.sort()
            .alias(f"pooled_{rank}")
            for rank in POOLED
        ),
        (pl.col("coll").list.len() > 0).alias("coconut_collection"),
    )


def build(data: Path, out: Path) -> dict:
    """Keep exact LOTUS ranks distinct from the existing pooled annotation fields.

    The pooled species, genus and family use the historical LOTUS/COCONUT
    merge. Family imputation in that source is suitable for optional backfill.
    Use exact family to assign source-backed cohorts.
    """
    raw_path, pooled_path = data / RAW_LOTUS, data / COLLECTION_PRIOR
    report = receipt.receipt(
        {"raw_lotus": raw_path, "collection_prior": pooled_path, "definition": Path(__file__)},
        {"format": "lotus-eb-taxonomy-v1", "ranks": RANKS, "pooled_ranks": POOLED},
    )
    raw = _raw_lotus(raw_path)
    lotus = raw.group_by(KEY).agg(*(pl.col(rank).drop_nulls().unique().sort() for rank in RANKS))
    table = (
        lotus.with_columns(lotus=pl.lit(True))
        .join(_pooled_taxa(pooled_path), on=KEY, how="full", coalesce=True, validate="1:1")
        .with_columns(pl.col(LIST).fill_null([]), pl.col(pl.Boolean).fill_null(False))
        .select(KEY, *RANKS, "lotus", *(f"pooled_{rank}" for rank in POOLED), "coconut_collection")
        .sort(KEY)
    )
    report["census"] = {
        "raw_rows_valid_key": raw.height,
        "raw_keys_valid": lotus.height,
        "keys": table.height,
        "keys_coconut_collection": int(table["coconut_collection"].sum()),
        "ranks": {
            rank: {
                "rows": raw.height - raw[rank].null_count(),
                "taxa": int(raw[rank].drop_nulls().n_unique()),
                "keys": int((table[rank].list.len() > 0).sum()),
                "multi_taxon_keys": int((table[rank].list.len() > 1).sum()),
                **(
                    {"keys_pooled_fallback": int(
                        ((table[rank].list.len() == 0) & (table[f"pooled_{rank}"].list.len() > 0)).sum()
                    )} if rank in POOLED else {}
                ),
            }
            for rank in RANKS
        },
    }
    out.mkdir(parents=True, exist_ok=True)
    path = out / "taxonomy.parquet"
    with TemporaryDirectory(prefix=".taxonomy-", dir=out) as tmp:
        staged = Path(tmp) / path.name
        table.write_parquet(staged, compression="zstd")
        report["outputs"] = {path.name: receipt.file_digest(staged)}
        staged.replace(path)
    receipt.write(out / "taxonomy.json", report)
    return report
