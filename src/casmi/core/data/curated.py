from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[4]
TABLE = ROOT / "data/db/curated_flags.parquet"
SOURCES = {"in_hmdb": "hmdb", "in_chebi": "chebi", "in_lipidmaps": "lipidmaps", "in_npatlas": "npatlas"}
COLUMNS = set(SOURCES)


def build(external: Path, out: Path = TABLE) -> pl.DataFrame:
    keys = pl.concat([
        pl.read_parquet(external / f"{name}.parquet", columns=["ik14"]).drop_nulls().unique()
        .with_columns(source=pl.lit(flag))
        for flag, name in SOURCES.items()
    ])
    table = (keys.with_columns(present=pl.lit(True))
             .pivot(on="source", index="ik14", values="present", aggregate_function="first")
             .with_columns([pl.col(flag).fill_null(False) for flag in SOURCES])
             .select("ik14", *SOURCES).sort("ik14"))
    tmp = out.with_suffix(".tmp.parquet")
    table.write_parquet(tmp)
    tmp.replace(out)
    return table


def flags(candidates: pl.DataFrame, table: Path | None = None) -> pl.DataFrame:
    table = TABLE if table is None else table
    if not table.is_file():
        raise FileNotFoundError(f"curated membership table is missing: {table}")
    members = pl.read_parquet(table, columns=["ik14", *SOURCES])
    if members["ik14"].is_duplicated().any():
        raise ValueError(f"curated membership table repeats ik14 keys: {table}")
    keys = ["qid", "ik14"]
    flags = (candidates.select(keys)
             .join(members, on="ik14", how="left", validate="m:1", maintain_order="left")
             .with_columns(pl.col(flag).fill_null(False) for flag in SOURCES))
    if "variant_provenance" in candidates.columns:
        chebi = candidates.select(pl.col("variant_provenance").list.eval(
            pl.element().struct.field("source") == "chebi",
        ).list.any().fill_null(False)).to_series()
        flags = flags.with_columns(in_chebi=pl.col("in_chebi") | chebi)
    return flags


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--external", type=Path, default=ROOT / "data/db/external")
    parser.add_argument("--out", type=Path, default=TABLE)
    args = parser.parse_args()
    table = build(args.external, args.out)
    print(table.select(pl.len().alias("ik14"), *[pl.col(f).sum() for f in SOURCES]))


if __name__ == "__main__":
    main()
