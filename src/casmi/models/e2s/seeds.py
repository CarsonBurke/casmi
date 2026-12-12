from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl

from casmi.pipeline.analogs import _published, build_index, search_analogs
from casmi.core.data.library import reference_store, reference_structures
from casmi.models.e2s.isomers import ROOT
from casmi.core.spectra import SpectrumStore

SEEDS = ROOT / "data/e2s/seeds"
STRUCTURES = "structures.parquet"


def build(store: SpectrumStore, structures: pl.DataFrame, out: Path, workers: int) -> None:
    out.mkdir(parents=True, exist_ok=True)
    build_index(store, np.ones(len(store), bool), out, workers)
    structures.select(pl.col("mol_id").cast(pl.Int64), "smiles").write_parquet(out / STRUCTURES)


def files(index: Path) -> list[Path]:
    manifest, published = _published(index)
    return [index / "index.json", index / STRUCTURES, *(published.path / name for name in manifest["files"])]


def analog_seeds(index: Path, queries: pl.DataFrame, spectra: SpectrumStore, workers: int) -> pl.DataFrame:
    found = search_analogs(queries.select("qid", "spectra"), spectra, _published(index)[1], max(1, workers))
    return (found.join(pl.read_parquet(index / STRUCTURES), on="mol_id", how="inner", maintain_order="left", validate="m:1")
            .select("qid", "smiles", "sim"))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    commands = ap.add_subparsers(dest="command", required=True)
    b = commands.add_parser("build", help="index the reference library")
    b.add_argument("--out", type=Path, default=SEEDS)
    b.add_argument("--workers", type=int, default=8)
    args = ap.parse_args(argv)
    build(reference_store(), reference_structures(["mol_id", "smiles"]), args.out, args.workers)
    print(f"{args.out}: {sum(f.stat().st_size for f in files(args.out)) / 2**30:.2f} GiB in {len(files(args.out))} files")


if __name__ == "__main__":
    main()
