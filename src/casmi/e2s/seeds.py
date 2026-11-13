"""Analog seeds at serving: the library structures whose spectra most resemble a query's, as SMILES. The
serving cascade's generation stage reads them: they seed the reach generator (`casmi.generate.products`) for a
query (`docs/history/fragment-kinetics-trainer-2026-11-12.md`, section 6).

    python -m casmi.e2s.seeds build --out data/e2s/seeds           # the shipped index, once a library
    seeds.analog_seeds(index, queries, spectra, workers)            # qid, smiles, sim: a query's best first

The search is `casmi.analogs`' (flash entropy hybrid search over every high-resolution library spectrum of the
query's polarity; `K_ANALOGS` structures a query), what the generator's seeds were measured with
(`casmi.generate.products`). The index is built here over the whole reference library, as a test query sees it:
an evaluation withholds a query's own spectra and structure from the search (`casmi.analogs.search_analogs`'
exclusions) and gives the generation stage that table instead.

A built index holds what the search reads (the index's arrays, about 2 GB) and the library's structures
(`structures.parquet`: mol_id, smiles); the library's spectra themselves are not needed to search it.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl

from casmi.analogs import _published, build_index, search_analogs
from casmi.data.library import reference_store, reference_structures
from casmi.e2s.isomers import ROOT
from casmi.spectra import SpectrumStore

SEEDS = ROOT / "data/e2s/seeds"
STRUCTURES = "structures.parquet"


def build(store: SpectrumStore, structures: pl.DataFrame, out: Path, workers: int) -> None:
    """The index over every spectrum of `store`, and `structures` (mol_id, smiles) beside it."""
    out.mkdir(parents=True, exist_ok=True)
    build_index(store, np.ones(len(store), bool), out, workers)
    structures.select(pl.col("mol_id").cast(pl.Int64), "smiles").write_parquet(out / STRUCTURES)


def files(index: Path) -> list[Path]:
    """The files of a built index a release ships: the published generation's, its manifest, the structures."""
    manifest, published = _published(index)
    return [index / "index.json", index / STRUCTURES, *(published.path / name for name in manifest["files"])]


def analog_seeds(index: Path, queries: pl.DataFrame, spectra: SpectrumStore, workers: int) -> pl.DataFrame:
    """(qid, smiles, sim): each query's analog structures, best first. `queries`: qid, spectra (rows of `spectra`)."""
    found = search_analogs(queries.select("qid", "spectra"), spectra, _published(index)[1], max(1, workers))
    # Inner: an analog whose structure the table lacks is no seed.
    return (found.join(pl.read_parquet(index / STRUCTURES), on="mol_id", how="inner", maintain_order="left", validate="m:1")
            .select("qid", "smiles", "sim"))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = ap.add_subparsers(dest="command", required=True)
    b = commands.add_parser("build", help="index the reference library")
    b.add_argument("--out", type=Path, default=SEEDS)
    b.add_argument("--workers", type=int, default=8)
    args = ap.parse_args(argv)
    build(reference_store(), reference_structures(["mol_id", "smiles"]), args.out, args.workers)
    print(f"{args.out}: {sum(f.stat().st_size for f in files(args.out)) / 2**30:.2f} GiB in {len(files(args.out))} files")


if __name__ == "__main__":
    main()
