"""Bind full release acquisitions and sparse-copy exclusions to the frozen Enveda panel."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.bench.build import take_rows
from casmi.cache import CACHE, cached_values, locked
from casmi.data.mirrors import Mirrors, groups, is_copy
from casmi.data.test_set import convert
from casmi.studies.prior import np_score_chunk
from scripts.bench.prepare import wire


def inputs(data: Path, split: Path, panel: str) -> tuple[pl.DataFrame, pl.DataFrame, int]:
    queries = pl.read_parquet(split / "queries.parquet")
    scans = pl.read_parquet(split / "scans.parquet")
    if "lib" not in scans.columns:
        scans = scans.with_columns(lib=pl.lit("enveda-180"), ce_units=pl.lit("eV"))
    raw, = (data / "raw/competition").rglob("train.parquet")
    ids = scans["spec_id"].sort()
    source = pl.from_arrow(take_rows(
        raw, ["ingest_lib", "base_peak_intensity", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities",
              "instrument_type", "ionization_mode", "collision_energy_orig_units", "collision_energy_ev"],
        ids.to_numpy(), batch_size=1 << 15,
    )).with_columns(ids).select(
            "spec_id", "ingest_lib", "base_peak_intensity", "precursor_mz",
            raw_mz="ms2_mzs", raw_intensity="ms2_normalized_intensities",
            instrument="instrument_type", mode="ionization_mode", release_ce_units="collision_energy_orig_units",
            release_ce="collision_energy_ev",
    )
    full = scans.join(source, on="spec_id", validate="1:1").join(
        queries.select("qid", "key", "formula"), on="qid", validate="m:1"
    )
    if len(full) != len(scans) or not full.select(
        (
            (pl.col("ingest_lib") == pl.col("lib"))
            & pl.col("ce").eq_missing(pl.col("release_ce"))
            & pl.col("ce_units").eq_missing(pl.col("release_ce_units"))
            & (pl.col("raw_mz").list.len() == pl.col("raw_peaks"))
            & (pl.col("raw_intensity").list.len() == pl.col("raw_peaks"))
        ).fill_null(False).all()
    ).item():
        raise ValueError("frozen scan IDs, energies or declared peak counts disagree with the release")
    rows = full.with_columns(
        panel=pl.lit(panel), accession=pl.col("spec_id").cast(pl.String).str.pad_start(10, "0")
    )
    blind, answers = wire(rows)
    return blind, answers, int(full["raw_peaks"].sum())


def sparse_copy_guard(data: Path, split: Path) -> pl.DataFrame:
    store = data / "library/spectra_store"
    mirrors = Mirrors.open(store, data / "library/mirrors")
    pairs = mirrors.pairs()
    keep = is_copy(pairs, n_min=1)
    component = groups(len(mirrors.group), pairs["a"][keep], pairs["b"][keep])
    original = pl.read_parquet(split / "held-reference-scans.parquet")["spectrum_row"].to_numpy()
    extra = np.flatnonzero(np.isin(component, component[original]))
    reference = pl.read_parquet(store / "meta.parquet", columns=["spec_id", "mol_id"])
    return reference[extra].with_columns(spectrum_row=pl.Series(extra))


def build(data: Path, split: Path, out: Path) -> dict:
    frozen = json.loads((split / "manifest.json").read_text())
    for name, sig in frozen["outputs"].items():
        if receipt.file_digest(split / name) != sig:
            raise ValueError(f"frozen panel input changed: {name}")
    blind, answers, n_peaks = inputs(data, split, frozen["panel"])
    blind.write_parquet(out / "blind.parquet")
    answers.write_parquet(out / "answers.parquet")
    convert(out / "blind.parquet", out / "input", data / "corpus")
    converted = pl.read_parquet(out / "input/queries.parquet")
    if len(converted) != len(answers) or converted["spectra"].list.len().sum() != len(blind):
        raise ValueError("serving conversion dropped a frozen bag or acquisition")
    sparse = sparse_copy_guard(data, split)
    sparse.write_parquet(out / "held-reference-scans-n1.parquet")

    corpus = pl.read_parquet(data / "corpus/structures.parquet", columns=["mol_id", "smiles"])
    selected = pl.read_parquet(split / "queries.parquet", columns=["qid", "mol_id"])
    selected = selected.join(corpus, on="mol_id", validate="1:1")
    np_score = cached_values(data / "cache" / CACHE.name / "np_score_rdkit", selected["smiles"].to_list(),
                             np_score_chunk, {"np_score": pl.Float64}, workers=1)
    structure = selected.join(np_score, on="smiles", validate="m:1").drop("smiles").sort("qid")
    structure.write_parquet(out / "np-score.parquet")
    valid = structure.filter(pl.col("np_score").is_finite())
    if not valid.height:
        raise ValueError("the structural NP score was unavailable")
    return {
        "split": receipt.file_digest(split / "manifest.json"),
        "queries": len(answers), "scans": len(blind), "release_peaks": n_peaks,
        "median_release_peaks": blind["ms2_mzs"].list.len().median(),
        "held_reference_rows_n1": len(sparse),
        "np_score": {"finite_n": len(valid), "above_zero": int(valid["np_score"].gt(0).sum()),
                     "median": valid["np_score"].median()},
        "source": receipt.source_digests(),
        "outputs": {str(p.relative_to(out)): receipt.file_digest(p) for p in out.rglob("*") if p.is_file()},
        "copy_scope": "equal-peak n>=1; processed-copy audit pending",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    with locked(out.with_name(f".{out.name}.lock")):
        if out.exists():
            raise FileExistsError(out)
        with tempfile.TemporaryDirectory(prefix=f".{out.name}.", dir=out.parent) as name:
            with usage.Scope(whole=True, interval=0.05) as scope:
                result = build(args.data.resolve(), args.split.resolve(), Path(name))
            receipt.write(Path(name) / "manifest.json", result | {"scope": scope.report()})
            Path(name).rename(out)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
