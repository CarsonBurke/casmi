"""Freeze an unrestricted-catalogue natural-product scaffold holdout."""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.cache import CACHE, cached_values, locked
from casmi.e2s.isomers import COCONUT, LOTUS
from casmi.studies.prior import np_score_chunk
from scripts.bench.panel import INTACT
from scripts.bench.series import c2_fit_rows, corpus_anchors, prior_panels, reference_rows

PANEL = "np-series-v1"
DOMAIN_PRIORITY = {"timstof": 0, "qtof": 1, "orbitrap": 2, "itft": 3}


def candidates(data: Path, primary: Path, paths: dict[str, Path]) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    corpus = corpus_anchors(data, paths)
    _, _, cross_label = reference_rows(data, paths)
    ids, formulas, _ = prior_panels(data)
    primary_queries = pl.read_parquet(primary / "queries.parquet")
    reserved_scaffolds = pl.read_parquet(primary / "held-scaffolds.parquet")
    corpus_files = data / "corpus/structures.parquet"
    eligible = (
        corpus.filter(
            (pl.col("catalogue_row") >= 0) & (pl.col("scaffold") != "")
            & (pl.col("charge") == 0) & pl.col("mass").is_between(100, 1500)
        )
        .join(ids, on="key", how="anti")
        .join(formulas, on="formula", how="anti")
        .join(primary_queries.select("formula"), on="formula", how="anti")
        .join(reserved_scaffolds, on="scaffold", how="anti")
        .join(pl.read_parquet(corpus_files, columns=["mol_id", "smiles"]), on="mol_id", validate="1:1")
    )
    scans = (
        pl.scan_parquet(data / "corpus/spectra.parquet")
        .with_row_index("spectrum_row")
        .filter(
            pl.col("high_res") & (pl.col("ppm").abs() <= 20)
            & (pl.col("n_peaks") >= 4) & pl.col("adduct").is_in(sorted(INTACT))
        )
        .join(eligible.lazy().select("mol_id"), on="mol_id", how="semi")
        .select("spectrum_row", "spec_id", "mol_id", "lib", "domain", "adduct", "ce", "ce_units", "n_peaks")
        .collect(engine="streaming")
    )
    scans = scans.filter(pl.Series(~cross_label[scans["spectrum_row"].to_numpy()]))
    instrument = (
        scans.group_by("mol_id", "domain")
        .agg(scans=pl.len())
        .with_columns(priority=pl.col("domain").replace_strict(DOMAIN_PRIORITY))
        .sort("priority", "mol_id")
        .unique("mol_id", keep="first", maintain_order=True)
    )
    eligible = eligible.join(instrument, on="mol_id", validate="1:1")
    np_score = cached_values(data / "cache" / CACHE.name / "np_score_rdkit", eligible["smiles"].to_list(),
                             np_score_chunk, {"np_score": pl.Float64}, workers=4)
    paths["catalogue_flags"] = data / "e2s/isomers/flags.npy"
    flags = np.load(paths["catalogue_flags"], mmap_mode="r")[eligible["catalogue_row"].to_numpy()]
    eligible = (
        eligible.with_columns(np_db=pl.Series((flags & (COCONUT | LOTUS)) != 0))
        .join(np_score, on="smiles", validate="m:1")
        .filter(pl.col("np_score").is_finite() & (pl.col("np_score") > 0))
        .drop("smiles", "charge", "libs")
    )
    return corpus, eligible, scans


def select(eligible: pl.DataFrame, count: int) -> pl.DataFrame:
    names = eligible.select("key", "scaffold", "formula", "priority")
    digest = {s: hashlib.sha256((PANEL + s).encode()).digest() for s in eligible["scaffold"].unique()}
    ordered = sorted(names.iter_rows(), key=lambda row: (row[3], digest[row[1]], row[0]))
    keys: list[str] = []
    scaffolds, formulas = set(), set()
    for key, scaffold, formula, _ in ordered:
        if scaffold in scaffolds or formula in formulas:
            continue
        keys.append(key)
        scaffolds.add(scaffold)
        formulas.add(formula)
        if len(keys) == count:
            break
    if len(keys) < count:
        raise ValueError(f"only {len(keys)} of {count} requested distinct formula-scaffold groups")
    return eligible.filter(pl.col("key").is_in(keys)).sort("key").with_row_index("qid")


def build(data: Path, primary: Path, out: Path, count: int) -> dict:
    paths: dict[str, Path] = {}
    corpus, eligible, scans = candidates(data, primary, paths)
    owners = select(eligible, count)
    scans = scans.join(owners.select("qid", "mol_id", "domain"), on=["mol_id", "domain"], validate="m:1")
    raw, = (data / "raw/competition").rglob("train.parquet")
    paths["release"] = raw
    raw_counts = (
        pl.scan_parquet(raw).with_row_index("spec_id")
        .filter(pl.col("spec_id").is_in(scans["spec_id"].implode()))
        .select("spec_id", raw_peaks="num_peaks").collect(engine="streaming")
    )
    scans = scans.join(raw_counts, on="spec_id", how="left", validate="1:1")
    if scans["raw_peaks"].null_count():
        raise ValueError("a selected spectrum lacks a release peak count")
    scaffolds = owners.select("scaffold").sort("scaffold")
    series = corpus.join(scaffolds, on="scaffold", how="semi")
    formulas = owners.select("formula").sort("formula")
    veto = (
        pl.concat([series, corpus.join(formulas, on="formula", how="semi")])
        .select("mol_id", "key", "formula", "scaffold").unique("mol_id").sort("mol_id")
    )
    reference, mirror, _ = reference_rows(data, paths)
    measured = reference["mol_id"].is_in(veto["mol_id"].implode()).to_numpy()
    copy_rows = np.flatnonzero(mirror.copies(np.flatnonzero(measured)))
    reference_veto = reference[copy_rows].with_columns(spectrum_row=pl.Series(copy_rows))

    fit = c2_fit_rows(data)
    combined = pl.concat([reference_veto.select("spectrum_row"), pl.read_parquet(
        primary / "held-reference-scans.parquet", columns=["spectrum_row"]
    )]).unique()
    c2_veto = fit["spectrum_row"].is_in(reference_veto["spectrum_row"].implode()).sum()
    combined_veto = fit["spectrum_row"].is_in(combined["spectrum_row"].implode()).sum()
    frames = {
        "queries": owners.drop("priority"), "scans": scans.sort("qid", "spec_id"),
        "held-scaffolds": scaffolds, "held-formulas": formulas,
        "held-corpus": veto, "held-reference-scans": reference_veto,
    }
    for name, frame in frames.items():
        frame.write_parquet(out / f"{name}.parquet")
    return {
        "panel": PANEL, "query_owners": len(owners), "scans": len(scans),
        "domains": owners.group_by("domain").len().sort("domain").to_dicts(),
        "candidate_support": eligible.group_by("domain").agg(
            owners=pl.len(), formulas=pl.n_unique("formula"), scaffolds=pl.n_unique("scaffold")
        ).sort("domain").to_dicts(),
        "selected_np_db_owners": int(owners["np_db"].sum()),
        "selected_positive_np_score": int(owners["np_score"].gt(0).sum()),
        "selected_np_score_n": int(owners["np_score"].is_finite().sum()),
        "series_members": len(series), "held_formulas": len(formulas), "held_corpus_keys": len(veto),
        "c2_fit_scans": len(fit), "c2_veto_scans": c2_veto, "combined_c2_veto_scans_n4": combined_veto,
        "primary": receipt.file_digest(primary / "manifest.json"),
        "sources": {name: str(path) for name, path in paths.items()},
        "outputs": {p.name: receipt.file_digest(p) for p in sorted(out.glob("*.parquet"))},
        "copy_scope": "registered equal-peak n>=4 groups; sparse and processed closure pending",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--primary", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--owners", type=int, default=2000)
    args = parser.parse_args()
    if args.out is None:
        with usage.Scope(whole=True, interval=0.05) as scope:
            _, eligible, _ = candidates(args.data.resolve(), args.primary.resolve(), {})
            summary = eligible.group_by("domain").agg(
                owners=pl.len(), formulas=pl.n_unique("formula"), scaffolds=pl.n_unique("scaffold"),
                np_db=pl.col("np_db").sum()
            ).sort("domain").to_dicts()
        print(json.dumps({"support": summary, "scope": scope.report()}, indent=2))
        return
    out = args.out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    with locked(out.with_name(f".{out.name}.lock")):
        if out.exists():
            raise FileExistsError(out)
        with tempfile.TemporaryDirectory(prefix=f".{out.name}.", dir=out.parent) as name:
            with usage.Scope(whole=True, interval=0.05) as scope:
                result = build(args.data.resolve(), args.primary.resolve(), Path(name), args.owners)
            receipt.write(Path(name) / "manifest.json", result | {"scope": scope.report()})
            Path(name).rename(out)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
