"""Bind fresh scorer rosters to complete catalogue formula windows."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.cache import locked
from casmi.e2s.isomers import IsomerStore
from scripts.bench.series_guard import frozen


def build(data: Path, split: Path, inputs: Path, source_prior: Path, out: Path) -> dict:
    queries = frozen(split, "queries.parquet").select("qid", "key", "formula", "catalogue_row").sort("qid")
    answers = frozen(inputs, "answers.parquet").select("qid", "key", "formula", "molecule_id")
    binding = json.loads((inputs / "manifest.json").read_text())
    if binding["split"] != receipt.file_digest(split / "manifest.json"):
        raise ValueError("the serving input belongs to another development panel")
    prior = json.loads((source_prior / "report.json").read_text())
    prior_path = source_prior / "per-query.parquet"
    if prior["split"] != binding["split"] or receipt.file_digest(prior_path) != prior["per_query"]:
        raise ValueError("the formula prior belongs to different bags")
    store = IsomerStore.open(data / "e2s/isomers", unmasked=True)
    if prior["isomers_build"] != store.meta["build"]:
        raise ValueError("the catalogue generation differs from the prior diagnostic")
    groups = [store.group(formula) for formula in queries["formula"]]
    starts = np.fromiter((g.start for g in groups), np.int64)
    stops = np.fromiter((g.stop for g in groups), np.int64)
    witness = queries["catalogue_row"].to_numpy()
    if not ((starts <= witness) & (witness < stops) & (store.ident[witness] == witness)).all():
        raise ValueError("a truth witness is outside its formula roster or lacks an identity representative")
    rosters = queries.join(answers, on=["qid", "key", "formula"], validate="1:1", maintain_order="left").with_columns(
        isomer_start=pl.Series(starts), isomer_stop=pl.Series(stops),
        metric_identities=pl.Series([g.reps for g in groups], dtype=pl.UInt32),
    )
    expected = pl.read_parquet(prior_path, columns=["qid", "drawings", "identities"]).sort("qid")
    if len(rosters) != len(queries) or not rosters.select(
        "qid", drawings=(pl.col("isomer_stop") - pl.col("isomer_start")).cast(pl.UInt32),
        identities="metric_identities",
    ).equals(expected):
        raise ValueError("physical and metric roster widths differ from the frozen prior diagnostic")
    rosters.write_parquet(out / "rosters.parquet")
    return {
        "panel": receipt.file_digest(split / "manifest.json"),
        "inputs": receipt.file_digest(inputs / "manifest.json"),
        "prior": receipt.file_digest(source_prior / "report.json"),
        "blind_full_peaks": binding["outputs"]["blind.parquet"],
        "isomer_store": store.meta["build"],
        "score_join": ["qid", "isomer_row"],
        "identity": "store.ident[isomer_row], per formula",
        "drawings": int((stops - starts).sum()),
        "outputs": {"rosters.parquet": receipt.file_digest(out / "rosters.parquet")},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "split", "input", "prior", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    with locked(out.with_name(f".{out.name}.lock")):
        if out.exists():
            raise FileExistsError(out)
        with tempfile.TemporaryDirectory(prefix=f".{out.name}.", dir=out.parent) as stage:
            with usage.Scope(whole=True, interval=0.05) as scope:
                report = build(args.data, args.split, args.input, args.prior, Path(stage))
            receipt.write(Path(stage) / "manifest.json", report | {"scope": scope.report()})
            Path(stage).rename(out)


if __name__ == "__main__":
    main()
