"""Seal the signed inverse and reference features for one W1 training roster."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import polars as pl

from casmi import receipt, usage
from scripts.bench.refit_inverse_scores import IDENTITY
from scripts.bench.refit_reference import checked


def assemble(donors: Path, roster: Path, plan: Path, scores: Path, reference_scores: Path, out: Path,
             with_library: bool) -> dict:
    specs = json.loads((donors / "manifest.json").read_text())
    queries = checked(donors / "queries.parquet", specs["outputs"]["queries.parquet"])
    folds = checked(donors / "fold-map.parquet", specs["outputs"]["fold-map.parquet"])
    rsig, qsig = receipt.file_digest(roster), receipt.file_digest(queries)
    route = json.loads((plan / "manifest.json").read_text())
    if (route["roster"], route["donors"]) != (rsig, qsig):
        raise ValueError("the score plan belongs to a different roster or donor set")
    files = ["inverse.parquet", "analogs.parquet"]
    if with_library:
        files.append("library.parquet")
    receipts = {}
    origins = {}
    results = {name: [] for name in files}
    cands = pl.scan_parquet(roster).select(IDENTITY)
    for i, part in enumerate(route["parts"]):
        key = f"{i:04d}"
        boundaries = {"roster": rsig, "donors": qsig, "part": part}
        ids = cands.slice(part["start"], part["stop"] - part["start"]).collect()
        for folder, names, source in ((scores, files[:1], "checkpoint"), (reference_scores, files[1:], "reference")):
            root = folder / key
            signed = root / "manifest.json"
            entry = json.loads(signed.read_text())
            if any(entry.get(field) != value for field, value in boundaries.items()):
                raise ValueError(f"mixed physical score stream at {signed}")
            if entry[source] != origins.setdefault(source, entry[source]):
                raise ValueError(f"mixed scoring configuration at {signed}")
            if source == "checkpoint":
                for field in ("scorer", "runtime"):
                    if entry.get(field) != origins.setdefault(field, entry.get(field)):
                        raise ValueError(f"mixed inverse scorer source at {signed}")
            receipts[str(signed)] = receipt.file_digest(signed)
            for name in names:
                table = pl.scan_parquet(checked(root / name, entry["outputs"][name]))
                if not table.select(IDENTITY).collect().equals(ids):
                    raise ValueError(f"the scorer changed physical row order at {root / name}")
                results[name].append(table)
    if not all(results.values()):
        raise ValueError("the score plan has no populated parts")
    for name, parts in results.items():
        pl.concat(parts).sink_parquet(out / name, maintain_order=True)
    return {"roster": rsig, "donors": receipt.file_digest(donors / "manifest.json"), "folds": receipt.file_digest(folds),
            "provenance": origins | {"score_plan": receipt.file_digest(plan / "manifest.json"), "receipts": receipts}}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("donors", "roster", "plan", "inverse", "reference", "out"):
        p.add_argument(f"--{name}", required=True, type=Path)
    p.add_argument("--without-library", action="store_true")
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{a.out.name}-", dir=a.out.parent) as tmp:
        stage = Path(tmp)
        with usage.Scope(whole=True) as scope:
            result = assemble(a.donors, a.roster, a.plan, a.inverse, a.reference, stage, not a.without_library)
        receipt.write(stage / "manifest.json", {"format": 1, **result, "scope": scope.report(),
                                               "outputs": {p.name: receipt.file_digest(p) for p in stage.iterdir()}})
        stage.rename(a.out)


if __name__ == "__main__":
    main()
