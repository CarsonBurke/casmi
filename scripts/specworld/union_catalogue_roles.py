"""Seal measured ranker roster and catalogue policy before V4 nomination."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl

from casmi import receipt, usage
from casmi.cache import locked
from casmi.specworld.data import check_unsealed
from casmi.specworld.union_slate import METRIC_KEY
from scripts.specworld.pack_union_ranker import (
    ROSTER_COLUMNS,
    SELECTION_FOLD,
    _read_signed,
    _validate_selection,
    _validate_v4,
)

FORMAT = "casmi.specworld.union-catalogue-roles.v1"


def _roster(path: Path, bound: dict[Path, list[int]]) -> pl.DataFrame:
    source = json.loads(path.read_text())["outputs"]["keys.parquet"]
    keys = _read_signed(path.parent, {"path": "keys.parquet", **source}, bound)
    return (pl.read_parquet(keys).rename({METRIC_KEY: "truth_key"}).select(ROSTER_COLUMNS)
            .cast({"qid": pl.Int64, "fold": pl.Int32}).sort("qid"))


def write_roles(v4: Path, selection: Path, catalogue: Path, out: Path) -> dict:
    """Bind the declared inventory and an explicit no-embargo V4 simulation policy."""
    v4, selection, catalogue, out = map(check_unsealed, (v4, selection, catalogue, out))
    with usage.Scope() as scope:
        bound = {path: receipt.raw_file_identity(path) for path in (v4, selection, catalogue)}
        fit, plateau = _roster(v4, bound), _roster(selection, bound)
        _validate_v4(fit, v4, bound)
        _validate_selection(plateau, selection, v4, bound)
        roster = pl.concat((fit, plateau)).sort("qid")
        if (roster["qid"].n_unique() != roster.height or roster["truth_key"].n_unique() != roster.height
                or not (plateau["fold"] == SELECTION_FOLD).all()):
            raise ValueError("fit and plateau roles must be disjoint exact owners")
        # This flag means an imposed embargo. Naturally missing identities cannot be nominated.
        exclusions = roster.select("qid", pl.col("truth_key").alias(METRIC_KEY)).with_columns(
            exclude_catalogue=pl.lit(False),
        )
        inputs = {str(path): receipt.file_digest(path) for path in (v4, selection, catalogue)}
        out.parent.mkdir(parents=True, exist_ok=True)
        with locked(out.parent / f".{out.name}.lock"), TemporaryDirectory(dir=out.parent) as tmp:
            stage = Path(tmp) / "roles"
            stage.mkdir()
            roster.write_parquet(stage / "roster.parquet")
            exclusions.write_parquet(stage / "exclusions.parquet")
            exclusions.filter("exclude_catalogue").drop("exclude_catalogue").write_parquet(
                stage / "nomination-mask.parquet",
            )
            if any(receipt.raw_file_identity(path) != before for path, before in bound.items()):
                raise ValueError("a signed input changed during catalogue role preparation")
            result = {
                "format": FORMAT, "inputs": inputs,
                "policy": "declared V7 catalogue without imposed absence on V4 fit and selection",
                "counts": {"fit": len(fit), "selection": len(plateau), "imposed_mask": 0},
                "outputs": {path.name: receipt.file_digest(path) for path in stage.iterdir()},
                "usage": scope.report(),
            }
            receipt.write(stage / "manifest.json", result)
            stage.rename(out)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("v4", "selection", "catalogue", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    print(json.dumps(write_roles(**vars(parser.parse_args()))), flush=True)


if __name__ == "__main__":
    main()
