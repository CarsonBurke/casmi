"""Widen only the W1 database seeds over the signed K8 neighbor slates."""

from __future__ import annotations

import argparse
from pathlib import Path
from shutil import copyfile

import polars as pl

from casmi import receipt, usage
from casmi.aligned.feedback_contract import read_json, require_digest
from scripts.editsearch.c3_evolve import _sealed_directory
from scripts.editsearch.c3_inputs import ROOT
from scripts.editsearch.c3_neighbor_w1 import C3, CAP, SEEDS, w1_inputs

KEY = ["panel", "qid"]
POSITION = [*KEY, "source", "rank"]
DB_SOURCES = ("db_spec2fp", "db_w1_historical")
ARM_CAPS = (16, 32)
BASELINE = Path("tmp/c3_neighbor_20261125/slates")


def merge_prefix(queries: pl.DataFrame, seeds: pl.DataFrame, w1_queries: pl.DataFrame,
                 w1_seeds: pl.DataFrame, db_cap: int) -> pl.DataFrame:
    """Verify the full baseline and add only newly available W1 DB positions."""
    baseline = queries.filter(panel="w1").select(w1_queries.columns).sort(KEY)
    if (not baseline.equals(w1_queries.sort(KEY)) or baseline.select(KEY).is_duplicated().any()
            or not w1_seeds["panel"].eq("w1").fill_null(False).all()
            or w1_seeds.join(w1_queries.select(KEY), on=KEY, how="anti").height
            or w1_seeds.select(POSITION).is_duplicated().any()
            or w1_seeds.select(*KEY, "source", "mkey").is_duplicated().any()):
        raise ValueError("widening changed the signed W1 queries, acquisitions or unique seed positions")
    db = pl.col("source").is_in(DB_SOURCES)
    if (not w1_seeds["rank"].is_between(1, db_cap).fill_null(False).all()
            or not w1_seeds["source"].is_in([*DB_SOURCES, "spectral"]).fill_null(False).all()):
        raise ValueError("a widened W1 seed has an invalid rank or source")
    positions = w1_seeds.filter(db).group_by(*KEY, "source").agg(
        first=pl.col("rank").min(), last=pl.col("rank").max(), positions=pl.len())
    if positions.filter((pl.col("first") != 1) | (pl.col("last") != pl.col("positions"))).height:
        raise ValueError("widened W1 DB order must preserve contiguous eligible positions")
    frozen = seeds.filter(panel="w1").select(SEEDS).sort(POSITION)
    rebuilt = w1_seeds.filter(~db | (pl.col("rank") <= CAP)).select(SEEDS).sort(POSITION)
    if not rebuilt.equals(frozen):
        raise ValueError("the widened slate does not reproduce every signed W1 K8 seed and spectral slot")
    extension = w1_seeds.filter(db & (pl.col("rank") > CAP)).select(SEEDS)
    return pl.concat([seeds.select(SEEDS), extension]).sort(POSITION)


def stage(data: Path, baseline: Path, out: Path, db_cap: int = 32) -> dict:
    if db_cap not in ARM_CAPS:
        raise ValueError("select the W1 K16 or K32 DB slate")
    seal = baseline / "slates.json"
    prior = read_json(seal)
    config = prior["config"]
    if config["format"] != "c3-neighbor-slates-v1" or config["cap"] != CAP:
        raise ValueError("W1 widening requires the original signed K8 neighbor slates")
    source = require_digest(baseline / "queries.parquet", prior["outputs"]["queries.parquet"])
    seed_path = require_digest(baseline / "seeds.parquet", prior["outputs"]["seeds.parquet"])
    c3 = require_digest(data / C3 / "manifest.json", prior["inputs"]["c3"])
    guard = require_digest(data / C3 / "guard_keys.parquet", prior["inputs"]["guard"])
    queries, seeds = pl.read_parquet(source), pl.read_parquet(seed_path)
    w1_queries, w1_seeds, proof = w1_inputs(data, db_cap=db_cap)
    frozen_proof = {k: v for k, v in config["w1"].items() if k != "db_cap"}
    if proof.get("db_cap") != db_cap or frozen_proof != {k: v for k, v in proof.items() if k != "db_cap"}:
        raise ValueError("the widened W1 DB slate uses another model, archive or guard binding")
    combined = merge_prefix(queries, seeds, w1_queries, w1_seeds, db_cap)
    copyfile(source, out / source.name)
    require_digest(out / source.name, prior["outputs"][source.name])
    combined.write_parquet(out / seed_path.name)
    sizes = {}
    for cap in (k for k in (CAP, *ARM_CAPS) if k <= db_cap):
        part = w1_seeds.filter(pl.col("source").is_in(DB_SOURCES) & (pl.col("rank") <= cap))
        sizes[str(cap)] = part.group_by("source").agg(rows=pl.len(), queries=pl.col("qid").n_unique()).sort("source").to_dicts()
    info = receipt.receipt({"c3": c3, "guard": guard, "baseline": seal, "baseline_queries": source,
                            "baseline_seeds": seed_path, "w1_adapter": Path(__file__).with_name("c3_neighbor_w1.py"),
                            "widen_adapter": Path(__file__)},
                           {"format": config["format"], "cap": db_cap, "w1": proof, "clean_z": config["clean_z"],
                            "db_caps": {"clean_z": CAP, "w1": db_cap}, "w1_verified_prefix": CAP,
                            "w1_db_rows": sizes})
    info["inputs"]["clean_adapter"] = prior["inputs"]["clean_adapter"]
    info["outputs"] = {name: receipt.file_digest(out / name) for name in ("queries.parquet", "seeds.parquet")}
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--db-cap", choices=ARM_CAPS, type=int, default=32)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    data = args.data.resolve()
    baseline = args.baseline.resolve() if args.baseline is not None else data / BASELINE
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with _sealed_directory(args.out) as out:
        with usage.Scope() as scope:
            info = stage(data, baseline, out, args.db_cap)
        info["usage"] = scope.report()
        receipt.write(out / "slates.json", info)


if __name__ == "__main__":
    main()
