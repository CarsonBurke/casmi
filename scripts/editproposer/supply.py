"""Count directed measured training pairs and freeze the one-step held witness census."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl

from casmi import receipt, usage

SEARCH = Path("tmp/c3_search_20261124")
PAIR_ARCHIVE = Path("tmp/serve_20261110/pairs")
PAIR_COLS = ("parent_id", "child_id", "parent_key", "child_key", "parent_smiles", "child_smiles", "formula", "source")
WITNESS_SOURCES = ("audit_db_analog", "audit_z_writer")
ROW_ID = ("panel", "qid", "source", "rank")


def signed(directory: Path, filename: str, manifest: dict) -> Path:
    path = directory / filename
    expected = manifest["outputs"][filename]
    if receipt.file_digest(path) != {key: expected[key] for key in ("sha256", "bytes")}:
        raise ValueError(f"frozen source changed: {path}")
    return path


def held_witnesses(search: Path) -> tuple[pl.DataFrame, dict, dict]:
    inputs = search / "inputs"
    manifest = json.loads((inputs / "manifest.json").read_text())
    truth_file = signed(inputs, "truths.parquet", manifest)
    seed_file = signed(inputs, "seeds.parquet", manifest)
    labels = pl.read_parquet(truth_file)
    selected = labels.filter(pl.col("pool") == "z_np")
    if len(selected) != 204 or selected.select("panel", "qid").n_unique() != 204:
        raise ValueError("expected the signed 204-query z_np roster")
    audits = [search / kind / "audit.parquet" for kind in WITNESS_SOURCES]
    found = (pl.concat([pl.read_parquet(path) for path in audits]).filter(pl.col("distance") == 1)
             .join(selected.select("panel", "qid", target_formula="formula"), on=["panel", "qid"], validate="m:1"))
    seeds = pl.read_parquet(seed_file)
    witness = found.join(seeds.select(*ROW_ID, "seed_ok", "formula", mkey=pl.col("mkey")), on=ROW_ID, validate="1:1")
    if len(witness) != len(found) or not witness.select(
        (pl.col("seed_ok") & (pl.col("seed_key") == pl.col("mkey"))).all(),
    ).item():
        raise ValueError("one-step witness rows do not bind to their blind seeds")
    stats = {
        "queries": len(selected),
        "witness_pairs": len(witness),
        "witness_queries": witness["qid"].n_unique(),
        "zero_delta_pairs": witness.filter(pl.col("formula") == pl.col("target_formula")).height,
        "catalogue_analog_queries": witness.filter(pl.col("source") != "writer")["qid"].n_unique(),
        "lanes": witness.group_by("source").agg(pairs=pl.len(), queries=pl.col("qid").n_unique()).sort("source").to_dicts(),
    }
    return witness, stats, {"frozen_manifest": inputs / "manifest.json", "true_roster": truth_file,
                            "blind_seeds": seed_file, "mechanical_audits": audits}


def endpoint(owners: pl.DataFrame, role: str) -> pl.DataFrame:
    return owners.select(pl.col("mol_id").alias(f"{role}_id"), pl.col("key").alias(f"{role}_key"),
                         pl.col("smiles").alias(f"{role}_smiles"), pl.col("formula").alias(f"{role}_formula"))


def bind_pairs(pairs: pl.DataFrame, owners: pl.DataFrame, source: str) -> pl.DataFrame:
    sites = owners["mol_id"].to_numpy().dtype
    ids = owners["mol_id"].dtype
    if sites.kind != "u":
        raise ValueError("corpus must use unsigned physical owner rows")
    keyed = pairs.cast({"parent_id": ids, "child_id": ids}).unique()
    x = (keyed.join(endpoint(owners, "parent"), on="parent_id", validate="m:1")
         .join(endpoint(owners, "child"), on="child_id", validate="m:1")
         .filter((pl.col("parent_key") != pl.col("child_key")) & (pl.col("parent_formula") == pl.col("child_formula")))
         .rename({"child_formula": "formula"}).with_columns(source=pl.lit(source)))
    return x.select(PAIR_COLS)


def archive_pairs(data: Path) -> tuple[pl.DataFrame, dict]:
    corpus = data / "corpus/structures.parquet"
    switch = data / "decoys/switch1.parquet"
    old = data / PAIR_ARCHIVE / "localise_library_tasks.parquet"
    cuts = sorted((data / PAIR_ARCHIVE / "cuts").glob("mols-*.parquet"))
    if not cuts:
        raise ValueError("legacy localisation owner index is unavailable")
    q = pl.read_parquet(corpus, columns=["mol_id", "key", "smiles", "formula"])
    map_ = q.select("mol_id", "key").sort("mol_id").unique("key", keep="first")
    delta = (pl.scan_parquet(switch).select(child_id=pl.col("mol_id"), parent_key=pl.col("key"))
             .filter(pl.col("parent_key").is_not_null()).collect()
             .join(map_, left_on="parent_key", right_on="key", validate="m:1")
             .select("child_id", parent_id=pl.col("mol_id")))
    # The old archive's positive column encodes ion polarity. The operation
    # itself is re-certified on corpus drawings after applying the embargo.
    archive_codes = (pl.scan_parquet(cuts).select("id", "key").collect()
                     .join(map_, on="key", validate="m:1").select("id", "mol_id"))
    local = (pl.scan_parquet(old).filter(pl.col("formula_a") == pl.col("formula_b")).select("a", "b").collect()
             .join(archive_codes.rename({"mol_id": "parent_id"}), left_on="a", right_on="id", validate="m:1")
             .join(archive_codes.rename({"mol_id": "child_id"}), left_on="b", right_on="id", validate="m:1")
             .select("parent_id", "child_id"))
    out = []
    for source, p in (("measured_switch", delta), ("measured_localisation", local)):
        reversed_pairs = p.select(parent_id=pl.col("child_id"), child_id=pl.col("parent_id"))
        out.append(bind_pairs(pl.concat([p.select("parent_id", "child_id"), reversed_pairs]), q, source))
    rows = pl.concat(out).unique(["parent_id", "child_id"], keep="first", maintain_order=True).sort("parent_id", "child_id")
    return rows, {"corpus": corpus, "switch_archive": switch, "localisation_tasks": old, "localisation_owners": cuts}


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "source-pairs.parquet"
    with usage.Scope() as scope:
        _, held, held_inputs = held_witnesses(args.data / SEARCH)
        pairs, pair_inputs = archive_pairs(args.data)
        pairs.write_parquet(path)
        endpoints = pairs["parent_id"].append(pairs["child_id"]).n_unique()
        report = {
            "binding": receipt.receipt(held_inputs | pair_inputs, {"direction": "both", "formula_delta": 0}),
            "outputs": {path.name: receipt.file_digest(path)},
            "held": held,
            "pair_supply": {"directed_pairs": len(pairs), "unique_endpoints": endpoints,
                            "lanes": pairs.group_by("source").len().sort("source").to_dicts()},
        }
    report["usage"] = scope.report()
    receipt.write(args.out / "supply.json", report)
    print(json.dumps({"held": report["held"], "pair_supply": report["pair_supply"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
