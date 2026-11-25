"""Read the structural support of sealed clean-z formula and founder slates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl

from casmi import receipt, usage
from casmi.aligned.feedback_contract import read_json, require_digest
from scripts.editsearch.c3_evolve_read import _truth_path
from scripts.editsearch.c3_macro_autopsy import _prior_pairs
from scripts.editsearch.c3_neighbor_beam import _slates
from scripts.editsearch.c3_neighbor_inputs import C3

POOLS = {"z_np": 204, "z_other": 534}
FOUNDER = ["qid", "mkey", "smiles"]


def _output(stamp: Path, name: str, columns: list[str]) -> pl.DataFrame:
    path = require_digest(stamp.with_name(name), read_json(stamp)["outputs"][name])
    return pl.read_parquet(path, columns=columns)


def _iso_donors(path: Path, slate: dict, queries: pl.DataFrame) -> pl.DataFrame:
    stamp = read_json(path)
    if stamp["inputs"]["c3_queries"] != slate["c3_queries"]:
        raise ValueError("expected the signed Iso-RAG panel on the same acquisitions")
    refs = _output(path, "reference_structures.parquet", ["metric_key", "smiles"])
    shards = []
    for name, digest in sorted(stamp["outputs"]["shards"].items()):
        source = require_digest(path.parent / name / "input.json", digest)
        shard = read_json(source)
        if (shard["parents"]["c3_acquisitions"] != slate["c3_queries"]
                or shard["parents"]["donor_receipt"] != stamp["inputs"]["donors"]
                or shard["tables"]["reference_structures"]["digest"] != stamp["outputs"]["reference_structures.parquet"]):
            raise ValueError(f"Iso-RAG shard {name} has different acquisitions or reference identity")
        donors = shard["tables"]["donors"]
        shards.append(pl.read_parquet(require_digest(source.with_name(donors["path"]), donors["digest"]),
                                      columns=["bag_id", "key", "query_row", "rank", "exact_eligible"]))
    rows = pl.concat(shards).rename({"bag_id": "qid", "key": "mkey"}).cast({"qid": pl.Int64})
    joined = (rows.join(queries.select("qid", "spectra"), on="qid", how="left", validate="m:1")
              .join(refs.rename({"metric_key": "mkey"}), on="mkey", how="left", validate="m:1"))
    if (joined["exact_eligible"].any() or not joined["rank"].is_between(0, 3).all()
            or joined.select("qid", "mkey").is_duplicated().any() or joined["smiles"].null_count()
            or not joined.select(pl.col("spectra").list.contains(pl.col("query_row")).fill_null(False).all()).item()):
        raise ValueError("Iso-RAG donors differ from the signed physical bags or reference drawings")
    return joined.select(FOUNDER)


def _counts(rows: pl.DataFrame, *, outside: bool) -> dict[str, dict[str, int]]:
    scope = rows.filter(~pl.col("direct")) if outside else rows
    qids = scope.group_by("pool", "qid").agg(
        pl.col("edit_distance").min(), pl.col("zero_delta").any(), (~pl.col("zero_delta")).any().alias("nonzero_delta"),
    )
    columns = ("queries", "one_step", "two_step", "zero_delta", "nonzero_delta", "both_deltas")
    counts = qids.group_by("pool").agg(
        pl.col("zero_delta", "nonzero_delta").sum(), queries=pl.len(),
        one_step=(pl.col("edit_distance") == 1).sum(), two_step=(pl.col("edit_distance") == 2).sum(),
        both_deltas=(pl.col("zero_delta") & pl.col("nonzero_delta")).sum(),
    )
    by_pool = {row["pool"]: {name: row[name] for name in columns} for row in counts.to_dicts()}
    return {pool: by_pool.get(pool, dict.fromkeys(columns, 0)) for pool in POOLS}


def audit(data: Path, served: Path, old: Path, distance: Path, nomination: Path, read: Path,
          iso: Path | None) -> dict:
    queries, founders, veto, slates = _slates(data, served)
    queries = queries.filter(panel="clean_z")
    if dict(queries.group_by("pool").len().iter_rows()) != POOLS or queries["qid"].is_duplicated().any():
        raise ValueError("expected every query in each sealed clean-z pool")
    nominees = read_json(nomination)
    reread = read_json(read)
    require_digest(slates, nominees["inputs"]["slates"])
    require_digest(nomination, reread["inputs"]["nomination"])
    if (nominees["config"]["formula_cap"] != 5 or nominees["config"]["draw_cap"] != 25
            or nominees["config"]["founder_cap"] != 20 or reread["config"]["formula_cap"] != 5):
        raise ValueError("expected the matched guarded K1 and reserved K5 nomination and read")

    truth_path = require_digest(_truth_path(data / C3), reread["inputs"]["truths"])
    truth = (pl.read_parquet(truth_path, columns=["panel", "qid", "pool", "mkey", "formula"])
             .filter(panel="clean_z").drop("panel").sort("qid"))
    if (not truth.select("qid", "pool").equals(queries.select("qid", "pool").sort("qid"))
            or truth["formula"].null_count() or not truth["mkey"].is_in(veto.implode()).all()):
        raise ValueError("the scoring truth roster differs from the served queries or exact-key embargo")
    ranks = _output(read, "per_query.parquet", ["qid", "pool", "arm", "any_variant", "any_msg", "formula_hit"])
    direct = (ranks.filter(arm="reserved_msg").select("qid", "pool", direct=pl.col("any_variant") | pl.col("any_msg"))
              .sort("qid"))
    if not direct.select("qid", "pool").equals(truth.select("qid", "pool")) or direct["direct"].null_count():
        raise ValueError("the direct comparison must have one verdict for every signed query")
    plans = (_output(nomination, "plans.parquet", ["qid", "formula", "arm", "founder_cap"])
             .filter(pl.col("arm").is_in(["guard", "reserved"]))
             .join(truth.select("qid", "formula"), on=["qid", "formula"], how="semi"))
    for arm in ("guard", "reserved"):
        expected = ranks.filter(pl.col("arm") == arm, "formula_hit")["qid"].sort()
        if not plans.filter(pl.col("arm") == arm)["qid"].sort().equals(expected):
            raise ValueError(f"{arm} formula availability disagrees with the sealed held read")

    # _slates applies the same rank, source and exact-key order used by nomination.
    # The prefix is taken before formula compatibility filtering in the original beam.
    founders = (founders.filter(panel="clean_z").with_columns(position=pl.col("qid").cum_count().over("qid"))
                .select(*FOUNDER, "position", "source", "formula"))
    prior, inputs = _prior_pairs(distance, old, truth_path)
    exact = (prior.filter(panel="clean_z").filter(pl.col("edit_distance").is_between(1, 2))
             .select(*FOUNDER, "edit_distance"))
    matched = (founders.join(exact, on=FOUNDER, how="inner", validate="1:1")
               .join(direct, on="qid", validate="m:1")
               .join(truth.select("qid", truth_formula="formula"), on="qid", validate="m:1")
               .with_columns(zero_delta=pl.col("formula") == pl.col("truth_formula")))
    spectral = pl.col("source").is_in(["spectral", "spectral_delta"])
    k1 = matched.join(plans.filter(arm="guard"), on="qid", validate="m:1").filter(pl.col("position") <= pl.col("founder_cap"))
    k5_formula = matched.join(plans.filter(arm="reserved"), on="qid", validate="m:1")
    k5_prefix = k5_formula.filter(pl.col("position") <= pl.col("founder_cap"))
    scopes = {"served": matched, "served_spectral": matched.filter(spectral), "guard_k1_prefix": k1,
              "reserved_k5_formula": k5_formula, "reserved_k5_prefix": k5_prefix,
              "reserved_k5_spectral_prefix": k5_prefix.filter(spectral)}
    if iso is not None:
        inputs["physical_iso_rag"] = iso
        donors = _iso_donors(iso, read_json(slates)["config"]["clean_z"]["spectral"]["v3_copy"], queries)
        scopes["physical_iso_rag_k4"] = matched.filter(spectral).join(donors, on=FOUNDER, how="semi")
    inputs |= {"served": slates, "nomination": nomination, "reach_read": read, "truths": truth_path}
    return receipt.receipt(inputs, {
        "format": "c3-site-support-audit-v1",
        "panels": POOLS,
        "direct_available": dict(direct.group_by("pool").agg(pl.col("direct").sum()).iter_rows()),
        "all": {name: _counts(rows, outside=False) for name, rows in scopes.items()},
        "outside_direct": {name: _counts(rows, outside=True) for name, rows in scopes.items()},
        "process": usage.process(),
    })


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=Path("data"))
    cli.add_argument("--served", type=Path, default=Path("tmp/c3_macro_20261125/slates"))
    cli.add_argument("--old", type=Path, default=Path("tmp/c3_neighbor_20261125/slates"))
    cli.add_argument("--distance", type=Path, default=Path("tmp/c3_neighbor_20261125/read"))
    cli.add_argument("--nomination", type=Path, default=Path("tmp/c3_formula_rank_20261125/loss/structures/nomination.json"))
    cli.add_argument("--read", type=Path, default=Path("tmp/c3_formula_rank_20261125/loss/structure-read/read.json"))
    cli.add_argument("--iso", type=Path, default=Path("tmp/iso_rag_20261124/clean-z-stage/clean-z.json"))
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    result = audit(args.data, *(args.data / p for p in (args.served, args.old, args.distance, args.nomination, args.read, args.iso)))
    if args.out is None:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        receipt.write(args.out, result)


if __name__ == "__main__":
    main()
