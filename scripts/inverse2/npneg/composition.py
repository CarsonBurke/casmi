"""Measure S1-P local negative exposure and W1's frozen plain shortlist."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.config import apply_overrides
from casmi.compile_cache import grant
from casmi.inverse.exclusions import audit_table, heavy_composition
from casmi.inverse.train import DECOY, OWNER, ContrastiveBatches, InverseTrainConfig, SpectrumStore, populations

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data"
CATEGORIES = ("measured", "np_member", "pubchem_only", "generated_only", "other", "np_inclusive")


def flags() -> list[pl.Expr]:
    measured = pl.col("in_library").fill_null(False)
    np_member = pl.col("in_coconut").fill_null(False) | pl.col("in_lotus").fill_null(False)
    pubchem = pl.col("in_pubchem").fill_null(False)
    generated = pl.col("generated").fill_null(False) | pl.col("guided").fill_null(False)
    return [
        measured.alias("measured"),
        (~measured & np_member).alias("np_member"),
        (~measured & ~np_member & pubchem).alias("pubchem_only"),
        (~measured & ~np_member & ~pubchem & generated).alias("generated_only"),
        (~measured & ~np_member & ~pubchem & ~generated).alias("other"),
        np_member.alias("np_inclusive"),
    ]


def summarize(groups: pl.DataFrame) -> list[dict]:
    names = [name for name in (*CATEGORIES, "same_formula") if name in groups.columns]
    return (groups.group_by("pool").agg(
        pl.len().alias("queries"),
        (pl.col("n") > 0).sum().alias("nonempty"),
        pl.col("n").sum().alias("negative_slots"),
        *((pl.col(c).sum() / pl.col("n").sum()).alias(f"{c}_pooled") for c in names),
        *((pl.when(pl.col("n") > 0).then(pl.col(c) / pl.col("n"))).mean().alias(c) for c in names),
    ).sort("pool").to_dicts())


def served() -> dict:
    directory = DATA / "eval_lists/v1"
    queries = pl.read_parquet(directory / "queries.parquet", columns=["qid", "pool", "formula"])
    rows = (pl.scan_parquet(directory / "rows.parquet").filter(pl.col("source") == "listed")
        .select("qid", "metric_key", "w1_score", "w1_raw_rank", "is_true", "formula", "in_library",
                "in_pubchem", "in_coconut", "in_lotus", "generated", "guided")
        .sort("w1_raw_rank").unique(["qid", "metric_key"], keep="first").collect())
    truths = rows.filter("is_true").select("qid", pl.col("w1_score").alias("truth_score"))
    rows = (rows.filter(~pl.col("is_true"))
        .join(queries.rename({"formula": "truth_formula"}), on="qid", validate="m:1")
        .with_columns(*flags(), (pl.col("formula") == pl.col("truth_formula")).alias("same_formula")))
    present = rows.join(truths, on="qid", validate="m:1")
    same = rows.filter("same_formula")
    present_same = present.filter("same_formula")
    scopes = (
        ("all", rows, queries),
        ("same_formula", same, queries),
        ("same_formula_truth_present", present_same, queries.join(truths, on="qid", validate="1:1")),
        ("same_formula_strict_outranks", present_same.filter(pl.col("w1_score") > pl.col("truth_score")),
         queries.join(truths, on="qid", validate="1:1")),
    )
    return {
        label: summarize(scope.select("qid", "pool").join(
            frame.group_by("qid").agg(pl.len().alias("n"), pl.col(*CATEGORIES, "same_formula").sum()),
            on="qid", validate="1:1",
        ).fill_null(0))
        for label, frame, scope in scopes
    }


def training(config: Path, label_path: Path) -> dict:
    options = json.loads(config.read_text())
    options.pop("shape", None)  # a completed run records the fitted shape beside its options
    cfg = InverseTrainConfig()
    apply_overrides(cfg, options)
    if cfg.objective != "contrastive" or any((cfg.hard, cfg.mined, cfg.foreign, cfg.matched_negatives)):
        raise ValueError("expected ordinary contrastive decoys")
    spectra = SpectrumStore()
    mols, pop = populations(cfg, spectra, enabled_sources=(OWNER, DECOY))
    decoys = pl.read_parquet(DATA / "decoys/decoys.parquet", columns=["key", "smiles", "source"])
    corpus = pl.read_parquet(DATA / "corpus/structures.parquet", columns=["key", "smiles"])
    catalogue = (
        pl.scan_parquet(DATA / "db/structures.parquet", parallel="prefiltered")
        .filter(pl.col("in_coconut") | pl.col("in_lotus")).select("smiles")
        .join(pl.concat([decoys.select("smiles"), corpus.select("smiles")]).unique().lazy(),
              on="smiles", how="semi")
        .unique().collect(engine="streaming")["smiles"]
    )
    provenance = (decoys.with_columns(
            (pl.col("key").is_in(corpus["key"].unique().implode()) | (pl.col("source") == "corpus")).alias("in_library"),
            pl.col("smiles").is_in(catalogue.implode()).alias("in_coconut"),
            pl.lit(False).alias("in_lotus"),
            (pl.col("source") == "db").alias("in_pubchem"),
            pl.lit(False).alias("generated"),
            pl.lit(False).alias("guided"),
        ).select(flags()))
    provenance.write_parquet(label_path)
    labels = provenance.to_numpy()
    batches = ContrastiveBatches(pop.groups, mols, cfg, cfg.seed, pop.e180_only)
    # Every included owner carries a single positive. The last incomplete batch is discarded.
    owners = batches.order()[: len(batches) * cfg.batch_mols]
    result = np.zeros((len(owners), 1 + len(CATEGORIES)), np.float64)
    for i, owner in enumerate(owners):
        rows = mols.decoy_rows(owner)
        if rows.size:
            slots = min(cfg.decoys, rows.size)
            result[i, 0] = slots
            result[i, 1:] = labels[rows].sum(axis=0) * (slots / rows.size)
    owner_np = corpus["smiles"].is_in(catalogue.implode()).to_numpy()
    owner_cells = np.where(np.isin(owners, pop.e180_only), "e180_only",
                           np.where(owner_np[owners], "public_np_member", "public_other"))
    groups = pl.DataFrame(result, schema=["n", *CATEGORIES], orient="row").with_columns(
        pl.Series("pool", owner_cells), pl.col("n").alias("same_formula"),
    )
    panel = pl.read_parquet(DATA / "tmp/verifier_20261122/np500/query_list.parquet", columns=["key", "formula"])
    audited_corpus = pl.read_parquet(
        DATA / "tmp/inverse_architecture_packed_v1/audit/corrected_corpus_metric_keys.parquet",
        columns=["mol_id", "metric_key"])
    panel_keys = set(panel["key"])
    matching = audited_corpus.filter(pl.col("metric_key").is_in(panel["key"].implode()))
    uncovered = matching.filter(~pl.col("mol_id").is_in(pop.held_out.tolist()))
    exact, audit = audit_table(DATA / "decoys/decoys.parquet", panel_keys, panel_keys,
                               {heavy_composition(f) for f in panel["formula"]}, grant())
    exposed = mols.ok[DECOY] & (exact | decoys["key"].is_in(panel["key"].implode()).to_numpy())
    return {"local": summarize(pl.concat([groups, groups.with_columns(pool=pl.lit("all"))])),
            "held_out_owners": len(pop.held_out), "np500_keys": len(panel_keys),
            "np500_in_corpus_keys": matching["metric_key"].n_unique(),
            "np500_in_corpus_owners_outside_holdout": uncovered.height,
            "np500_eligible_negative_rows": int(exposed.sum()), "np500_audit": audit}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = {"w1": served(), "s1p": training(args.config, args.output.with_name("decoy-provenance.parquet"))}
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
