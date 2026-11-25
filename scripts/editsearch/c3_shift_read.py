"""Late exact-key reach read for sealed formula, shifted and shuffled C3 slates."""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl

from casmi import receipt
from scripts.editsearch.c3_evolve import _reference_rows
from scripts.editsearch.c3_evolve_read import _label, _truth_path
from scripts.editsearch.c3_inputs import SIZES

BAG = ["panel", "qid"]
POOL = ("z_np", "z_other")
ARMS = ("formula", "shift", "shuffle")
CUTOFFS = (25, 96)
COUNTS = ("n_donors", "n_exact_donors", "n_aligned_donors", "n_annotated_donors", "n_sites", "n_routes",
          "n_generic_loss_donors", "n_variable_site_donors", "n_same_site_routes")
SCOPES = {"all": pl.lit(True), "covered": pl.col("n_annotated_donors") > 0, "has_sites": pl.col("n_sites") > 0}


def _drawings(path: Path, queries: pl.DataFrame) -> pl.DataFrame:
    draws = pl.read_parquet(path, columns=[*BAG, "arm", "rank", "ik14", "smiles", "formula"])
    if (not draws.schema["qid"].is_integer() or not draws.schema["rank"].is_integer()
            or any(draws.select(*BAG, "arm", "rank", "ik14", "smiles", "formula").null_count().row(0))
            or not draws["arm"].is_in(ARMS).all() or not draws["ik14"].str.contains(r"^[A-Z]{14}$").all()
            or (draws["smiles"].str.len_chars() == 0).any()
            or draws.select(*BAG, "arm", "rank").is_duplicated().any()
            or draws.select(*BAG, "arm", "ik14").is_duplicated().any()):
        raise ValueError("the sealed shift slate needs distinct metric keys, issue ranks and known arms")
    draws = draws.cast({"qid": pl.Int64})
    keys = draws.join(queries.select(*BAG, "truth_key", query_formula="formula"), on=BAG, how="left", validate="m:1")
    if keys.filter(pl.col("truth_key").is_null() | (pl.col("formula") != pl.col("query_formula"))).height:
        raise ValueError("a sealed shift candidate falls outside its signed bag or observed formula")
    bounds = draws.group_by(*BAG, "arm").agg(lo=pl.col("rank").min(), hi=pl.col("rank").max(), n=pl.len())
    if bounds.filter((pl.col("lo") != 1) | (pl.col("hi") != pl.col("n")) | (pl.col("n") > max(CUTOFFS))).height:
        raise ValueError("sealed shift issue ranks must be contiguous from one")
    unmatched = bounds.group_by(BAG).agg(arms=pl.len(), widths=pl.col("n").n_unique())
    if unmatched.filter((pl.col("arms") != len(ARMS)) | (pl.col("widths") != 1)).height:
        raise ValueError("the three shift arms must issue the same number of nominations per query")
    return keys


def _historical_support(path: Path, inputs: Path, truths: pl.DataFrame) -> tuple[pl.DataFrame, dict]:
    seal = path / "reference.json"
    meta = json.loads(seal.read_text())
    if ("rows.parquet" not in meta["config"]["outputs"] or any(
        meta["inputs"].get(k) != receipt.file_digest(inputs / f"{k}.parquet") for k in ("queries", "seeds")
    )):
        raise ValueError("the historical reference is not signed to these queries and seed pool")
    rows = _reference_rows(path).filter(pl.col("direct") | pl.col("incumbent")).cast({"qid": pl.Int64})
    rows = rows.join(truths.select(BAG), on=BAG, how="semi")
    labeled = _label(rows, truths)
    flags = labeled.group_by(BAG).agg(
        direct=pl.col("is_true").filter(pl.col("direct")).any(),
        incumbent=pl.col("is_true").any(),
    )
    return flags, {"path": str(path.resolve()), "receipt": receipt.file_digest(seal),
                   "drawings": meta["config"]["outputs"]["rows.parquet"],
                   "support": {"direct": "full signed historical direct slate",
                               "incumbent": "full signed historical direct or incumbent slate"},
                   "union": "support of the historical slate or the arm at its own cutoff; no joint ranking"}


def _endpoint(hit: pl.Series, formula: pl.Series) -> dict:
    rescued = int((hit & ~formula).sum())
    lost = int((~hit & formula).sum())
    return {"hits": int(hit.sum()), "reach": float(hit.mean()) if len(hit) else None,
            "rescues_vs_formula": rescued, "losses_vs_formula": lost, "net_vs_formula": rescued - lost}


def read(inputs: Path, candidates: Path, diagnostics: Path, reference: Path | None = None) -> dict:
    """Read held truth only after the caller seals its proposals and independent diagnostics."""
    values = pl.read_parquet(diagnostics, columns=[*BAG, "pool", *COUNTS])
    pools = set(values["pool"])
    if (not pools or not pools.issubset(POOL) or not values.schema["qid"].is_integer()
            or values.select(BAG).is_duplicated().any() or any(values.null_count().row(0))
            or any(not values.schema[c].is_integer() for c in COUNTS)
            or values.select(pl.any_horizontal(pl.col(*COUNTS) < 0).any()).item()):
        raise ValueError("invalid post-nomination clean-z coverage diagnostics")
    values = values.cast({"qid": pl.Int64}).sort(BAG)
    path = _truth_path(inputs)
    truths = (pl.read_parquet(path, columns=[*BAG, "pool", "formula", "mkey", "smiles"])
              .filter((pl.col("panel") == "clean_z") & pl.col("pool").is_in(sorted(pools)))
              .cast({"qid": pl.Int64}).sort(BAG))
    if (dict(truths.group_by("pool").len().iter_rows()) != {pool: SIZES[pool] for pool in pools}
            or not truths.select(*BAG, "pool").equals(values.select(*BAG, "pool"))
            or truths["formula"].null_count()
            or not truths["mkey"].str.contains(r"^[A-Z]{14}$").fill_null(False).all()):
        raise ValueError("diagnostics must preserve every held query in each selected clean-z pool")
    draws = _drawings(candidates, truths.rename({"mkey": "truth_key"}))
    rank = (draws.filter(pl.col("ik14") == pl.col("truth_key")).group_by(BAG).agg(
        pl.col("rank").filter(pl.col("arm") == arm).min().alias(arm) for arm in ARMS
    ))
    values = values.join(rank, on=BAG, how="left", validate="1:1")
    historical = None
    baselines = ()
    if reference is not None:
        support, historical = _historical_support(reference, inputs, truths)
        baselines = ("direct", "incumbent")
        values = values.join(support, on=BAG, how="left", validate="1:1").with_columns(
            pl.col(*baselines).fill_null(False))

    reports, coverage = [], []
    panels = [(pool, values.filter(pl.col("pool") == pool)) for pool in POOL if pool in pools]
    if len(panels) > 1:
        panels.append(("all", values))
    for pool, population in panels:
        coverage.append({"pool": pool, "queries": len(population),
                         **{name: population.filter(mask).height for name, mask in SCOPES.items() if name != "all"},
                         "with_evidence": {name: int((population[name] > 0).sum()) for name in COUNTS}})
        for scope, select in SCOPES.items():
            subset = population.filter(select)
            reference_hits = {k: int(subset[k].sum()) for k in baselines}
            for arm in ARMS:
                report = {"pool": pool, "scope": scope, "arm": arm, "queries": len(subset),
                          "reference_hits": reference_hits, "reach": {}}
                for cutoff in CUTOFFS:
                    hit = (subset[arm] <= cutoff).fill_null(False)
                    base = (subset["formula"] <= cutoff).fill_null(False)
                    endpoint = _endpoint(hit, base)
                    if arm == "shift":
                        negative = (subset["shuffle"] <= cutoff).fill_null(False)
                        endpoint["vs_shuffle"] = {"rescues": int((hit & ~negative).sum()),
                                                  "losses": int((~hit & negative).sum())}
                    for source in baselines:
                        fixed = subset[source]
                        endpoint[f"with_{source}"] = _endpoint(hit | fixed, base | fixed)
                        endpoint[f"new_beyond_{source}"] = int((hit & ~fixed).sum())
                    report["reach"][str(cutoff)] = endpoint
                reports.append(report)
    return {"inputs": {"truth": receipt.file_digest(path), "candidates": receipt.file_digest(candidates),
                       "diagnostics": receipt.file_digest(diagnostics)},
            "scopes": {"all": "all signed queries in the pool", "covered": "n_annotated_donors > 0",
                       "has_sites": "n_sites > 0 before spectral ranking"}, "reference": historical, "coverage": coverage, "metrics": reports}
