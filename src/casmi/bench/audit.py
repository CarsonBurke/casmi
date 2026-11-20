"""Compare pre-score historical C2 strata with the published H1 stage profile."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.bench.build import ASTRA, LISTS
from casmi.metric import mrr

EXPOSURE = ASTRA / "challenge_f0_placement/cross_writer/evaluation/exposure.parquet"
FORWARD = ASTRA / "challenge_native_sim/v2_exposure/queries.parquet"
ARCHIVED = ASTRA / "challenge_c2_510/placement/discriminative/contact/historical_stages.parquet"
REACH = ASTRA / "challenge_f0_placement/policy/fresh_confirmation/stage_loss/historical/per_query.parquet"
NOVELTY = Path("aligned/novelty.parquet")
# Physical stage orders and final issued order, previously published in ABLATIONS.md.
H1 = dict(stage1=.36828, stage2=.38518, fusion=.38554, release=.36967)


def audit(data: Path) -> dict:
    queries = pl.read_parquet(data / LISTS / "queries.parquet").filter(pl.col("cls") == "C2")
    archive = pl.read_parquet(data / ARCHIVED).rename({"rr": "release"})
    archive = archive.with_columns(
        pl.Series(name, [mrr([rank]) for rank in archive[col]])
        for name, col in (("stage1", "s1"), ("stage2", "s2"), ("fusion", "c2"))
    )
    forward = pl.read_parquet(data / FORWARD, columns=[
        "qid", "trained_scans", "trained_views", "registered_trained_links", "sparse_trained_links"
    ])
    fields = ["metric_key", "c2_prior", "c2_synth", "unknown_prior_alias"]
    exposure = pl.read_parquet(data / EXPOSURE, columns=fields)
    writer = pl.read_parquet(data / "aligned/wpack2/molecules.parquet", columns=["key", "train"])
    writer = writer.group_by("key").agg(c2_measured=pl.col("train").any())
    nearest = pl.read_parquet(data / NOVELTY).filter(pl.col("set") == "eval").select(
        pl.col("mol_id").cast(queries.schema["mol_id"]), "train_nn"
    )
    reached = pl.read_parquet(data / REACH, columns=["qid", "base", "guided_pool", "retrieved"])
    q = (
        queries.join(archive, on="qid", validate="1:1").join(reached, on="qid", validate="1:1")
        .join(exposure, left_on="key", right_on="metric_key", validate="m:1")
        .join(writer, on="key", validate="m:1").join(nearest, on="mol_id", validate="1:1")
        .join(forward, on="qid", validate="1:1")
        .with_columns(n_views=pl.col("spectra").list.len())
    )
    if len(q) != len(queries):
        raise ValueError("an archived C2 query lost its audit binding")
    stages = tuple(H1)
    strata = {
        "all": pl.lit(True), "e180": pl.col("pool") == "e180", "pub": pl.col("pool") == "pub",
        "np": pl.col("pool") == "np", "one_scan": pl.col("n_views") == 1,
        "two_or_more_scans": pl.col("n_views") >= 2,
        "nn_lib_le_0.5": pl.col("nn_lib") <= .5, "nn_lib_0.5_to_0.6": pl.col("nn_lib").is_between(.5, .6, closed="right"),
        "train_nn_le_0.5": pl.col("train_nn") <= .5, "train_nn_le_0.6": pl.col("train_nn") <= .6,
        "prior_and_synthetic": pl.col("c2_prior") & pl.col("c2_synth"),
        "prior_only": pl.col("c2_prior") & ~pl.col("c2_synth"),
        "neither_prior_nor_synthetic": ~pl.col("c2_prior") & ~pl.col("c2_synth") & ~pl.col("unknown_prior_alias"),
    }
    cells = {}
    for name, mask in strata.items():
        cell = q.filter(mask)
        ns = len(cell)
        rr = cell.select(stages).to_numpy()
        keep = (cell["s1"] == 1).fill_null(False).to_numpy()
        stage2_delta = rr[:, 1] - rr[:, 0]
        fusion_delta = rr[:, 2] - rr[:, 1]
        deltas = {"stage2_minus_stage1": stage2_delta, "fusion_minus_stage2": fusion_delta}
        cells[name] = {
            "queries": ns,
            "archive_rr": dict(zip(stages, rr.mean(axis=0).tolist(), strict=True)) if ns else None,
            "stage2_preserved_leader": int((cell["s2"].to_numpy()[keep] == 1).sum()),
            "stage1_leaders": int(keep.sum()),
            "guided_pool_truth": int(cell["guided_pool"].sum()),
            "retrieved_truth": int(cell["retrieved"].sum()),
            "mean_views": cell["n_views"].mean(),
            "paired_mde80": {k: float(2.8 * np.std(v, ddof=1) / np.sqrt(ns)) for k, v in deltas.items()}
            if ns > 1 else None,
        }
    return {
        "h1_archived_physical_profile": H1,
        "cells": cells,
        "exposure": {
            "fwd_v2_trained_key": int((q["trained_scans"] > 0).sum()),
            "fwd_v2_trained_view": int((q["trained_views"] > 0).sum()),
            "fwd_v2_registered_trained_copy": int((q["registered_trained_links"] > 0).sum()),
            "fwd_v2_sparse_trained_link": int((q["sparse_trained_links"] > 0).sum()),
            "c2_measured_eligible_key": int(q["c2_measured"].sum()),
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    with usage.Scope(whole=True) as scope:
        result = audit(a.data)
        result["usage"] = scope.report()
        result["process"] = usage.process()
    result["input_receipt"] = receipt.receipt(
        {str(path): a.data / path for path in (EXPOSURE, ARCHIVED, FORWARD, REACH, NOVELTY,
                                               LISTS / "queries.parquet", Path("aligned/wpack2/molecules.parquet"))},
        {"h1_published_stages": H1},
    )
    receipt.write(a.out, result)
    print(json.dumps(result["exposure"], indent=2))
