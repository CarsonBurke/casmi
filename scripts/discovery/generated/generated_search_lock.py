"""Read the frozen compact-only ordered list of generated candidates."""

from __future__ import annotations

import json

import polars as pl

from scripts.discovery import generated_search_run as run
from scripts.discovery.far_proposer_grammar import require, sha

ISSUED = "a53f6ab76f5bc1335ad81845aa6e16dafba50df1cffb0dd9f2f4ce8853ff7ddb"


def lock(folder=run.DEST):
    proof = folder / "issue.json"
    require(sha(proof) == ISSUED, "unregistered compact projection")
    doc = json.loads(proof.read_bytes())
    require(
        doc["assignment"] == run.MASK_SHA
        and doc["controller"] == run.code()
        and doc["custody"] == run.custody.PINS,
        "changed compact selectors",
    )
    path = folder / "offers.parquet"
    require(
        sha(path) == doc["file"] and pl.read_parquet_metadata(path)["assignment"] == run.MASK_SHA,
        "changed offers",
    )
    rows = pl.read_parquet(path)
    plans = run.design.load(run.MASK_SHA)
    roles = run.custody.load()
    require(doc["plans"] == run.bind(plans, roles), "changed owner assignment")
    run.validate(rows, doc["search"], plans, roles)
    return rows, doc
