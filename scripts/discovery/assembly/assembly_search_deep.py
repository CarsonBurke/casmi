"""Read-only signed 128-position proposals, matched by source contract and original roster."""

import json
from pathlib import Path

import polars as pl

from scripts.discovery import assembly_search_decode as writer
from scripts.discovery.far_proposer_grammar import require, sha

ISSUED = "9f4c9e64fd7140133d9af635465b1ada57262672949c2f84d3efb30247ec6201"


def lock(folder=writer.OUTPUT):
    proof = folder / "issue.json"
    require(sha(proof) == ISSUED, "unsigned deep proposal")
    doc = json.loads(proof.read_bytes())
    require(
        doc["trace"] == writer.TRACE
        and doc["release"] == writer.RELEASE
        and doc["script"] == sha(Path(writer.__file__)),
        "decoder drift",
    )
    require(doc["views"] == 32 and doc["depth"] == writer.DEPTH, "policy drift")
    fixed, _ = writer.replay()
    offers = {}
    for arm in writer.ARMS:
        path = folder / f"{arm}.parquet"
        require(sha(path) == doc["arms"][arm]["file"], "unknown deep arm")
        frame = offers[arm] = pl.read_parquet(path)
        require(
            frame.columns == ["molecule_id", *writer.FIELDS]
            and frame["molecule_id"].equals(fixed[arm]["molecule_id"]),
            "unknown cohort",
        )
        for k in writer.FIELDS:
            require(
                (frame[k].list.len() == writer.DEPTH).all()
                and frame[k].list.head(writer.LIMIT).equals(fixed[arm][k]),
                "different route prefix",
            )
    return offers
