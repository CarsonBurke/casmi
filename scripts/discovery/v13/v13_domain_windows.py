"""Share production's mass-window database scan across domain settings."""

import argparse
import json
import time

import numpy as np
import polars as pl

from casmi import usage
from casmi.generate import guided

from .v13_domain_data import ROOT, publish, sha
from .v13_domain_grade import read_support


def roster():
    truth, _ = read_support()
    missing = truth.filter(pl.col("first").is_null()).sort("qid")
    assert len(missing) == 154 and missing["masked_c3"].all()
    return missing


def windows(ids):
    masses = (
        pl.scan_parquet(ROOT / "pool.parquet")
        .filter(pl.col("qid").is_in(ids.implode()))
        .group_by("qid")
        .agg(pl.col("query_mass").first())
        .collect()
        .sort("qid")
    )
    assert len(masses) == len(ids)
    edits = pl.DataFrame(
        {
            "edit": np.array(guided.GUIDED_EDITS, np.int64),
            "delta": [round(float(guided.EDITS[i].mass), 6) for i in guided.GUIDED_EDITS],
        }
    )
    deltas = (
        edits.select("delta")
        .unique()
        .sort("delta")
        .with_row_index("window")
        .with_columns(pl.col("window").cast(pl.Int64))
    )
    table = (
        masses.join(deltas, how="cross")
        .with_columns(target=pl.col("query_mass") - pl.col("delta"))
        .select(
            "qid",
            pl.col("window").alias("edit"),
            lo=pl.col("target") * (1 - 10e-6),
            hi=pl.col("target") * (1 + 10e-6),
        )
    )
    return table, edits.join(deltas, on="delta").select("window", "edit")


def acquire(mode):
    ids = roster()["qid"]
    table, edits = windows(ids)
    files = []
    meta = json.loads((guided.ISOMERS / "meta.json").read_text())
    assert meta["database"]["sha256"] == sha(guided.pipeline.DB)
    for a, b in (
        [(0, 10)] if mode == "profile" else [(i, min(i + 48, len(ids))) for i in range(10, len(ids), 48)]
    ):
        t = time.monotonic()
        subset = table.filter(pl.col("qid").is_in(ids[a:b].implode()))
        seeds = guided.window_seeds(subset, 4, indexed=True).sort("qid", "edit")
        path = ROOT / f"windows-{a:03d}.parquet"
        seeds.write_parquet(path)
        print(a, b, len(seeds), time.monotonic() - t, flush=True)
        files.append(dict(start=a, end=b, rows=len(seeds), sha=sha(path)))
    return dict(
        files=files,
        edits=edits.to_dicts(),
        guidance=sha(guided.__file__),
        source=sha(__file__),
        catalogue=meta["database"]["sha256"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["profile", "full"])
    mode = p.parse_args().mode
    with usage.Scope() as scope:
        report = acquire(mode)
    publish(ROOT / f"windows-{mode}.json", scope, **report)
