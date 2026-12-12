"""Public-only series arrival rates and edit-specific first-appearance counts."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl

from casmi import usage
from scripts.discovery import bio_position as public
from scripts.discovery import isolation_forecast_search as old
from scripts.discovery.refit_model_data import digest, require, sha

ROOT = Path("data/tmp/discovery_isolation_derivatives_20261212")
C, io = old.C, old.rates.issue.io
DELTAS = np.unique([e.mass for e in old.EDITS if e.kind != "detach"])


def dates():
    x, block = old.rates.release(2014)
    events, b = old.rates.issue.read()
    require(block == b, "changed dates")
    earlier = (
        events.filter(C("lotus") & C("year").is_between(1990, 2014))
        .group_by("key")
        .agg(first=C("year").min())
    )
    formulas = (
        x.select("formula")
        .drop_nulls()
        .unique()
        .with_columns(mono=C("formula").map_elements(old.mass, return_dtype=pl.Float64))
    )
    t = x.join(earlier, on="key", validate="1:1")
    require(len(t) == len(x), "inconsistent calendar support")
    return t.join(formulas, on="formula", validate="m:1").filter(C("mono").is_finite()).sort(
        "mono", "key"
    ).with_row_index("idx"), block


def shared(t, cols):
    z = t.select("idx", *cols).unique()
    z = z.filter(pl.len().over(*cols) > 1)
    return z.join(z, on=cols).filter(C("idx") != C("idx_right")).select("idx", other="idx_right")


def relations(t, banned, shards):
    world = public.WORLD
    cutparts = []
    owners = []
    for i in range(shards):
        mol = (
            pl.read_parquet(world / f"mols-{i:03d}.parquet", columns=["id", "ik14", "key", "graph"])
            .rename({"key": "metric", "ik14": "key"})
            .filter(~C("metric").is_in(banned.implode()))
            .join(t.select("key", "idx"), on="key", validate="m:1")
        )
        owners.append(mol)
        part = (
            pl.scan_parquet(world / f"cuts-{i:03d}.parquet")
            .filter((C("n_core") >= 6) & (C("n_core") >= C("n_sub")))
            .select("id", "core", "free", "sub")
            .collect()
            .join(mol.select("id", "idx"), on="id", validate="m:1")
            .drop("id")
        )
        cutparts.append(part)
    cuts = pl.concat(cutparts)
    owner = pl.concat(owners)
    require(owner["idx"].n_unique() == len(owner), "multiple world records per physical key")
    # Different metric keys sharing the same marked core differ in the substituent.
    direct = shared(cuts, ["core"])
    positional = shared(cuts.drop_nulls("free"), ["free", "sub"])
    redox = shared(owner.drop_nulls("graph"), ["graph"])
    edges = pl.concat([direct, positional, redox]).unique()
    x = owner.select("idx", "metric").join(t.select("idx", "first", "mono"), on="idx")
    edges = (
        edges.join(x.select("idx", "metric"), on="idx")
        .join(x.rename({"idx": "other", "metric": "peer"}), on="other")
        .filter(C("metric") != C("peer"))
    )
    # Count an alias group only once via its earliest dated witness.
    edges = edges.sort("idx", "peer", "first", "other").unique(
        ["idx", "peer"], keep="first", maintain_order=True
    )
    stats = dict(
        matched=len(owner),
        cuts=len(cuts),
        direct=len(direct),
        positional=len(positional),
        redox=len(redox),
        edges=len(edges),
        active=edges["idx"].n_unique(),
    )
    return edges.select("idx", "first", "mono"), stats


def score(t, edges):
    size = len(t)
    idx = edges["idx"].to_numpy()
    dates = t["first"].to_numpy().copy()
    arrival = edges["first"].to_numpy()
    np.minimum.at(dates, idx, arrival)
    w = np.exp2((arrival.astype(float) - 2014) / 4)
    opener = np.exp2((dates.astype(float) - 2014) / 4)
    total = (
        np.bincount(idx, weights=w, minlength=size)
        + np.exp2((t["first"].to_numpy().astype(float) - 2014) / 4)
        - opener
    )
    annual = np.exp2(-np.arange(25) / 4.0).cumsum()
    series = np.log1p(np.bincount(idx, minlength=size))
    rate = np.log1p(total) - np.log(4 + annual[2014 - dates])
    delta = edges["mono"].to_numpy() - t["mono"].to_numpy()[idx]
    evidence = np.column_stack(
        [np.bincount(idx, weights=w * (np.abs(delta - d) <= 0.003), minlength=size) for d in DELTAS]
    )
    return dict(series=series, rate=rate, edit=np.log1p(evidence), keys=t["key"].to_numpy().astype("S14"))


def run(profile):
    public.authenticate()
    t, block = dates()
    denied = public.source.mask(public.source.data.index())
    require(sha(denied) == block, "changed authority")
    edges, stats = relations(t, pl.Series(np.char.decode(denied, "ascii")), 4 if profile else 32)
    a = score(t, edges)
    print(stats, usage.process(), flush=True)
    if not profile:
        return dict(
            program=digest(__file__),
            world=public.PIN,
            prior=old.rates.PIN,
            block=block,
            stats=stats,
            payload=io.save(ROOT / "prices.npz", **a),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    ROOT.mkdir(exist_ok=True)
    with usage.Scope() as scope:
        result = run(args.profile)
        if result:
            io.publish(ROOT / "issue.json", scope, **result)
        else:
            print(scope.report())
