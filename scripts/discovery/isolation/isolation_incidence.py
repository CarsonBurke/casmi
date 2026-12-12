"""Issue independent bibliographic arrival choices, never CASMI model inputs."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl

from casmi import usage
from scripts.discovery import bio_position as public
from scripts.discovery import isolation_forecast_grade as earlier
from scripts.discovery.refit_model_data import digest, require, sha

ROOT = Path("data/tmp/discovery_isolation_incidence_20261212")
C, io = earlier.C, earlier.issue.io
DATES = earlier.issue.dates
CUTS = (2003, 2013, 2017)
FOLDS = 8
GROUPS = ("key", "formula", "metric", "scaffold")
FIELDS = (
    "count",
    "recent",
    "age",
    "wait",
    "span",
    "recency",
    "years",
    "burst",
    "green",
    "plant_share",
    "genera",
    "breadth",
    "narrow",
    "review",
    "peers",
    "early",
    "explicit",
    "journal",
    "acs",
    "elsevier",
    "marine",
    "rarity",
    "focus",
    "cross",
    "green_recent",
    "old_single",
)


def inventory():
    public.authenticate()
    frame, mask = earlier.issue.read()
    denied = public.source.mask(public.source.data.index())
    require(sha(denied) == mask, "different publication withdrawals")
    world = pl.scan_parquet(public.WORLD / "mols-*.parquet").select(key="ik14", metric="key").collect()
    permitted = world.filter(
        ~C("metric").is_in(pl.Series(np.char.decode(denied, "ascii")).implode())
        & C("metric").str.contains("^[A-Z]{14}$")
    )
    path = DATES.frozen.COCONUT
    scaffold = DATES.stream(path, dict(standard_inchi_key="key", murcko_framework="scaffold"), None)
    scaffold = (
        scaffold.with_columns(C("key").str.head(14))
        .drop_nulls()
        .filter(~C("scaffold").str.to_lowercase().is_in(["", "none", "nan", "null", "n/a", "na"]))
        .group_by("key")
        .agg(n=C("scaffold").n_unique(), scaffold=C("scaffold").first())
        .filter(C("n") == 1)
        .drop("n")
    )
    permitted = permitted.join(scaffold, on="key", validate="1:1")
    # No held-year event becomes part of an issuer's forecast.
    dates = frame.filter(C("lotus") & C("year").is_between(1990, 2017))
    return dates, permitted, mask, digest(path)


def risk(events, permitted, cut):
    history = events.filter(C("year") <= cut)
    table = earlier.issue.posterior(history, cut) if cut == 2003 else earlier.release(cut)[0]
    shelf = table.drop_nulls("formula").join(permitted, on="key", validate="1:1").sort("key")
    # Keep the earliest alphabetical physical key per canonical identity.
    shelf = shelf.unique("metric", keep="first", maintain_order=True).with_columns(
        fold=(C("formula").hash(seed=1987) % FOLDS).cast(pl.Int8)
    )
    return shelf.select(*GROUPS, "fold", "count", "plant", "mixture")


def projection(history, shelf, cut):
    require(history["year"].max() <= cut and history["year"].min() >= 1990, "crossed cutoff")
    x = history.drop("formula").join(shelf.select("key", "formula"), on="key", validate="m:1")
    x = x.with_columns(
        width=pl.len().over("doi").cast(pl.Float64),
        peer=pl.len().over("doi", "formula").cast(pl.Float64),
        lag=cut - C("year"),
        times=pl.len().over("key", "year").cast(pl.Float64),
    )
    features = x.group_by("key").agg(
        recent=(C("lag") <= 3).sum().log1p(),
        age=C("lag").max().log1p(),
        wait=C("lag").min().log1p(),
        span=(C("lag").max() - C("lag").min()).log1p(),
        recency=(-C("lag") / 4).exp().mean(),
        years=C("year").n_unique().log1p(),
        burst=C("times").max().log1p(),
        green=C("plant").any().cast(pl.Float64),
        plant_share=C("plant").mean(),
        genera=C("genera")
        .list.explode(keep_nulls=False, empty_as_null=False)
        .drop_nulls()
        .n_unique()
        .log1p(),
        breadth=C("width").log().mean(),
        narrow=(C("width") <= 4).mean(),
        review=(C("width") >= 24).mean(),
        peers=C("peer").log().mean(),
        early=(C("lag") >= 8).mean(),
        explicit=C("refyear").is_not_null().mean(),
        journal=C("rule").n_unique().log1p(),
        acs=C("rule").is_in([1, 2, 3]).mean(),
        elsevier=C("rule").eq(0).mean(),
        marine=C("rule").eq(7).mean(),
        rarity=(1 / C("width")).sum().log1p(),
        focus=(C("peer") == 1).mean(),
        cross=C("plant").n_unique().cast(pl.Float64),
    )
    result = (
        shelf.join(features, on="key", how="left", validate="1:1")
        .with_columns(
            green_recent=C("green") * C("recent"), old_single=(C("count") == 0).cast(pl.Float64) * C("age")
        )
        .sort("formula", "key")
    )
    require(np.isfinite(result.select(FIELDS).to_numpy()).all(), "missing feature")
    return result


def partition(events, train, test, fold):
    held = test.filter(C("fold") == fold)
    previous = events.filter(C("year") <= 2009)
    held_articles = events.join(held.select("key"), on="key", how="semi").select("doi").unique()
    train_articles = previous.join(held_articles, on="doi", how="semi")
    keep = train.join(train_articles.select("key"), on="key", how="anti")
    for col in GROUPS:
        keep = keep.join(held.select(col), on=col, how="anti")
    h = events.filter(C("year") <= 2003).join(keep.select("key"), on="key", how="semi")
    y = previous.filter(C("year").is_between(2006, 2009)).join(
        keep.select("key", "formula"), on=["key", "formula"], how="semi"
    )
    require(
        all(not keep[k].is_in(held[k].implode()).any() for k in GROUPS)
        and not pl.concat([h["doi"], y["doi"]]).is_in(held_articles["doi"].implode()).any(),
        "crossed chemical family or DOI",
    )
    fit = keep.with_columns(pl.len().over("formula").alias("size")).filter(C("size") > 1)
    outcomes = fit.join(y.select("key").unique(), on="key", how="semi")
    stats = dict(
        train=len(keep),
        choices=len(fit),
        recurrences=len(outcomes),
        groups=outcomes["formula"].n_unique(),
        test=len(held),
    )
    return keep, stats


def run(profile):
    events, permitted, block, source = inventory()
    train = risk(events, permitted, 2003)
    reports = {}
    for cut in CUTS[1:]:
        history = events.filter(C("year") <= cut)
        test = risk(history, permitted, cut)
        counts = []
        allowed = []
        for fold in range(1 if profile else FOLDS):
            keep, stats = partition(history, train, test, fold)
            allowed.append(train["key"].is_in(keep["key"].implode()).to_numpy())
            counts.append(stats)
            if profile:
                sample = projection(events.filter(C("year") <= 2003), keep, 2003)
                print("profile", stats, len(sample), usage.process(), flush=True)
                return
        print(cut, len(train), len(test), counts, usage.process(), flush=True)
        path = ROOT / f"{cut}.parquet"
        with path.open("xb") as f:
            projection(history, test, cut).write_parquet(f)
        path.chmod(0o444)
        reports[cut] = dict(
            counts=counts, table=digest(path), mask=io.save(ROOT / f"{cut}.npz", allowed=np.stack(allowed))
        )
    path = ROOT / "past.parquet"
    with path.open("xb") as f:
        train.write_parquet(f)
    path.chmod(0o444)
    return dict(
        program=digest(__file__),
        scaffold=source,
        block=block,
        past=digest(path),
        reports=reports,
        ledger=earlier.issue.EVENTS,
        world=public.PIN,
        temporal=earlier.PIN,
        fields=FIELDS,
        transfer=False,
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
