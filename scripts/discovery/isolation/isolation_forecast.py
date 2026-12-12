"""Update and seal report rates from the past, one natural product at a time."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import isolation_dating as dates
from scripts.discovery.refit_model_data import digest, require

ROOT = Path("data/tmp/discovery_isolation_forecast_20261212")
EVENTS = "fb16752fd7a03a0e97b464829035a40cb2613b50cdf8e60f813b4f5f29939b87"
CUTS = (2009, 2013, 2014, 2017, 2024)
ARMS = ("count", "plant", "mixture", "slow", "fast", "diverse")
io = dates.io
C = pl.col


def read():
    proof = json.loads(checked(dates.ROOT / "issue.json", EVENTS).read_bytes())
    require(proof["program"] == digest(dates.__file__) and not proof["promotion"], "different calendar")
    return pl.read_parquet(checked(dates.ROOT / "events.parquet", proof["payload"])), proof["block"]


def posterior(history, cut):
    require(
        history["year"].min() >= 1990
        and history["year"].max() <= cut
        and history["lotus"].all()
        and history["doi"].null_count() == 0,
        "out of period",
    )
    # One article is one annual opportunity, irrespective of how many structures it reports.
    year = history["year"].to_numpy() - 1990
    annual = history.unique("doi")["year"].to_numpy() - 1990
    extent = np.bincount(annual, minlength=cut - 1989).astype(float)
    effort = extent / extent.mean()
    age = cut - 1990 - np.arange(len(extent))
    data = history
    for name, discount in (("slow", np.ones_like(effort)), ("fast", np.exp2(-age / 4))):
        exposure = (effort * discount)[::-1].cumsum()[::-1]
        data = data.with_columns(pl.Series(name, discount[year]), pl.Series(name + "_time", exposure[year]))
    aggregations = []
    for name in ("slow", "fast"):
        # Later articles in the opening year count without imposing an intra-year order.
        weight = C(name)
        aggregations.append(((1 + weight.sum() - weight.min()) / (4 + C(name + "_time").max())).alias(name))
    x = data.group_by("key").agg(
        *aggregations,
        n=pl.len(),
        green=C("plant").any(),
        genera=C("genera").list.explode(keep_nulls=False, empty_as_null=False).drop_nulls().unique().sort(),
        formula=pl.when(C("formula").drop_nulls().n_unique() == 1).then(C("formula").drop_nulls().first()),
    )
    return (
        x.with_columns(
            mixture=(C("fast") + C("slow")) * 0.5,
            count=C("n").cast(pl.Float64),
            plant=C("n") * pl.when(C("green")).then(2.0).otherwise(1.0),
        )
        .with_columns(diverse=C("mixture") * (1 + C("genera").list.len()).sqrt())
        .with_columns(C(k).log().alias(k) for k in ARMS)
        .sort("key")
    )


def issue(profile):
    events, block = read()
    reports = {}
    for cut in CUTS:
        before = events.filter(C("lotus") & C("year").is_between(1990, cut))
        x = posterior(before, cut)
        stats = dict(
            keys=len(x), formula=x["formula"].count(), events=len(before), works=before["doi"].n_unique()
        )
        print(cut, stats, usage.process(), flush=True)
        if profile:
            return
        path = ROOT / f"{cut}.parquet"
        with path.open("xb") as f:
            x.write_parquet(f)
        path.chmod(0o444)
        reports[cut] = dict(**stats, payload=digest(path))
    return dict(program=digest(__file__), reports=reports, events=EVENTS, block=block, arms=ARMS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    ROOT.mkdir(exist_ok=True)
    with usage.Scope() as scope:
        result = issue(args.profile)
        if result:
            io.publish(ROOT / "issue.json", scope, **result)
        else:
            print(scope.report())
