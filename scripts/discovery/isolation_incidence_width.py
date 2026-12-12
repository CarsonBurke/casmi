"""Isolate mismatched width definitions and journal instability on 42119."""

import json

import numpy as np
import polars as pl
from threadpoolctl import threadpool_limits

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import isolation_incidence_grade as previous
from scripts.discovery.refit_model_data import digest, require, sha

data, C, ROOT = previous.data, previous.C, previous.ROOT
PIN = "d0815512ecfffdc6797510ee682e5ffd45bee60502d6f36af03e9f2bd3c2e7af"
SELF = ("count", "recent", "age", "wait", "span", "recency", "years", "burst", "early", "old_single")
WIDTH = ("breadth", "narrow", "review", "peers", "rarity", "focus")
BIO = ("green", "plant_share", "genera", "cross", "green_recent")
SUBSETS = dict(intrinsic=SELF, biology=(*SELF, *BIO), width=(*SELF, *WIDTH), corrected=data.FIELDS)
ARMS = ("count", "incidence", *SUBSETS)


def corrected(events):
    # Compute width on the complete dated article before any shelf restriction.
    x = events.with_columns(
        width=pl.len().over("doi").cast(pl.Float64), peer=pl.len().over("doi", "formula").cast(pl.Float64)
    )
    return x.group_by("key").agg(
        breadth=C("width").log().mean(),
        narrow=(C("width") <= 4).mean(),
        review=(C("width") >= 24).mean(),
        peers=C("peer").log().mean(),
        rarity=(1 / C("width")).sum().log1p(),
        focus=(C("peer") == 1).mean(),
    )


def update(x, full):
    z = x.drop(WIDTH).join(full, on="key", how="left", validate="1:1", maintain_order="left")
    require(
        z["key"].equals(x["key"]) and np.isfinite(z.select(WIDTH).to_numpy()).all(), "lost previous candidate"
    )
    return z


def masked(x, names):
    return x.with_columns(pl.lit(0.0).alias(k) for k in data.FIELDS if k not in names)


def reprice(cut, doc, original, past, events):
    report = doc["reports"][str(cut)]
    test = pl.read_parquet(checked(ROOT / f"{cut}.parquet", report["table"]))
    require(test["key"].equals(original["key"]), "changed chemistry")
    masks = data.io.load(ROOT / f"{cut}.npz", report["mask"]).allowed
    before = events.filter(C("year") <= 2003)
    complete = corrected(before)
    future = (
        events.filter(C("year").is_between(2006, 2009))
        .select("key", "formula")
        .unique()
        .with_columns(affirm=pl.lit(1.0))
    )
    new = update(test, corrected(events.filter(C("year") <= cut)))
    prices = np.full((len(test), len(SUBSETS)), np.nan)
    widths = []
    for i, allow in enumerate(masks):
        take = test["fold"].to_numpy() == i
        train = data.projection(before, past.filter(allow), 2003).filter(pl.len().over("formula") > 1)
        corrected_train = update(train, complete)
        held = new.filter(take)
        y = (
            train.select("key", "formula")
            .join(future, on=["key", "formula"], how="left", maintain_order="left", validate="1:1")["affirm"]
            .fill_null(0)
            .to_numpy()
        )
        require(int(y.sum()) == report["counts"][i]["recurrences"], "different cohort")
        widths.append([float(x["breadth"].mean()) for x in (train, corrected_train, test.filter(take), held)])
        for j, names in enumerate(SUBSETS.values()):
            prices[take, j] = previous.estimate(masked(corrected_train, names), masked(held, names), y)[:, 1]
    require(np.isfinite(prices).all(), "missing forecast")
    return original.select("key", "formula", "count", "incidence").with_columns(
        pl.Series(k, prices[:, i]) for i, k in enumerate(SUBSETS)
    ), np.mean(widths, axis=0).tolist()


def assess(scores, events, start, end):
    y = events.filter(C("year").is_between(start, end)).select("key", "formula").unique()
    sample = (
        scores.with_row_index("idx")
        .filter(pl.len().over("formula") > 1)
        .join(y, on=["key", "formula"], how="semi")
        .sort("key")
    )
    values = data.earlier.rewards(scores, ARMS)[sample["idx"].to_numpy()]
    effects = np.concatenate((values[:, 1:] - values[:, :1], values[:, -1:] - values[:, 1:2]), axis=1)
    _, band = previous.round_grade.intervals(
        sample["formula"].rank("dense").to_numpy(), effects.reshape(len(sample), -1, 1)
    )
    return dict(
        n=len(sample),
        scores=dict(zip(ARMS, values.mean(0).tolist(), strict=True)),
        contrasts={
            k: dict(delta=v.tolist(), band=b.tolist())
            for k, v, b in zip(
                (*ARMS[1:], "corrected_vs_original"), effects.mean(0), band.reshape(-1, 3, 2), strict=True
            )
        },
    )


def run():
    doc = json.loads(checked(ROOT / "issue.json", previous.PIN).read_bytes())
    saved = json.loads(checked(ROOT / "grade.json", PIN).read_bytes())
    require(
        not doc["transfer"]
        and doc["program"] == digest(data.__file__)
        and saved["program"] == digest(previous.__file__),
        "changed diagnostic",
    )
    past = pl.read_parquet(checked(ROOT / "past.parquet", doc["past"]))
    root = data.DATES.ROOT
    source = json.loads(checked(root / "issue.json", doc["ledger"]).read_bytes())
    scan = pl.scan_parquet(checked(root / "events.parquet", source["payload"])).filter(C("lotus"))
    prices, summary = {}, {}
    for cut in data.CUTS[1:]:
        history = scan.filter(C("year").is_between(1990, cut)).collect()
        original = previous.price(cut, doc, past, history.filter(C("year") <= 2009))
        require(sha(original.hash_rows().to_numpy()) == saved["prices"][str(cut)], "original price drift")
        prices[cut], widths = reprice(cut, doc, original, past, history)
        summary[cut] = dict(prices=sha(prices[cut].hash_rows().to_numpy()), widths=widths)
        print("sealed", cut, summary[cut], flush=True)
    for cut, start, end in data.DATES.PERIODS[1:]:
        outcome = assess(prices[cut], scan.filter(C("year").is_between(start, end)).collect(), start, end)
        require(outcome["n"] == saved["summary"][str(cut)]["n"], "different support")
        summary[cut].update(outcome)
        print(cut, outcome["scores"], flush=True)
    return dict(earlier=PIN, program=digest(__file__), summary=summary, transfer=False)


if __name__ == "__main__":
    with usage.Scope() as scope, threadpool_limits(limits=1):
        data.io.publish(ROOT / "width.json", scope, **run())
