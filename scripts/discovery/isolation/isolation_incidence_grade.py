"""Paper-only prediction. No trained parameters or candidate prices leave the process."""

import json

import numpy as np
import polars as pl
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import isolation_incidence as data
from scripts.discovery import round_grade
from scripts.discovery.refit_model_data import digest, require, sha

ROOT, C = data.ROOT, data.C
PIN = "b960034eda3d60aa5385ffed0fce552aacc9e56ae1ffe5570a6be72965a6cb13"
ARMS = ("count", "plant", "mixture", "slope", "incidence")


def objective(beta, X, base, y, start, group):
    score = base + X @ beta
    peak = np.maximum.reduceat(score, start)
    w = np.exp(score - peak[group])
    z = np.add.reduceat(w, start)
    n = np.add.reduceat(y, start)
    loss = n @ (np.log(z) + peak) - y @ score + 16 * (beta @ beta)
    gradient = X.T @ (w * (n / z)[group] - y) + 32 * beta
    return loss, gradient


def estimate(past, test, y):
    cols = data.FIELDS
    inputs = past.select(cols).to_numpy().astype(float)
    future = test.select(cols).to_numpy().astype(float)
    a, b = inputs[:, 0].copy(), future[:, 0].copy()
    center = inputs.mean(0)
    scale = np.maximum(inputs.std(0), 0.05)
    x = (inputs - center) / scale
    t = (future - center) / scale
    groups = past["formula"].to_numpy()
    first = np.r_[True, groups[1:] != groups[:-1]]
    start = np.flatnonzero(first)
    group = first.cumsum() - 1
    require(groups[start].size == past["formula"].n_unique() and len(test) > 0, "invalid contest")
    scores = []
    for width in [1, len(cols)]:
        fit = minimize(
            objective, np.zeros(width), args=(x[:, :width], a, y, start, group), jac=True, method="L-BFGS-B"
        )
        require(fit.success and np.isfinite(fit.fun), "unresolved estimator")
        scores.append(b + t[:, :width] @ fit.x)
    return np.stack(scores, axis=1)


def price(cut, doc, past, events):
    report = doc["reports"][str(cut)]
    test = pl.read_parquet(checked(ROOT / f"{cut}.parquet", report["table"]))
    mask = data.io.load(ROOT / f"{cut}.npz", report["mask"]).allowed
    before = events.filter(C("year") <= 2003)
    future = events.filter(C("year") >= 2006)
    prices = np.full((len(test), 2), np.nan)
    for fold, allowed in enumerate(mask):
        take = test["fold"].to_numpy() == fold
        held = test.filter(take)
        train = past.filter(allowed)
        require(all(not train[k].is_in(held[k].implode()).any() for k in data.GROUPS), "incorrect family")
        exposed = events.join(held.select("key"), on="key", how="semi")["doi"]
        training = events.join(train.select("key"), on="key", how="semi")["doi"]
        require(not training.is_in(exposed.implode()).any(), "article crossed")
        f = data.projection(before, train, 2003).filter(pl.len().over("formula") > 1)
        later = future.select("key", "formula").unique().with_columns(affirm=pl.lit(1.0))
        y = (
            f.select("key", "formula")
            .join(later, on=["key", "formula"], how="left", maintain_order="left", validate="1:1")["affirm"]
            .fill_null(0)
            .to_numpy()
        )
        require(int(y.sum()) == report["counts"][fold]["recurrences"], "training population changed")
        prices[take] = estimate(f, held, y)
    require(np.isfinite(prices).all(), "missing predictions")
    return test.select("key", "formula", *ARMS[:3]).with_columns(
        pl.Series("slope", prices[:, 0]), pl.Series("incidence", prices[:, 1])
    )


def assess(x, events, start, end):
    links = (
        events.filter(C("year").is_between(start, end))
        .select("key", "formula", "doi")
        .with_columns(w=1 / pl.len().over("doi"))
    )
    eligible = x.with_row_index("idx").with_columns(size=pl.len().over("formula"))
    rewards = data.earlier.rewards(x, ARMS)
    reached = links.join(eligible, on=["key", "formula"], how="inner", validate="m:1")
    weight = reached["w"].to_numpy()
    means = np.einsum("i,ijk->jk", weight, rewards[reached["idx"].to_numpy()])
    means[:, :2] /= links["w"].sum()
    means[:, 2] /= weight.sum()
    distinct = reached.filter(C("size") > 1).unique("key").sort("key")
    sample = rewards[distinct["idx"].to_numpy()]
    contrast = sample[:, -1:, :] - sample[:, :-1, :]
    group = distinct["formula"].rank("dense").to_numpy()
    _, bands = round_grade.intervals(group, contrast.reshape(len(group), -1, 1))
    bands = bands.reshape(len(ARMS) - 1, 3, 2)
    results = {}
    for k, name in enumerate(ARMS):
        results[name] = dict(conditional=sample[:, k].mean(0).tolist(), all=means[k].tolist())
        if name != "incidence":
            results[name].update(delta=contrast[:, k].mean(0).tolist(), band=bands[k].tolist())
    print(start, len(sample), results["count"], results["incidence"], flush=True)
    return dict(
        n=len(sample), formulas=len(np.unique(group)), events=len(links), reached=len(reached), arms=results
    )


def run():
    doc = json.loads(checked(ROOT / "issue.json", PIN).read_bytes())
    require(
        not doc["promotion"]
        and not doc["transfer"]
        and doc["program"] == digest(data.__file__)
        and tuple(doc["fields"]) == data.FIELDS
        and doc["ledger"] == data.earlier.issue.EVENTS,
        "invalid public contract",
    )
    past = pl.read_parquet(checked(ROOT / "past.parquet", doc["past"]))
    root = data.DATES.ROOT
    source = json.loads(checked(root / "issue.json", doc["ledger"]).read_bytes())
    scan = pl.scan_parquet(checked(root / "events.parquet", source["payload"])).filter(C("lotus"))
    events = scan.filter(C("year").is_between(1990, 2009)).collect()
    costs = {cut: price(cut, doc, past, events) for cut in data.CUTS[1:]}
    seal = {cut: sha(x.hash_rows().to_numpy()) for cut, x in costs.items()}
    print("frozen choices", seal, flush=True)
    later = scan.filter(C("year").is_between(2016, 2024)).collect()
    summary = {cut: assess(costs[cut], later, start, end) for cut, start, end in data.DATES.PERIODS[1:]}
    return dict(
        issue=PIN,
        program=digest(__file__),
        prices=seal,
        metrics=["rr25", "first", "nll"],
        summary=summary,
        transfer=False,
    )


if __name__ == "__main__":
    with usage.Scope() as scope, threadpool_limits(limits=1):
        data.io.publish(ROOT / "grade.json", scope, **run())
