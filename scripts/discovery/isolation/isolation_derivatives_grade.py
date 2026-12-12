"""First-report retrieval credited once per future molecule at equal seed budgets."""

import json

import numpy as np
import polars as pl
from threadpoolctl import threadpool_limits

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import isolation_derivatives as issue
from scripts.discovery import round_grade
from scripts.discovery.refit_model_data import digest, require, sha

old, C = issue.old, issue.C
PIN = "fc0c7916dd78a9ab27193282cbb0a0345a5f89d1b9caca8f063f668f9c491f75"
PREVIOUS = "f5ede869cb9977c8ffda32d90c4768c4655f70e91a9b138e70577a1072d1e3dd"
ARMS = (*old.ARMS, "series", "rate", "edit", "main", "hybrid")


def choose(t, a, observed):
    masses = t["mono"].to_numpy()
    keys = t["key"].to_numpy().astype("S14")
    require(np.array_equal(keys, a.keys), "changed purchase slots")
    prices = t.select(old.ARMS).to_numpy()
    out = np.full((len(observed), len(ARMS), 64), b"", dtype="S14")
    offsets = observed[:, None] - issue.DELTAS
    starts = np.searchsorted(masses, offsets - 0.003)
    stops = np.searchsorted(masses, offsets + 0.003, side="right")
    candidates = 0
    for i, (s, e) in enumerate(zip(starts, stops, strict=True)):
        channel = np.repeat(np.arange(len(s)), e - s)
        if not len(channel):
            continue
        take = s[channel] + np.arange(len(channel)) - np.repeat(np.cumsum(e - s) - (e - s), e - s)
        require(len(np.unique(take)) == len(take), "overlapping edits")
        candidates += len(take)
        b = a.edit[take, channel]
        main = a.rate[take] + 0.5 * b
        score = np.column_stack(
            (prices[take], a.series[take], a.rate[take], b, main, 0.5 * (main + prices[take, 1]))
        )
        order = np.lexsort((np.broadcast_to(keys[take], score.T.shape), -score.T))[:, :64]
        out[i, :, : order.shape[1]] = keys[take[order]]
    return out, candidates


def report(ok, mask, family):
    u = ok[mask]
    differences = u.astype(float) - u[:, 1:2].astype(float)
    flat = differences.reshape(len(u), -1)
    _, ci = round_grade.intervals(family[mask], flat[:, :, None])
    bands = ci.reshape(len(ARMS), 2, 2)
    return dict(
        n=len(u),
        groups=len(np.unique(family[mask])),
        scores={
            k: dict(
                hits=u[:, i].sum(0).tolist(),
                gains=(u[:, i] & ~u[:, 1]).sum(0).tolist(),
                losses=(~u[:, i] & u[:, 1]).sum(0).tolist(),
                band=bands[i].tolist(),
            )
            for i, k in enumerate(ARMS)
        },
    )


def grade():
    prior = json.loads(checked(old.rates.ROOT / "search.json", PREVIOUS).read_bytes())
    doc = json.loads(checked(issue.ROOT / "issue.json", PIN).read_bytes())
    t, block = issue.dates()
    require(
        doc["program"] == digest(issue.__file__)
        and doc["prior"] == prior["prior"] == old.rates.PIN
        and doc["block"] == block
        and prior["program"] == digest(old.__file__)
        and not doc["promotion"],
        "changed search release",
    )
    a = issue.io.load(issue.ROOT / "prices.npz", doc["payload"])
    target = checked(old.BASE / "reach.parquet", old.TARGET)
    q = pl.scan_parquet(target).filter(C("group") == "target").select("qid", "mono").sort("qid").collect()
    mono = q["mono"].to_numpy()
    picks, n = choose(t, a, mono)
    require(
        n == 489725 and sha(np.ascontiguousarray(picks[:, : len(old.ARMS)])) == prior["picks"],
        "different historical controls",
    )
    receipt = sha(picks)
    print("sealed", receipt, n, flush=True)
    y = (
        pl.scan_parquet(target)
        .filter(C("group") == "target")
        .select("qid", "ik14", "truth_key")
        .sort("qid")
        .collect()
    )
    require(y.select("qid").equals(q.select("qid")) and y["ik14"].is_unique().all(), "different targets")
    seed = (
        pl.read_parquet(checked(old.BASE / "seeds.parquet", old.EDGES), columns=["qid", "ik14", "truth_key"])
        .join(y.select("qid", "truth_key").with_row_index("row"), on=["qid", "truth_key"])
        .unique(["qid", "ik14"])
    )
    ledger, mask = old.rates.issue.read()
    require(block == mask, "changed censoring")
    confirmed = (
        ledger.group_by("key")
        .agg(good=C("year").is_not_null().all() & (C("year").min() >= 2017))
        .filter(C("good"))
    )
    good = y["ik14"].is_in(confirmed["key"].implode()).to_numpy()
    row = seed["row"].to_numpy()
    hit = picks[row] == seed["ik14"].to_numpy().astype("S14")[:, None, None]
    ok = np.zeros((len(q), len(ARMS), 2), bool)
    for j, b in enumerate((8, 64)):
        np.logical_or.at(ok[:, :, j], row, hit[:, :, :b].any(2))
    results = {}
    for name, pop in dict(all=np.ones(len(q), bool), confirmed=good).items():
        results[name] = report(ok, pop, np.rint(mono * 1000).astype(np.int64))
        counts = results[name]["scores"]
        require(
            all(counts[k]["hits"] == prior["results"][name]["covered"][k] for k in old.ARMS),
            "different rollback",
        )
        print(name, {k: v["hits"] for k, v in counts.items()}, counts["main"], flush=True)
    return dict(program=digest(__file__), issue=PIN, previous=PREVIOUS, ordered=receipt, results=results)


if __name__ == "__main__":
    with usage.Scope() as scope, threadpool_limits(limits=1):
        issue.io.publish(issue.ROOT / "grade.json", scope, **grade())
