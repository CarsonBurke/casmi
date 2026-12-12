"""Audit the physical-key retrieval comparison on resolved canonical ancestors."""

import json
from types import SimpleNamespace

import numpy as np
import polars as pl
from threadpoolctl import threadpool_limits

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import isolation_derivatives_grade as grade
from scripts.discovery.refit_model_data import digest, require, sha

issue, old, C = grade.issue, grade.old, grade.C
PIN = "7e263b21df52bf572e79677edef3c0cb0f045800f3bc503ed29f342772294a1e"
SAMPLE = "debb609fe02d1b78980a4325703fe3337f8cf8414cb2f1801525a5c28a22431d"


def run():
    doc = json.loads(checked(issue.ROOT / "issue.json", grade.PIN).read_bytes())
    previous = json.loads(checked(issue.ROOT / "grade.json", PIN).read_bytes())
    require(
        doc["program"] == digest(issue.__file__)
        and previous["program"] == digest(grade.__file__)
        and not doc["promotion"],
        "changed series",
    )
    issue.public.authenticate()
    denied = issue.public.source.mask(issue.public.source.data.index())
    t, block = issue.dates()
    require(sha(denied) == doc["block"] == block, "different mask")
    blocked = pl.Series(np.char.decode(denied, "ascii")).implode()
    world = issue.public.WORLD
    mapping = pl.scan_parquet(world / "mols-*.parquet").select(key="ik14", metric="key").collect()
    joined = t.join(mapping, on="key", validate="1:1")
    allowed = joined.filter(~C("metric").is_in(blocked) & ~C("key").is_in(blocked))
    unique = allowed.sort("key").unique("metric", keep="first").sort("idx")
    require(len(allowed) == doc["stats"]["matched"], "coverage changed")
    a = issue.io.load(issue.ROOT / "prices.npz", doc["payload"])
    trait = SimpleNamespace(**{k: x[unique["idx"].to_numpy()] for k, x in vars(a).items()})
    path = checked(old.BASE / "reach.parquet", old.TARGET)
    q = pl.scan_parquet(path).filter(C("group") == "target").select("qid", "mono").sort("qid").collect()
    mono = q["mono"].to_numpy()
    picks, n = grade.choose(unique, trait, mono)
    seal = sha(picks)
    print("sealed", seal, n, flush=True)
    sample = (
        pl.scan_parquet(checked(world.parent / "sample.parquet", SAMPLE))
        .filter(C("group") == "target")
        .select("ik14", metric="key")
        .collect()
    )
    y = (
        pl.scan_parquet(path)
        .filter(C("group") == "target")
        .select("qid", "ik14", "truth_key")
        .sort("qid")
        .collect()
        .join(sample, on="ik14", validate="1:1", maintain_order="left")
    )
    require(y.select("qid").equals(q.select("qid")) and len(y) == 3000, "incomplete audit")
    known = C("metric").is_in(unique["metric"].implode())
    clean = y.with_row_index("row").filter(~known & ~C("metric").is_in(blocked) & ~C("ik14").is_in(blocked))
    selected = clean.sort("ik14").unique("metric", keep="first")
    include = np.zeros(len(q), bool)
    include[selected["row"].to_numpy()] = True
    seed = pl.read_parquet(
        checked(old.BASE / "seeds.parquet", old.EDGES), columns=["qid", "ik14", "truth_key"]
    ).join(selected.select("qid", "truth_key", "row"), on=["qid", "truth_key"])
    row = seed["row"].to_numpy()
    hit = picks[row] == seed["ik14"].to_numpy().astype("S14")[:, None, None]
    ok = np.zeros((len(q), len(grade.ARMS), 2), bool)
    for j, b in enumerate((8, 64)):
        np.logical_or.at(ok[:, :, j], row, hit[:, :, :b].any(2))
    result = grade.report(ok, include, np.rint(mono * 1000).astype(np.int64))
    census = dict(
        raw=len(t),
        resolved=len(joined),
        allowed=len(allowed),
        unique=len(unique),
        known=len(y.filter(known)),
        clean=len(clean),
        selected=len(selected),
        short=[int((picks[:, 0, b - 1] == b"").sum()) for b in (8, 64)],
    )
    print(census, {k: v["hits"] for k, v in result["scores"].items()}, flush=True)
    return dict(
        program=digest(__file__), previous=PIN, sample=SAMPLE, picks=seal, census=census, result=result
    )


if __name__ == "__main__":
    with usage.Scope() as scope, threadpool_limits(limits=1):
        issue.io.publish(issue.ROOT / "alias.json", scope, **run())
