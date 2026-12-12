"""Count exact guided admissions, displacements and opportunity for seed-set union."""

import argparse
import json

import numpy as np
import polars as pl

from casmi import usage

from .v13_domain_data import ROOT, check, publish, sha
from .v13_domain_grade import paired, read_support, samples

ARCHIVE = {
    "profile": "0c18f524b21e65e52785b5883e444d740947720aa6c72c4d80a3e65b385dad70",
    "archive": "62930508dfdd7057b989ba9c1ac647e1b83eaa3f63b846421040c528ac6c2f66",
}
KEYS = ["qid", "edit", "seed_ik14"]


def collect(mid):
    hosts, seed = [], []
    pins = {**ARCHIVE, "full": sha(ROOT / "guided-full.json")}
    if mid:
        pins["mid"] = sha(ROOT / "guided-mid.json")
    for mode, pin in pins.items():
        doc = json.loads(check(ROOT / f"guided-{mode}.json", pin).read_text())
        for rec in doc["results"]:
            name = f"{rec['arm']}-{rec['start']:03d}.parquet"
            owners = pl.read_parquet(check(ROOT / ("guided-" + name), rec["receipt"]))
            seeds = pl.read_parquet(check(ROOT / ("seeds-" + name), rec["keys"]))
            hosts.append(owners.with_columns(arm=pl.lit(rec["arm"])))
            seed.append(seeds.with_columns(arm=pl.lit(rec["arm"])))
    return pl.concat(hosts), pl.concat(seed), pins


def compare(owners, seeds):
    # The original drawing wins every ik14 collision in merge_guided.
    offered = (
        owners.select("arm", "qid", "recovered")
        .explode("recovered")
        .drop_nulls()
        .rename({"recovered": "ik14"})
    )
    keys = ["qid", "ik14"]
    existing = (
        pl.scan_parquet(ROOT / "pool.parquet")
        .select(keys)
        .join(offered.lazy().select(keys), on=keys, how="semi")
        .collect()
    )
    novel = (
        offered.join(existing, on=keys, how="anti")
        .select("arm", "qid")
        .unique()
        .with_columns(issued=pl.lit(True))
    )
    owners = owners.join(novel, on=["arm", "qid"], how="left", validate="1:1").with_columns(
        hit=pl.col("issued").fill_null(False)
    )
    panel, _ = read_support()
    panel = panel.filter(pl.col("masked_c3"))
    result = {"colliding_keys": existing.height}
    for arm in owners["arm"].unique().to_list():
        outcome = owners.filter(pl.col("arm") == arm)
        assert len(outcome) == 154 and outcome["qid"].n_unique() == 154
        panel = panel.join(
            outcome.select("qid", pl.col("hit").alias(arm)), on="qid", how="left", validate="1:1"
        )
        assert panel[arm].is_null().equals(panel["first"].is_not_null())
        panel = panel.with_columns(pl.col(arm).fill_null(True))
        s = seeds.filter(pl.col("arm") == arm)
        assert s.unique(subset=KEYS).height == len(s)
    assert panel["archive"].equals(panel["grown"].is_not_null())
    for baseline, arm in (
        [("archive", "mid"), ("own", "mid")]
        if "mid" in owners["arm"]
        else [("archive", "own"), ("own", "qtof"), ("archive", "qtof")]
    ):
        native = seeds.filter(pl.col("arm") == baseline)
        alt = seeds.filter(pl.col("arm") == arm)
        changed = alt.join(native, on=KEYS, how="anti")
        for (name,), t in panel.group_by("pool"):
            active = t["qid"].implode()
            delta = changed.filter(pl.col("qid").is_in(active))
            b = t[baseline].to_numpy().astype(float)
            a = t[arm].to_numpy().astype(float)
            draws = samples(t["merged_family"].to_numpy())
            result[f"{name}/{baseline}/{arm}"] = dict(
                n=len(t),
                first=t["first"].count(),
                native=int(b.sum()),
                arm=int(a.sum()),
                union=int(np.maximum(b, a).sum()),
                delta=paired(b, a, draws),
                union_delta=paired(b, np.maximum(b, a), draws),
                new_seeds=len(delta),
                seed_owners=delta["qid"].n_unique(),
                admitted=native.filter(pl.col("qid").is_in(active)).height,
            )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mid", action="store_true")
    mid = p.parse_args().mid
    with usage.Scope() as scope:
        owners, seeds, pins = collect(mid)
        result = compare(owners, seeds)
        print(result)
    publish(
        ROOT / ("delta-mid.json" if mid else "delta.json"),
        scope,
        code=sha(__file__),
        inputs=pins,
        summary=result,
    )
