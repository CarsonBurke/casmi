"""Aggregate signed reference diagnostics after frozen guided issuance. No outcomes."""

import argparse
import json

import polars as pl

from casmi import usage

from ..v13.v13_domain_data import check, publish, sha
from .cross_v13_masked_search import CUTOFF, MASKED, ROOT, SOURCE, STARTS

KEYS = ["qid", "ik14"]
MASK_PIN = "32e436b4c160045361ab767b7a3d0f691c1760113004ac641384b9e16ba812d4"


def survival():
    parents = {}
    axes = []
    totals = []
    for start in STARTS:
        r = ROOT / f"rank-grown-{start:03d}.parquet"
        stamp = r.with_suffix(".json")
        parents[stamp.name] = sha(stamp)
        doc = json.loads(stamp.read_text())
        panel = pl.read_parquet(check(r, doc["prices"]), columns=[*KEYS, "slot", "member", "in_library"])
        assert len(panel) == doc["rows"]
        measured = []
        for kind in ("pool", "new"):
            path = ROOT / f"library-{kind}-{start:03d}.parquet"
            key = path.with_suffix(".json")
            proof = json.loads(check(key, doc["parents"][key.name]).read_text())
            assert proof["source"] == SOURCE
            data = pl.read_parquet(check(path, proof["features"]), columns=[*KEYS, "lib_sim_max"])
            rows = data.filter(pl.col("lib_sim_max") >= CUTOFF)
            measured.append(rows)
        hits = pl.concat(measured)
        totals.append(hits.select(KEYS))
        out = panel.join(hits, on=KEYS, how="left", validate="1:1")
        assert out.filter(pl.col("lib_sim_max").is_not_null() & ~pl.col("in_library")).is_empty()
        axes.append(out)
    slots = pl.concat(axes)
    original = pl.concat(totals)
    assert slots["qid"].n_unique() == 730 and slots.filter(pl.col("slot") == 0).height == 730
    assert not slots.select("qid", "slot").is_duplicated().any()

    def cells(c):
        exact = c.filter(pl.col("lib_sim_max").is_not_null())
        return dict(
            rows=len(c), owners=c["qid"].n_unique(), direct=len(exact), direct_owners=exact["qid"].n_unique()
        )

    member = slots.filter(pl.col("member"))
    result = dict(
        initial=len(original),
        initial_owners=original["qid"].n_unique(),
        admitted=cells(slots),
        member=cells(member),
        member_leader=cells(member.filter(pl.col("slot") == pl.col("slot").min().over("qid"))),
    )
    for name, subset in (
        ("leader", slots.filter(pl.col("slot") == 0)),
        ("other", slots.filter(pl.col("slot") != 0)),
    ):
        result[name] = cells(subset)
        result[name + "_member"] = cells(subset.filter(pl.col("member")))
        result[name + "_nonmember"] = cells(subset.filter(~pl.col("member")))
    return dict(parents=parents, result=result)


def masked():
    check(MASKED / "masked-references.json", MASK_PIN)
    parents = {}
    costs = {}
    size = 0
    stats = {}
    for kind in ("pool", "new"):
        tallies = []
        for start in STARTS:
            path = MASKED / f"library-{kind}-{start:03d}.parquet"
            receipt = path.with_suffix(".json")
            parents[receipt.name] = sha(receipt)
            proof = json.loads(receipt.read_text())
            source = json.loads((MASKED / f"{kind}-{start:03d}.json").read_text())
            assert source["pool"] == proof["pool"] and source["references"] == proof["references"] == MASK_PIN
            assert proof["source"] == source["source"] == SOURCE
            fields = pl.read_parquet(check(path, proof["features"]), columns=["ana_s1", "lib_sim_max"])
            assert len(fields) == proof["rows"] == source["rows"] == fields["ana_s1"].count()
            assert fields["lib_sim_max"].count() == proof["matching"]
            assert not (fields["ana_s1"] >= CUTOFF).any() and not (fields["lib_sim_max"] >= CUTOFF).any()
            tallies.append({k: proof[k] for k in ("rows", "matching", "library_rows")})
            size += receipt.stat().st_size + path.stat().st_size
            scope = proof["scope"]
            costs[scope["cgroup"]] = dict(
                cpu=scope["cpu_s"], rss=proof["process"]["peak_rss_gb"], anon=scope["anon_peak_gb"]
            )
        stats[kind] = pl.DataFrame(tallies).sum().row(0, named=True)
    return dict(
        parents=parents,
        references=MASK_PIN,
        result=dict(
            size=size,
            jobs=len(costs),
            cpu=sum(x["cpu"] for x in costs.values()),
            rss=max(x["rss"] for x in costs.values()),
            anon=max(x["anon"] for x in costs.values()),
            **stats,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("survival", "masked"))
    mode = parser.parse_args().mode
    with usage.Scope() as scope:
        result = survival() if mode == "survival" else masked()
    print(result["result"])
    publish(
        (ROOT if mode == "survival" else MASKED) / f"library-{mode}.json",
        scope,
        source=SOURCE,
        code=sha(__file__),
        **result,
    )
