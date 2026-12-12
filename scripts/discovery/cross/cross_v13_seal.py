"""Close the full admission tape, checking every owner and every producer link. No grades."""

import argparse
import json

import numpy as np
import polars as pl

from casmi import usage

from ..v13.v13_domain_data import check, publish, sha
from .cross_v13_pool import ROOT, SOURCE, STARTS, tables

KEYS = ["qid", "ik14"]


def validate(rows, expected):
    assert not rows.select(KEYS).is_duplicated().any()
    assert (
        rows.select("qid", "molecule_id").unique().sort("qid").equals(expected.select("qid", "molecule_id"))
    )
    assert all(
        rows[c].null_count() == 0
        for c in (
            "smiles",
            "ik14",
            "member",
            "written",
            "score",
            "in_pubchem",
            "in_coconut",
            "in_lotus",
            "in_library",
        )
    )
    assert rows["score"].is_finite().all() and not rows["written"].any()
    assert rows["member"].equals(rows.select(pl.any_horizontal("in_pubchem", "in_coconut", "in_lotus"))[:, 0])
    assert rows.equals(rows.sort("qid", "slot"))
    check_counts = (
        rows.group_by("qid")
        .agg(
            n=pl.len(),
            slots=pl.col("slot").n_unique(),
            max=pl.col("slot").max(),
            score_ordered=pl.col("score").diff().drop_nulls().le(0).all(),
        )
        .sort("qid")
    )
    assert check_counts["n"].equals(expected["n"])
    assert check_counts["slots"].equals(check_counts["n"]) and (check_counts["max"] + 1).equals(
        check_counts["n"]
    )
    assert check_counts["score_ordered"].all()


def stats(x):
    by = x.group_by("qid", maintain_order=True).agg(
        n=pl.len(),
        members=pl.col("member").sum(),
        refs=pl.col("in_library").sum(),
        first_member=pl.col("member").first(),
        first_library=pl.col("in_library").first(),
    )
    return dict(
        rows=len(x),
        owners=len(by),
        abstentions=738 - len(by),
        short=int((by["n"] < 500).sum()),
        members=int(by["members"].sum()),
        empty=int((by["members"] == 0).sum()),
        refs=int(by["refs"].sum()),
        first_member=int(by["first_member"].sum()),
        first_library=int(by["first_library"].sum()),
    )


def impact(base, other):
    key = KEYS + ["smiles", "formula"]
    both = base.filter(pl.col("member")).join(
        other.filter(pl.col("member")).select(key), on=key, how="semi", nulls_equal=True
    )

    def first(x):
        return x.filter(pl.col("slot") == 0)

    def counts(x):
        return x.group_by("qid").len().sort("qid")

    q = counts(base).select("qid")

    def aligned(y):
        return (
            q.join(counts(y), how="left", on="qid", maintain_order="left")["len"]
            .fill_null(0)
            .to_numpy()
            .astype(float)
        )

    common = aligned(both)
    available = aligned(base.filter(pl.col("member")))
    same = aligned(first(base).join(first(other).select(key), on=key, how="semi", nulls_equal=True))
    changed = 1 - same
    rng = np.random.default_rng(42156)
    draws = []
    for _ in range(32):
        ix = rng.integers(0, len(q), size=(256, len(q)))
        draws.append(np.stack((changed[ix].mean(1), common[ix].sum(1) / available[ix].sum(1)), axis=1))
    intervals = np.quantile(np.concatenate(draws), [0.025, 0.975], axis=0).T.tolist()
    return dict(
        first_changed=int(changed.sum()),
        first_fraction=changed.mean(),
        first_ci=intervals[0],
        shared_members=int(common.sum()),
        share=common.sum() / available.sum(),
        share_ci=intervals[1],
    )


def seal(root, comparison=None):
    q, _ = tables()
    references = sha(root / "masked-references.json") if comparison else None
    parts = []
    counts = []
    receipts = {}
    costs = {}
    for start in STARTS:
        ticket = root / f"rank-grown-{start:03d}.json"
        meta = json.loads(ticket.read_text())
        receipts[ticket.name] = sha(ticket)
        for parent in [
            ticket,
            *[check(root / f, pin) for f, pin in meta["parents"].items()],
            root / f"rank-pool-{start:03d}.json",
        ]:
            doc = json.loads(parent.read_text())
            if references and parent.name.startswith(("pool-", "new-", "library-")):
                assert doc["references"] == references
            if "scope" in doc:
                c = doc["scope"]
                costs[c["cgroup"]] = max(
                    costs.get(c["cgroup"], (0, 0, 0, 0)),
                    (c["cpu_s"], doc["process"]["peak_rss_gb"], c["anon_peak_gb"], doc.get("peak", 0)),
                )
            if parent.name.startswith("rank-pool-"):
                for file, pin in doc["parents"].items():
                    assert meta["parents"][file] == pin
            if parent.name.startswith("grown-"):
                check(parent.with_suffix(".parquet"), doc["pool"])
                check(root / f"rank-pool-{start:03d}.json", doc["rank"])
            if parent.name.startswith("new-"):
                check(root / f"grown-{start:03d}.json", doc["grown"])
        rows = pl.read_parquet(check(ticket.with_suffix(".parquet"), meta["prices"]))
        assert len(rows) == meta["rows"]
        parts.append(rows)
        counts.append(
            pl.scan_parquet(root / f"grown-{start:03d}.parquet")
            .group_by("qid")
            .len()
            .select("qid", n=pl.col("len").clip(upper_bound=500))
            .collect()
        )
    x = pl.concat(parts)
    expected = q.select("qid", "molecule_id").join(
        pl.concat(counts), on="qid", how="left", validate="1:1", maintain_order="left"
    )
    validate(x, expected)
    report = stats(x)
    if comparison:
        companion = json.loads(check(ROOT / "seal.json", comparison).read_text())
        report["comparison"] = comparison
        report["references"] = references
        report["delta"] = impact(pl.read_parquet(check(ROOT / "slots.parquet", companion["slots"])), x)
    out = root / "slots.parquet"
    x.write_parquet(out)
    print(report, sha(out), flush=True)
    return dict(report, source=SOURCE, slots=sha(out), receipts=receipts, code=sha(__file__), costs=costs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--comparison")
    args = parser.parse_args()
    root = ROOT / "masked" if args.comparison else ROOT
    with usage.Scope() as scope:
        info = seal(root, args.comparison)
    publish(root / "seal.json", scope, **info)
