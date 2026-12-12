"""Intersect previously registered winner changes without combining any score interventions."""

import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.eval.replay import require
from casmi.eval.transfer import checked
from scripts.discovery import c3_margins as prior
from scripts.discovery import c3_survival as old
from scripts.discovery import system_grade, system_reach

PREVIOUS = "efac61a685faed6424d9275d2b5758144517b6b61f229f7510290fe260d7d6c8"
OUT = prior.OUT.with_name("intersections.json")


def intersect(a, b, include):
    """Disjoint counts for two independent changes on a fixed starting group."""
    counts = np.bincount(a[include].astype(int) + 2 * b[include], minlength=4)
    require(len(counts) == 4 and sum(counts) == include.sum(), "non-binary change")
    return dict(zip(("neither", "first_only", "second_only", "both"), map(int, counts), strict=True))


def changes():
    from scripts.v34 import prior_limits_decompose as decompose
    from scripts.v34 import prior_limits_upstream as upstream

    _, data, search, _, parts = upstream.load_search()
    _, uids, ordered = system_grade.read_release(system_reach.POLICY)
    slots = pl.read_parquet(
        checked(old.TMP / "wide_rank_20261211/full_held.parquet", system_reach.UNION),
        columns=["uid", "mk", "retain"],
    ).filter("retain")
    keys = slots["mk"].to_numpy()
    require(
        system_reach.slot_digest(slots) == system_grade.SLOTS
        and decompose.TERMS == "CGHL"
        and np.array_equal(uids[data["owner"]], slots["uid"].to_numpy())
        and np.array_equal(system_grade.order(data["start"], keys, data["direct"]), ordered["direct"]),
        "changed 37677 layout",
    )
    packet = upstream.PACKETS.index("panel")
    all_rows = np.arange(len(uids))
    outcomes = dict(writer=data["direct"] - data["terms"][:, 2])
    for remove in ("C", "H", "L"):
        c, g, h, likelihood = (parts[k] if k != remove else 0.0 for k in decompose.TERMS)
        raw = likelihood + parts["c1"] + (c + g) + h
        outcomes[remove] = search.issue(all_rows, raw=raw)[2][0, packet]
    panel = (
        pl.scan_parquet(checked(old.TMP / "discovery_upstream_loss_20261211/owners.parquet", old.UPSTREAM))
        .filter(pl.col("uid").is_in(pl.Series(uids).implode()))
        .select("uid", "truth_key", "pool", "masked_c3", "rr_ship_raw")
        .sort("uid")
        .collect()
    )
    require(np.array_equal(panel["uid"].to_numpy(), uids), "different control owners")
    contest = prior.Contest.bind(
        data["start"], data["owner"], keys, data["direct"], panel["truth_key"].to_numpy()
    )
    baseline = contest.standings(data["direct"])
    groups = prior.populations(panel, contest, data, baseline)
    return groups, contest.has, baseline, {k: contest.standings(z) for k, z in outcomes.items()}


def run():
    mask = np.ones(5, bool)
    left = np.array([True, False, True, False, True])
    right = np.array([True, False, True, True, False])
    require(
        intersect(left, right, mask) == dict(neither=1, first_only=1, second_only=1, both=2), "intersection"
    )
    require(
        intersect(left, right, ~right) == dict(neither=1, first_only=1, second_only=0, both=0), "membership"
    )
    previous = json.loads(checked(prior.OUT, PREVIOUS).read_bytes())
    require(previous["script"] == receipt.file_digest(Path(prior.__file__)), "changed sign or winner routine")
    groups, has, base, states = changes()
    out = {}
    for label, use in groups.items():
        values = previous["scopes"][label]["removal"]
        for k, state in states.items():
            require(prior.change(base, state, use, has) == values[k], "different original reversal")
        lost = use & has & (base["one"] == 0)
        won = use & base["strict"]
        out[label] = {}
        for a, b in (("C", "H"), ("writer", "L")):
            first, second = states[a], states[b]
            out[label][a + "_" + b] = dict(
                pair=intersect(first["pair"], second["pair"], lost),
                rescue=intersect(first["strict"], second["strict"], lost),
                damage=intersect(~first["strict"], ~second["strict"], won),
            )
    return out


if __name__ == "__main__":
    require(not OUT.exists(), "refuse to replace overlap audit")
    with usage.Scope(whole=True) as scope:
        result = run()
    receipt.write(
        OUT,
        dict(
            previous=PREVIOUS,
            allow_promotion=False,
            script=receipt.file_digest(Path(__file__)),
            groups=result,
            scope=scope.report(),
            process=usage.process(),
        ),
    )
    print(receipt.file_digest(OUT), scope.report(), usage.process())
    print(result["np"]["C_H"], result["members"]["C_H"], result["writer_only"]["writer_L"])
