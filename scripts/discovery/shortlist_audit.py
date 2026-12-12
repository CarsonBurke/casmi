"""Verify the saved shortlist replay, then isolate the best possible subset of scored tails."""

from __future__ import annotations

import json

import numpy as np
import polars as pl

from casmi.eval.replay import require
from casmi.metric import grouped_rr
from casmi.usage import process
from scripts.discovery import shortlist as sl


def margins(data, rec):
    """Score gap to the strongest retained rival, with exact rank and logit-gap terms.

    Unscored entrants get optimistic bounds. A larger residual than the one
    reported can therefore be required to overtake the leading candidate.
    """
    starts, values = data.menu.start, rec["score"]
    leaders = starts + np.array([np.argmax(scores) for scores in np.split(values, starts[1:])])
    q = data.d.owner[~data.d.retain]
    fixed = data.menu.x["direct"][leaders, :2]
    change = data.d.x[~data.d.retain, :2] - fixed[q]
    penalties = (change * rec["weights"][q, :2]).sum(1)
    actual = rec["extension"]
    upper = np.where(rec["active"], actual, rec["upper"])
    fallback = np.isfinite(data.menu.fallback[leaders[q]])
    return values[leaders[q]] - upper, penalties, fallback


def run():
    data = sl.inputs()
    panel, masks = sl.roster(sl.choice.base.DATA)
    subset = masks["v13_C1C2"] | masks["c3"]
    frame, qids = sl._design(sl.choice.base.DATA, panel, masks)
    require(data.ids.equals(panel.filter(pl.Series(subset))["uid"]), "roster mismatch")
    records = dict(
        panel=sl.screen(data, "panel", data.folds),
        libraries=sl.screen(data, "libraries", frame[qids]["library"].to_numpy()),
    )
    coverage = sl.issued(data, records)
    gaps = {key: margins(data, rec) for key, rec in records.items()}
    old = json.loads((sl.ROOT / "shortlist_20261211/report.json").read_bytes())
    require(coverage["rows"] == old["coverage"]["rows"] and not coverage["new"], "cache coverage drift")

    d = data.d
    truth = data.keys == panel["truth_key"].to_numpy()[subset][d.owner]
    member = masks["v13_C1C2"][subset]
    weight = np.where(member, 0.85 / member.sum(), 0.15 / (~member).sum())
    tail = truth[~d.retain]
    for key, rec in records.items():
        rr, policies, _ = sl.grade(data, rec, truth, weight)
        require(policies == old["policies"][key], "published contrast drift")
        score = np.full(len(truth), np.nan)
        score[d.retain] = rec["score"]
        score[~d.retain] = np.where(tail & rec["active"], rec["extension"], np.nan)
        ideal = np.nan_to_num(grouped_rr(d.start, truth, score))
        require((ideal >= rr["full"]).all() and (ideal <= rr["oracle"]).all(), "oracle violated")
        gap, change, fallback = gaps[key]
        viable = tail & ~fallback
        print(
            key,
            dict(
                upper_gain=float(weight @ (ideal - rr["baseline"])),
                winners=int((ideal > rr["baseline"]).sum()),
                fallback=int((tail & fallback).sum()),
                measured=int((viable & rec["active"]).sum()),
                median_gap_lower=float(np.median(gap[viable])),
                median_rank_penalty=float(np.median(-change[viable])),
                behind_without_penalty=int(np.sum((gap + change > 0) & viable)),
            ),
        )
    print(process())


if __name__ == "__main__":
    run()
