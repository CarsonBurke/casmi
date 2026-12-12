"""Measure conditional placement and its displacement of correct incumbents on exposed controls."""

import argparse
import json

import numpy as np

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import bio_position_grade as reference
from scripts.discovery import series_placement as issue

io, ROOT, judge = issue.io, issue.ROOT, reference.judge


def grade(name, scores):
    d = judge.load(name)
    z = getattr(scores, name + "_v13")
    valid = getattr(scores, name + "_valid")
    io.require(
        np.array_equal(d["valid"], valid) and np.array_equal(z[valid], d["v13"][valid]), "wrong price axis"
    )
    p = judge.Panel(d)
    total = getattr(scores, name + "_total")
    exact = getattr(scores, name + "_exact")
    live = p.live.copy()
    info = {}
    results = {}
    diffs = []
    for scope, values in (("all", total - total[:, :1]), ("exact", exact)):
        p.live = live & np.isfinite(values)
        info[scope] = {
            k: reference.detail(p, values, p.live & filt)
            for k, filt in (
                ("all", True),
                ("close", p.gap <= 2),
                ("listed", d["member"]),
                ("generated", ~d["member"]),
                ("close_tied", (p.gap <= 2) & (d["strong"] == 0) & (d["opposed"] == 0)),
            )
        }
        for mult in (0.25, 0.5, 1.0):
            for listed in (True, False):
                p.live = live & np.isfinite(values) & (d["member"] if listed else True)
                tag = f"{scope}_{mult}" + ("_listed" if listed else "")
                results[tag], delta = judge.decision(p, mult * values - p.gap)
                diffs.append(delta)
    bands = judge.intervals(p.w, d["family"], d["c3"], np.column_stack(diffs), np.ones(len(p.w), bool))
    for row, band in zip(results.values(), bands, strict=True):
        row["simultaneous"] = band
    print(name, info["all"]["all"], info["exact"]["all"], results["all_0.25"], flush=True)
    return dict(detail=info, comparisons=results)


def run(pin, scope):
    doc = json.loads(checked(ROOT / "placement_score.json", pin).read_bytes())
    io.require(doc["index"] == issue.PIN and doc["program"] == io.digest(issue.__file__), "foreign estimates")
    scores = io.load(ROOT / "placement_score.npz", doc["payload"])
    reports = {k: grade(k, scores) for k in judge.PINS}
    io.publish(
        ROOT / "placement_grade.json",
        scope,
        stage=pin,
        program=io.digest(__file__),
        panels=judge.PINS,
        reports=reports,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("pin")
    with usage.Scope() as scope, judge.threadpool_limits(limits=1):
        run(p.parse_args().pin, scope)
