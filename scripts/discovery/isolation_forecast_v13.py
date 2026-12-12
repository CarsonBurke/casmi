"""Compare fixed independent reporting hypotheses on 41540 exposed head contests."""

import argparse

import numpy as np

from casmi import usage
from scripts.discovery import bio_position_grade as contests
from scripts.discovery import isolation_forecast_grade as rates
from scripts.discovery.refit_model_data import digest

judge = contests.judge
C = rates.C
ARMS = ("mixture", "count", "plant", "residual")


def transfer(name):
    x, block = rates.release(2024)
    d = judge.load(name)
    rows, metadata = contests.offers(name, d, block)
    matched = (
        rows.filter(C("ik14") == C("key"))
        .join(x, on="key", how="inner", validate="m:1")
        .with_columns(residual=C("mixture") - C("count"))
    )
    values = np.full((*d["valid"].shape, len(ARMS)), np.nan)
    values[matched["i"].to_numpy(), matched["j"].to_numpy()] = matched.select(ARMS).to_numpy()
    delta = values - values[:, :1]
    p = judge.Panel(d)
    p.live &= d["member"] & np.isfinite(delta).all(2)
    tied = (d["opposed"] == 0) & (d["strong"] == 0)
    results = {}
    changes = []
    for k, v in zip(ARMS, delta.transpose(2, 0, 1), strict=True):
        stats = {
            label: contests.detail(p, v, p.live & filt)
            for label, filt in dict(
                all=True, tied=tied, matched_source=metadata, close=tied & (p.gap <= 2)
            ).items()
        }
        swap, change = judge.decision(p, v - p.gap)
        results[k] = dict(
            stats=stats,
            swap=swap,
            listed=float(p.w @ (change * ~d["c3"])),
            masked=float(p.w @ (change * d["c3"])),
        )
        changes.append(change)
    bands = judge.intervals(p.w, d["family"], d["c3"], np.column_stack(changes), np.ones(len(p.w), bool))
    for k, band in zip(ARMS, bands, strict=True):
        results[k]["band"] = band
    print(name, len(matched), results["mixture"], flush=True)
    return dict(
        panel=name,
        program=digest(__file__),
        prior=rates.PIN,
        judge=judge.PINS[name],
        archive=digest(contests.__file__),
        results=results,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=judge.PINS)
    args = parser.parse_args()
    with usage.Scope() as scope, judge.threadpool_limits(limits=1):
        result = transfer(args.panel)
        rates.issue.io.publish(rates.ROOT / (args.panel + ".json"), scope, **result)
