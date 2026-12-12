"""Adjudicate the sealed 23-arm spectral-reference ledger, including all outside positions."""

from __future__ import annotations

import json

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import analog_memory_balance as balance
from scripts.discovery import refit_model_data as data
from scripts.discovery import rel_issue_grade, rel_reader_grade, round_grade
from scripts.discovery.refit_model_data import require

PIN = "07787a89601cb683bb2277ac372bba40492dac0c539cff488dce6653624acf77"
TARGET = balance.ROOT.parent / "balance-grade.json"
ARMS = balance.ARMS
PAIRS = (
    *((k, "structure") for k in ARMS[1:]),
    ("vote", "displaced"),
    ("vote", "nearest"),
    ("localized", "shared_peak"),
    ("rooted", "inventory"),
    ("root_fraction", "rooted"),
    ("localized", "root_fraction"),
    ("ratio_vote", "ratio_displaced"),
    ("ratio_rooted", "ratio_inventory"),
    ("ratio_localized", "ratio_shared_peak"),
    ("ratio_paired", "ratio_vote"),
)
METRICS = ("rr25", "first", "paid")


def splits(pack, target):
    v = pack.features
    live = target < pack.menu.sid.shape[1]
    i = np.arange(len(target))
    slot = np.where(live, target, 0)
    unique = v["unique_five"] > 0
    dual = v["two_sided"] > 0
    exact = v["nearest"] >= 1 - 1e-7
    leader = v["nearest"].max(1)
    return dict(
        all=np.ones(len(target), bool),
        retained=live,
        outside=~live,
        has_unique=unique.any(1),
        unique_truth=live & unique[i, slot],
        has_two_sided=dual.any(1),
        two_sided_truth=live & dual[i, slot],
        any_bits_equal=exact.any(1),
        target_bits_equal=live & exact[i, slot],
        no_bits_equal=~exact.any(1),
        nearest_below_030=leader < 0.30,
        nearest_030_to_050=(leader >= 0.30) & (leader < 0.50),
        nearest_050_to_075=(leader >= 0.50) & (leader < 0.75),
        nearest_075_to_100=(leader >= 0.75) & (~exact.any(1)),
        first_native=target == 0,
        paid_rival=(target > 0) & (target < 25),
        unpaid_rival=(target >= 25) & live,
    )


def judge():
    pack, arm = balance.load(PIN)
    labels = rel_issue_grade.attach(pack.menu)
    require(
        (labels.target == 128).sum() == 1188
        and (~labels.indexed).sum() == 446
        and len(labels.target) == 18038,
        "different denominator",
    )
    values = np.stack([rel_reader_grade.positions(arm[k], labels.target)[0] for k in ARMS], axis=1)
    cells = {}
    for name, pick in splits(pack, labels.target).items():
        cells[name] = dict(
            n=int(pick.sum()),
            families=len(np.unique(labels.family[pick])),
            measures={a: values[pick, i].mean(0).tolist() for i, a in enumerate(ARMS)} if pick.any() else {},
        )
    left, right = np.asarray([(ARMS.index(a), ARMS.index(b)) for a, b in PAIRS]).T
    delta = values[:, left] - values[:, right]
    point, simultaneous = round_grade.intervals(labels.family, delta)
    intervals = {}
    for i, (a, b) in enumerate(PAIRS):
        d = delta[:, i, 0]
        intervals[f"{a} - {b}"] = dict(
            average=delta[:, i].mean(0).tolist(),
            point=point[i].tolist(),
            simultaneous=simultaneous[i].tolist(),
            wins=int((d > 1e-9).sum()),
            losses=int((d < -1e-9).sum()),
        )
    return dict(
        schema="casmi.discovery.analog-receiver.v1",
        ledger=PIN,
        labels=labels.sha256,
        source=data.digest(__file__),
        arms=list(ARMS),
        metrics=list(METRICS),
        cells=cells,
        paired=intervals,
        promotion=False,
    )


if __name__ == "__main__":
    with usage.Scope() as scope, threadpool_limits(limits=1):
        summary = judge()
        with TARGET.open("x") as out:
            json.dump(summary, out, indent=2, allow_nan=False)
            out.write("\n")
        print("Grade", data.digest(TARGET))
        for k, v in summary["cells"]["all"]["measures"].items():
            print(k, [round(x, 6) for x in v])
    print(usage.process(), scope.report())
