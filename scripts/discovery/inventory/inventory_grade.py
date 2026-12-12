"""Assess frozen precursor-density contrasts on existing exposed v13 offers."""

import sys

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import inventory_issue as issue
from scripts.discovery.refit_model_data import digest, require

ROOT = issue.ROOT
old = issue.old
replay = old.replay
PAIRS = [(k, "v13") for k in issue.ARMS] + [
    ("conditional", "shuffle"),
    ("conditional", "natural"),
    ("absolute", "static"),
]


def main(name, pin, scope):
    doc = issue.model.read_receipt(ROOT / "issue.json", pin)
    require(
        doc["program"] == digest(issue.__file__)
        and doc["parent"] == issue.SIM
        and doc["control"] == old.PIN
        and tuple(doc["arms"]) == issue.ARMS
        and not doc["promotion"],
        "changed release",
    )
    receipt = doc["issues"][name]
    tape = issue.io.load(ROOT / (name + ".npz"), receipt["payload"])
    control, _ = old.release(name)
    require(
        np.array_equal(tape.active, control.active) and np.array_equal(tape.natural, control.natural),
        "drift in activated slots",
    )
    archived = replay.issue.read(name, old.GENERATION, old.REPLAY)
    slots, z, outcome, family, masks, member = replay.panel(name, archived)
    require(
        issue.raw.binding(slots) == receipt["axis"] and not (tape.active & ~member).any(), "wrong slot order"
    )
    blocked = old.controls(name, tape.active, slots)
    position = replay.source_positions(slots, z, tape.active)
    anchor = position.adjust(np.zeros_like(z), 0)
    base = outcome(z)
    require(np.array_equal(outcome(anchor), base), "price drift")
    values = dict(v13=base)
    movements = {}
    for k in issue.ARMS:
        delta = getattr(tape, k)
        require(np.isfinite(delta).all() and not delta[~tape.active].any(), "invalid adjustment")
        current = position.adjust(delta, 1.0)
        changed = current != anchor
        require(not changed[~tape.active].any(), "moved unavailable key")
        new = values[k] = outcome(current)
        movements[k] = dict(
            slots=int(changed.sum()),
            gains=int((new > base).sum()),
            losses=int((new < base).sum()),
            firsts=int((new == 1).sum()),
        )
    if name == "w1":
        report = replay.system_grade.intervals(family, masks, values, PAIRS)
        cell = "exact"
    else:
        report = dict(scores={}, counts={}, contrasts={f"{a} - {b}": {} for a, b in PAIRS})
        for label, take in masks.items():
            diff = np.column_stack([(values[a] - values[b])[take] for a, b in PAIRS])
            point, band = replay.round_grade.intervals(family[take], diff[:, :, None])
            report["scores"][label] = {k: float(v[take].mean()) for k, v in values.items()}
            report["counts"][label] = dict(n=int(take.sum()), families=len(np.unique(family[take])))
            for i, (a, b) in enumerate(PAIRS):
                report["contrasts"][f"{a} - {b}"][label] = dict(
                    delta=float(diff[:, i].mean()),
                    ci95=point[i, 0].tolist(),
                    simultaneous95=band[i, 0].tolist(),
                )
        cell = "all"
    print(name, report["scores"][cell], report["contrasts"]["conditional - v13"][cell], flush=True)
    payload = issue.io.save(ROOT / (name + "_credits.npz"), **values)
    issue.io.publish(
        ROOT / (name + "_grade.json"),
        scope,
        payload=payload,
        parent=pin,
        program=digest(__file__),
        cell=cell,
        report=report,
        movements=movements,
        blocked=blocked,
    )


if __name__ == "__main__":
    with usage.Scope() as scope, threadpool_limits(limits=1):
        main(sys.argv[1], sys.argv[2], scope)
