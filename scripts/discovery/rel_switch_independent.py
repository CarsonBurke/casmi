"""Sensitivity of a fixed exchange to requiring distinct families at *both* endpoints."""

from __future__ import annotations

import json

import numpy as np

from casmi import usage
from scripts.discovery import (
    catalogue_replay,
    isomer_exchange,
    rel_bank,
    rel_issue_grade,
    rel_reader_grade,
    rel_switch,
    rel_switch_grade,
)
from scripts.discovery.refit_model_data import require

GRADE = "176893b34c06d823abde43b18ea6bfb28515b71885687dd82c59a1a329eb081c"


def independent(edges, values, use, names, metrics):
    ids = np.flatnonzero(use)
    chosen = ids[isomer_exchange.independent(edges[ids])]
    unique = np.unique(edges[chosen])
    require(
        len(unique) == 2 * len(chosen) - np.count_nonzero(edges[chosen, 0] == edges[chosen, 1]),
        "a family participates twice",
    )
    result = rel_switch_grade.estimate(edges[chosen, 0], values[chosen], names, metrics)
    return dict(
        n=len(chosen),
        families=len(unique),
        contrasts={
            name: {m: [v["delta"], *v["simultaneous95"]] for m, v in group.items()}
            for name, group in result["contrasts"].items()
        },
    )


def run():
    doc = json.loads(rel_switch.rel_issue._read(rel_switch.ROOT / "grade" / "grade.json", GRADE, 2**20))
    menu, assign, base, tape = rel_switch.load(rel_switch_grade.PIN)
    labels = rel_issue_grade.attach(menu)
    require(
        doc["labels"] == labels.sha256 and doc["scores"] == tape.sha256 and doc["menu"] == menu.sha256,
        "wrong primary experiment",
    )
    z = {}
    for t in (base, tape):
        z.update(zip(t.arms, t.logits, strict=True))
    rank = np.stack(
        [rel_reader_grade.positions(z[name], labels.target)[0][:, :1] for name in rel_switch_grade.ARMS], 1
    )
    edges = np.stack((labels.family, labels.family[assign.source]), 1)
    delta = rel_switch_grade.effects(rank)
    truth = rel_bank.sids(menu.bits.bank, catalogue_replay.answers(menu.bits.bank))
    pair, margin = rel_switch_grade.paired_margin(menu.sid, labels.target, assign.source, truth, z)
    out = {}
    for name, mask in (("all", assign.exchanged), ("matched", assign.matched)):
        out[name] = independent(edges, delta, mask, rel_switch_grade.EFFECTS, ("rr25",))
        out[name + "_margin"] = independent(
            edges[pair], margin, mask[pair], rel_switch_grade.EFFECTS[:3], ("log_odds", "positive")
        )
    return out


if __name__ == "__main__":
    with usage.Scope() as scope:
        result = run()
    print(json.dumps(dict(result=result, process=usage.process(), scope=scope.report()), allow_nan=False))
