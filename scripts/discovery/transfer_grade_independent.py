"""Limit ion comparisons to the families that actually occur in each tested assignment."""

from __future__ import annotations

import json

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import rel_switch_independent, transfer_grade, transfer_issue
from scripts.discovery.refit_model_data import require

GRADE = "f40d9b7ed7d84e425d28b66c90e1589f5dd8adaad714e0bc25be3a703a89f679"
NAMES = ("joint_minus_swap",)


def run():
    g = transfer_grade
    role = "receiver"
    doc = json.loads(g.rel_issue._read(g.ROOT / role / "grade.json", GRADE, 2**21))
    tape = transfer_issue.load(doc["issue"], doc["fit"], role)
    menu = g.rel_issue.load_receiver()
    g.stats.verify_tape(tape, doc["issue"], menu.sha256, menu.valid)
    pairing = g.rel_switch.pairing(menu)
    labels = g.rel_issue_grade.attach(menu)
    require(
        doc["evaluator"] == g.data.digest(g.__file__)
        and doc["menu"] == menu.sha256
        and doc["labels"] == labels.sha256
        and np.array_equal(pairing.source, tape.peer)
        and g.data.sha(pairing.matched) == doc["masks"]["matched"],
        "different judge or assignment",
    )
    family = labels.family
    edges = np.column_stack((family, family[tape.peer]))
    prices = [tape.logits[tape.arms.index(k)] for k in ("joint", "swap_ions")]
    real, other = (g.reader.positions(z, labels.target)[0][:, 0] for z in prices)
    delta = (real - other)[:, None, None]
    bank = menu.bits.bank
    truth = g.reader.rel_bank.sids(bank, g.reader.catalogue_replay.answers(bank))
    both, odds = g.peer_direction(tape, menu.sid, labels.target, truth[tape.peer])
    out = {}
    for name, use in (("peer_changed", pairing.exchanged), ("matched", pairing.matched)):
        ref = doc["cells"][name]["matched"]["joint - swap_ions"]["rr25"]
        require(abs(delta[use].mean() - ref["delta"]) < 1e-12, "changed intervention")
        out[name] = dict(
            linked=g.rel_switch_grade.summarize(family, tape.peer, use, delta, NAMES, ("rr25",))["component"],
            independent=rel_switch_independent.independent(edges, delta, use, NAMES, ("rr25",)),
            direction=rel_switch_independent.independent(
                edges, odds, use & both, NAMES, ("log_odds", "positive")
            ),
        )
    return out


if __name__ == "__main__":
    with usage.Scope() as scope, threadpool_limits(limits=1):
        result = run()
    print(json.dumps(dict(result=result, process=usage.process(), scope=scope.report()), allow_nan=False))
