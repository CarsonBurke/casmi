"""Conditional loss floor for one global head preserving every 37958 perfect first."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import receipt, usage
from casmi.eval.transfer import checked
from scripts.discovery import rank_capacity as cap
from scripts.discovery import rank_capacity_extension as ext
from scripts.discovery import rank_capacity_read as read
from scripts.discovery import rank_capacity_witness as witness
from scripts.discovery.rank_capacity import require

PRIOR = "1ab962b3dd2962a6beeb46e3c22c9d3da745f03aa1e7c97056bbc90434c32330"
OUT = read.ROOT / "joint.json"


def joint(p, designs, q, deadline):
    """Condition on the union of strict firsts across all test libraries.

    Every exact primal from the base model is also a witness with a zero
    product coefficient. Conversely, every failure forced in the larger
    class is forced in the smaller one. Never add counts across models.
    """
    first = p["rr"] == 1
    locked = np.flatnonzero(first[q])
    gap = p["held"][designs[0].truth] - p["held"][designs[0].other]
    initial = ext.hardest(q, locked, gap)
    shape = (2, len(first))
    feasible = np.zeros(shape, bool)
    paid = np.zeros(shape, bool)
    failures = np.zeros(shape, int)
    goals = np.unique(q[~first[q]])
    pending = [(j, i, np.flatnonzero(q == i)) for i in goals for j in range(2)]
    calls = []
    for _ in range(5):
        followup = []
        used = 0
        for j, i, edges in pending:
            if time.process_time() >= deadline:
                break
            if feasible[j, i]:
                continue
            test = ext.check(designs[j], locked, initial, edges)
            used += 1
            if test.proof is not None:
                keep = ~np.isin(edges, test.proof)
                require(not keep.all(), "unexpected contradiction within protected set")
                failures[j, i] += 1
                if keep.any():
                    followup.append((j, i, edges[keep]))
            elif failures[j, i] == 0 and test.status == "feasible":
                feasible[j:, i] = True
                paid[j:, i] = test.paid
        calls.append(used)
        pending = followup
        if not pending:
            break
    failures[0] = np.maximum(failures[0], failures[1])
    require(not (feasible & (failures > 0)).any(), "incompatible certificates")
    cohorts = {
        name: ext.cohort(p, goals[mask[goals]], feasible, paid, failures)
        for name, mask in {
            "all": p["active"],
            "member": p["member"],
            "masked": ~p["member"],
            "writer": p["writer"],
        }.items()
    }
    return dict(calls=calls, cohorts=cohorts)


def run():
    parent = json.loads(checked(read.ROOT / "report.json", ext.PARENT).read_bytes())
    prior = json.loads(checked(ext.OUT, PRIOR).read_bytes())
    checked(Path(ext.__file__), prior["source"]["sha256"])
    for module in (read, cap, witness):
        path = Path(module.__file__)
        checked(path, parent["source"][path.name]["sha256"])
    require(all(item["paid"] for item in prior["preserve_first"]["joint"]), "no protected witness")
    p = read.panel()
    require(p["design"] == parent["design"] and p["point"] == parent["held"], "changed primary")
    owner, truth = p["owner"], p["truth"]
    y = np.maximum.reduceat(np.where(truth, np.arange(len(truth)), -1), p["start"])
    rivals = np.flatnonzero(~truth & (y[owner] >= 0) & ~np.isfinite(p["fallback"]))
    q = owner[rivals]
    x = p["x"]
    designs = [cap.Differences(z, y[q], rivals) for z in (x, ext.augmented(x))]
    return joint(p, designs, q, deadline=89)


def main():
    require(not OUT.exists(), "existing joint protection report")
    with usage.Scope() as scope, threadpool_limits(limits=1):
        report = run()
    report.update(
        schema="casmi.discovery.rank-capacity-joint.v1",
        allow_promotion=False,
        parent=PRIOR,
        source=receipt.file_digest(Path(__file__)),
        usage=usage.process(),
        scope=scope.report(),
    )
    with OUT.open("x") as f:
        json.dump(report, f, sort_keys=True, allow_nan=False)
    print(receipt.file_digest(OUT), report["usage"], report["cohorts"]["all"])


if __name__ == "__main__":
    main()
