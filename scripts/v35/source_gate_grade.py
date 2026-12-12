"""Independently grade all blind Direct policies. Keep only aggregated readouts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from casmi.eval.replay import require
from casmi.usage import Scope, process
from scripts.v35 import source_gate as gate

ROOT = Path("data/tmp/v35_source_gate_20261211")
KEEP = (
    "v13_C1C2",
    "c3",
    "strict/complete",
    "strict/partial",
    "instrument/timstof",
    "enveda-np-examples/c3",
    "enveda-180/c3",
    "enveda-np-examples/v13_C1C2",
    "enveda-180/v13_C1C2",
)
PAIRS = (
    ("joint", "origin"),
    ("joint", "peak"),
    ("joint", "within"),
    ("joint", "source"),
    ("within", "one"),
    ("within", "origin"),
    ("source", "peak"),
)


def place(prior, issued, d, key, usable):
    """A local reorder can draw only its own eligible source-and-formula destinations."""
    from scripts.v34.slate_judge import Slots

    generated, owner = prior["generated"], prior["owner"]
    cell = np.unique(np.column_stack((prior["formula_id"], generated)), axis=0, return_inverse=True)[
        1
    ].ravel()
    local = Slots.build(d, owner, key, usable, cell)
    all_slots = Slots.build(d, owner, key, usable)
    within = local.apply(issued.values["within"])
    placed = dict(
        origin=all_slots.apply(issued.values["origin"]),
        peak=all_slots.apply(issued.values["peak"]),
        one=local.apply(issued.values["one"]),
        within=within,
        source=all_slots.apply(issued.values["source"]),
        joint=all_slots.apply(within + generated * issued.shifts[owner]),
    )
    for name, x in placed.items():
        np.testing.assert_array_equal(x[~usable], d[~usable])
        if name in ("within", "one"):
            group = np.column_stack((owner, cell))
            np.testing.assert_array_equal(x[np.lexsort((x, *group.T))], d[np.lexsort((d, *group.T))])
    return placed


def _leaders(c, x):
    a = np.maximum.reduceat(np.where(c.generated, x, -np.inf), c.start)
    b = np.maximum.reduceat(np.where(~c.generated, x, -np.inf), c.start)
    return a > b


def evaluate(prior, slots, packets):
    from scripts.v34 import (
        slate_inputs,
        slate_judge_reference,
    )
    from scripts.v34 import (
        slate_judge as judge,
    )
    from scripts.v34 import (
        slate_judge_tapes as tapes,
    )

    meta, d = tapes.projection(tapes.PROJECTION)
    c = slate_judge_reference.reference()
    require(slots == c.slots, "wrong registered slot order")
    archive = tapes.check_projection(c, meta, d)
    for field in ("start", "owner", "generated", "formula_id", *gate.PACKETS):
        np.testing.assert_array_equal(archive[field], prior[field])
    masks, cells, coverage = judge.supports(c, d, tapes.ancestry(tapes.ANCESTRY))
    values, reports, pairs = {}, {}, []
    for base in gate.PACKETS:
        x = c.score if base == "direct" else prior[base]
        control, reports[base] = judge.account(c, x, base, None)
        if base == "direct":
            np.testing.assert_array_equal(control, c.outcomes[base])
        values[base] = control
        old = _leaders(c, x)
        for scope in ("strict", "technical"):
            prefix = f"{base}/{scope}/"
            policies = place(prior, packets[base], x, c.key, masks[scope])
            for name, placed in policies.items():
                rr, report = judge.account(c, placed, base, control)
                leaders = _leaders(c, placed)
                report.update(
                    to_generated=int((leaders & ~old).sum()),
                    to_catalogue=int((~leaders & old).sum()),
                    moved_slots=int((placed != x).sum()),
                    moved_owners=int(np.logical_or.reduceat(placed != x, c.start).sum()),
                )
                if name in ("one", "within"):
                    require(np.array_equal(old, leaders), "within-source policy switched source")
                values[prefix + name] = rr
                reports[prefix + name] = report
                pairs.append((prefix + name, base))
            pairs.extend((prefix + a, prefix + b) for a, b in PAIRS)

    paired = judge.intervals(c.family, {k: cells[k] for k in KEEP}, values, pairs)
    reference = paired["scores"]["exact"]
    np.testing.assert_allclose(reference["direct"], 0.787209, atol=5e-7, rtol=0)
    for arm, delta in (("origin", -0.002020), ("peak", 0.001117)):
        np.testing.assert_allclose(
            reference["direct/strict/" + arm] - reference["direct"], delta, atol=5e-7, rtol=0
        )
    return dict(
        projection=tapes.PROJECTION,
        prior=tapes.PRIOR,
        ancestry=tapes.ANCESTRY,
        slots=slots,
        model=gate.MODEL,
        code={Path(p).name: slate_inputs.sha(p) for p in (gate.__file__, __file__, judge.__file__)},
        condition="Reused Direct development, measured domains, ancestry restricts actions only",
        allow_promotion=False,
        coverage=coverage,
        reports=reports,
        paired=paired,
    )


def main():
    with Scope() as scope:
        prior, slots, packets = gate.issue()
        # Commit to every surface in memory before importing the external judge.
        digest = {
            k: {n: hashlib.sha256(x.tobytes()).hexdigest() for n, x in issue.values.items()}
            for k, issue in packets.items()
        }
        print("issued", slots, digest, flush=True)
        result = evaluate(prior, slots, packets)
        result.update(
            issued=digest,
            blind={k: p.stats for k, p in packets.items()},
            usage=process(),
            scope=scope.report(),
        )
    payload = json.dumps(result, allow_nan=False, indent=2) + "\n"
    ROOT.mkdir(exist_ok=True)
    with (ROOT / "report.json").open("x") as f:
        f.write(payload)
    print(hashlib.sha256(payload.encode()).hexdigest(), result["usage"], result["scope"])


if __name__ == "__main__":
    main()
