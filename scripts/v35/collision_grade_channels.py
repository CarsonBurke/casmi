"""Fixed-support attribution of order changes inside shared formula groups.

No estimation or use of labels in the permutation. A channel means the current
Direct role of a canonical key, irrespective of where another issuer found it.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.receipt import file_digest
from casmi.usage import Scope, process
from scripts.v34 import slate_judge, slate_judge_reference
from scripts.v34 import slate_judge_tapes as inputs
from scripts.v35 import collision_grade

FIRST = "40ec8ea8608ab79c2b8a04859be8d6f6f7756cc11a0157f652c738247af88d73"
ROOT = collision_grade.ROOT


def permutations(slots, generated, donor):
    """Cross the channel sequence and the queue within each channel.

    A stable sort maps the nth occurrence of a channel in a group to
    the nth candidate in the required queue. Ties retain the Direct order.
    """
    original = slots.index
    new = original[np.lexsort((-donor[original], slots.groups))]
    by_original = np.lexsort((generated[original], slots.groups))
    by_new = np.lexsort((generated[new], slots.groups))
    joint = slots.apply(donor)

    def combine(positions, queue):
        out = slots.incumbent.copy()
        out[queue] = slots.incumbent[original[positions]]
        return out

    seq = combine(by_new, original[by_original])
    within = combine(by_original, new[by_new])
    np.testing.assert_array_equal(combine(by_original, original[by_original]), slots.incumbent)
    np.testing.assert_array_equal(combine(by_new, new[by_new]), joint)
    return dict(sequence=seq, within=within, joint=joint)


def attribution(incumbent, sequence, within, joint):
    """Represent each two-switch average marginal as a paired difference."""
    return {
        "sequence": ((sequence + joint) / 2, (incumbent + within) / 2),
        "within": ((within + joint) / 2, (incumbent + sequence) / 2),
    }


def grade(c, fid, gates, cells, donors, first):
    base = c.outcomes["direct"]
    shared = np.isfinite(donors["v13"])
    outcomes = {"direct": base}
    pairs, changes = [], {}
    strata = {
        k: cells[k] for k in ("v13_C1C2", "c3", "enveda-np-examples/c3", "enveda-180/c3", "strict/complete")
    }
    for scope in ("technical", "strict"):
        slots = slate_judge.Slots.build(c.score, c.owner, c.key, shared & gates[scope], fid)
        for name, values in donors.items():
            prefix = scope + "/" + name + "/"
            orders = permutations(slots, c.generated, values)
            measured = {k: c.grade(v)["rr"] for k, v in orders.items()}
            for k, rr in measured.items():
                outcomes[prefix + k] = rr
                pairs.append((prefix + k, "direct"))
                changes[prefix + k] = {
                    label: dict(
                        wins=int(((rr > base + 1e-12) & mask).sum()),
                        losses=int(((rr < base - 1e-12) & mask).sum()),
                    )
                    for label, mask in strata.items()
                }
            for k, (a, b) in attribution(base, **measured).items():
                plus, minus = prefix + k + "_plus", prefix + k + "_minus"
                outcomes[plus], outcomes[minus] = a, b
                pairs.append((plus, minus))
    report = slate_judge.intervals(c.family, strata, outcomes, pairs)
    for cell, measured in report["scores"].items():
        for k, ref in (("direct", "direct"), ("technical/v13/joint", "shared_formula")):
            np.testing.assert_allclose(measured[k], first["paired"]["scores"][cell][ref], atol=1e-12, rtol=0)
    return dict(changes=changes, paired=report)


def run():
    first = json.loads(checked(ROOT / "report.json", FIRST).read_bytes())
    checked(Path(collision_grade.__file__), first["source"]["sha256"])
    meta, d = inputs.projection(inputs.PROJECTION)
    vectors, pins = inputs.read_all(inputs.registered("domains"), meta["slots"], d)
    require(
        meta["slots"] == first["slots"]
        and first["model"] == pins["model_domains"]
        and first["ancestry"] == inputs.ANCESTRY,
        "changed score parents",
    )
    c = slate_judge_reference.reference()
    inputs.check_projection(c, meta, d)
    gates, cells, _ = slate_judge.supports(c, d, inputs.ancestry(inputs.ANCESTRY))
    historical, *_ = collision_grade.archive(c)
    donors = dict(
        v13=historical, raw=vectors["model_domains/raw"], conditional=vectors["model_domains/conditional"]
    )
    return dict(
        **grade(c, d["formula_id"], gates, cells, donors, first),
        parent=FIRST,
        allow_promotion=False,
        source=file_digest(Path(__file__)),
        note="Order attribution on shared keys by current Direct channel. Each *_plus versus *_minus "
        "contrast averages marginal effects across the two switch orders. Historical issuer is exposed.",
    )


if __name__ == "__main__":
    path = ROOT / "channels.json"
    require(not path.exists(), "already graded")
    with Scope() as scope:
        report = run()
    report.update(usage=process(), resources=scope.report())
    with path.open("x") as f:
        json.dump(report, f, sort_keys=True, allow_nan=False)
    print(path, file_digest(path), report["usage"])
