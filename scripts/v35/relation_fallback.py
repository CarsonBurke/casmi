"""Identify the effect of partial exchanges from a signed aggregate only."""

import hashlib
import json
from pathlib import Path

from casmi.usage import Scope, process

SOURCE = Path("data/tmp/v35_relation_transfer_20261211/report.json")
SHA = "2838b19a6731ebcb7eb579d397ea0383a4753a71480b732201efb9435d09ffd0"
OUTPUT = Path("data/tmp/v35_relation_fallback_20261211/report.json")
CLASSES = ("v13_C1C2", "c3")
COMPLETE = "strict/complete"
PARTIAL = "strict/partial"
TOL = 1e-11


def check(ok, message):
    if not ok:
        raise ValueError(message)


def weighted_bounds(total, weights, upper, lower=(0.0, 0.0)):
    """Allocate an observed RR sum to two classes with bounded contributions."""
    lo = max(lower[0], total - upper[1])
    hi = min(upper[0], total - lower[1])
    check(lo <= hi + TOL, "infeasible class totals")
    return sorted(weights[0] * x + weights[1] * (total - x) for x in (lo, hi))


def _row(paired, scope, treatment, control):
    prefix = scope + "/all/relation_domains/relation_"
    a, b = prefix + treatment, "direct" if control == "direct" else prefix + control
    key = f"{a} - {b}"
    group = paired["by_population"][key]
    counts = paired["counts"]
    scores = paired["scores"]
    old, new = scores["exact"][b], scores["exact"][a]
    gross = paired["gross"][key]
    check(abs(new - old - gross["gross_gain"] + gross["gross_loss"]) < TOL, "gross drift")
    complete = []
    for name in CLASSES:
        cell = COMPLETE + "/" + name
        complete.append(counts[cell]["n"] * (scores[cell][a] - scores[cell][b]))
    check(abs(sum(complete) - counts[COMPLETE]["n"] * group[COMPLETE]["net"]) < TOL, "complete drift")
    return dict(
        before=old,
        after=new,
        delta=new - old,
        complete=complete,
        groups=group,
        gain=gross["gross_gain"],
        loss=gross["gross_loss"],
        oracle=old + gross["gross_gain"],
    )


def strict_split(paired, treatment, control="direct"):
    """Strict actions outside complete and partial owners have identically zero effect."""
    row = _row(paired, "strict", treatment, control)
    counts = paired["counts"]
    n = [counts[k]["n"] for k in CLASSES]
    weights = [0.85 / n[0], 0.15 / n[1]]
    group = row["groups"]
    gains = [n[i] * group[k]["gross_gain"] for i, k in enumerate(CLASSES)]
    losses = [n[i] * group[k]["gross_loss"] for i, k in enumerate(CLASSES)]
    net = row["complete"]
    complete = sum(w * v for w, v in zip(weights, net, strict=True))
    partial = row["delta"] - complete
    reconstructed = sum(weights[i] * (gains[i] - losses[i] - net[i]) for i in range(2))
    check(abs(reconstructed - partial) < TOL, "partial contribution drift")
    # Complete gains less complete losses are known exactly in each class.
    # Neither gross term may exceed the corresponding total in that class.
    complete_gains = weighted_bounds(
        counts[COMPLETE]["n"] * group[COMPLETE]["gross_gain"],
        weights,
        [min(gains[i], losses[i] + net[i]) for i in range(2)],
        [max(0, x) for x in net],
    )
    return dict(
        delta=row["delta"],
        complete=complete,
        partial=partial,
        ineligible=0.0,
        complete_share=complete / row["delta"] if row["delta"] else None,
        complete_gain_bounds=complete_gains,
        partial_gain_bounds=[row["gain"] - x for x in reversed(complete_gains)],
    )


def fallback(paired, treatment):
    """The two fixed orders and the eligible-slot order use the same Direct roster."""
    counts = paired["counts"]
    n = [counts[k]["n"] for k in CLASSES]
    weights = [0.85 / n[0], 0.15 / n[1]]
    strict = _row(paired, "strict", treatment, "direct")
    tech = _row(paired, "technical", treatment, "direct")
    check(strict["complete"] == tech["complete"], "orders differ on complete owners")
    direct = strict["before"]
    split = strict_split(paired, treatment)
    # Technical partial gross changes are unweighted. Each class must have
    # spent at least its complete net improvement or damage on complete owners.
    group = tech["groups"]
    limits = {}
    for item, sign in (("gross_gain", 1), ("gross_loss", -1)):
        capacity = [n[i] * group[k][item] - max(0, sign * tech["complete"][i]) for i, k in enumerate(CLASSES)]
        limits[item] = weighted_bounds(counts[PARTIAL]["n"] * group[PARTIAL][item], weights, capacity)
    low, high = limits["gross_gain"]
    damage_lo, damage_hi = limits["gross_loss"]
    partial = [low - damage_hi, high - damage_lo]
    complete_only = direct + split["complete"]
    restore_ineligible = [complete_only + x for x in partial]
    return dict(
        direct=direct,
        technical=tech["after"],
        strict=strict["after"],
        strict_split=split,
        technical_partial_bounds=partial,
        technical_ineligible_bounds=[tech["after"] - v for v in reversed(restore_ineligible)],
        fallback_ineligible_only_bounds=restore_ineligible,
        restrict_partial_slots_delta_bounds=[strict["after"] - v for v in reversed(restore_ineligible)],
        fallback_ineligible_and_partial=complete_only,
        best_partial_gate_bounds=[complete_only + x for x in split["partial_gain_bounds"]],
        best_strict_gate=strict["oracle"],
        best_technical_gate=tech["oracle"],
        strict_upside=strict["gain"],
        strict_harm=strict["loss"],
        technical_upside=tech["gain"],
        technical_harm=tech["loss"],
    )


def analyze(payload):
    check(hashlib.sha256(payload).hexdigest() == SHA, "unregistered aggregate")
    report = json.loads(payload)
    p = report["paired"]
    counts = p["counts"]
    check(
        report["schema"] == "casmi.v35.relation-transfer.v1"
        and report["allow_promotion"] is False
        and p["joint_contrasts"] == 1360
        and [counts[k]["n"] for k in (*CLASSES, COMPLETE, PARTIAL)] == [607, 238, 247, 132]
        and report["coverage"]["strict"]["no_slots"] == 466,
        "incompatible development panel",
    )
    return dict(
        source=dict(
            path=str(SOURCE),
            sha256=SHA,
            job=37638,
            aggregate_only=True,
            candidate_scores=False,
            owner_outcomes=False,
            raw_masks=False,
            refitted=False,
        ),
        allow_promotion=False,
        scope="Fixed orders per owner, reused 845-owner development mixture. "
        "Gate ceilings require hindsight. Bounds describe missing cross-tabulations. Sampling uncertainty is separate.",
        recycled=fallback(p, "recycled"),
        local=fallback(p, "local"),
        recycled_minus_local=strict_split(p, "recycled", "local"),
    )


if __name__ == "__main__":
    with Scope() as scope:
        result = analyze(SOURCE.read_bytes())
    result.update(usage=process(), resources=scope.report())
    OUTPUT.parent.mkdir(exist_ok=True)
    with OUTPUT.open("x") as out:
        json.dump(result, out, indent=2, allow_nan=False)
    print(OUTPUT, hashlib.sha256(OUTPUT.read_bytes()).hexdigest(), result)
