"""Exact contributions to observed bit loss and matched-count rival decisions."""

import json

import numpy as np

from casmi import usage
from casmi.eval.replay import require
from casmi.eval.transfer import checked
from scripts.discovery import challenge_live_adaptive_grade as previous
from scripts.discovery import common_e
from scripts.v33.masked_policy import population

PIN = "7f4f96bc7bb77e5d85e464e0740c13358643271194e20c6bc8dcaa4974f841c7"


def decomposition(active, stats, count, dimension):
    """Decompose per-bit Bernoulli loss exactly using only sufficient statistics."""
    z, mu = stats.astype(float).T
    require(np.all((count > 0) & (count < dimension)), "invalid true bit population")
    constant = np.logaddexp(0, mu)
    base = constant - mu * count / dimension
    dispersion = z / dimension - constant
    active = active.astype(float)
    alignment = (active - mu * count) / dimension
    loss = (z - active) / dimension
    require(
        (dispersion >= -1e-6).all()
        and (loss >= 0).all()
        and np.allclose(loss, base + dispersion - alignment, atol=1e-12, rtol=0),
        "inconsistent probability statistics",
    )
    return dict(
        loss=loss,
        constant=base,
        dispersion=dispersion,
        alignment=alignment,
        partition=z / dimension,
        active=active / count,
        inactive=(mu * dimension - active) / (dimension - count),
    )


def matched(owner, keys, truth, count, formula, scores):
    positive = keys == truth[owner]
    ref = np.full(len(truth), -1, int)
    ref[owner[positive]] = np.flatnonzero(positive)
    require((ref >= 0).sum() == positive.sum(), "duplicate answer")
    other = ref[owner]
    pairs = (other >= 0) & ~positive
    same = count == count[other]
    supported = (formula != "") & (formula[other] != "")
    equal = (formula[other] == formula) & supported
    out = {}
    for label, mask in (
        ("all", pairs),
        ("same_formula", pairs & equal),
        ("different_formula", pairs & supported & ~equal),
        ("same_count", pairs & same),
        ("same_both", pairs & equal & same),
    ):
        active = owner[mask]
        require(len(active), "no eligible comparisons")
        n = np.bincount(active)
        use = n > 0
        row = dict(n=int(use.sum()), pairs=len(active), rates={})
        for name, x in scores.items():
            d = x[other[mask]] - x[mask]
            w = (d > 0) + 0.5 * (d == 0)
            row["rates"][name] = float(np.mean(np.bincount(active, weights=w)[use] / n[use]))
        out[label] = row
    return out


def run():
    proof = json.loads(checked(previous.issue.ROOT / "grade.json", PIN).read_bytes())
    require(
        proof["issuer"] == common_e.sha(previous.__file__) and proof["release"] == previous.RELEASE,
        "changed score release",
    )
    prices, stats = previous.release()
    ids, owner, tab, count, prices["v4/posterior_m2"], stats["v4"] = previous.controls()
    owner, count = owner[: common_e.N], count[: common_e.N]
    pop = population(previous.source.base.DATA).sort("uid")
    require(pop["uid"].equals(ids), "changed roster")
    keys, truth = tab["mk"].to_numpy(), pop["truth_key"].to_numpy()
    accepted = keys == truth[owner]
    require(accepted.sum() == 792, "different positive support")
    report = {}
    scores = {}
    for k, s in stats.items():
        v = prices[k + "/posterior_m2"][: len(owner)]
        terms = decomposition(v[accepted], s[owner[accepted]], count[accepted], previous.issue.M2)
        report[k] = {key: float(x.mean()) for key, x in terms.items()}
        require(
            abs(report[k]["loss"] - proof["attribution"]["bce"]["all"][k]) < 1e-12, "changed positive loss"
        )
        scores[k] = v
    for k in ("tower", "adaptive"):
        scores[k + "/native"] = prices[k][: len(owner)]
    comparisons = matched(owner, keys, truth, count, tab["formula"].fill_null("").to_numpy(), scores)
    historical = proof["attribution"]["density"]["equal/all"]
    require(
        comparisons["same_count"]["pairs"] == historical["pairs"]
        and comparisons["same_count"]["rates"]["tower"] == historical["rate"]["tower/posterior_m2"],
        "changed equal-count pairs",
    )
    return report, comparisons


if __name__ == "__main__":
    with usage.Scope() as scope:
        report, comparisons = run()
    print(common_e.sha(__file__), json.dumps(report, allow_nan=False))
    print(json.dumps(comparisons, allow_nan=False))
    print(usage.process(), scope.report())
