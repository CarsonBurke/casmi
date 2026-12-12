"""Open the sealed six-source interventions and count decisions on disjoint FIT families."""

from __future__ import annotations

import json
from statistics import NormalDist
from types import SimpleNamespace

import numpy as np
from scipy.special import expit, logsumexp

from casmi import usage
from scripts.discovery import fit_rare as rare
from scripts.discovery import fit_rare_issue as issue
from scripts.discovery import fit_structure_issue as source
from scripts.discovery import fit_structure_issue_grade as judge
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

PIN = "54d8418146663a7af01ac075ad744a36e1524be3085e48030d561c5d23c75040"


def interval(delta, family, tests):
    """One cluster per molecular family, paired outcomes, Bonferroni over report endpoints."""
    keys, idx = np.unique(family, return_inverse=True)
    count = len(keys)
    require(count >= 2 and len(delta) == len(family), "different families")
    value = float(delta.mean())
    influence = np.bincount(idx.ravel(), delta - value)
    se = np.sqrt(count / (count - 1) * (influence @ influence)) / len(family)
    margin = NormalDist().inv_cdf(1.0 - 0.025 / tests) * se
    return dict(delta=value, simultaneous95=[value - margin, value + margin], se=float(se))


def outcomes(menu, labels, tape, arm):
    n, k = menu.valid.shape
    hit = labels.target < k
    j = rare.ARMS.index(arm)
    changes = tape.shifts[:, j]
    flags = tape.flags
    shifted = tape.prices.astype(np.float64) + changes[tape.folds[:, None] - 1, flags]
    credits = judge.credits(SimpleNamespace(owners=menu.owners, sid=menu.sid, scores=shifted), labels)
    shifted[~menu.valid] = -np.inf
    ix = np.flatnonzero(hit)
    total = logsumexp(shifted, axis=1)
    conditional = np.zeros(n)
    conditional[ix] = total[ix] - shifted[ix, labels.target[ix]]
    odds = tape.misses[j].astype(np.float64)
    null = np.logaddexp(0.0, np.where(hit, odds, -odds))
    valid_prob = expit(-odds)
    require(np.isfinite(null + conditional).all(), "invalid posterior")
    best = shifted.argmax(1)
    leader = flags[np.arange(n), best]
    top_sources = rare.BITS[leader].sum(0)
    prob = np.exp(shifted - total[:, None])
    masses = np.zeros((n, 6))
    for bit in range(6):
        masses[:, bit] = np.sum(prob, axis=1, where=(flags & (1 << bit)) != 0)
    any_flag = np.sum(prob, axis=1, where=flags > 0)
    summary = dict(
        credit=credits.mean(0).tolist(),
        conditional_nll=float(conditional[hit].mean()),
        miss_nll=float(null.mean()),
        predicted_outside=float((1 - valid_prob).mean()),
        total_nll=float((conditional + null).mean()),
        header=top_sources.astype(int).tolist(),
        mass_if_reached=masses[hit].sum(0).tolist(),
        expected_hits=(valid_prob @ masses).tolist(),
        information=(masses[hit] * (1 - masses[hit])).sum(0).tolist(),
        any_expected=float(valid_prob @ any_flag),
        any_first=int((leader > 0).sum()),
    )
    return summary, dict(rr=credits[:, 3], best=best, nll=conditional + null)


def compare(arm, summary, old, new, labels):
    changed = old["best"] != new["best"]
    y = labels.target
    summary.update(
        changed=int(changed.sum()),
        won=int((changed & (new["best"] == y)).sum()),
        lost=int((changed & (old["best"] == y)).sum()),
        large_nll_gains=int(((new["nll"] - old["nll"]) < -5).sum()),
        large_nll_costs=int(((new["nll"] - old["nll"]) > 5).sum()),
    )
    tests = 2 * (len(rare.ARMS) - 1)
    if arm != "original":
        summary["contrasts"] = {k: interval(new[k] - old[k], labels.family, tests) for k in ("rr", "nll")}


def grade():
    tape, doc = issue.load(PIN)
    menu = source.load_fit()
    require(
        menu.sha256 == doc["menu"]
        and data.sha(menu.owners) == doc["owners"]
        and not tape.flags[~menu.valid].any()
        and not tape.shifts[:, 0].any(),
        "different held menu",
    )
    labels = judge.attach(menu)
    require(labels.sha256 == doc["targets"], "different supplied exposure")
    retained = labels.target < menu.sid.shape[1]
    i = np.flatnonzero(retained)
    flags = tape.flags
    positive = rare.BITS[flags[i, labels.target[i]]]
    summary = {}
    baseline = None
    for arm in rare.ARMS:
        record, measured = outcomes(menu, labels, tape, arm)
        if baseline is None:
            baseline = measured
        compare(arm, record, baseline, measured, labels)
        summary[arm] = record
    return dict(
        tape=PIN,
        targets=labels.sha256,
        roles=len(menu.owners),
        families=len(np.unique(labels.family)),
        hits=len(i),
        outside=int((~retained).sum()),
        fields=doc["binding"]["fields"],
        offered=(np.bincount(flags.ravel(), minlength=64) @ rare.BITS).astype(int).tolist(),
        exposed=[int(((flags & (1 << k)) != 0).any(1).sum()) for k in range(6)],
        reached=positive.sum(0).astype(int).tolist(),
        cooccur=(positive.T @ positive).astype(int).tolist(),
        any=int(positive.any(1).sum()),
        summary=summary,
        grader=data.digest(__file__),
        allow_promotion=False,
        allow_evaluation=False,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        result = grade()
    result.update(usage=usage.process(), scope=scope.report())
    path = issue.ROOT / "grade.json"
    with path.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(data.digest(path), result["usage"], result["scope"])
    for k, v in result["summary"].items():
        print(k, v["credit"][3], v["total_nll"], v["changed"], v.get("contrasts"))
