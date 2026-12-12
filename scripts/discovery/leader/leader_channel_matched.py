"""Estimate channel evidence only from within-library discordant pairs."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, minimize
from scipy.special import expit

from casmi.eval.replay import paired, require
from casmi.eval.transfer import checked
from casmi.metric import grouped_rr
from casmi.receipt import file_digest
from casmi.usage import process
from scripts.discovery import anchor
from scripts.discovery import arbitrate as base
from scripts.discovery import leader_channel as policy
from scripts.discovery import leader_channel_eval as evaluator
from scripts.discovery import leader_channel_language as language
from scripts.discovery.arbitrate_sensitivity import exclusion

PREVIOUS = "b290d923f45863a5996533a83e925eec082e15875b80913068b553266ba7407b"
OUTPUT = base.ROOT / "leader_channel_matched.json"


def pairs(groups, target):
    blocks = []
    for g in np.unique(groups):
        pos = np.flatnonzero((groups == g) & (target == 1))
        neg = np.flatnonzero((groups == g) & (target == 0))
        if len(pos) and len(neg):
            blocks.append((pos, neg, 2.0 / (len(pos) + len(neg))))
    return blocks


def objective(beta, design, blocks, center):
    logits = design @ beta
    grad = np.zeros(len(logits))
    diff = beta - center
    value = 0.5 * (diff @ diff)
    for pos, neg, weight in blocks:
        delta = logits[neg][None, :] - logits[pos][:, None]
        value += weight * np.logaddexp(0.0, delta).sum()
        prob = expit(delta)
        grad[pos] -= weight * prob.sum(axis=1)
        grad[neg] += weight * prob.sum(axis=0)
    return value, design.T @ grad + diff


def anchored(names, beta, design):
    """Restore the probability level on the training fold without a domain lookup at serving."""
    z = design @ beta
    expected = expit(design[:, 0]).sum()
    radius = 1 + np.max(np.abs(z - design[:, 0]))
    bias = brentq(lambda b: expit(z + b).sum() - expected, -radius, radius)
    return policy.Allocator(tuple(names), (float(bias), *beta.tolist()))


def fit(names, base_odds, x, blocks):
    design = np.column_stack((base_odds, x))
    center = np.zeros(design.shape[1])
    center[0] = 1.0
    solved = minimize(
        objective,
        center,
        args=(design, blocks, center),
        jac=True,
        method="L-BFGS-B",
        bounds=[(0.0, None)] + [(None, None)] * x.shape[1],
        options={"ftol": 1.0e-11},
    )
    require(solved.success and np.isfinite(solved.x).all(), f"pair fit failed {solved.message}")
    return anchored(names, solved.x, design)


def allocate(plans, inputs, raw, target, domain, training, held):
    train = training & (target >= 0) & np.array([e.mixed for e in plans.evidence])
    mixed = pairs(domain[train], target[train])
    pooled = pairs(np.zeros(int(train.sum())), target[train])
    ids = plans.x.owner
    odds = np.array([policy.head_odds(raw[sl], plans.generated[sl]) for sl in plans.slices])
    fits = {}
    names, x, _ = inputs["leaders"]
    natural = policy.fit(odds[train], x[train], target[train], names)
    fits["leaders"] = natural
    fits["recenter"] = anchored(names, np.array(natural.coef[1:]), np.column_stack((odds[train], x[train])))
    fits["pooled"] = fit(names, odds[train], x[train], pooled)
    for label in ("ranks", "leaders", "lift", "joint", "rotated"):
        names, x, _ = inputs[label]
        fits["matched" if label == "leaders" else label] = fit(names, odds[train], x[train], mixed)
    issued = {"base": raw[held[ids]]}
    for name, model in fits.items():
        key = name if name in inputs else "leaders"
        design = inputs[key][1]
        require(model.names == inputs[key][0], "wrong feature order")
        shift = model.coef[0] + (model.coef[1] - 1) * odds + design @ np.array(model.coef[2:])
        shift[~np.array([e.mixed for e in plans.evidence])] = 0.0
        keep = held[ids]
        issued[name] = issued["base"] + plans.generated[keep] * shift[ids[keep]]
    return issued, dict(
        n_train=int(train.sum()),
        n_pairs=sum(len(i) * len(j) for i, j, _ in mixed),
        support=[[len(i), len(j)] for i, j, _ in mixed],
        weights={k: asdict(model) for k, model in fits.items()},
    )


def crossfit(plans, inputs, truth, target, domain, group, axis, active, recipient, archive):
    fits = {}
    issued = {}
    owner = plans.x.owner
    x = plans.x.x[recipient]
    for label in np.unique(axis[active]):
        row = archive[str(label)]
        train, held = evaluator.partition(group, axis, active, label, row)
        raw = x @ np.asarray(row["weights"][recipient])[: x.shape[1]]
        raw = np.where(np.isfinite(plans.x.fallback), plans.x.fallback, raw)
        results, fits[str(label)] = allocate(plans, inputs, raw, target, domain, train, held)
        for name, values in results.items():
            if name not in issued:
                issued[name] = np.full(len(raw), np.nan)
            issued[name][held[owner]] = values
    support = active[owner]
    require(all(np.isfinite(x[support]).all() for x in issued.values()), "missing matched arm")
    counts = np.diff(np.r_[plans.x.start, len(owner)])[active]
    first = counts.cumsum() - counts
    rr = {
        f"{recipient}_{k}": np.nan_to_num(grouped_rr(first, truth[support], scores[support]), nan=0.0)
        for k, scores in issued.items()
    }
    return rr, fits


def run():
    prior, _ = anchor.controls()
    previous = json.loads(checked(language.OUTPUT, PREVIOUS).read_bytes())
    checked(Path(language.__file__), previous["program"]["sha256"])
    plans = evaluator.construct()
    inputs = language.language(plans)
    inputs["ranks"] = evaluator.designs(plans)["ranks"]
    truth, target, group, axes, cells = evaluator.judge_inputs(plans)
    domains = axes["libraries"]
    results = {}
    contrasts = [
        ("matched", "base"),
        ("matched", "leaders"),
        ("matched", "pooled"),
        ("matched", "recenter"),
        ("recenter", "base"),
        ("pooled", "base"),
        ("ranks", "base"),
        ("lift", "base"),
        ("joint", "base"),
        ("joint", "rotated"),
        ("joint", "matched"),
        ("lift", "matched"),
    ]
    for roster, active in (("refit", ~exclusion(plans.ids, group)), ("full", np.ones(len(group), bool))):
        results[roster] = {}
        for name, axis in axes.items():
            fits, rr = {}, {}
            for recipient in ("global", "direct"):
                scores, fits[recipient] = crossfit(
                    plans,
                    inputs,
                    truth,
                    target,
                    domains,
                    group,
                    axis,
                    active,
                    recipient,
                    prior[roster]["fits"][name],
                )
                rr.update(scores)
            compare = [(f"{r}_{a}", f"{r}_{b}") for r in ("global", "direct") for a, b in contrasts]
            compare.append(("direct_matched", "global_base"))
            result = paired(group[active], {k: m[active] for k, m in cells.items()}, rr, compare, draws=8192)
            for k, grades in result["scores"].items():
                for arm in ("global_base", "direct_base", "direct_leaders", "global_leaders"):
                    require(
                        abs(grades[arm] - previous[roster][name]["scores"][k][arm]) < 1e-12, "control changed"
                    )
            result["by_library"] = {
                d: dict(
                    n=int((domains[active] == d).sum()),
                    scores={k: float(x[domains[active] == d].mean()) for k, x in rr.items()},
                )
                for d in np.unique(domains[active])
            }
            result["fits"] = fits
            results[roster][name] = result
    results.update(
        program=file_digest(Path(__file__)), previous=PREVIOUS, usage=process(), allow_promotion=False
    )
    return results


if __name__ == "__main__":
    result = run()
    with OUTPUT.open("x") as out:
        json.dump(result, out, indent=2, allow_nan=False)
    print(result["refit"]["libraries"]["scores"]["exact"], result["usage"])
