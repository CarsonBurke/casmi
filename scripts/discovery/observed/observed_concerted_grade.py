"""Compare common-state evidence at identical per-peak marginal likelihoods."""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from casmi import usage
from scripts.discovery import observed_concerted_prices as prices
from scripts.discovery import observed_fragment_lineage_grade as typed
from scripts.discovery import observed_scalar_policy as policy
from scripts.discovery.refit_model_data import digest, require, sha

REFERENCE = {
    "history": "cb7448b2666c1301e2f335709492aec1b789f3bdeb6ee43d5f27be77ee672893",
    "prospective": "e15ec1363861a8792ca6f2b577608b2493fdf8d88eb5ec2f61debb4a0af8cef3",
}


def subsets(menu, target, first, second, signature):
    """Use exact primary, chain and ring bitsets. Distinct peaks count once."""
    masks = typed.subsets(menu, target, first, second)
    active = masks["different_k1"] | masks["same_k1_different_k2"] | masks["both"]
    i = np.arange(len(target))
    t = np.minimum(target, menu.sid.shape[1] - 1)
    require(
        np.array_equal(masks["both"], active & (signature == signature[i, t, None])),
        "wrong aggregate coverage labels",
    )
    words = first[:, i, t] | second[0, :, i, t].T | second[1, :, i, t].T
    peaks = np.unpackbits(words.T.copy().view(np.uint8), axis=1).sum(1)
    matched = masks["matched"]
    require((peaks[matched.any(1)] > 0).all(), "unexpected empty match")
    masks.update(
        all=active,
        at_most_one=masks["empty"] | (matched & (peaks[:, None] == 1)),
        at_least_two=matched & (peaks[:, None] >= 2),
    )
    return masks


def restore(role, owners, menu, signature, family, target):
    """Read the same product prefixes as the earlier ancestry audit."""
    path = typed.event.ROOT / typed.TRIAL / (role + "_grade.json")
    require(path.resolve() == path.absolute() and digest(path) == REFERENCE[role], "changed audit")
    ref = json.loads(path.read_bytes())
    require(ref["owners"] == owners and ref["family"] == sha(family), "different coverage control")
    q = typed.products.resolve
    order, src = typed.products.event.products.menus()
    require(
        src["reports"][role]["owners"] == owners
        and typed.products.axes(order[role]["products"]) == typed.products.axes(menu),
        "wrong raw projection",
    )
    v = typed.products.project(
        role, order[role], owners, q.ext.load(q.products.EXTENDED)[0][role], q.products.load(q.PIN)[0][role]
    )
    k2 = typed.second.load(role, "products", v)
    first = typed.support.restore_words(v, v.hit_off, v.hits)
    split = v.restore(typed.separated(k2.off, k2.hits).reshape(2, 3, *v.index.shape))
    masks = subsets(menu, target, first, split, signature)
    for k in ("different_k1", "same_k1_different_k2", "both", "chain_ring_different", "empty", "matched"):
        control = ref["extra"]["groups"][k]
        require(
            masks[k].sum() == control["pairs"] and masks[k].any(1).sum() == control["owners"],
            "inconsistent support counts",
        )
    return masks


def score_class(gap, start):
    """Conditional on the answer and its rivals, one normalizer per owner."""
    return np.logaddexp(0.0, np.logaddexp.reduceat(-gap, start))


def resolution(delta):
    """Raw differences can contain round-off from the two marginal reductions."""
    x = np.abs(delta)
    return dict(
        n=len(delta),
        zero=int((x == 0).sum()),
        within_1e_minus_5=int((x <= 1e-5).sum()),
        within_1e_minus_4=int((x <= 1e-4).sum()),
        mean_absolute=float(x.mean()),
        p05_p50_p95=np.quantile(x, [0.05, 0.5, 0.95]).tolist(),
        maximum=float(x.max()),
    )


def evidence(before, after, difference, start, owner):
    """Exact gain and endpoint slopes of a common-state intervention.

    Each input is a flat array of truth minus rival log scores. 'difference'
    uses raw FP32 model responses widened separately, without any retrieval term.
    """
    require(
        np.allclose(after - before, difference, rtol=0, atol=1e-10),
        "the intervention changed another within-formula input",
    )
    base = score_class(before, start)
    loss = score_class(after, start)

    def gradient(gap, x):
        return np.add.reduceat(np.exp(-gap - x[owner]) * difference, start)

    left = gradient(before, base)
    right = gradient(after, loss)
    gain = base - loss
    require(
        np.all((right - 1e-10 <= gain) & (gain <= left + 1e-10)),
        "conditional likelihood gain violates concavity",
    )
    return dict(log_gain=gain, initial=left, final=right)


def compare(use, target, family, rows, scores, effects, *, draws=8192):
    """An eligible owner has one vote, regardless of the number of rivals."""
    r, c = np.nonzero(use)
    i, start, owner, count = np.unique(r, return_index=True, return_inverse=True, return_counts=True)
    out = dict(owners=len(i), pairs=len(r), families=len(np.unique(family[i])))
    if not len(i):
        return out
    t = target[r]
    require(not np.any(t == c), "self comparison")
    best = np.where(use[i], scores["scalar"][i], -np.inf).argmax(1)
    selected = c == best[owner]
    require(np.array_equal(r[selected], i), "missing strongest scalar rival")

    def gap(x):
        return x[r, t].astype(np.float64) - x[r, c].astype(np.float64)

    def average(x):
        return np.add.reduceat(x, start) / count

    def preference(x):
        return policy.matched.rivals.preference(x)

    physical = {k: gap(effects[k]) for k in prices.STUDY.arms}
    posterior = {k: gap(scores[k]) for k in prices.STUDY.arms}
    measures = {}
    for k in prices.STUDY.arms:
        measures[k] = {
            "physical": average(preference(physical[k])),
            "posterior": average(preference(posterior[k])),
            "physical_strongest": preference(physical[k][selected]),
            "posterior_strongest": preference(posterior[k][selected]),
            "nll": score_class(posterior[k], start),
        }
    out["scores"] = {a: {k: float(x.mean()) for k, x in metrics.items()} for a, metrics in measures.items()}
    contrasts = {}
    first = {}
    for a, b in prices.PAIRS:
        key = a + " - " + b
        for k in measures[a]:
            contrasts[key, k] = measures[a][k] - measures[b][k]
        first[key] = dict(
            gained=int(((rows[a]["top"][r] == t) & (rows[b]["top"][r] == c)).sum()),
            lost=int(((rows[b]["top"][r] == t) & (rows[a]["top"][r] == c)).sum()),
        )
    out["first"] = first
    out["resolution"] = {}
    for a in prices.TRAINED:
        b = a + "_erased"
        difference = physical[a] - physical[b]
        out["resolution"][a] = resolution(difference)
        key = a + " dependence"
        for k, value in evidence(posterior[b], posterior[a], difference, start, owner).items():
            contrasts[key, k] = value
        contrasts[key, "preference_above_half"] = average(preference(difference)) - 0.5
        contrasts[key, "conservative_above_half"] = 0.5 * average(
            np.sign(difference) * (np.abs(difference) > 1e-4)
        )
        contrasts[key, "strongest_above_half"] = preference(difference[selected]) - 0.5
        contrasts[key, "mean_absolute"] = average(np.abs(difference))
    out["effects"] = {}
    if out["families"] >= 10:
        matrix = np.column_stack(list(contrasts.values()))
        _, limits = policy.matched.round_grade.intervals(family[i], matrix[..., None], draws=draws)
    for j, ((pair, name), x) in enumerate(contrasts.items()):
        row = dict(mean=float(x.mean()))
        if out["families"] >= 10:
            row["simultaneous95"] = limits[j, 0].tolist()
        out["effects"].setdefault(pair, {})[name] = row
    return out


def extra(role, owners, menu, signature, family, target, rows, values, effects):
    masks = restore(role, owners, menu, signature, family, target)
    groups = {k: compare(mask, target, family, rows, values, effects) for k, mask in masks.items()}
    scale = {
        k: resolution(effects[k][menu.valid].astype(float) - effects[k + "_erased"][menu.valid])
        for k in prices.TRAINED
    }
    return dict(coverage_control=REFERENCE[role], groups=groups, resolution=scale)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pin")
    parser.add_argument("role", choices=tuple(REFERENCE))
    args = parser.parse_args()
    with usage.Scope() as scope:
        report = policy.grade(
            prices.STUDY,
            args.role,
            args.pin,
            extra=extra,
            dependencies=(sys.modules[__name__], prices, typed, typed.products, typed.support, typed.second),
        )
    report.update(usage=usage.process(), scope=scope.report())
    path = prices.STUDY.root / (args.role + "_grade.json")
    with path.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(args.role, digest(path), report["usage"], report["scope"])
    print(report["prices"], report["contrasts"]["products.products - products.scalar"])
