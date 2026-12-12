"""Cross two frozen Arm1 fits with their Forward menus on repaired historical tapes."""

from __future__ import annotations

import gc
import json
from collections import Counter
from itertools import product

import numpy as np
import polars as pl

from casmi import usage
from casmi.eval.replay import require
from scripts.discovery.v13_ko_rank_inputs import build, load, readers, without_f5
from scripts.kaggle.v13_replay import support_signature

# Endpoints from the repaired owner-local read in discovery_v13-ko-rank.
ENDPOINTS = {"h1": (0.554422, 0.554566), "np500": (0.834846, 0.835312)}
TERMS = ("anchor", "lead", "inverse", "physics", "w5")


def gate_logit(arm, context):
    return arm.gate_bias + context @ np.asarray(arm.gate_weights)


def q_weight(arm, logit):
    return arm.w_c2_lo + (arm.w_c2_hi - arm.w_c2_lo) / (1 + np.exp(-logit))


def gate_limits(old, new):
    """Query features have these bounds in query_c2_reliability_features."""
    box = np.array(list(product((-3, 3), (-2, 3), (-3, 4), (-4, 2))))
    z = gate_logit(new, box)
    w = q_weight(new, z)
    # Sigmoid is 1/4-Lipschitz, and interpolating the endpoints is convex.
    endpoints = max(abs(new.w_c2_lo - old.w_c2_lo), abs(new.w_c2_hi - old.w_c2_hi))
    change = endpoints + (new.w_c2_hi - new.w_c2_lo) * np.max(abs(z - gate_logit(old, box))) / 4
    return dict(lo=w.min(), hi=w.max(), change_bound=change)


def decompose(arm, d):
    """Exact member utility and the contribution of S2-q agreement via the gate."""
    require(arm.alpha_q == 1 and arm.additive_phys and not arm.cross_formula_member, "unexpected design")
    z = gate_logit(arm, d["R_c2"])
    w = q_weight(arm, z)
    no_agree = q_weight(arm, z - arm.gate_weights[2] * d["R_c2"][:, 2])
    terms = np.column_stack(
        (
            d["z_s2"],
            arm.w_s2_gap_z * d["s2_gap_z"],
            w * d["z_q"],
            arm.w_phys * d["resid_phys"],
            arm.w_w5 * d["resid_w5"],
        )
    )
    return terms, w, (w - no_agree) * d["z_q"]


def batches(module, slots, owner, phys):
    """Batch by coverage as in score_by_owner, keeping original row indices for the audit."""
    module.validate_required_physics_engines(slots, phys)
    listed = ~slots["written"].to_numpy()
    effective = module.add_bilat_forward_column(slots, group=["qid"])
    support = np.isfinite(effective.select(*phys.engine_cols).to_numpy()) & listed[:, None]
    groups = support_signature(owner, support)[owner]
    del effective, support
    for group in np.unique(groups):
        mask = groups == group
        yield slots.filter(pl.Series(mask)), mask, mask & listed


def replay(module, slots, owner, sf, *, dual):
    # Load both parameter sets into THIS reader. Reusing an Arm1 object from the
    # other module would silently carry its engine menu across the intervention.
    models = [module.load_bundle(path) for path in (build.DATA / "model_bundle.json", build.MODEL)]
    phys = models[0].pure_physics
    require(phys.align_partial_coverage and phys == models[1].pure_physics, "changed physics reducer")
    require(models[0].arm2_cross_channel == models[1].arm2_cross_channel, "changed source weights")
    n = len(slots)
    scores = np.full((2, n), np.nan)
    u = np.full_like(scores, np.nan)
    if dual:
        terms = np.full((2, n, len(TERMS)), np.nan)
        coef, agreement, raw_phys = np.full((3, n), np.nan)
    for sub, mask, use in batches(module, slots, owner, phys):
        if dual:
            design = models[1].arm1_within_formula._design_listed(sub.filter(~pl.col("written")))
            raw_phys[use] = design["p_phys"]
        for i, model in enumerate(models):
            arm = model.arm1_within_formula
            mod, sc, hyp, _ = arm.apply_to_slots(sub, sf)
            scores[i, mask] = model.arm2_cross_channel.score(mod, sc, hyp)[0]
            u[i, mask] = mod["__u_member"].to_numpy()
            if dual:
                terms[i, use], coef[use], agreement[use] = decompose(arm, design)
                np.testing.assert_allclose(terms[i, use].sum(axis=1), u[i, use], rtol=0, atol=2e-12)
    listed = ~slots["written"].to_numpy()
    require(np.isfinite(scores).all() and np.isfinite(u[:, listed]).all(), "incomplete replay")
    return scores, u, (terms, coef, agreement, raw_phys) if dual else None


def margin_summary(pairs, parent_u, dual_u, terms):
    first, second = np.asarray(pairs).T

    def gap(x):
        return x[first] - x[second]

    inputs = gap(dual_u[0]) - gap(parent_u[0])
    fit = gap(dual_u[1]) - gap(dual_u[0])
    interaction = fit - (gap(parent_u[1]) - gap(parent_u[0]))
    effect = gap(terms[1]) - gap(terms[0])
    np.testing.assert_allclose(effect.sum(axis=1), fit, rtol=0, atol=5e-12)

    def rms(x):
        return np.sqrt(np.mean(np.square(x), axis=0))

    return dict(
        n=len(first),
        input_median=np.median(abs(inputs)),
        fit_median=np.median(abs(fit)),
        input_rms=rms(inputs),
        fit_rms=rms(fit),
        total_rms=rms(inputs + fit),
        interaction_rms=rms(interaction),
        mean_product=np.mean(inputs * fit),
        terms_fit_rms=dict(zip(TERMS, rms(effect), strict=True)),
        terms_dual_abs=dict(zip(TERMS, np.median(abs(gap(terms[1])), axis=0), strict=True)),
    )


def conflict(counts, rows, terms, truth, agreement):
    """One comparison per owner among supported members of the answer's formula."""
    counts["eligible"] += 1

    def winner(v):
        hits = rows[v >= v.max() - 1e-10]
        return int(hits[0]) if len(hits) == 1 else None

    t = terms[rows]
    q, phys = winner(t[:, 2]), winner(t[:, 3])
    if q is None or phys is None:
        counts["ties"] += 1
        return
    if q == phys:
        counts["agree"] += 1
        counts["agree_correct"] += int(truth[q])
        return
    counts["disagree"] += 1
    anchor = winner(t[:, 0] + t[:, 1])
    u = t.sum(axis=1)
    full = winner(u)
    neutral = winner(u - agreement[rows])
    side = "q" if full == q else "phys" if full == phys else "third" if full is not None else "tie"
    correct = "q" if truth[q] else "phys" if truth[phys] else "neither"
    counts["chose_" + side] += 1
    counts["correct_" + correct] += 1
    counts["correct_" + correct + "_chose_" + side] += 1
    counts["anchor_correct"] += int(anchor is not None and truth[anchor])
    counts["anchor_chosen"] += int(anchor is not None and full == anchor)
    counts["anchor_ties"] += int(anchor is None)
    counts["anchor_wrong_fixed"] += int(
        (anchor is None or not truth[anchor]) and full is not None and truth[full]
    )
    counts["anchor_correct_lost"] += int(
        anchor is not None and truth[anchor] and (full is None or not truth[full])
    )
    counts["neutral_changed"] += int(full != neutral)
    counts["neutral_correct"] += int(neutral is not None and truth[neutral])
    counts["full_correct"] += int(full is not None and truth[full])


def best_mix(delta):
    """Can a convex mixture beat every rival? One row per truth-minus-rival difference.

    Certify strict wins with an actual mixture. Certify strict impossibility
    with a rival (or rival distribution) superior in every evidence channel.
    Leave near ties unclassified.
    """
    if (delta > 1e-8).all(axis=0).any():
        return "single"
    if (delta < -1e-8).all(axis=1).any():
        return "dominated"
    from scipy.optimize import linprog

    n, k = delta.shape
    # Maximize t with delta @ weights >= t and weights on the simplex.
    result = linprog(
        np.r_[np.zeros(k), -1.0],
        A_ub=np.column_stack((-delta, np.ones(n))),
        b_ub=np.zeros(n),
        A_eq=[np.r_[np.ones(k), 0.0]],
        b_eq=[1.0],
        bounds=[(0, 1)] * k + [(None, None)],
        method="highs",
    )
    require(result.success, "simplex solve")
    weights = np.maximum(result.x[:k], 0)
    if (delta @ (weights / weights.sum())).min() > 1e-8:
        return "mixture"
    rival = np.maximum(-result.ineqlin.marginals, 0)
    require(rival.sum() > 0, "empty rival certificate")
    if ((rival / rival.sum()) @ delta).max() < -1e-8:
        return "blocked"
    return "boundary"


def geometry(counts, peers, correct, terms, coef, gate):
    """Check true member attainability within its formula against every other member."""
    if len(peers) < 2:
        return
    require(np.max(abs(coef[peers] - coef[correct])) < 1e-12, "gate is not query-shared")
    counts["eligible"] += 1
    delta = terms[correct] - terms[peers[peers != correct]]
    if delta.sum(axis=1).min() > 1e-8:
        counts["current"] += 1
        return
    require(delta.sum(axis=1).min() < -1e-8, "tied current leader")
    anchor = delta[:, 0] + delta[:, 1]
    # The entire fixed-input gate response is the segment joining these two endpoint scores.
    gate_delta = np.column_stack(
        [anchor + delta[:, 3] + w * delta[:, 2] / coef[correct] for w in (gate["lo"], gate["hi"])]
    )
    gated = best_mix(gate_delta)
    mixed = best_mix(np.column_stack((anchor, delta[:, 2], delta[:, 3])))
    require(gated not in ("mixture", "single") or mixed in ("mixture", "single"), "inconsistent mixture")
    counts["gate_" + gated] += 1
    counts["any_" + mixed] += 1


def panel(name, parent, dual, sf, gate):
    slots, judge, _ = load(name, corrected=True)
    owner = np.searchsorted(judge.targets["qid"].to_numpy(), slots["qid"].to_numpy())
    ps, pu, _ = replay(parent, slots, owner, sf, dual=False)
    ds, du, (components, coef, agreement, phys) = replay(dual, without_f5(slots), owner, sf, dual=True)
    a, b, c, d = map(judge.grade, [*ps, *ds])
    np.testing.assert_allclose([a.rr.mean(), d.rr.mean()], ENDPOINTS[name], atol=5.1e-7, rtol=0)
    print(
        name,
        "cross",
        json.dumps(
            dict(
                parent=a.compare(a),
                input=c.compare(a),
                refit_on_parent=b.compare(a),
                refit_on_dual=d.compare(c),
                input_if_refit=d.compare(b),
                net=d.compare(a),
            )
        ),
        flush=True,
    )
    keys = judge.keys["key"].to_numpy()
    truth = judge.targets["truth_key"].to_numpy()[owner] == keys
    formula = slots["formula"].to_numpy()
    supported = np.isfinite(phys) & np.isfinite(slots["q"].to_numpy())
    member = (slots["member"] & ~slots["written"]).to_numpy()
    grouped = np.lexsort((-ps[0], owner))
    require(not components[1, member, 4].any(), "unexpected W5 response")
    pairs, counts, bounds = [], Counter(), Counter()
    for rows in np.split(grouped, np.flatnonzero(np.diff(owner[grouped])) + 1):
        m = rows[member[rows]]
        if not len(m):
            continue
        local = m[formula[m] == formula[m[0]]]
        if len(local) > 1:
            require(np.all(np.diff(pu[0, local]) < 0), "non-strict parent order")
            pairs.append(local[:2])
        answer = m[truth[m]]
        if len(answer):
            require(len(answer) == 1, "multiple true members")
            peers = m[formula[m] == formula[answer[0]]]
            geometry(bounds, peers, answer[0], components[1], coef, gate)
            keep = peers[supported[peers]]
            if len(keep) > 1 and truth[keep].any():
                conflict(counts, keep, components[1], truth, agreement)
    print(name, "margin", json.dumps(margin_summary(pairs, pu, du, components)))
    print(name, "q coefficient p10/50/90", np.quantile(coef[np.array(pairs)[:, 0]], [0.1, 0.5, 0.9]))
    print(name, "feasibility", json.dumps(bounds, sort_keys=True), flush=True)
    print(name, "conflict", json.dumps(counts, sort_keys=True), flush=True)


if __name__ == "__main__":
    with usage.Scope() as scope:
        (old, original), (new, refit), weights = readers()
        limits = gate_limits(original.arm1_within_formula, refit.arm1_within_formula)
        print("gate", limits, flush=True)
        for name in ENDPOINTS:
            panel(name, old, new, weights, limits)
            gc.collect()
    print(usage.process(), scope.report())
