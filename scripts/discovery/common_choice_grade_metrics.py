"""External diagnostics on held predictions. Nothing in this module enters a fit."""

from __future__ import annotations

import numpy as np

from casmi import metric
from casmi.eval.replay import require
from scripts.discovery import density_grade, inverse_mechanism, system_grade

DIRECT = "direct"
NATIVE = "canonical/native"
CONTROLS = (DIRECT, NATIVE)


def comparisons(model):
    """Both registered baselines for every new arm, with simultaneous coverage."""
    names = (*CONTROLS, *model.ARMS)
    require(
        model.PRIMARY == "conditional"
        and model.PRIMARY in model.ARMS
        and len(names) == len(set(names))
        and all(isinstance(k, str) and k and " - " not in k for k in names),
        "wrong arm registry",
    )
    pairs = [*model.PAIRS, *((a, b) for a in model.ARMS for b in CONTROLS), (NATIVE, DIRECT)]
    result = []
    for a, b in pairs:
        require(a != b and a in names and b in names, "invalid comparison")
        if (a, b) not in result:
            result.append((a, b))
    return result


def composition(formula, known):
    """Group as-drawn counts. Unknown formulas stay singletons and never serve as matches."""
    require(
        formula.shape == (len(known), 16)
        and formula.dtype.kind in "iu"
        and known.ndim == 1
        and known.dtype == bool
        and (formula >= 0).all()
        and np.array_equal(formula.any(1), known),
        "invalid composition",
    )
    _, codes = np.unique(formula, axis=0, return_inverse=True)
    codes = codes.ravel().astype(np.int64)
    codes[~known] = len(codes) + np.arange((~known).sum())
    return codes


def contribution_masks(views):
    """Four disjoint sources of movement in the registered 85/15 metric."""
    members, masked = views["v13_C1C2"], views["c3"]
    exclusive, shared_np = views["writer_only"], views["np_shared"]
    require(
        np.array_equal(members, ~masked)
        and members.any()
        and masked.any()
        and not (exclusive & shared_np).any()
        and not ((exclusive | shared_np) & members).any(),
        "incompatible cost groups",
    )
    weights = 0.85 * members / members.sum() + 0.15 * masked / masked.sum()
    return weights, dict(
        members=members,
        writer_only=exclusive,
        shared_np=shared_np,
        other_masked=masked & ~(exclusive | shared_np),
    )


def ranking_outcomes(menu, target, keys, truth, same, active, scores):
    """Keep the literal paid rank separate from tie-expected reciprocal rank."""
    require(set(CONTROLS) <= scores.keys(), "missing control")
    credits, ranks, orders = {}, {}, {}
    for arm, z in scores.items():
        require(z.shape == truth.shape and np.isfinite(z).all(), "invalid held score")
        c = density_grade.credit(menu, truth, same, z)
        independent = np.nan_to_num(metric.grouped_rr(menu.start, truth, z), nan=0.0)
        require(np.allclose(c.rr, independent, rtol=0, atol=1.0e-14), "RR check failed")
        issued = system_grade.order(menu.start, keys, z)[active]
        match = issued == target[active, None]
        rank = np.where(match.any(1), 1 + match.argmax(1), 0)
        literal = (rank > 0) / np.maximum(1, rank)
        require(np.array_equal(literal, system_grade.paid(issued, target[active])), "literal mismatch")
        credits[arm], ranks[arm] = c, rank
        orders[arm] = system_grade.sha(issued.astype("S14").tobytes())
    return credits, ranks, orders


def diagnostics(menu, truth, z, incumbent, wrong, active, views):
    """Mass and NLL are conditional on the menu. Strongest wrong key is fixed by Direct + N."""
    start, owner = menu.start, menu.owner
    offer = menu.x[DIRECT][:, 2] == 1
    row = np.maximum.reduceat(np.where(truth, np.arange(len(owner)), -1), start)
    hit = row[active] >= 0
    normalizer = np.logaddexp.reduceat(z, start)
    logp = z - normalizer[owner]
    writer = np.add.reduceat(np.where(offer, np.exp(logp), 0.0), start)[active]
    require(np.isfinite(logp).all() and (writer <= 1.0 + 1.0e-10).all(), "invalid normalization")
    out = {}
    for name, use in views.items():
        if not use.any():
            continue
        eligible = use & hit
        target = row[active][eligible]
        challenger = wrong[active][eligible]
        old = incumbent[target] - incumbent[challenger]
        delta = z[target] - z[challenger] - old
        out[name] = dict(
            retained=len(target),
            conditional_writer_mass=float(writer[use].mean()),
            conditional_nll=float(-logp[target].mean()) if len(target) else None,
            margin_vs_native_rival=float((old + delta).mean()) if len(target) else None,
            margin_change=float(delta.mean()) if len(target) else None,
            overtook=int(((old < 0.0) & (old + delta > 0.0)).sum()),
            fell_behind=int(((old > 0.0) & (old + delta < 0.0)).sum()),
        )
    return out


def readout(menu, keys, target, truth, same, active, views, scores, pairs):
    credits, rank, orders = ranking_outcomes(menu, target, keys, truth, same, active, scores)
    rr = {a: c.rr[active] for a, c in credits.items()}
    missing = ~np.logical_or.reduceat(truth, menu.start)[active]
    weights, roles = contribution_masks(views)
    views = {k: v for k, v in views.items() if v.any()}
    incumbent = scores[NATIVE]
    wrong = inverse_mechanism.strongest_wrong(menu.start, menu.owner, truth, incumbent)
    arms = {}
    for a, c in credits.items():
        require(not rr[a][missing].any() and not rank[a][missing].any(), "unrepresented truth got credit")
        literal = (rank[a] > 0) / np.maximum(rank[a], 1)
        groups = diagnostics(menu, truth, scores[a], incumbent, wrong, active, views)
        for name, m in views.items():
            groups[name].update(
                first=int((rank[a][m] == 1).sum()),
                paid=int((rank[a][m] > 0).sum()),
                expected_first=float(c.first[active][m].sum()),
                expected_paid=float(c.paid[active][m].sum()),
                tied=int((np.abs(rr[a][m] - literal[m]) > 1.0e-12).sum()),
                literal_rr=float(literal[m].mean()),
                same_formula=float(c.same[active][m].mean()),
            )
        arms[a] = groups
    changes, contributions = {}, {}
    for a, b in pairs:
        key = f"{a} - {b}"
        delta = rr[a] - rr[b]
        contributions[key] = {
            role: dict(
                n=int(mask.sum()),
                delta=float(weights[mask] @ delta[mask]),
                gain=float(weights[mask] @ np.maximum(delta[mask], 0.0)),
                cost=float(weights[mask] @ np.maximum(-delta[mask], 0.0)),
            )
            for role, mask in roles.items()
        }
        require(
            abs(sum(x["delta"] for x in contributions[key].values()) - weights @ delta) < 1.0e-12,
            "unaccounted rank movement",
        )
        changes[key] = {}
        for name, m in views.items():
            mask = active.copy()
            mask[active] = m
            effect = density_grade.contrast(credits[a], credits[b], mask)
            for k, cutoff in (("first", 1), ("paid", metric.MAX_RANK)):
                new = (rank[a][m] > 0) & (rank[a][m] <= cutoff)
                old = (rank[b][m] > 0) & (rank[b][m] <= cutoff)
                effect[f"literal_{k}"] = dict(saved=int((new & ~old).sum()), lost=int((~new & old).sum()))
            changes[key][name] = effect
    return rr, dict(orders=orders, arms=arms, changes=changes, contributions=contributions)
