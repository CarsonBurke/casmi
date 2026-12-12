"""Exact on-support pressure, factor attribution and rival accounting."""

from __future__ import annotations

import numpy as np

from scripts.discovery.refit_model_data import require


def probabilities(groups, logits):
    maximum = np.maximum.reduceat(logits, groups.starts)
    z = np.exp(logits - maximum[groups.index])
    return z / np.add.reduceat(z, groups.starts)[groups.index]


def integrate(groups, start, end):
    """Mean softmax along a straight path. Validate the log-partition increment in every group."""
    movement = end - start
    exact = groups.total(end) - groups.total(start)
    for terms in (8, 16, 32, 64, 128):
        x, w = np.polynomial.legendre.leggauss(terms)
        weight = np.zeros_like(start, dtype=float)
        for u, v in zip(x, w, strict=True):
            weight += 0.5 * v * probabilities(groups, start + 0.5 * (1 + u) * movement)
        increment = np.add.reduceat(weight * movement, groups.starts)
        gap = float(np.max(np.abs(increment - exact)))
        if gap < 1e-9:
            return weight, dict(terms=terms, residual=gap)
    raise ValueError(f"inexact partition attribution {gap}")


def parts(segments, probability, terms, truth):
    ix = segments.index[truth]
    return {k: np.add.reduceat(probability * v, segments.starts)[ix] - v[truth] for k, v in terms.items()}


def likelihood(segments, start, end, truth):
    a, b = sum(start.values()), sum(end.values())
    change = {k: end[k] - v for k, v in start.items()}
    mean, audit = integrate(segments, a, b)
    effects = parts(segments, mean, change, truth)
    exact = (segments.total(b) - segments.total(a))[segments.index[truth]] - (b - a)[truth]
    require(np.allclose(sum(effects.values()), exact, rtol=0, atol=1e-9), "inexact loss attribution")
    return effects, audit


def rivals(segments, truth, score):
    """The strongest non-answer alternative per matched owner, stable on exact ties."""
    active = segments.length[segments.index[truth]] > 1
    other = score.copy()
    other[truth] = -np.inf
    maximum = np.maximum.reduceat(other, segments.starts)
    ii = np.arange(len(other))
    lead = np.minimum.reduceat(np.where(other == maximum[segments.index], ii, len(ii)), segments.starts)
    index = lead[segments.index[truth[active]]]
    require(
        np.all(index != truth[active]) and np.all(segments.index[index] == segments.index[truth[active]]),
        "bad challenger",
    )
    return active, index


def endpoints(g, slot):
    offered = np.full(g.shape, -1, np.int64)
    offered[g.cells] = np.arange(len(g.base))
    rows = np.flatnonzero(slot < g.shape[-1])
    matched = offered[rows, slot[rows]]
    require(np.all(matched >= 0) and (g.cells[0][matched] == rows).all(), "answer mismatch")
    ix = g.structure.index[matched]
    require(np.array_equal(g.owners[g.formula.index[ix]], rows), "owner mismatch")
    return rows, dict(structure=matched, formula=ix)


def stages(axes, level):
    old = axes["old"]
    terms = getattr(old, level)
    gate = terms["gate"]
    if level == "formula":
        gate = gate + terms["count"]
    density = gate + terms["density"]
    prior = density + terms["discount"]
    return dict(
        gate=gate,
        density=density,
        prior=prior,
        **{k: sum(getattr(v, level).values()) for k, v in axes.items()},
    )


def variance(segments, score):
    centered = segments.center(score)
    return np.sqrt(segments.mean(centered**2))


def measure(g, axes, slot):
    """Terms indexed by retained owners, with separate eligibility for paired competitions."""
    owner, target = endpoints(g, slot)
    levels, summary = {}, {}
    for level, pos in target.items():
        groups = getattr(g, level)
        axis = groups.index[pos]
        steps = stages(axes, level)
        counts = groups.length[axis]
        setup = dict(rivals=counts - 1)
        traces = {}
        for k, x in steps.items():
            p = probabilities(groups, x)
            trace = {
                "p": p[pos],
                "nll": groups.total(x)[axis] - x[pos],
                "winner": (x[pos] == np.maximum.reduceat(x, groups.starts)[axis]).astype(float),
                "ess": 1 / np.add.reduceat(p * p, groups.starts)[axis],
            }
            if k in axes:
                fields = getattr(axes[k], level)
                if level == "formula":
                    slope = axes[k].slope
                    directions = dict(
                        physical=slope, absolute=fields["absolute"], contrast=slope - fields["absolute"]
                    )
                    prior = fields["gate"] + fields["count"] + fields["density"] + fields["discount"]
                else:
                    slope = fields["physical"]
                    directions = dict(physical=slope)
                    prior = x - slope
                grad = parts(groups, p, directions, pos)
                trace.update({f"slope_{a}": v for a, v in grad.items()})
                trace["rms"] = variance(groups, x - prior)[axis]
            traces[k] = trace
        gaps = {}
        for key in ("gate", "old"):
            eligible, other = rivals(groups, pos, steps[key])
            positive = pos[eligible]

            def delta(x, positive=positive, other=other):
                return x[positive] - x[other]

            values = {k: delta(x) for k, x in steps.items()}
            for k, arm in axes.items():
                for name, term in getattr(arm, level).items():
                    values[k + "_" + name] = delta(term)
            values["old_response"] = values["old"] - values["prior"]
            values["fixed_response"] = values["fixed"] - values["prior"]
            gaps[key] = eligible, values
        attribution = {}
        summary[level] = {}
        for k in ("fixed", "actual"):
            effect, audit = likelihood(groups, getattr(axes["old"], level), getattr(axes[k], level), pos)
            require(
                np.allclose(sum(effect.values()), traces[k]["nll"] - traces["old"]["nll"], rtol=0, atol=1e-9),
                "wrong endpoint loss",
            )
            attribution[k] = effect
            summary[level][k] = audit
        levels[level] = dict(setup=setup, stages=traces, rivals=gaps, attribution=attribution)
    return owner, levels, summary
