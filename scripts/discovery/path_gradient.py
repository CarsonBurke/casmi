"""Exact reached-risk derivatives for a fixed two-boundary spectrum reader.

No optimizer or new ranks. The pre-reader distribution is an observed covariate.
The truth is needed only to choose an owner’s derivative in two nested softmaxes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import chem, usage
from scripts.discovery import observed_transfer, round_grade
from scripts.discovery import path_opportunity_grade as signed
from scripts.discovery import refit_catalogue_build as catalogue
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_path_gradient_20261212")
AUTHORITY = {
    "history": "0556a813ee77ace3f4c9fddda0dfe2a0938888f7b495a56f2834c093f3c062b9",
    "prospective": "37ffe204ffd50c99dfd966cd8a0ff65fbc506a228a2e630f96f74d03622868e4",
}
CHANNELS = ("primary", "chain", "ring")
LEVELS = ("formula", "structure", "sum")
CHECKS = ("trial_mix", "trial_half_primary", "trial_stopping", "trial_saturated_rate")


def geometry(groups):
    """Compact owner and formula axes. Empty owners have no row or target."""
    require(groups.ndim == 2 and groups.dtype.kind == "i" and (groups >= 0).any(), "no offers")
    i, j, lo = observed_transfer._groups(groups)
    counts = np.diff(np.r_[lo, len(i)])
    owner = i[lo]
    first = np.flatnonzero(np.r_[True, owner[:-1] != owner[1:]])
    distinct = owner[first]
    grp = np.repeat(np.arange(len(lo)), counts)
    slot = np.full_like(groups, -1, dtype=np.int64)
    slot[i, j] = np.arange(len(i))
    return SimpleNamespace(
        n=len(groups),
        pos=(i, j),
        lo=lo,
        owner=owner,
        first=first,
        distinct=distinct,
        grp=grp,
        slot=slot,
        fkey=groups[i[lo], j[lo]],
    )


def probabilities(g, score):
    """Log normalizers within and across groups with stable rare-group arithmetic."""
    x = score[g.pos].astype(np.float64)
    require(np.isfinite(x).all(), "nonfinite price")
    f = np.logaddexp.reduceat(x, g.lo)
    z = np.zeros(g.n)
    z[g.distinct] = np.logaddexp.reduceat(f, g.first)
    top = np.full(g.n, -1)
    best = np.maximum.reduceat(f, g.first)
    maxima = np.zeros(g.n)
    maxima[g.distinct] = best
    # First maximum is the smaller formula id when masses are equal.
    wins = np.flatnonzero(f == maxima[g.owner])
    top[g.distinct] = wins[np.r_[True, g.owner[wins][1:] != g.owner[wins][:-1]]]
    return SimpleNamespace(
        top=top,
        score=x,
        formula=f,
        total=z,
        p=np.exp(x - z[g.pos[0]]),
        pf=np.exp(f - z[g.owner]),
        local=np.exp(x - f[g.grp]),
    )


def average(g, a, w, *, formulas=False):
    start = g.first if formulas else g.lo[g.first]
    out = np.zeros((g.n, *a.shape[1:]), float)
    weighted = a * w.reshape(len(w), *(1,) * (a.ndim - 1))
    out[g.distinct] = np.add.reduceat(weighted, start, axis=0)
    return out


def slopes(g, fields, scores):
    x = dict(base=fields["base"], physical=fields["native"])
    for k in CHANNELS:
        x[k] = fields[k + "_pressure"]
        x[k + "_earned"] = fields[k + "_earned"]
        x[k + "_cost"] = x[k] - x[k + "_earned"]
    x["activity"] = fields["sensitivity"]
    for k in CHECKS:
        x[k] = scores[k] - scores["independent"]
    return tuple(x), np.column_stack([a[g.pos] for a in x.values()]).astype(float)


def moments(g, p, z):
    """Model-weighted derivatives and the two terms in total Fisher variance."""
    conditional = np.add.reduceat(z * p.local[:, None], g.lo, axis=0)
    avg = average(g, conditional, p.pf, formulas=True)
    require(np.allclose(avg, average(g, z, p.p), atol=2e-10), "incorrect weighted derivative")
    # Centering separates conditional from between-formula score fluctuations.
    return SimpleNamespace(
        global_mean=avg,
        by_formula=conditional,
        residual_f=conditional - avg[g.owner],
        residual_s=z - conditional[g.grp],
    )


def visible(g, p0, p, a, primary, fields, peaks, vectors):
    """All regimes use only measurement, prices, published physics and formulae."""

    def base_price(x):
        return average(g, x[g.pos], p0.p)

    expected = base_price(fields["primary_earned"] - fields["primary_pressure"])
    earned = base_price(fields["primary_earned"])
    require((expected >= -1e-5).all() and (earned >= -1e-5).all(), "invalid primary intensity")
    kl = a.global_mean[:, primary] - average(g, a.by_formula[:, primary], p0.pf, formulas=True)
    v = vectors[g.fkey].astype(float)
    atoms = average(g, v, p0.pf, formulas=True)
    rare = sum(atoms[:, chem.ELEMENT_INDEX[k]] for k in ("F", "Cl", "Br", "I", "P"))
    ce_count = peaks[:, :, 8].sum(1)
    mask = peaks[:, :, 2] > 0
    # Reliability, peak count and scan count are acquisition constants on live slots.
    reliability = base_price(fields["reliability"])
    scans = base_price(fields["nscan"])
    tags = {
        "low": (expected > 0) & (2 * earned < expected),
        "high": (expected > 0) & (earned > 2 * expected),
        "deficit": earned - expected < -1,
        "negative": (mask & (peaks[:, :, 7] < 0)).any(1),
        "multi": scans > 1.5,
        "ce40": (ce_count > 0) & (peaks[:, :, 10:].sum((1, 2)) >= 40 * ce_count),
        "heavy": atoms @ chem.ELEMENT_MASSES >= 550,
        "oxygen": atoms[:, chem.ELEMENT_INDEX["O"]] >= 6 - 1e-8,
        "nitrogen": atoms[:, chem.ELEMENT_INDEX["N"]] >= 1 - 1e-8,
        "exceptional": rare >= 0.5 - 1e-8,
        "bridges": base_price(fields["cuts"]) >= 10 - 1e-8,
        "rings": base_price(fields["ring_bonds"]) >= 12 - 1e-8,
        "large": reliability >= 48 * np.sqrt(np.maximum(1, scans)),
        "changed": p0.top != p.top,
        "kl": kl >= 0.1,
    }
    return tags


def answers(g, target):
    use = np.flatnonzero((target >= 0) & (target < g.slot.shape[1]))
    ix = g.slot[use, target[use]]
    require((ix >= 0).all() and len(ix), "unknown target slot")
    return SimpleNamespace(rows=use, ix=ix, f=g.grp[ix])


def pressure(a, truth):
    formula = -a.residual_f[truth.f]
    structure = -a.residual_s[truth.ix]
    return np.stack((formula, structure, formula + structure), 2)


def loss(p, truth):
    f = p.formula[truth.f]
    formula = p.total[truth.rows] - f
    structure = f - p.score[truth.ix]
    return np.stack((formula, structure, formula + structure), 1)


def residual(g, p, a, truth, derivative):
    """Fisher projection off the two score temperatures.

    The coefficients are pure model moments over the reached candidate sets.
    This excludes response labels from centering. A singular temperature pair is allowed.
    """
    active = np.zeros(g.n, bool)
    active[truth.rows] = True
    n = len(truth.rows)

    def fisher(z, w):
        return (z.T * w) @ z / n

    between = fisher(a.residual_f, p.pf * active[g.owner])
    within = fisher(a.residual_s, p.p * active[g.pos[0]])
    cov = [between, within, between + within]
    y = []
    var = []
    for index, m in enumerate(cov):
        beta = np.linalg.pinv(m[:2, :2], rcond=1e-10) @ m[:2]
        y.append(derivative[:, :, index] - derivative[:, :2, index] @ beta)
        var.append(np.maximum(0, (m - m[:, :2] @ beta).diagonal()))
    return np.stack(y, 2), np.stack(var, 1)


def summarize(names, delta, projected, checks, use):
    d = delta[use]
    pieces = {}
    for k in ("base", "physical", "primary", "primary_earned", "primary_cost", "chain", "ring", "activity"):
        x = d[:, names.index(k)]
        both = np.minimum(np.abs(x[:, 0]), np.abs(x[:, 1])) > 0.05
        opposing = (x[:, 0] * x[:, 1] < 0) & both
        pieces[k] = dict(
            mean=x.mean(0).tolist(),
            pos=np.maximum(x, 0).sum(0).tolist(),
            neg=np.minimum(x, 0).sum(0).tolist(),
            both=int(both.sum()),
            opposing=int(opposing.sum()),
            projected=projected[use, names.index(k)].mean(0).tolist(),
        )
    return dict(
        n=int(use.sum()), derivative=pieces, cost={k: x[use].mean(0).tolist() for k, x in checks.items()}
    )


def confidence(family, names, delta, projected, triggers):
    v = {k: delta[:, j] for j, k in enumerate(names)}
    for k in CHANNELS:
        v["projected." + k] = projected[:, names.index(k)]
    for k, mask in triggers.items():
        if mask.any() and (~mask).any():
            # Binary-feature contribution after removing general pressure.
            v["excess." + k] = (mask - mask.mean())[:, None] * delta[:, names.index("primary")]
    x = np.stack(list(v.values()), axis=1)
    point, bands = round_grade.intervals(family, x.reshape(len(x), -1, 1), draws=8192)
    point = point.reshape(len(v), 3, 2)
    bands = bands.reshape(len(v), 3, 2)
    return {
        k: dict(mean=v[k].mean(0).tolist(), ci=point[j].tolist(), band=bands[j].tolist())
        for j, k in enumerate(v)
    }


def run(role, scope):
    root = signed.formula.trial.ROOT
    path = root / "grade" / role / "report.json"
    require(role in AUTHORITY and data.digest(path) == AUTHORITY[role], "wrong role grades")
    old = json.loads(path.read_bytes())
    require(
        old["grader"] == data.digest(signed.__file__)
        and old["formula"] == signed.PIN
        and old["shared"] == data.digest(signed.k1.__file__),
        "changed grade code",
    )
    panel, scores, fields, _, _anchor = signed.attach(role)
    require(
        old["family"] == data.sha(panel.family)
        and old["truth"] == panel.truth
        and old["owners"] == panel.owners,
        "changed grade population",
    )
    g = geometry(panel.m.groups)
    p0 = probabilities(g, fields["base"])
    p = probabilities(g, scores["independent"])
    names, z = slopes(g, fields, scores)
    a = moments(g, p, z)
    regimes = visible(
        g, p0, p, a, names.index("primary"), fields, panel.peaks, catalogue._read("group_formula")
    )
    truth = answers(g, panel.target)
    partial = pressure(a, truth)
    projected, var = residual(g, p, a, truth, partial)
    check = {k: loss(probabilities(g, scores[k]), truth) for k in ("independent", *CHECKS)}
    for k, v in check.items():
        item = old["partition"]["all"][k]
        require(
            item["n"] == len(v)
            and np.allclose(v.mean(0)[:2], [item["formula"], item["structure"]], atol=1e-10, rtol=0),
            "changed reached risk",
        )
    checks = {k: v - check["independent"] for k, v in check.items() if k != "independent"}
    checks.update(baseline=check["independent"])
    tags = {k: v[truth.rows] for k, v in regimes.items()}
    cells = {
        k: m[truth.rows]
        for k, m in panel.cells.items()
        if k
        in (
            "all",
            "heavy550_notwin",
            "np250",
            "v13_C1",
            "v13_C2_np",
            "enveda-np-examples",
            "enveda-180",
            "massbank",
            "gnps",
        )
    }
    cells.update({"visible." + k: m for k, m in tags.items()})
    cells.update({"complement." + k: ~m for k, m in tags.items()})
    table = {k: summarize(names, partial, projected, checks, m) for k, m in cells.items() if m.any()}
    result = dict(
        prices=table["all"]["derivative"]["primary"]["mean"],
        summary=table,
        bands=confidence(panel.family[truth.rows], names, partial, projected, tags),
        valid=len(truth.rows),
        owners=panel.owners,
        truth=panel.truth,
        family=data.sha(panel.family),
        input=AUTHORITY[role],
        grader=data.digest(__file__),
        levels=LEVELS,
        features={k: data.sha(v) for k, v in regimes.items()},
        formulas=catalogue.PINS["group_formula"],
        projected_variance=dict(zip(names, var.tolist(), strict=True)),
    )
    signed.k1.publish(ROOT / role, role, scope, result)


if __name__ == "__main__":
    options = argparse.ArgumentParser(description=__doc__)
    options.add_argument("role", choices=tuple(AUTHORITY))
    with usage.Scope() as scope, threadpool_limits(limits=1):
        run(options.parse_args().role, scope)
