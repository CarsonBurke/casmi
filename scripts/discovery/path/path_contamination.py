"""Bounded between-formula odds with active-route chemical fallback.

All calculations happen on the signed physical menus before grading. The conditional
K2 likelihoods over isomers are preserved exactly up to FP64 normalization error.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import observed_search_release as search
from scripts.discovery import path_gradient as pg
from scripts.discovery import path_opportunity as source
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_path_contamination_20261212")
LOCK = ROOT / "issue.json"
PRIMARY = "pair_reader"
EPSILON = 0.1
BUDGET = math.log(2.0)
ROLES = ("history", "prospective")
POLICIES = ("full", "products")


def logprob(g, v):
    return v - np.logaddexp.reduceat(v, g.first)[g.owner_index]


def arrangement(groups):
    """Compact Cartesian products among active formulas of one owner only."""
    g = pg.geometry(groups)
    g.owner_index = np.searchsorted(g.distinct, g.owner)
    g.count = np.diff(np.r_[g.first, len(g.fkey)])
    lengths = g.count[g.owner_index]
    g.left = np.repeat(np.arange(len(g.fkey)), lengths)
    g.right = (
        g.first[g.owner_index[g.left]]
        + np.arange(len(g.left))
        - np.repeat(lengths.cumsum() - lengths, lengths)
    )
    require(np.array_equal(g.owner[g.left], g.owner[g.right]), "crossed acquisition")
    return g


def bound(x, e):
    """Log likelihood ratio of the two symmetrically contaminated measurements."""
    e = np.asarray(e, dtype=float)
    require(np.isfinite(x).all() and ((e >= 0) & (e <= 0.5)).all(), "invalid likelihood or uncertainty")
    with np.errstate(divide="ignore"):
        good = np.log1p(-e)
        bad = np.log(e)
    return np.logaddexp(x + good, bad) - np.logaddexp(x + bad, good)


def increment(g, belief, delta, e, pair):
    """Compute the common-background or weighted pairwise log evidence."""
    if np.ndim(e) == 0 and e == 0:
        return delta
    if not pair:
        return bound(logprob(g, belief + delta) - belief, e)
    eps = e if np.ndim(e) == 0 else e[g.left]
    odds = bound(delta[g.left] - delta[g.right], eps)
    return np.bincount(g.left, weights=odds * np.exp(belief[g.right]), minlength=len(delta))


def update(g, z, q, d, e_av, e_reader, *, pair):
    availability = logprob(g, z + increment(g, z, q - z, e_av, pair))
    return logprob(g, availability + increment(g, availability, d, e_reader, pair))


def trust(g, q, d):
    """Largest evidence multiplier meeting the forward KL constraint by owner."""

    def values(alpha):
        pi = logprob(g, q + d * alpha[g.owner_index])
        kl = np.add.reduceat(np.exp(pi) * (pi - q), g.first)
        return pi, kl

    hi = np.ones(len(g.first))
    _, full = values(hi)
    lo = (full <= BUDGET).astype(float)
    for _ in range(44):
        mid = 0.5 * (hi + lo)
        _, k = values(mid)
        ok = k <= BUDGET
        lo = np.where(ok, mid, lo)
        hi = np.where(ok, hi, mid)
    pi, kl = values(lo)
    require(np.allclose(kl, np.minimum(BUDGET, full), rtol=0, atol=1e-9), "forward KL bound failed")
    return pi


def coordinates(g, routes):
    """Join signed sparse routes by both owner and formula, including inventory visibility."""
    routes.check(g.n)
    require(len(routes.owner) > 0 and (g.fkey >= 0).all(), "empty chemistry")

    def key(i, j):
        return (i.astype(np.uint64) << 32) | j.astype(np.uint64)

    complete = key(routes.owner, routes.group)
    wanted = key(g.owner, g.fkey)
    pos = np.searchsorted(complete, wanted)
    require((pos < len(complete)).all() and np.array_equal(complete[pos], wanted), "no physical formula")
    count = np.diff(np.r_[g.lo, len(g.grp)])
    require(
        (routes.active[pos]).all()
        and (routes.visible[pos] >= count).all()
        and np.array_equal(np.diff(routes.offsets) > 0, np.bincount(routes.owner, minlength=g.n) > 0),
        "inactive formula or excess drawings",
    )
    return pos


def chemical(g, routes, products):
    """Physical references retain all represented active routes outside the candidate set."""
    pos = coordinates(g, routes)
    active = np.flatnonzero(routes.active)
    require(products.shape == routes.evidence.shape and np.isfinite(products).all(), "wrong chemistry")
    i = routes.owner[active]
    require(np.isfinite(routes.evidence[active]).all(), "unsupported raw precursor")
    raw = routes.evidence[active].astype(float)
    corrected = raw + products[active]
    count = np.log(routes.visible[active])
    adjusted = search.update(routes, products)
    stats = dict(
        routes=len(routes.group),
        active=len(active),
        represented=len(pos),
        unknown=int(routes.unknown.sum()),
        retained_owners=len(g.distinct),
        owners=g.n,
        changed=int(np.count_nonzero(routes.probability != adjusted.probability)),
        route_owners=data.sha(routes.owner),
        route_groups=data.sha(routes.group),
        visible=data.sha(routes.visible),
        matched=data.sha(pos),
    )
    require(np.array_equal(adjusted.active, routes.active), "inactive route changed")
    refs = {}
    for k, value in {
        "mass": raw,
        "raw": raw + count,
        "chemical": corrected,
        "corrected": corrected + count,
    }.items():
        maximum = np.full(g.n, -np.inf)
        np.maximum.at(maximum, i, value)
        normalizer = np.bincount(i, weights=np.exp(value - maximum[i]), minlength=g.n)
        full = np.zeros(len(routes.owner))
        full[active] = np.exp(value - maximum[i]) / normalizer[i]
        require(
            np.allclose(
                np.bincount(i, weights=full[active], minlength=g.n) + routes.unknown, 1, rtol=0, atol=1e-10
            )
            and (full[pos] > 0).all()
            and not full[~routes.active].any(),
            "lost active route mass",
        )
        if k in ("raw", "corrected"):
            expected = routes.probability if k == "raw" else adjusted.probability
            require(np.allclose(expected, full, rtol=1e-8, atol=1e-11), "raw chemistry mismatch")
        retained = np.bincount(g.owner, weights=full[pos], minlength=g.n)
        z = np.log(full[pos]) - np.log(retained[g.owner])
        refs[k] = SimpleNamespace(z=z, retained=retained, probability=full)
        stats[k] = dict(
            active=data.sha(full),
            support=data.sha(z),
            mass=float(retained.mean()),
            availability=float(retained[g.distinct].mean()),
            below_half=int((retained[g.distinct] < 0.5).sum()),
        )
    return pos, refs, stats


def restore(g, reference, routes, pos, post):
    """Restore the posterior over all active groups. Only represented groups can change."""
    total = reference.probability.copy()
    total[pos] = np.exp(post) * reference.retained[g.owner]
    require(
        np.allclose(
            np.bincount(routes.owner, weights=total, minlength=g.n) + routes.unknown, 1.0, rtol=0, atol=1e-10
        )
        and not total[~routes.active].any()
        and np.allclose(total[pos] / reference.retained[g.owner], np.exp(post), rtol=0, atol=1e-10),
        "inconsistent outside mass",
    )
    return total


def lift(g, raw, p, logprobability):
    """Single per-formula displacement with native within-formula logits."""
    original = p.formula - p.total[g.owner]
    score = raw.copy()
    score[g.pos] += (logprobability - original)[g.grp]
    updated = np.logaddexp.reduceat(score[g.pos], g.lo)
    require(
        np.isfinite(score).all()
        and np.allclose(updated - p.total[g.owner], logprobability, rtol=0, atol=1e-10)
        and np.allclose(score[g.pos] - updated[g.grp], p.score - p.formula[g.grp], rtol=0, atol=1e-10),
        "conditional structure changed",
    )
    return score


def alternatives(g, z, q, d):
    """Cross-formula posterior family. No structure identity or answer accessed."""
    out = {"half": logprob(g, q + 0.5 * d), "fixed": q, "trust": trust(g, q, d)}
    for pair in (True, False):
        for label, ea, er in (
            ("reader", 0.0, EPSILON),
            ("availability", EPSILON, 0.0),
            ("both", EPSILON, EPSILON),
        ):
            out[("pair_" if pair else "common_") + label] = update(g, z, q, d, ea, er, pair=pair)
    out["failed_availability"] = logprob(g, z + d)
    out["failed_both"] = z
    return out


def apply(menu, prices, routes, products, policy, extra):
    raw = prices["independent"]
    groups = menu.groups
    g = arrangement(groups)
    require(
        np.array_equal(groups >= 0, menu.sid >= 0)
        and np.array_equal(menu.scores, menu.gate)
        and policy in POLICIES,
        "wrong menu",
    )
    p0 = pg.probabilities(g, menu.scores)
    p = pg.probabilities(g, raw)
    q = p0.formula - p0.total[g.owner]
    d = p.formula - p0.formula
    pos, refs, stats = chemical(g, routes, products)
    physical = "chemical" if policy == "products" else "mass"
    background = refs[physical]
    z = background.z
    probs = alternatives(g, z, q, d)
    for key, v in refs.items():
        if key != physical:
            probs["both_" + key] = update(g, v.z, q, d, EPSILON, EPSILON, pair=True)
            probs["reference_" + key] = v.z
    if policy == "products":
        require(
            extra is not None and np.array_equal(extra["native"] + menu.scores, raw),
            "incorrect primary slopes",
        )
        moments = pg.moments(g, p, extra["primary_pressure"][g.pos].astype(float)[:, None])
        visible = moments.global_mean - pg.average(g, moments.by_formula, p0.pf, formulas=True)
        delta = np.maximum(0, visible[:, 0][g.owner])
        probs["adaptive"] = update(g, z, q, d, 0.0, 0.5 * delta / (1 + delta), pair=True)
        mixed = pg.probabilities(g, raw + extra["mix"])
        probs["marginal"] = mixed.formula - mixed.total[g.owner]
    result = {k: prices[k] for k in ("independent", "coupled", "hazard")}
    for name, v in probs.items():
        result[name] = lift(g, raw, p, v)
    other = pg.signed.formula.formula.adjust(groups, menu.scores, raw)
    result["agreement"] = other["agreement"]
    # Prior preservation uses the pre-reader owner's total instead of the reader's.
    anchored = result["fixed"].copy()
    anchored[g.pos] += (p0.total - p.total)[g.pos[0]]
    require(np.allclose(other["fixed"], anchored, atol=1e-10, rtol=0), "different prior preservation")
    # A different row constant can change tie rounding. Use the already issued baseline verbatim.
    result["fixed"] = other["fixed"]
    stats.update(
        reference=physical,
        restored=data.sha(restore(g, background, routes, pos, probs[PRIMARY])),
        pair_count=len(g.left),
        sid=data.sha(menu.sid),
        positions=data.sha(menu.positions),
        groups=data.sha(groups),
        input=data.sha(menu.scores),
        native=data.sha(menu.native),
        hashes={k: data.sha(v) for k, v in result.items()},
    )
    return result, stats


def release():
    run = source.direct.event.trial(source.MODEL)
    prices, menus, doc = source.direct.prices(run, source.FIT, source.CONTROL)
    record, tape = source.read(pg.signed.formula.PIN)
    proof = dict(
        schema="path-contamination.v1",
        fit=source.FIT,
        source=source.CONTROL,
        pressures=pg.signed.formula.PIN,
        chemistry=search.PIN,
        budgets=[EPSILON, BUDGET],
        primary=PRIMARY,
        modules={m.__name__: data.digest(m.__file__) for m in (pg, search, pg.signed.formula.formula)},
        script=data.digest(__file__),
        roles={},
        allow_promotion=False,
    )
    results = {}
    for role in ROLES:
        panel = search.obs.load(role, search.chemistry.PINS[role])
        owner = data.sha(panel.ids)
        require(
            doc["reports"][role]["owners"] == record["report"][role]["owners"] == owner
            and data.sha(menus[role]["products"].sid) == record["report"][role]["positions"]
            and data.sha(menus[role]["products"].groups) == record["report"][role]["groups"],
            "wrong owner or assignment order",
        )
        proof["roles"][role] = dict(owners=owner, raw=panel.sha256)
        extras = dict(zip((*source.ARMS, *source.PEER, *source.FIELDS), tape[role], strict=True))
        inc = search.adjustments(role, panel.routes)["products"]
        results[role] = {}
        for policy in POLICIES:
            change, stats = apply(
                menus[role][policy], prices[role][policy], panel.routes, inc, policy, extras
            )
            proof["roles"][role][policy] = stats
            results[role][policy] = change
        del panel
    return proof, results, menus


if __name__ == "__main__":
    require(not ROOT.exists() and not ROOT.is_symlink(), "previous issuance")
    with usage.Scope() as scope, threadpool_limits(limits=1):
        proof, _, _ = release()
        ROOT.mkdir()
        summary = dict(binding=proof, usage=usage.process(), scope=scope.report())
        with LOCK.open("x") as f:
            json.dump(summary, f, allow_nan=False, indent=2)
        print("issued", data.digest(LOCK), summary["usage"], summary["scope"])
