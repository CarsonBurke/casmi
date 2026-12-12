"""Freeze admission decisions with original shared physical values for sensitivity analysis."""

from __future__ import annotations

import json

import numpy as np

from casmi import metric, usage
from scripts.discovery import selection_physical_issue as strict
from scripts.discovery import selection_physical_parity as parity
from scripts.discovery.refit_model_data import digest, require, sha
from scripts.discovery.refit_model_grade import credit

inputs = strict.inputs
gate = strict.gate
ROOT = strict.ROOT
PARITY = "3640077c1dcd2eac461faba65c6447105e34d61c73d197eebb3c42d9f977235d"
BOXES = (0.001, 0.01)
COMPARISONS = strict.COMPARISONS


def splice(effects, take, owner, slot, projected, sid, audit):
    """Authorize fresh positions only. Replayed controls are retained exclusively as evidence."""
    p, q = inputs.selected(sid, take, slot.shape[1])
    require(
        np.array_equal(owner, p)
        and np.array_equal(slot, q)
        and effects.shape == (2, *take.shape)
        and projected.shape == (2, *slot.shape)
        and projected.dtype == effects.dtype == np.float32
        and np.isfinite(projected).all()
        and not projected[:, slot < 0].any(),
        "changed projection",
    )
    i, j = np.nonzero(slot >= 0)
    row, col = owner[i], slot[i, j]
    source = take[row, col]
    keep = source >= 0
    require(
        sha(effects[:, row[keep], source[keep]]) == audit["stable"]
        and sha(projected[:, i[keep], j[keep]]) == audit["projected"],
        "different control audit",
    )
    added = ~keep
    require(
        np.array_equal(np.flatnonzero((sid >= 0) & (take < 0)), row[added] * take.shape[1] + col[added]),
        "lost admission",
    )
    result = np.zeros_like(effects)
    r, c = np.nonzero(take >= 0)
    result[:, r, c] = effects[:, r, take[r, c]]
    result[:, row[added], col[added]] = projected[:, i[added], j[added]]
    return result


def movement(groups, nominal, mix, fresh, eps):
    """Bound changes to group and owner partition shifts under independent ±eps channels.

    If only fresh logits move by at most t, log Z changes by at most
    log(1 + P(fresh) expm1(t)). The upper excursion dominates the lower one
    by convexity. Native logits have t=eps, integrated logits t=2eps.
    """
    row, col = np.nonzero(groups >= 0)
    _, inv = np.unique(np.stack((row, groups[row, col]), axis=1), axis=0, return_inverse=True)
    inv = inv.ravel()
    changed = fresh[row, col].astype(np.float64)
    z = nominal[row, col]
    m = z + mix[row, col]

    def excursion(index, value, width):
        maximum = np.full(index.max(initial=-1) + 1, -np.inf)
        np.maximum.at(maximum, index, value)
        w = np.exp(value - maximum[index])
        affected = np.bincount(index, w * changed)[index] / np.bincount(index, w)[index]
        return np.log1p(affected * np.expm1(width))

    local, common = np.zeros((2, *groups.shape))
    for out, ids in ((local, inv), (common, row)):
        out[row, col] = excursion(ids, z, eps) + excursion(ids, m, 2 * eps)
    return local, common


def bounds(groups, scores, target, fresh, eps, *, nominal=None, mix=None):
    """Outer bounds on RR, first and paid credit. Each missing answer always earns zero."""
    n, k = groups.shape
    valid = groups >= 0
    hit = target < k
    require(
        scores.shape == fresh.shape == groups.shape
        and target.shape == (n,)
        and (target >= 0).all()
        and (target <= k).all()
        and valid[np.flatnonzero(hit), target[hit]].all()
        and not fresh[~valid].any()
        and fresh.dtype == bool
        and np.isfinite(scores).all()
        and np.isfinite(eps)
        and eps >= 0
        and ((nominal is None) == (mix is None)),
        "invalid uncertainty inputs",
    )
    i, j = np.arange(n), np.minimum(target, k - 1)
    truth = scores[i, j, None]
    margin = scores - truth
    z = float(eps) * fresh
    perturbation = z + z[i, j, None]
    radius = z[i, j, None]
    if nominal is not None:
        local, common = movement(groups, nominal, mix, fresh, eps)
        same = groups == groups[i, j, None]
        # Common shifts cancel exactly in score differences. They still affect the tie width.
        perturbation += np.where(same, 0, local + local[i, j, None])
        radius += local[i, j, None] + common[i, j, None]
    high = metric.TIE_RTOL * np.maximum(1, np.abs(truth) + radius)
    low = metric.TIE_RTOL * np.maximum(1, np.abs(truth) - radius)
    rival = valid & hit[:, None] & (np.arange(k) != j[:, None])

    def extreme(gap, upper, lower):
        above = rival & (gap > upper)
        tied = rival & ~above & (gap >= -lower)
        return credit(np.where(hit, above.sum(1), metric.MAX_RANK), tied.sum(1))

    return extreme(margin + perturbation, low, high), extreme(margin - perturbation, high, low)


def project():
    path = ROOT / "parity.json"
    require(path.absolute() == path.resolve() and digest(path) == PARITY, "unverified control comparison")
    evidence = json.loads(path.read_bytes())["report"]
    require(
        evidence["script"] == digest(parity.__file__)
        and evidence["inputs"] == strict.run.PIN
        and evidence["effects"] == strict.PIN,
        "contradictory control comparison",
    )
    controls = gate.load(inputs.ISSUE)
    owner, slot, request, coverage = inputs.demands(controls)
    o, p, sid, delta = strict.run.load(strict.PIN)
    require(
        np.array_equal(owner, o) and np.array_equal(slot, p) and np.array_equal(request, sid),
        "price inputs changed",
    )
    d = gate.schema.load(gate.TABLE).dense()
    results = {}
    locked = {}
    start = 0
    for role in inputs.ROLES:
        (old, effects, _, owners), fresh, stable = controls[role]
        take = gate.offers.ext.alignment(old, fresh)
        this = (owner >= start) & (owner < start + len(old.sid))
        channels = splice(
            effects,
            take,
            owner[this] - start,
            slot[this],
            delta[:, this],
            fresh.sid,
            evidence["audits"][role],
        )
        baseline = fresh.scores - gate.schema.density.project(d, fresh.groups)
        new = dict(
            admitted=fresh.scores,
            new_density=fresh.scores + channels[0],
            new_both=gate.path_marginal.prices(fresh.groups, fresh.scores, channels),
            support=baseline + channels[0],
            support_activity=gate.path_marginal.prices(fresh.groups, baseline, channels),
        )
        row, col = np.nonzero(take >= 0)
        error = float(
            np.max(abs(new["support"][row, col] - stable["native"][row, take[row, col]]), initial=0)
        )
        require(
            error < 1e-10 and all(np.isfinite(a).all() and not a[~fresh.valid].any() for a in new.values()),
            "shared price changed",
        )
        results[role] = (old, fresh, stable, new, channels, take)
        locked[role] = dict(
            owners=owners,
            old=sha(old.sid),
            fresh=sha(fresh.sid),
            effects=sha(channels),
            support=coverage[role],
            shared=len(row),
            shared_error=error,
            prices={k: sha(x) for k, x in {**stable, **new}.items()},
        )
        start += len(old.sid)
    doc = dict(
        sources=[inputs.ISSUE, strict.run.PIN, strict.PIN, PARITY],
        producer=digest(__file__),
        roles=locked,
        boxes=list(BOXES),
        comparisons=[list(x) for x in COMPARISONS],
        allow_promotion=False,
    )
    return results, doc


def load(pin):
    path = ROOT / "stability.json"
    require(path.absolute() == path.resolve() and digest(path) == pin, "different physical decisions")
    data = json.loads(path.read_bytes())
    results, doc = project()
    require(doc == data["release"], "changed issued policy")
    return results, doc


if __name__ == "__main__":
    with usage.Scope() as scope:
        _, doc = project()
    path = ROOT / "stability.json"
    with path.open("x") as f:
        json.dump(
            dict(release=doc, scope=scope.report(), usage=usage.process()), f, indent=2, allow_nan=False
        )
    print(
        digest(path),
        [(v["shared"], v["shared_error"]) for v in doc["roles"].values()],
        usage.process(),
        scope.report(),
    )
