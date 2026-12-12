"""Test acquired precision at the endpoints of signed predictions.

No refit or new decision rule. The signed untempered branch exposes the
reaction evidence before the multiplier. Contrast its directional score
derivative against the achieved change in conditional likelihood.
"""

from __future__ import annotations

import argparse
import json
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import event_grade as grade
from scripts.discovery import path_alias_grade as audit
from scripts.discovery import scan_marks_grade as old
from scripts.discovery import yield_reissue
from scripts.discovery.refit_model_data import require, sha


def norm(x):
    return np.sqrt(np.einsum("ij,ij->i", x, x))


def powers(base, erased, issued):
    """Estimate positive powers without targets, allowing for FP32 rounding.

    Centering removes per-owner additive shifts. If a = erasure minus
    offset and b = scaled minus offset, rounding of the final multiplier
    and the two additions bounds ||b - true_power * a|| <= c0 + power*c1.
    Projection onto a then gives a bracket for the power when ||a|| > c1.
    """
    require(base.dtype == erased.dtype == issued.dtype == np.float32, "wrong precision")
    x, y = (old.centered(z, base) for z in (erased, issued))
    ok = np.isfinite(base)
    a, b = (np.where(ok, z, 0).astype(float) for z in (erased, issued))
    eps = np.finfo(np.float32).eps
    r = norm(x)
    projection = np.einsum("ij,ij->i", x, y)
    parallel = np.divide(projection, r, out=np.zeros_like(r), where=r > 0)
    estimate = np.divide(parallel, r, out=np.zeros_like(r), where=r > 0)
    c1 = 2 * eps * norm(a)
    c0 = 2 * eps * (norm(b) + norm(b - np.where(ok, base, 0)))
    resolved = r > c1
    lower, upper = np.zeros(len(r)), np.full_like(r, np.inf)
    lower[resolved] = np.maximum(0, (parallel[resolved] - c0[resolved]) / (r[resolved] + c1[resolved]))
    upper[resolved] = (parallel[resolved] + c0[resolved]) / (r[resolved] - c1[resolved])
    residual = norm(y - estimate[:, None] * x)
    require(
        (upper[resolved] > 0).all()
        and (residual[resolved] <= c0[resolved] + upper[resolved] * c1[resolved]).all(),
        "not a common positive power on this menu",
    )
    return SimpleNamespace(value=estimate, lower=lower, upper=upper, resolved=resolved, residual=residual)


def derivatives(erased, scaled, target):
    """Exact conditional NLL directional derivatives along the actual score change."""
    ok = np.isfinite(erased)
    n, k = ok.shape
    require(
        np.array_equal(ok, np.isfinite(scaled))
        and target.shape == (n,)
        and ((target >= 0) & (target <= k)).all(),
        "nonmatching alternatives",
    )
    hit = target < k
    row = np.flatnonzero(hit)
    col = target[row]
    require(ok[row, col].all(), "incorrect retained answers")
    a, b = (z[row].astype(float) for z in (erased, scaled))
    delta = np.zeros_like(a)
    np.subtract(b, a, out=delta, where=ok[row])
    out = np.zeros((n, 3))
    local = np.arange(len(row))
    for sign, z in ((-1, a), (1, b)):
        z -= z.max(1)[:, None]
        mass = np.exp(z)
        total = mass.sum(1)
        out[row, 1 + sign] = np.einsum("ij,ij->i", mass, delta) / total - delta[local, col]
        out[row, 1] += sign * (np.log(total) - z[local, col])
    require((np.diff(out, axis=1) >= -1e-10).all(), "nonconvex conditional log loss")
    return out


def summarize(change, rr, use):
    if not use.any():
        return dict(n=0)
    before, achieved, after = change[use].T
    return dict(
        n=len(before),
        derivatives=[before.mean(), after.mean()],
        nll=achieved.mean(),
        rr=rr[use].mean(),
        helpful_at_start=(before < 0).mean(),
        improved=(achieved < 0).mean(),
        crossed_minimum=((before < 0) & (after > 0)).mean(),
        helpful_at_end=(after < 0).mean(),
    )


def inspect(p, tape, base, arm):
    names = tape.arms
    unscaled, issued = (tape.logits[names.index(k)] for k in ("erased", arm))
    power = powers(base.transfer, unscaled, issued)
    reliable = power.resolved & (power.lower > 0) & (power.upper < 1.01 * power.lower)
    report = dict(
        identified=int(power.resolved.sum()),
        reliable=int(reliable.sum()),
        max_residual=float(power.residual[power.resolved].max(initial=0)),
        quantiles=np.quantile(power.value[reliable], [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1]).tolist()
        if reliable.any()
        else [],
    )
    masks = dict(
        informative=reliable & ((power.upper < 1) | (power.lower > 1)),
        attenuate=reliable & (power.upper < 1),
        increase=reliable & (power.lower > 1),
    )
    eligible = p.metrics.count > 0
    for suffix in ("", "_joint"):
        i, j = (names.index(k + suffix) for k in ("erased", arm))
        delta = derivatives(tape.logits[i], tape.logits[j], p.target)
        m = p.metrics
        nll = m.risk[:, j, :2] - m.risk[:, i, :2]
        require(np.allclose(delta[:, 1], nll[:, 0] - nll[:, 1], rtol=1e-10, atol=1e-10), "changed exact loss")
        d = m.rank[:, j, 0] - m.rank[:, i, 0]
        report["joint" if suffix else "transfer"] = {
            k: summarize(delta, d, eligible & v) for k, v in masks.items()
        }
    return report, power.value, reliable


def run(role, pin):
    from scripts.discovery import conditional_precision_issue as trial

    ref = grade.context.reference(role)
    prior, parent = audit.reopen(old.scan, role, old.PINS[old.scan][role], ref)
    doc, tape = audit.reopen(trial, role, pin, ref)
    require(prior["fit"] == trial.PARENT and doc["primary"] == "stability - quality", "wrong reference")
    p = grade.population(role, tape, ref)
    require(sha(p.target) == ref["target"] and sha(p.family) == ref["family"], "changed role")
    lexical = None
    if role == "historical":
        history = grade.live.inputs.load(ref["menu"])
        lexical = history.keys[history.selected()]
        del history
    replay = {}
    for key in ("quality", "quality_joint"):
        replay[key] = yield_reissue.positions(
            parent.logits[parent.arms.index(key)], tape.logits[tape.arms.index(key)], p.target, lexical
        )
    del parent
    base = grade.old.cleavage_base.load(role)
    require(base.menu == ref["menu"] and base.sha256 == ref["offsets"], "changed offset")
    a, x, known = inspect(p, tape, base, "stability")
    b, y, other = inspect(p, tape, base, "exchange")
    both = known & other
    comparison = dict(n=int(both.sum()))
    if both.any():
        comparison.update(
            exchange_larger=(y[both] > x[both]).mean(),
            sign_disagreement=((x[both] - 1) * (y[both] - 1) < 0).mean(),
            mean_absolute_delta=np.abs(y[both] - x[both]).mean(),
        )
    return dict(replay=replay, stability=a, exchange=b, comparison=comparison)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=grade.ROLE)
    parser.add_argument("--grade", required=True)
    args = parser.parse_args()
    with usage.Scope() as scope, threadpool_limits(limits=1):
        result = run(args.role, args.grade)
    print(json.dumps(result, allow_nan=False))
    print(usage.process(), scope.report())
