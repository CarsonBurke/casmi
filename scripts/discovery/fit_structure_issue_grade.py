"""Attach FIT outcomes only after the new Structure menu is sealed. Never a training sampler."""

from __future__ import annotations

import hashlib
import json
from statistics import NormalDist

import numpy as np

from casmi import metric, usage
from scripts.discovery import (
    fit_structure_audit,
    fit_structure_bank,
    fit_structure_issue,
    fit_structure_issue_release,
    panel_nested,
    rel_bank,
    rel_issue,
    rel_issue_grade,
)
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require


def _authenticate(menu):
    require(type(menu) is rel_issue.Menu and menu.role == "fit", "expected FIT-only menu")
    ref = fit_structure_issue.load_fit()
    require(
        ref.sha256 == menu.sha256
        and all(
            a.dtype == b.dtype and np.array_equal(a, b)
            for a, b in ((ref.owners, menu.owners), (ref.sid, menu.sid), (ref.scores, menu.scores))
        ),
        "changed FIT menu",
    )
    return ref.bits.bank


def attach(menu):
    """As rel_issue_grade.attach, with the direct-only parent authenticated."""
    bank = _authenticate(menu)
    slots = rel_bank.answers(bank)
    plan = panel_nested.Plan()
    axis = plan._a
    fit = axis.assignment[axis.family] != 0
    require(
        plan.sha256 == data.PLAN
        and np.array_equal(axis.owners[fit], menu.owners)
        and (slots < 0).sum() == 1790,
        "changed FIT role or witness",
    )
    arrays = (rel_issue_grade.identify(menu.sid, bank, slots), axis.family[fit], slots >= 0)
    provenance = (
        data.digest(__file__),
        data.digest(rel_issue_grade.__file__),
        menu.sha256,
        rel_bank.ANSWER_SHA,
    )
    pin = hashlib.sha256("".join((*provenance, *(data.sha(x) for x in arrays))).encode("ascii")).hexdigest()
    return rel_issue_grade.Labels(*(np.frombuffer(x.tobytes(), x.dtype) for x in arrays), pin)


def credits(menu, labels):
    """Bound temporary fp64 tie arrays independently of the owner count."""
    result = np.empty((len(menu.owners), 4))
    for i in range(0, len(result), 2048):
        block = slice(i, i + 2048)
        sid, scores, target = menu.sid[block], menu.scores[block], labels.target[block]
        valid = sid >= 0
        hit = target < sid.shape[1]
        price = scores[np.arange(len(target)), np.where(hit, target, 0)]
        above, tied = metric.place(scores, price[:, None])
        higher = (above & valid).sum(1)
        count = (tied & valid).sum(1)
        require((count > 0).all(), "invalid top positions")
        result[block] = np.column_stack(
            (
                hit,
                hit * (higher == 0) / count,
                hit * np.clip((metric.MAX_RANK - higher) / count, 0, 1),
                hit * metric.expected_rr(higher, count - 1),
            )
        )
    return result


def comparison(old, new, family, mask):
    n = int(mask.sum())
    diff = new[mask, 3] - old[mask, 3]
    keys, cluster = np.unique(family[mask], return_inverse=True)
    require(len(keys) >= 2, "too few families")
    mean = diff.mean()
    residual = np.bincount(cluster, diff - mean)
    se = np.sqrt(len(keys) / (len(keys) - 1) * (residual @ residual)) / n
    radius = NormalDist().inv_cdf(1 - 0.05 / (2 * 3)) * se
    return dict(
        n=n,
        families=len(keys),
        old=old[mask].mean(0).tolist(),
        new=new[mask].mean(0).tolist(),
        delta=float(mean),
        simultaneous95=[float(mean - radius), float(mean + radius)],
    )


def matched(group, indexed, touched, change):
    """Overlap-weighted contrast within a formula and scoring producer."""
    use = group[indexed]
    n = np.bincount(use)
    m = np.bincount(use, weights=touched[indexed], minlength=len(n))
    common = (m > 0) & (m < n)
    centered = touched[indexed] - m[use] / n[use]
    weight = centered @ centered
    require(weight > 0, "no within-draw overlap")
    return dict(
        groups=int(common.sum()),
        owners=int(n[common].sum()),
        sampled=int(m[common].sum()),
        delta=float((centered @ change[indexed]) / weight),
    )


def margin(menu, target):
    """Truth minus the best incorrect price, only where both exist."""
    rows = np.arange(len(target))
    valid = (target < menu.sid.shape[1]) & (menu.sid[:, 1] >= 0)
    price = menu.scores[rows, np.where(valid, target, 0)].astype(float)
    rival = menu.scores[rows, (target == 0).astype(int)]
    return np.where(valid, price - rival, np.nan)


def run():
    current = fit_structure_issue.load_fit()
    previous = rel_issue.load_fit()
    require(np.array_equal(current.owners, previous.owners), "different FIT roster")
    target = attach(current)
    baseline = rel_issue_grade.attach(previous)
    require(
        np.array_equal(target.family, baseline.family) and np.array_equal(target.indexed, baseline.indexed),
        "witness or family mismatch",
    )
    slots = rel_bank.answers(current.bits.bank)
    touched = np.zeros(len(slots), bool)
    route = np.full(len(slots), -1, np.int32)
    for k in (0, 1):
        draws = fit_structure_bank.read(k, fit_structure_issue_release.SUPPORT)
        contact = fit_structure_audit.contact(draws, slots) > 0
        donors = np.searchsorted(current.owners, draws.owners)
        require(
            contact.sum() == (7958, 7927)[k]
            and not contact[donors].any()
            and (route[donors] == -1).all()
            and not (touched & contact).any(),
            "unexpected exposure",
        )
        route[donors] = 1 - k
        touched |= contact
        del draws
    old = credits(previous, baseline)
    fresh = credits(current, target)
    require(
        (route >= 0).all()
        and data.sha(route.astype(np.uint8)) == fit_structure_issue.ROUTES
        and abs(old[:, 3].mean() - 0.47198598) < 1e-8,
        "different baseline or mixed roles",
    )
    gap = margin(current, target.target) - margin(previous, baseline.target)
    common = np.isfinite(gap)
    return dict(
        menu=current.sha256,
        labels=target.sha256,
        agree=float(np.mean(current.sid[:, 0] == previous.sid[:, 0])),
        hits=int(fresh[:, 0].sum()),
        misses=int((~target.indexed).sum()),
        matched=matched(
            2 * current.bits.bank.group + route, target.indexed, touched, fresh[:, 3] - old[:, 3]
        ),
        margin_change={
            name: dict(n=int(mask.sum()), change=float(gap[mask].mean()))
            for name, mask in (("touched", common & touched), ("other", common & ~touched))
        },
        measures=["retained", "first", "paid", "rr25"],
        groups={
            name: comparison(old, fresh, target.family, mask)
            for name, mask in (("all", touched | ~touched), ("touched", touched), ("other", ~touched))
        },
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        report = run()
    print(json.dumps(dict(**report, usage=usage.process(), scope=scope.report()), allow_nan=False))
