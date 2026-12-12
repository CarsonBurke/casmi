"""Bound unseen joint effects from six source masses without revisiting the raw catalogue."""

from __future__ import annotations

import argparse
import json
from types import SimpleNamespace

import numpy as np

from casmi import usage
from scripts.discovery import fit_rare as rare
from scripts.discovery import fit_rare_grade as supplied
from scripts.discovery import fit_rare_issue as issue
from scripts.discovery import fit_routes_menu, fit_routes_target
from scripts.discovery import fit_structure_issue_grade as judge
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

MENU = "076c1962467efb9d15576b1e217f63fabde3974637fc2c976b2b00d8e7f135ba"
ARMS = ("partial", "lipid_zero", "erased")
BITS = rare.BITS.astype(bool)
SENSITIVITY = 1e-5


def marginals(logz, retained, complete):
    """Residual lower/upper mass, measured in units of the stored total.

    Both total and each of the six source masses are rounded separately. The
    resulting box is enlarged by a predeclared tolerance on the streaming sum.
    A non-full menu has no omitted competitors, even if the estimates differ.
    """
    require(
        logz.shape == retained.shape == (len(complete), 7)
        and np.isfinite(logz[:, 0]).all()
        and not (np.isnan(logz) | np.isposinf(logz)).any()
        and np.all(retained >= 0)
        and (retained[:, 1:] <= retained[:, :1] + 1e-12).all(),
        "inconsistent source measurements",
    )
    u = np.where(np.isfinite(logz), np.abs(logz), 0).astype(np.float32)
    err = np.spacing(u).astype(float) * 0.5 + SENSITIVITY
    x = logz.astype(float) - logz[:, :1]
    lower = np.maximum(np.exp(x - err) - retained, 0)
    upper = np.exp(x + err) - retained
    upper[:, 1:] = np.minimum(upper[:, 1:], upper[:, :1])
    require((lower <= upper).all() and not lower[complete].any(), "inconsistent residual masses")
    lower[complete] = upper[complete] = 0
    return lower, upper


def envelope(lower, upper, cutoff, shifts):
    """Bound shifted omitted mass and largest omitted weight, one fold at a time.

    Complementing every negatively shifted bit makes the product expansion
    positive. The Fréchet bounds on each subset intersection then give valid
    simultaneous bounds on the expansion without any independence assumption.
    """
    require(
        shifts.shape == (64,)
        and lower.shape == upper.shape == (len(cutoff), 7)
        and np.all((lower >= 0) & (lower <= upper))
        and np.all(upper[:, 1:] <= upper[:, :1]),
        "invalid source box",
    )
    delta = shifts[1 << np.arange(6)]
    require(np.max(np.abs(shifts - rare.BITS @ delta)) < 1e-10, "nonadditive intervention")
    total_lo, total_hi = lower[:, :1], upper[:, :1]
    lo, hi = lower[:, 1:], upper[:, 1:]
    lpos = np.where(delta >= 0, lo, np.maximum(total_lo - hi, 0))
    hpos = np.where(delta >= 0, hi, total_hi - lo)
    factors = np.where(BITS, np.expm1(np.abs(delta)), 1.0).prod(1)
    left = total_lo[:, 0].copy()
    right = total_hi[:, 0].copy()
    for bits, weight in zip(BITS[1:], factors[1:], strict=True):
        if weight > 0:
            left += weight * np.maximum(lpos[:, bits].sum(1) - (bits.sum() - 1) * total_hi[:, 0], 0)
            right += weight * hpos[:, bits].min(1)
    base = np.exp(np.minimum(delta, 0).sum())

    # The largest unseen individual cannot exceed any one of the component
    # masses that contains it or the price of the last retained structure.
    best = np.zeros(len(cutoff))
    off = total_hi - lo
    for bits, multiplier in zip(BITS, np.exp(shifts), strict=True):
        possible = np.minimum(cutoff, total_hi[:, 0])
        for j, present in enumerate(bits):
            possible = np.minimum(possible, (hi if present else off)[:, j])
        best = np.maximum(best, possible * multiplier)
    return left * base, right * base, best


def support(menu, labels):
    n, k = menu.sid.shape
    logz = menu.mass
    prices = np.where(menu.valid, menu.scores, -np.inf)
    w = np.exp(prices - logz[:, :1])
    mass = np.zeros((n, 7))
    mass[:, 0] = w.sum(1)
    exposed = np.isfinite(logz[:, 1:])
    available = np.zeros_like(exposed)
    for bit in range(6):
        marked = (menu.flags & (1 << bit)) != 0
        mass[:, bit + 1] = np.sum(w, axis=1, where=marked)
        available[:, bit] = marked.any(1)
    require(not (available & ~exposed).any(), "retained flag absent in full projection")
    lower, upper = marginals(logz, mass, ~menu.valid[:, -1])
    q = np.exp(logz[:, 1:].astype(float) - logz[:, :1]).clip(0, 1)
    require(np.all(mass[:, 0] > 0), "empty menu")
    kept = mass[:, 1:] / mass[:, :1]
    hit = np.flatnonzero(labels.target < k)
    truth = rare.BITS[menu.flags[hit, labels.target[hit]]]
    excluded = (1 - mass[:, 0]).clip(min=0)
    result = dict(
        exposed=exposed.sum(0).tolist(),
        available=available.sum(0).tolist(),
        entirely_pruned=np.where(available, 0, q).sum(0).tolist(),
        expected=q.sum(0).tolist(),
        expected_retained=mass[:, 1:].sum(0).tolist(),
        expected_given_retained=kept.sum(0).tolist(),
        expected_given_hit=kept[hit].sum(0).tolist(),
        reached=truth.sum(0).astype(int).tolist(),
        cooccur=(truth.T @ truth).astype(int).tolist(),
        excluded_mean=float(excluded.mean()),
        excluded_p50_p90_p99_max=np.quantile(excluded, (0.5, 0.9, 0.99, 1)).tolist(),
        excluded_above_tenth=int((excluded > 0.1).sum()),
    )
    return result, prices, mass[:, 0], lower, upper, w[:, -1]


def changed(menu, labels, shifts, old_rr, price, kept, lower, upper, cutoff):
    fold = labels.folds - 1
    adjusted = price + shifts[fold[:, None], menu.flags]
    row = np.arange(len(price))
    top = adjusted.argmax(1)
    new_kept = np.exp(adjusted - menu.mass[:, :1]).sum(1)
    left, right, unseen = np.zeros((3, len(row)))
    for k in range(len(shifts)):
        take = fold == k
        left[take], right[take], unseen[take] = envelope(lower[take], upper[take], cutoff[take], shifts[k])
    require((left <= right + 1e-12).all(), "inverted mass interval")
    low = np.log((new_kept + left) / (kept + upper[:, 0]))
    high = np.log((new_kept + right) / (kept + lower[:, 0]))
    hit = labels.target < menu.sid.shape[1]
    shift = shifts[fold[hit], menu.flags[hit, labels.target[hit]]]
    witness = np.exp(adjusted[row, top] - menu.mass[:, 0])
    possibly_unseen = witness <= unseen
    retained = judge.credits(SimpleNamespace(owners=menu.owners, sid=menu.sid, scores=adjusted), labels)
    return dict(
        fixed_credit=retained.mean(0).tolist(),
        fixed_contrast=supplied.interval(retained[:, 3] - old_rr, labels.family, len(ARMS)),
        changed_retained_first=int(np.sum(top != 0)),
        strict_first_changes=int(np.sum(adjusted[row, top] > adjusted[:, 0])),
        possible_new_from_tail=int(possibly_unseen.sum()),
        possible_first_changes=int(np.sum(possibly_unseen | (top != 0))),
        full_delta_log_normalizer=[float(low.mean()), float(high.mean())],
        full_retained_answer_delta_nll=[float((v[hit] - shift).mean()) for v in (low, high)],
        fixed_retained_answer_delta_nll=float((np.log(new_kept[hit] / kept[hit]) - shift).mean()),
        full_tail_mass=[float((v / (new_kept + v)).mean()) for v in (left, right)],
    )


def grade(pin):
    tape, doc = issue.load(supplied.PIN)
    labels = fit_routes_target.load(pin)
    require(labels.menu == MENU, "wrong target issuer")
    menu = fit_routes_menu.load(MENU)
    datafile = fit_routes_menu.ROOT / "receipt.json"
    proposal = json.loads(datafile.read_bytes())["binding"]["proposal"]
    require(
        data.digest(datafile) == MENU
        and proposal["prior"] == issue.FIT
        and proposal["donor_menu"] == doc["menu"]
        and data.sha(menu.owners) == doc["owners"]
        and np.array_equal(labels.folds, tape.folds)
        and not tape.shifts[:, 0].any(),
        "different priors or owners",
    )
    base, *tails = support(menu, labels)
    old = judge.credits(menu, labels)
    interventions = {
        name: changed(menu, labels, tape.shifts[:, rare.ARMS.index(name)], old[:, 3], *tails) for name in ARMS
    }
    return dict(
        tape=supplied.PIN,
        targets=pin,
        menu=MENU,
        roles=len(labels.target),
        families=len(np.unique(labels.family)),
        fields=doc["binding"]["fields"],
        tolerance=SENSITIVITY,
        support=base,
        baseline=old.mean(0).tolist(),
        changes=interventions,
        grader=data.digest(__file__),
        sources={
            m.__name__: data.digest(m.__file__)
            for m in (supplied, issue, rare, judge, fit_routes_menu, fit_routes_target)
        },
        allow_promotion=False,
        allow_evaluation=False,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("targets")
    args = cli.parse_args()
    with usage.Scope() as scope:
        result = grade(args.targets)
    result.update(usage=usage.process(), scope=scope.report())
    path = issue.ROOT / "raw.json"
    with path.open("x") as out:
        json.dump(result, out, indent=2, allow_nan=False)
    print(data.digest(path), result["usage"], result["scope"])
    print(result["support"])
    for name, values in result["changes"].items():
        print(name, values)
