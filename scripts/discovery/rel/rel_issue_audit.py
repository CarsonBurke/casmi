"""Post-issue checks of search support, stored candidate identities and confidence transfer."""

from __future__ import annotations

import json

import numpy as np
from scipy.optimize import brentq

from casmi import chem, metric, usage
from scripts.discovery import (
    adaptive_issue,
    catalogue_replay,
    refit_catalogue_build,
    rel_bank,
    rel_issue,
    rel_issue_grade,
    rel_issue_oof,
    rel_issue_release,
)
from scripts.discovery.refit_model_data import require

EXCEPTIONS = ((32661968, 32662086), (32662088, 32662240), (37652557, 37652610), (37652676, 37653091))
MASS = (350, 550)
WIDTH = (128, 2048, 10000)
GAP = (0.25, 0.5, 1.0, 2.0, 4.0)


def boundary(sid, scores, tape, layout, starts):
    """Directly count rank at the selected boundary without calling any top-k algorithm."""
    for i, (lo, hi) in enumerate(zip(layout.scores[:-1], layout.scores[1:], strict=True)):
        row = np.asarray(tape[lo:hi])
        n = min(len(row), sid.shape[1])
        slots = sid[i, :n] - starts[i]
        require(np.array_equal(row[slots], scores[i, :n]), "score moved between physical rows")
        threshold = row[slots[-1]]
        last = np.count_nonzero(row > threshold) + np.count_nonzero(row[: slots[-1] + 1] == threshold)
        require(last == n, "higher-priority key outside the menu")


def identities(sid, ident):
    for lo in range(0, len(sid), 4096):
        rows = sid[lo : lo + 4096]
        live = rows[rows >= 0]
        require(np.array_equal(ident[live], live), "nonrepresentative selected")
    for left, right in EXCEPTIONS:
        require(not ((sid == left).any(1) & (sid == right).any(1)).any(), "duplicate certificate identity")


def conditional(scores, valid, target):
    """Population-optimal inverse temperature, for comparing the two recorded energy scales only."""
    live = target < scores.shape[1]
    raw = scores[live].astype(float)
    x = np.where(valid[live], raw - raw[:, :1], -np.inf)
    truth = x[np.arange(len(x)), target[live]].mean()
    grad_x = np.where(np.isfinite(x), x, 0.0)

    def slope(beta):
        p = np.exp(beta * x)
        return ((p * grad_x).sum(1) / p.sum(1)).mean() - truth

    beta = brentq(slope, 1e-4, 128, xtol=1e-7)

    def describe(b):
        norm = np.exp(b * x).sum(1)
        return dict(nll=np.log(norm).mean() - b * truth, confidence=(1 / norm).mean())

    return dict(beta=beta, raw=describe(1.0), best=describe(beta))


def _data(menu, labels):
    b = menu.bits.bank
    vectors = b.formula[b.group]
    mass = vectors @ chem.ELEMENT_MASSES
    atoms = vectors.sum(1) - vectors[:, chem.ELEMENT_INDEX["H"]]
    width = np.diff(b.off)[b.group]
    hit = labels.target < menu.sid.shape[1]
    z = menu.scores
    truth = z[np.arange(len(z)), np.where(hit, labels.target, 0)]
    greater, tied = metric.place(z, truth[:, None])
    above = (greater & menu.valid).sum(1)
    same = (tied & menu.valid).sum(1)
    first = hit * (above == 0) / same
    rr = metric.expected_rr(above, same - 1) * hit
    gap = z[:, 0] - z[:, 1]
    mass_bin, width_bin = np.digitize(mass, MASS), np.digitize(width, WIDTH)

    def summarize(mask):
        return dict(
            n=int(mask.sum()),
            absent=int((mask & ~labels.indexed).sum()),
            pruned=int((mask & labels.indexed & ~hit).sum()),
            reached=hit[mask].mean(),
            first=first[mask].mean(),
            rr=rr[mask].mean(),
            leader=z[mask, 0].mean(dtype=np.float64),
            gap=gap[mask & (width >= 2)].mean(dtype=np.float64),
        )

    groups = {
        "mass": [summarize(mass_bin == j) for j in range(len(MASS) + 1)],
        "width": [summarize(width_bin == j) for j in range(len(WIDTH) + 1)],
        "heavy": summarize(atoms > 48),
        "all": summarize(width > 0),
        "gap": [summarize((width >= 2) & (np.digitize(gap, GAP) == j)) for j in range(len(GAP) + 1)],
        "conditional": conditional(z, menu.valid, labels.target),
    }
    return groups, mass_bin * (len(WIDTH) + 1) + width_bin, rr


def read(role):
    if role == "fit":
        menu = rel_issue.load_fit()
        b, layout = rel_bank.open_bank()
        proof = rel_issue_oof.binding(rel_issue_release.OOF, b, layout)
        tape = rel_issue_oof.kernel.open_prices(rel_issue_oof.ROOT, rel_issue_release.TAPE, proof)[0]
    else:
        menu = rel_issue.load_receiver()
        b, layout = catalogue_replay.open_bank(catalogue_replay.RECEIPT_SHA)
        prices, proof = adaptive_issue.tape(rel_issue.RELEASE, rel_issue.STRUCTURE)
        tape = prices[proof["arms"].index("structure")]
    require(
        refit_catalogue_build.sha(refit_catalogue_build.ISO / "meta.json") == refit_catalogue_build.META,
        "changed isomer metadata",
    )
    boundary(menu.sid, menu.scores, tape, layout, b.rep_start[b.group])
    ident = refit_catalogue_build._read("ident")
    identities(menu.sid, ident)
    labels = rel_issue_grade.attach(menu)
    return _data(menu, labels)


def standardized(a, b):
    """Weight FIT strata by receiver owner counts on the same mass and width cells."""
    _, cells, rr = a
    _, other, y = b
    counts = np.bincount(cells, minlength=int(other.max()) + 1)
    require((counts[other] > 0).all(), "unmatched mass and width cell")
    rates = np.bincount(cells, weights=rr) / np.maximum(counts, 1)
    adjusted = rates[other].mean()
    return dict(fit=rr.mean(), receiver=y.mean(), adjusted=adjusted, remaining=y.mean() - adjusted)


if __name__ == "__main__":
    with usage.Scope() as scope:
        fit, receiver = read("fit"), read("receiver")
        result = dict(fit=fit[0], receiver=receiver[0], standardized=standardized(fit, receiver))
    print(json.dumps(dict(result, usage=usage.process(), scope=scope.report()), allow_nan=False))
