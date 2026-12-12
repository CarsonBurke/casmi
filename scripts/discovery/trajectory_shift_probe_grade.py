"""Conditional discrimination among alternatives with identical measured peak coverage."""

from __future__ import annotations

import numpy as np

from scripts.discovery import round_grade
from scripts.discovery import trajectory_shift_prices as issued
from scripts.discovery.refit_model_data import require


def questions(m, slots, signature, fit_sid, clear, heavy):
    """Hold the exact support fixed. Exclude the answer from every rival mask."""
    n, k = m.sid.shape
    require(
        fit_sid.ndim == 1
        and fit_sid.dtype.kind == "i"
        and np.all(fit_sid >= 0)
        and np.all(np.diff(fit_sid) > 0)
        and signature.shape == m.sid.shape == m.groups.shape
        and np.array_equal(m.valid, signature >= 0)
        and clear.shape == heavy.shape == slots.shape == (n,)
        and clear.dtype == heavy.dtype == bool
        and slots.dtype.kind == "i"
        and np.all((slots >= 0) & (slots <= k)),
        "invalid transfer exposure",
    )
    hit = slots < k
    i = np.arange(n)
    j = np.minimum(slots, k - 1)
    require(m.valid[i[hit], j[hit]].all(), "missing truth")
    rivals = hit[:, None] & m.valid & (np.arange(k) != j[:, None]) & (m.groups == m.groups[i, j, None])
    same = rivals & (signature == signature[i, j, None])
    pos = fit_sid.searchsorted(m.sid)
    new = m.valid.copy()
    inside = m.valid & (pos < len(fit_sid))
    new[inside] = m.sid[inside] != fit_sid[pos[inside]]
    strict = clear & new[i, j] & hit
    both = strict[:, None] & new
    return dict(
        formula=rivals,
        same=same,
        different=rivals & ~same,
        same_clear=same & clear[:, None],
        same_clear_new_truth=same & strict[:, None],
        same_clear_new_both=same & both,
        same_heavy=same & heavy[:, None],
        same_heavy_clear_new_both=same & heavy[:, None] & both,
    )


def summarize(i, t, mask, values, family, pairs, *, draws=8192):
    """The restricted NLL counts each owner once, with its truth and all eligible rivals."""
    n = int(len(i))
    if not n:
        return dict(n=0)
    require(mask[i].any(1).all() and not mask[i, t].any(), "unsigned rival support")
    rows = mask[i]
    size = rows.sum(1)
    nll = {}
    estimates = {}
    for key, z in values.items():
        gap = z[i, t, None] - z[i]
        opponents = np.where(rows, -gap, -np.inf)
        hardest = opponents.max(1)
        terms = np.logaddexp.reduce(opponents, axis=1, initial=0.0)
        nll[key] = terms
        votes = (gap > 1e-5) + 0.5 * (abs(gap) <= 1e-5)
        estimates[key] = dict(
            nll=float(terms.mean()),
            first=float(((hardest < -1e-5) + 0.5 * (abs(hardest) <= 1e-5)).mean()),
            pairwise=float(((votes * rows).sum(1) / size).mean()),
        )
    clusters = int(len(np.unique(family[i])))
    changes = {}
    if clusters > 1:
        matrix = np.column_stack([nll[a] - nll[b] for a, b in pairs])
        _, ci = round_grade.intervals(family[i], matrix[..., None], draws=draws)
        changes = {
            f"{a} - {b}": dict(delta=float(matrix[:, j].mean()), simultaneous95=ci[j, 0].tolist())
            for j, (a, b) in enumerate(pairs)
        }
    return dict(n=n, families=clusters, pairs=int(size.sum()), scores=estimates, contrasts=changes)


def grade(m, scores, mask, slots, family, *, pairs=issued.PAIRS, draws=8192):
    n, k = m.sid.shape
    require(
        "scalar" in scores and all(x.shape == (n, k) and np.isfinite(x).all() for x in scores.values()),
        "different score support",
    )
    # The exact same nominal top two in the retained answer's formula
    # under the unperturbed scalar model are used for all interventions.
    live = mask["formula"].copy()
    hit = np.flatnonzero(slots < k)
    live[hit, slots[hit]] = True
    best = np.argsort(np.where(live, -scores["scalar"], np.inf), axis=1, kind="stable")[:, :2]
    retained = (best == slots[:, None]).any(1)
    allowed = np.zeros_like(live)
    allowed[np.arange(n)[:, None], best] = retained[:, None]
    report = {}
    for key, questions_ in mask.items():
        for rule, grid in (("group", questions_), ("leaders", questions_ & allowed)):
            owners = np.flatnonzero(grid.any(1))
            report.setdefault(rule, {})[key] = summarize(
                owners, slots[owners], grid, scores, family, pairs, draws=draws
            )
    return report
