"""Audit public-count directions in fixed, adjacent same-formula Structure contests."""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from casmi import usage
from scripts.discovery import refit_model_data as data
from scripts.discovery import rel_issue, rel_issue_grade, rel_live_inputs, round_grade, transfer_prior
from scripts.discovery.refit_model_data import require

DEPTH = 24
LEFT = np.arange(0, DEPTH, 2)
COST = 1 / (LEFT + 1) - 1 / (LEFT + 2)
FIELDS = (*transfer_prior.NAMES, "curated_total", "has_any")
CONTESTS = ("adjacent", "first", "close")


@dataclass(frozen=True, slots=True)
class Plan:
    valid: np.ndarray
    eligible: np.ndarray
    direction: np.ndarray


def contests(public, scores, valid, *, formula=None):
    """Choose pairs before reading answers. Each public column gets a separate vote.

    The receiver inventory is supplied for every owner, so its rivals already
    share a composition. Historical menus require a known exact formula match.
    """
    n, k = valid.shape
    require(
        k >= DEPTH + 1
        and scores.shape == valid.shape
        and valid.dtype == bool
        and public.shape == (n, k, len(transfer_prior.NAMES))
        and np.isfinite(public).all()
        and np.isfinite(scores[valid]).all()
        and not public[~valid].any()
        and (public >= 0).all()
        and not (valid[:, 1:] & ~valid[:, :-1]).any()
        and not ((scores[:, 1:] > scores[:, :-1]) & valid[:, 1:]).any(),
        "wrong support or order",
    )
    head = public[:, :DEPTH]
    known = head.any(-1)
    eligible = known[:, ::2] & known[:, 1::2]
    if formula is not None:
        require(formula.shape == valid.shape and formula.dtype.kind in "UO", "invalid formula axis")
        first = formula[:, :DEPTH:2]
        eligible &= (first != "") & np.not_equal(first, None) & (first == formula[:, 1:DEPTH:2])

    last = valid[:, : DEPTH + 1].sum(1).clip(min=1) - 1
    s = scores[:, : DEPTH + 1].astype(float)
    span = s[:, 0] - s[np.arange(n), last]
    close = 10 * (s[:, 0] - s[:, 1]) <= span
    top = eligible & (LEFT == 0)
    masks = np.stack([eligible, top, top & close[:, None]], -1)
    values = np.concatenate((head, head[:, :, 6:].sum(-1, keepdims=True), known[..., None]), axis=-1)
    direction = np.sign(values[:, 1::2] - values[:, ::2]).astype(np.int8)
    return Plan(valid, masks, direction)


def adjudicate(plan, target, owners, family=None):
    """Only a strict challenger preference changes credit. All owners stay in the mean."""
    n, k = plan.valid.shape
    require(
        owners.dtype == bool
        and target.dtype.kind == "i"
        and owners.shape == target.shape == (n,)
        and owners.any()
        and np.all((target >= 0) & (target <= k))
        and np.all((target == k) | plan.valid[np.arange(n), target.clip(max=k - 1)]),
        "invalid target or owner subset",
    )
    eligible = plan.eligible[owners]
    # An answer can occupy at most one pair. Read the pair at its ordinal,
    # retaining the original column indices even across incompatible neighbors.
    chosen = target[owners]
    row = np.arange(len(chosen))
    pair = (chosen // 2).clip(max=len(LEFT) - 1)
    matched = eligible[row, pair] & (chosen < DEPTH)[:, None]
    below = (chosen % 2 == 1)[:, None]
    pref = plan.direction[owners][row, pair]
    changed = matched[:, None] & (pref > 0)[:, :, None]
    delta = changed * (np.where(below, 1, -1) * COST[pair, None])[:, None, :]
    report = dict(owners=len(row), contests={})
    bound = None
    if family is not None:
        require(family.shape == (n,), "different family axis")
        # One family bootstrap across every field and all three strata together.
        _, simultaneous = round_grade.intervals(family[owners], delta.reshape(len(row), -1, 1))
        bound = simultaneous.reshape(len(FIELDS), len(CONTESTS), 2)
        report.update(families=len(np.unique(family[owners])), draws=round_grade.judge.DRAWS)
    means = delta.mean(0)
    wins = (delta > 0).sum(0)
    losses = (delta < 0).sum(0)
    for j, label in enumerate(CONTESTS):
        live = matched[:, j]
        cell = dict(
            pairs=int(eligible[:, :, j].sum()),
            eligible_owners=int(eligible[:, :, j].any(1).sum()),
            answers=int(live.sum()),
            answers_below=int((live & below[:, 0]).sum()),
            fields={},
        )
        for i, field in enumerate(FIELDS):
            cell["fields"][field] = dict(
                wins=int(wins[i, j]),
                losses=int(losses[i, j]),
                ties=int((live & (pref[:, i] == 0)).sum()),
                delta=float(means[i, j]),
                simultaneous95=None if bound is None else bound[i, j].tolist(),
            )
        report["contests"][label] = cell
    return report


def receiver():
    public = transfer_prior.load("receiver")
    menu = rel_issue.load_receiver()
    require(public.menu == menu.sha256 and public.names == transfer_prior.NAMES, "wrong receiver")
    plan = contests(public.values, menu.scores, menu.valid)
    labels = rel_issue_grade.attach(menu)
    result = adjudicate(plan, labels.target, np.ones(len(menu.sid), bool), labels.family)
    return dict(result, menu=menu.sha256, public=public.sha256, labels=labels.sha256)


def historical():
    from casmi.eval.replay import roster
    from scripts.posterior import domains
    from scripts.v33.masked_policy import population

    public = transfer_prior.load("historical")
    menu = rel_live_inputs.load(public.menu)
    ids, owner, table = rel_live_inputs.source.offers()
    selected = menu.selected()
    require(
        np.array_equal(owner, menu.owner)
        and np.array_equal(table["mk"].to_numpy(), menu.keys)
        and public.names == transfer_prior.NAMES,
        "changed historical observations",
    )
    ok = selected >= 0
    formula = np.where(ok, table["formula"].fill_null("").to_numpy()[selected], "")
    plan = contests(public.values, menu.prices[selected], ok, formula=formula)

    root = rel_live_inputs.source.base.DATA
    panel, cells = roster(root)
    frame, qids = domains._design(root, panel, cells)
    family = frame[qids]["family"].to_numpy()
    answer = population(root).sort("uid")
    masked = answer["masked_c3"].to_numpy()
    hits = ok & (menu.keys[selected] == answer["truth_key"].to_numpy()[:, None])
    require(
        ids.equals(answer["uid"])
        and np.array_equal(panel["uid"].to_numpy()[cells["v13_C1C2"] | cells["c3"]], ids.to_numpy())
        and np.array_equal(cells["c3"][cells["v13_C1C2"] | cells["c3"]], masked)
        and (hits.sum(1) <= 1).all()
        and hits.sum() == 792
        and not public.values[hits & masked[:, None]].any(),
        "changed historical answers or exposed hidden key",
    )
    target = np.where(hits.any(1), hits.argmax(1), ok.shape[1])
    members = adjudicate(plan, target, ~masked, family)
    hidden = adjudicate(plan, target, masked)
    require(hidden["contests"]["adjacent"]["answers"] == 0, "unexpected masked contest")
    return dict(
        members=members,
        masked=hidden,
        menu=public.menu,
        public=public.sha256,
        target=data.sha(target),
        family=data.sha(family),
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        result = dict(receiver=receiver(), historical=historical())
    result.update(program=data.digest(__file__), process=usage.process(), scope=scope.report())
    print(json.dumps(result, allow_nan=False))
