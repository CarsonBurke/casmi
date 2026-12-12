"""Authorized composition read after all proposal and product orders are frozen."""

from __future__ import annotations

import json

import numpy as np

from casmi import usage
from scripts.discovery import observed_search_absent_grade as old
from scripts.discovery import observed_search_universal_products as issued
from scripts.discovery.refit_model_data import digest, require, sha

PIN = "a48a5ae4934e4f8bf73ef3a6ba06ed9943683862c875aad5c348c2bc94464559"
OLD = "228a1307387a08484c78d63c9fea2fc7e7df8a11f013eff09b8f4f310ddf8f1d"
ARMS = (*issued.ARMS, "one_edit", "one_edit_omitted")
K = (1, 8, 32, 128)
CONTRASTS = ((1, 0), (2, 1), (3, 0), (4, 1), (5, 2), (6, 5), (6, 7), (6, 8), (5, 7))
model = issued.issue.rank.lattice


def order_ranks(x, target):
    """Compare only owner-local count vectors. No hydrogen, charge or tautomer repair."""
    rows = x["owner"]
    matches = np.all(x["atoms"] == target[rows], axis=1)
    n = len(target)
    require(np.bincount(rows[matches], minlength=n).max() <= 1, "duplicate exact composition")
    truth = np.full(n, -2, np.int64)
    truth[rows[matches]] = np.flatnonzero(matches)
    order = x["order"]
    q, _, _ = np.nonzero(order >= 0)
    require(np.array_equal(q, rows[order[order >= 0]]), "order crosses owners")
    hits = order == truth[:, None, None]
    require(np.all(hits.sum(2) <= 1), "duplicate nomination")
    return np.where(hits.any(2), 1 + hits.argmax(2), 0), truth >= 0


def exposures(v, x, vocab):
    pos = np.r_[0, x.counts.cumsum()]
    result = np.zeros((len(v), 2), bool)
    for j in range(len(v)):
        sl = slice(pos[j], pos[j + 1])
        for b in (0, 1):
            bands = model.branches(x.adduct[sl], x.mz[sl], vocab, broad=bool(b))[0]
            result[j, b] = model.compatible(v[j : j + 1], bands)[0]
    require((~result[:, 0] | result[:, 1]).all(), "invalid exposure nesting")
    return result.T


def summary(mask, rank, opportunities):
    scores = rank[mask]
    opportunity = {key: int(flags[mask].sum()) for key, flags in opportunities.items()}
    by_arm = {}
    for j, name in enumerate(ARMS):
        y = scores[:, j]
        by_arm[name] = dict(
            at=[int(((y > 0) & (y <= k)).sum()) for k in K], reciprocal=float(np.sum(1.0 / y[y > 0]) / len(y))
        )
    return dict(n=int(mask.sum()), exposure=opportunity, arms=by_arm)


def effects(mask, family, rank):
    p = rank[mask]
    success = np.stack([(p > 0) & (p <= k) for k in K], axis=2).astype(np.int8)
    delta = np.stack([success[:, a] - success[:, b] for a, b in CONTRASTS], axis=1)
    ci, sim = old.round_grade.intervals(family[mask], delta, draws=8192)
    return {
        ARMS[a] + " - " + ARMS[b]: {
            "at" + str(k): dict(
                gain=int((delta[:, i, j] > 0).sum()),
                loss=int((delta[:, i, j] < 0).sum()),
                delta=float(delta[:, i, j].mean()),
                ci95=ci[i, j].tolist(),
                sim95=sim[i, j].tolist(),
            )
            for j, k in enumerate(K)
        }
        for i, (a, b) in enumerate(CONTRASTS)
    }


def inspect(role, known, grid, prepared, prior):
    (raw, batch, x), choices = prepared
    target = old.exposed(role, known, grid)
    v = target.formula
    ranks, selected = order_ranks(choices, v)
    mask = target.masks
    tight, broad = exposures(v, x, batch._vocab)
    require(np.all(~selected | broad), "true formula outside enumerable domain")
    previous = old.issue.load(old.PINS[role], role)
    historic, causes = old.inspect(role, {role: previous}, target, grid)
    rank = np.column_stack((ranks, historic["complete"]["rank"][:, 3], historic["omitted"]["rank"][:, 3]))
    valid = v[:, 0] > 0
    admissible = model.admissible(v)
    code = model.cost(v) <= model.CAP
    parity = v.astype(np.int64) @ model.VALENCE
    odd = parity % 2 == 1
    one = historic["complete"]["active"]
    opportunity = dict(
        valid=valid,
        domain=admissible,
        complexity=valid & ~code,
        unsaturated=valid & code & ~admissible,
        tight=tight,
        wide=broad & ~tight,
        eligible=broad,
        measurement=admissible & ~broad,
        selected=selected,
        one=one,
        originally_unseen=selected & ~one,
        true_added_at128=(rank[:, 6] > 0) & (rank[:, 7] == 0),
        reached_after_omission=(rank[:, 6] > 0) & (rank[:, 8] == 0),
        odd=odd,
        unexpected=v[:, 10:].sum(1) > 0,
    )
    all_named = prior["cells"]["all"]["complete"]
    require(int(one.sum()) == all_named["active"] and len(raw.ids) == len(v), "different roles")
    m = mask["novel_absent"]
    mask.update(
        parentless=causes["no_parent"],
        absent_parentless=m & causes["no_parent"],
        no_prior=~one,
        new=selected & ~one,
        odd=odd,
        even_eligible=~odd & broad,
        novel_odd=odd & m,
        novel_even=~odd & m,
        novel_selected=m & selected,
        heavy550=(v @ model.MASS) > 550,
        exotic=v[:, 10:].sum(1) > 0,
    )
    cells = {k: summary(a, rank, opportunity) for k, a in mask.items() if a.any()}
    paired = {
        k: effects(a, target.family, rank)
        for k, a in mask.items()
        if k in ("all", "tims", "c3", "unindexed", "novel_absent", "np", "enveda", "heavy550")
        and a.sum() >= 20
        and len(np.unique(target.family[a])) >= 2
    }
    return dict(family=sha(target.family), cells=cells, paired=paired)


def run():
    path = old.issue.ROOT / "grade.json"
    require(digest(path) == OLD, "different prior outcome")
    previous = json.loads(path.read_bytes())
    menus = {r: issued.load(PIN, r) for r in issued.issue.source.ROLES}
    signed = old.released.grade_keys()
    grid = old.issue.prior.observation.obs.catalogue()
    out = {}
    for r, prepared in menus.items():
        out[r] = inspect(r, signed[r][0], grid, prepared, previous["results"][r])
        print(r, out[r]["cells"]["novel_absent"], flush=True)
    return dict(
        results=out,
        pin=PIN,
        prior=OLD,
        arms=list(ARMS),
        depths=list(K),
        code=digest(__file__),
        allow_promotion=False,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        res = run()
        res.update(usage=usage.process(), scope=scope.report())
    path = issued.issue.source.ROOT / "grade.json"
    with path.open("x") as f:
        json.dump(res, f, indent=2, allow_nan=False)
    print(digest(path), res["usage"], res["scope"])
