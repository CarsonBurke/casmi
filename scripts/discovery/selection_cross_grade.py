"""Post-issue catalogue decisions and the formula support available to a future writer."""

from __future__ import annotations

import json

import numpy as np
from scipy.special import expit

from casmi import metric, usage
from scripts.discovery import selection_cross as issued
from scripts.discovery import selection_prior_grade as auth
from scripts.discovery.refit_model_data import digest, require, sha

PIN = "28369ad49c9f3b6f21829da40e51b14afafa3095d6b63c8f88208edaf325776d"
REFERENCES = {
    "history": "09f6e4c055a80c8584c9553a911216e1fd835855ee4cc7709e91f100777b8c25",
    "prospective": "bbeb46ae4d0c750ff7624660c7c7b2f810e22d71fdf671007a791ccb67fd7f63",
}


class Compositions:
    """One latent position per real represented owner-composition pair."""

    def __init__(self, groups, known):
        require(groups.ndim == 2 and known.shape == (len(groups),) and (groups >= -1).all(), "invalid groups")
        i, j = np.nonzero(groups >= 0)
        require(len(i) > 0, "no represented formula")
        self.i, self.j, starts = issued.sealed.transfer._groups(groups)
        self.starts = starts
        r, c = self.i[starts], self.j[starts]
        self.owner = r
        self.correct = groups[r, c] == known[r]
        self.support = np.bincount(r[self.correct], minlength=len(groups)) > 0
        self.missing = known < 0
        self.size = len(known)
        self.valid = groups >= 0
        require(int(self.correct.sum()) == int(self.support.sum()), "duplicated composition outcome")

    def evaluate(self, score):
        n = self.size
        total = np.logaddexp.reduceat(score[self.i, self.j], self.starts)
        value = np.zeros(n)
        value[self.owner[self.correct]] = total[self.correct]
        # Missing compositions receive no credit. Their undefined conditional
        # metrics are excluded explicitly when aggregating conditional terms.
        above, tie = metric.place(total, value[self.owner])
        better = np.bincount(self.owner[above], minlength=n)
        equal = np.bincount(self.owner[tie & ~self.correct], minlength=n)
        credit = metric.expected_rr(np.where(self.support, better, metric.MAX_RANK), equal)
        leader = self.support & (better == 0)
        first = leader / (1.0 + equal)
        i = self.support
        z = np.where(self.valid[i], score[i], -np.inf)
        mass = np.zeros(n)
        mass[i] = np.exp(value[i] - np.logaddexp.reduce(z, axis=1))
        reserve = np.zeros(n)
        reserve[i] = expit(z.max(1) - value[i])
        tie_bound = expit(metric.TIE_RTOL * np.maximum(1, np.abs(value[leader])))
        require((mass <= 1 + 1e-10).all() and (reserve[leader] <= tie_bound + 1e-12).all(), "invalid mass")
        return dict(formula_rr=credit, formula_first=first, probability=mass, threshold=reserve)


def intervals(family, metrics, mask, pairs):
    n = np.unique(family[mask]).size
    if n < 2:
        return {}
    x = np.stack(
        [np.column_stack([y[a][mask] - y[b][mask] for a, b in pairs]) for y in metrics.values()], axis=-1
    )
    ci, bands = auth.intervals(family[mask], x, draws=8192)
    return {
        name: {
            f"{a} - {b}": dict(
                delta=float(x[:, j, h].mean()), ci95=ci[j, h].tolist(), simultaneous95=bands[j, h].tolist()
            )
            for j, (a, b) in enumerate(pairs)
        }
        for h, name in enumerate(metrics)
    }


def detail(mask, rows, loss, formula, grouped):
    n = int(mask.sum())
    supported = mask & grouped.support
    retained = mask & next(iter(rows.values()))["match"]
    result = {}
    for key, row in rows.items():
        f = formula[key]
        leaders = supported & (f["formula_first"] > 0)
        control = rows[key.removesuffix("_D")]
        rescued = (row["rank"] == 1) & (control["rank"] != 1)
        spoiled = (row["rank"] != 1) & (control["rank"] == 1)
        result[key] = dict(
            rr=float(row["rr"][mask].mean()),
            one=int((row["rank"][mask] == 1).sum()),
            rescued=int((rescued & mask).sum()),
            spoiled=int((spoiled & mask).sum()),
            formula_nll=float(loss[key][retained, 1].mean()) if retained.any() else None,
            isomer_nll=float(loss[key][retained, 2].mean()) if retained.any() else None,
            formula_rr=float(f["formula_rr"][mask].mean()),
            formula_first=float(f["formula_first"][mask].sum()),
            probability=float(f["probability"][mask].mean()),
            threshold=float(np.median(f["threshold"][supported])) if supported.any() else None,
            first_threshold=float(np.median(f["threshold"][leaders])) if leaders.any() else None,
        )
    return dict(
        n=n,
        retained=int(retained.sum()),
        supported=int(supported.sum()),
        unrepresented=int((mask & grouped.missing).sum()),
        scores=result,
    )


def assess(role, menu, prices, signed):
    path = issued.cross.event.trial(issued.cross.TRIAL).root / (role + "_grade.json")
    require(digest(path) == REFERENCES[role], "wrong fixed comparison")
    proof = json.loads(path.read_bytes())
    target = signed["target"]
    masks = {k.removeprefix("cell_"): v for k, v in signed.items() if k.startswith("cell_")}
    family = signed["family"]
    require(sha(family) == proof["family"] and masks["all"].all(), "wrong owner order")
    rows = auth.common.outcomes(prices, menu, target)
    losses = {}
    formula = {}
    grouped = Compositions(menu.groups, signed["known"])
    for k, z in prices.items():
        losses[k] = auth.losses(
            np.where(menu.valid, z, -np.inf), target[:, None] == np.arange(z.shape[1]), menu.groups
        )
        require(
            np.allclose(losses[k][:, 1:].sum(1), rows[k]["nll"], atol=1e-10, rtol=0), "invalid decomposition"
        )
        formula[k] = grouped.evaluate(z)
        require(
            np.allclose(losses[k][:, 2], losses[k.removesuffix("_D")][:, 2], atol=1e-10, rtol=0),
            "isomer change",
        )
    rr = {k: v["rr"] for k, v in rows.items()}
    points, contrasts = auth.common.intervals(role, family, masks, rr, issued.PAIRS)
    require(
        all(abs(points[k] - proof["prices"]["products." + k]) < 1e-12 for k in issued.MODELS),
        "39862 control drift",
    )
    if role == "prospective":
        masks["other"] = ~masks["tims"]
        masks["natural_clear"] = masks["unindexed"] & masks["train_and_v13_clear"]
    masks["unindexed_proposed"] = masks["unindexed"] & signed["correct"].any(1)
    masks["unindexed_no_proposal"] = masks["unindexed"] & ~signed["correct"].any(1)
    f_rr = {k: v["formula_rr"] for k, v in formula.items()}
    metrics = dict(rr=rr, formula_rr=f_rr)
    details = {}
    for k, m in masks.items():
        if not m.any():
            continue
        summary = detail(m, rows, losses, formula, grouped)
        summary["families"] = len(np.unique(family[m]))
        summary["paired"] = intervals(family, metrics, m, issued.PAIRS)
        details[k] = summary
    hit = rows["cross"]["match"]
    conditional = intervals(family, dict(nll={k: y[:, 1] for k, y in losses.items()}), hit, issued.PAIRS)
    print(role, points, contrasts["cross_D - cross"], conditional["nll"]["cross_D - cross"], flush=True)
    return dict(points=points, contrasts=contrasts, conditional=conditional, cells=details)


def grade():
    data = issued.load(PIN)
    labels = auth.grade_keys()
    results = {r: assess(r, *data[r], labels[r][0]) for r in issued.ROLES}
    return dict(
        results=results,
        pin=PIN,
        program=digest(__file__),
        slots=auth.JUDGE,
        reference=REFERENCES,
        draws=8192,
        allow_promotion=False,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        report = grade()
    report.update(usage=usage.process(), scope=scope.report())
    path = issued.ROOT / "grade.json"
    with path.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(digest(path), report["usage"], report["scope"])
