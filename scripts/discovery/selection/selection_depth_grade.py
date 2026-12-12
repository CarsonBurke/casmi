"""Open only two exposed roles after the adaptive support and all prices are sealed."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np

from casmi import metric, usage
from scripts.discovery import observed_event_grade as judge
from scripts.discovery import selection_cross_grade as prior
from scripts.discovery import selection_depth_issue as issued
from scripts.discovery.refit_model_data import digest, require, sha
from scripts.discovery.refit_model_grade import credit

PIN = "362b1ed187a2078850b3dbcfcf73110af9c8eedba3786ff335d89c1b77f19f14"
ANCHORS = {
    "history": "f43dfa02b6410fcf07564a0a916d9f9850861c8433657da2a93735426ff9eba3",
    "prospective": "71cbea0705ae78cc92e210d706987a8b0a91594811039c25ad9021a74168d9cf",
}
plan = issued.plan
BASE = issued.budget.BASE
PAID = issued.budget.PAID


def slots(role, m, reference, keys):
    """Only order indices leave the existing judge. Do not serialize them."""
    require(role in ANCHORS, "not an exposed role")
    bank, layout, z, raw = judge.rank.open_all(role, *judge.judge.closure()[role])
    require(sha(bank.ids) == m.owners == reference["owners"], "changed exposed roster")
    del z
    labels = judge.judge.labels(bank, layout, raw)
    del bank, layout, raw
    require(
        sha(labels.family) == reference["family"]
        and np.array_equal(labels.family, keys["family"])
        and sha(labels.truth_key) == reference["truth"],
        "changed grade",
    )
    result = np.full(len(m.offset) - 1, len(m.sid), np.int64)
    for i, (start, end) in enumerate(zip(m.offset[:-1], m.offset[1:], strict=True)):
        if start == end:
            continue
        menu = SimpleNamespace(**{k: getattr(m, k)[None, start:end] for k in ("sid", "groups", "positions")})
        row = SimpleNamespace(**{k: (getattr(labels, k)[i],) for k in ("offered", "groups", "positions")})
        match = judge.grade.target_slots(menu, row)[0]
        if match < end - start:
            result[i] = match
    require(np.array_equal(np.minimum(result, BASE), keys["target"]), "different fixed answer slots")
    return result


class Panel:
    """Prefix-summed competitor counts avoid B x max(depth) padding and repeated sorting."""

    def __init__(self, m, d, target):
        self.target = target
        self.off = m.offset
        self.size = np.diff(m.offset)
        self.q = np.repeat(np.arange(len(target)), self.size)
        self.p = np.arange(len(m.sid)) - self.off[self.q]
        self.valid = target < self.size
        self.location = np.where(self.valid, self.off[:-1] + target, 0)
        self.prior = m.scores
        self.response = d.delta
        self.score = m.scores + d.delta
        self.correct = self.p == target[self.q]
        self.same = m.groups == m.groups[self.location[self.q]]
        self.fresh = d.source < 0
        require(
            np.isfinite(self.score).all()
            and (target >= 0).all()
            and np.array_equal(np.flatnonzero(self.correct), self.location[self.valid]),
            "bad target placement",
        )
        self.exact = self.count(self.score)
        self.within = self.count(self.score, within=True)

    def count(self, prices, *, within=False):
        goal = prices[self.location[self.q]]
        above, tie = metric.place(prices, goal)
        rivals = ~self.correct
        if within:
            rivals &= self.same
        above &= rivals
        tie &= rivals
        return tuple(np.r_[np.int64(0), x.cumsum()] for x in (above, tie))

    def credit(self, depth, count):
        require(((depth >= 0) & (depth <= self.size)).all(), "unsupported prefix")
        a = self.off[:-1]
        included = self.target < depth
        better, tied = (x[a + depth] - x[a] for x in count)
        return credit(np.where(included, better, metric.MAX_RANK), np.where(included, tied, 0))

    def row(self, depth):
        rr, first, paid = self.credit(depth, self.exact).T
        within = self.credit(depth, self.within)[:, 0]
        require((within + 1e-12 >= rr).all(), "negative cross-group penalty")
        return dict(rr=rr, first=first, paid=paid, within=within, match=self.target < depth)

    def stress(self, weights, choices):
        # Moving an affected truth down and all its rivals up gives the
        # pointwise lower bound. Every other truth remains at its fixed price.
        sign = self.fresh * np.where(self.correct, 1.0, -1.0)
        out = {}
        for eps in issued.BOXES:
            lower = self.count(self.score - eps * sign)
            upper = self.count(self.score + eps * sign)
            out[str(eps)] = {}
            for name, depth in choices.items():
                lo = self.credit(depth, lower)
                hi = self.credit(depth, upper)
                actual = self.credit(depth, self.exact)
                require((lo <= actual + 1e-13).all() and (hi + 1e-13 >= actual).all(), "invalid interval")
                out[str(eps)][name] = dict(
                    low=(weights @ lo).tolist(),
                    high=(weights @ hi).tolist(),
                    rows=int(np.count_nonzero(hi[:, 0] > lo[:, 0] + 1e-13)),
                )
        return out

    def reversal(self, subset, union):
        eligible = np.flatnonzero(subset & self.valid & (self.target >= BASE))
        if not len(eligible):
            return dict(n=0)
        addr = self.off[eligible, None] + np.arange(BASE)
        sorted_old = np.sort(self.score[addr], axis=1)
        incumbent_index = addr[np.arange(len(addr)), self.score[addr].argmax(1)]
        candidate = self.location[eligible]
        need_first = sorted_old[:, -1] - self.prior[candidate]
        need_paid = sorted_old[:, -PAID] - self.prior[candidate]
        actual = self.response[candidate].astype(float)

        def quantiles(x):
            return np.quantile(x, [0, 0.25, 0.5, 0.75, 1]).tolist()

        return dict(
            n=len(eligible),
            rank=quantiles(self.target[eligible] + 1),
            need_first=quantiles(need_first),
            need_paid=quantiles(need_paid),
            given=quantiles(actual),
            first_gap=quantiles(need_first - actual),
            paid_gap=quantiles(need_paid - actual),
            against_leader=quantiles(actual - self.response[incumbent_index]),
            prior_disadvantage=quantiles(self.prior[incumbent_index] - self.prior[candidate]),
            beats_old_leader=int((actual > need_first).sum()),
            beats_old_paid=int((actual > need_paid).sum()),
            first=float(union["first"][eligible].sum()),
            paid=float(union["paid"][eligible].sum()),
            rr=float(union["rr"][eligible].sum()),
            same_group=int(self.same[incumbent_index].sum()),
        )


def summary(rows, cell, weights):
    w = weights * cell
    w = w / w.sum()
    ref = rows["fixed"]
    out = {}
    for name, row in rows.items():
        promoted = row["match"] & ~ref["match"]
        removed = ~row["match"] & ref["match"]
        delta = row["rr"] - ref["rr"]
        shared = row["match"] & ref["match"]

        def count(x):
            return int(np.count_nonzero(x & cell))

        out[name] = dict(
            rr=float(w @ row["rr"]),
            first=float(w @ row["first"]),
            paid=float(w @ row["paid"]),
            within=float(w @ row["within"]),
            reach=float(w @ row["match"]),
            retained=count(row["match"]),
            new=count(promoted),
            lost=count(removed),
            net=float(w @ delta),
            new_gain=float((w * promoted) @ delta),
            drop_loss=float((w * removed) @ delta),
            shared_change=float((w * shared) @ delta),
            gross_gain=float(w @ np.maximum(delta, 0)),
            gross_loss=float(w @ np.minimum(delta, 0)),
            new_paid=float((promoted * cell) @ row["paid"]),
            new_first=float((promoted * cell) @ row["first"]),
            lost_paid=float((removed * cell) @ ref["paid"]),
            lost_first=float((removed * cell) @ ref["first"]),
            gainers=count(delta > 0),
            losers=count(delta < 0),
            rescued=count((row["first"] > 0) & (ref["first"] == 0)),
            spoiled=count((row["first"] == 0) & (ref["first"] > 0)),
        )
    return out


def assess(role, m, d, keys, cost):
    path = plan.cross.event.trial(plan.EVENT).root / (role + "_grade.json")
    require(digest(path) == ANCHORS[role], "changed original reader grade")
    ref = json.loads(path.read_bytes())
    require(ref["pin"] == plan.PIN and ref["fit"] == plan.FIT, "different original intervention")
    target = slots(role, m, ref, keys)
    family = keys["family"]
    masks = {k.removeprefix("cell_"): v for k, v in keys.items() if k.startswith("cell_")}
    require(masks["all"].all() and len(target) == len(family), "wrong question count")
    uniform = np.full(len(target), 1.0 / len(target))
    if role == "history":
        members = masks["v13_C1C2"]
        weights = 0.85 * members / members.sum() + 0.15 * (~members) / (~members).sum()
    else:
        weights = uniform
        masks["other"] = ~masks["tims"]
    p = Panel(m, d, target)
    choices = dict(zip(issued.MODES, d.lengths, strict=True))
    rows = {k: p.row(n) for k, n in choices.items()}
    rr = {k: row["rr"] for k, row in rows.items()}
    points, contrasts = judge.common.intervals(role, family, masks, rr, issued.PAIRS)
    require(
        abs(points["fixed"] - ref["prices"]["products.complete"]) < 1e-12
        and all(abs(v - weights @ rr[k]) < 1e-12 for k, v in points.items()),
        "original decision changed",
    )
    # A scored candidate cannot gain by adding competitors. The shortest
    # admissible prefix reaching the answer is therefore an upper bound.
    minimum = np.minimum(PAID, p.size)
    best = np.maximum(minimum, np.where(p.valid, target + 1, 0))
    oracle = p.row(best)
    require(all((v <= oracle["rr"] + 1e-12).all() for v in rr.values()), "violated prefix upper bound")
    bill = cost[p.p < best[p.q]].sum(0)
    fixed_bill = cost[p.p < choices["fixed"][p.q]].sum(0)
    ceiling = dict(
        slots=int(best.sum()),
        work=bill.tolist(),
        fixed_slots=int(choices["fixed"].sum()),
        fixed_work=fixed_bill.tolist(),
        below_limits=bool(best.sum() <= choices["fixed"].sum() and (bill <= fixed_bill).all()),
    )
    union = p.row(p.size)
    all_rows = {**rows, "union": union, "oracle": oracle}
    main = summary(all_rows, masks["all"], weights)
    report = {}
    for name, mask in masks.items():
        if not mask.any():
            continue
        report[name] = dict(
            n=int(mask.sum()),
            families=len(np.unique(family[mask])),
            results=summary(all_rows, mask, uniform),
            paired=prior.intervals(family, dict(rr=rr), mask, issued.PAIRS),
            reversal=p.reversal(mask, union),
        )
    events = p.reversal(masks["all"], union)
    depth = {
        f"{a + 1}-{b}": p.reversal((target >= a) & (target < b), union)
        for a, b in ((128, 192), (192, 256), (256, 512), (512, 1024), (1024, int(p.size.max())))
    }
    stress = p.stress(weights, choices)
    print(role, points, contrasts["value_work - fixed"], events, ceiling, flush=True)
    return dict(
        points=points,
        contrasts=contrasts,
        main=main,
        ceiling=ceiling,
        events=events,
        depths=depth,
        cells=report,
        stress=stress,
    )


def run():
    exposed = issued.load(PIN)
    require(tuple(exposed) == tuple(ANCHORS), "incomplete release")
    keys = prior.auth.grade_keys()
    cost, _, _ = issued.inputs.load(issued.scores.PIN, scheduling=True)
    start = 0
    results = {}
    for role, (m, d) in exposed.items():
        end = start + len(m.sid)
        results[role] = assess(role, m, d, keys[role][0], cost[start:end])
        start = end
    require(start == len(cost), "unmatched cost axis")
    return dict(
        issuer=digest(__file__),
        issue=PIN,
        reference=ANCHORS,
        labels=prior.auth.JUDGE,
        helpers={m.__name__: digest(m.__file__) for m in (prior, judge.judge, judge.grade, judge.common)},
        results=results,
        draws=8192,
        allow_promotion=False,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        out = run()
    out.update(usage=usage.process(), scope=scope.report())
    path = plan.ROOT / "grade.json"
    with path.open("x") as f:
        json.dump(out, f, indent=2, allow_nan=False)
    print(digest(path), out["usage"], out["scope"])
