"""Every crossed rival on the locked Global -> Direct path, including rank tails."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.metric import grouped_rr, place
from casmi.receipt import file_digest
from casmi.usage import process
from scripts.discovery import inverse_mechanism as inv

TARGET = inv.TARGET.with_name("inverse_mechanism_crossings.json")
COLUMNS = ("reweight", "common_inverse", "route_inverse", "physical", "net_inverse", "global", "direct")


def crossings(start, owner, truth, old, new):
    """Signed change in the number of positions in front of a present answer."""
    require((np.add.reduceat(truth.astype(int), start) <= 1).all(), "duplicate answer")
    true_row = np.maximum.reduceat(np.where(truth, np.arange(len(truth)), -1), start)[owner]
    eligible = (true_row >= 0) & ~truth

    def state(scores):
        above, tied = place(scores, scores[true_row])
        return above + 0.5 * tied

    return true_row, np.where(eligible, state(old) - state(new), 0.0)


def evidence(rows, answer, scores, change):
    """Truth-minus-rival logits. The route inverse includes both novel and shared interactions."""
    a = answer[rows]
    delta = change[a] - change[rows]
    inherited = delta[:, :6].sum(axis=1)
    common = delta[:, 6:10].sum(axis=1)
    modified = delta[:, 13:15].sum(axis=1)
    physical = delta[:, 10:13].sum(axis=1) + delta[:, 15]
    old, new = (scores[k][a] - scores[k][rows] for k in ("global", "direct"))
    np.testing.assert_allclose(old + inherited + common + modified + physical, new, rtol=0, atol=1e-12)
    return np.column_stack((inherited, common, modified, physical, common + modified, old, new))


def summarize(scores, changes, menu, truth, generated, groups, active, cells):
    rr = {k: np.nan_to_num(grouped_rr(menu.start, truth, x)) for k, x in scores.items()}
    answer, move = crossings(menu.start, menu.owner, truth, scores["global"], scores["direct"])
    route = menu.x["global"][:, [2, 4]].astype(int) @ [1, 2]
    source = np.where(answer >= 0, route[answer], -1)
    did_move = rr["direct"] != rr["global"]
    clamp = rr["clamped"] - rr["direct"]
    out = {}
    for cell in inv.POOLS:
        data = out[cell] = {}
        for i, name in enumerate(inv.attr.ROUTES):
            selected = active & cells[cell] & (source[menu.start] == i)
            if not selected.any():
                continue
            effect = clamp[selected]
            entry = data[name] = {
                "clamp_owners_up_down": [int((effect > 0).sum()), int((effect < 0).sum())],
                "clamp_families": int(len(np.unique(groups[selected & (clamp != 0)]))),
                "clamp_rr_gross": [float(effect[effect > 0].sum()), float(effect[effect < 0].sum())],
            }
            for sign, direction in ((1, "passed"), (-1, "lost")):
                all_rows = selected[menu.owner] & (sign * move > 0)
                rows = np.flatnonzero(all_rows & did_move[menu.owner])
                e = evidence(rows, answer, scores, changes)
                entry[direction] = {
                    "all": int(all_rows.sum()),
                    "rr_changed": len(rows),
                    "owners": int(len(np.unique(menu.owner[rows]))),
                    "half_tie": int((abs(move[rows]) == 0.5).sum()),
                    "routes": np.bincount(route[rows], minlength=3).tolist(),
                    "catalogue": int((~generated[rows]).sum()),
                    "positive": (e > 1e-12).sum(axis=0).tolist(),
                    "negative": (e < -1e-12).sum(axis=0).tolist(),
                    "mean": e.mean(axis=0).tolist() if len(rows) else [],
                    "median": np.median(e, axis=0).tolist() if len(rows) else [],
                }
        expect = float(clamp[active & cells[cell]].sum())
        got = sum(sum(k["clamp_rr_gross"]) for k in data.values())
        require(abs(got - expect) < 1e-12, "clamp change on missing candidates")
    return out


def run():
    frozen = json.loads(inv.TARGET.read_bytes())
    checked(Path(inv.__file__), frozen["program"]["sha256"])
    prior, _ = inv.anchor.controls()
    plans = inv.evaluation.construct()
    truth, _, groups, axes, cells = inv.evaluation.judge_inputs(plans)
    cells.update(masked_np=cells["c3"] & ~cells["e180"], masked_e180=cells["c3"] & cells["e180"])
    result = {}
    for variant, active in (
        ("full", np.ones(len(groups), bool)),
        ("refit", ~inv.exclusion(plans.ids, groups)),
    ):
        result[variant] = {}
        for name, axis in axes.items():
            base, direct, changes, offset, _ = inv.terms(plans.x, axis, prior[variant]["fits"][name])
            scores = {"global": base, "direct": direct, "clamped": direct + offset}
            output = summarize(scores, changes, plans.x, truth, plans.generated, groups, active, cells)
            for cell, summary in output.items():
                for route, counts in summary.items():
                    anchor = frozen[variant][name]["routes"][cell][route]["rr_sum"]
                    diff = anchor["clamped"] - anchor["direct"]
                    require(abs(diff - sum(counts["clamp_rr_gross"])) < 1e-12, "changed clamp control")
            result[variant][name] = output
    return dict(
        **result,
        program=file_digest(Path(__file__)),
        previous=file_digest(inv.TARGET),
        columns=COLUMNS,
        routes=inv.attr.ROUTES,
        usage=process(),
    )


if __name__ == "__main__":
    report = run()
    with TARGET.open("x") as out:
        json.dump(report, out, separators=(",", ":"), allow_nan=False)
    print(report["usage"])
