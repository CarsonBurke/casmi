"""Account for reach, conditional order and competing formula mass on signed FIT training rows."""

from __future__ import annotations

import argparse
import json
from types import SimpleNamespace

import numpy as np

from casmi import metric, usage
from scripts.discovery import (
    fit_routes,
    fit_routes_menu,
    fit_routes_menu_issue,
    fit_routes_target,
    fit_structure_issue,
    fit_structure_issue_grade,
    rel_bank,
)
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require


def readout(menu, labels, arm):
    scores = getattr(menu.offsets, arm)
    outside = getattr(menu.offsets, arm + "_miss")
    rr = fit_structure_issue_grade.credits(
        SimpleNamespace(owners=menu.owners, sid=menu.sid, scores=scores), labels
    )
    hit = labels.target < menu.sid.shape[1]
    keys = (
        "within_nll",
        "formula_nll",
        "outside_nll",
        "prior_outside",
        "correct_formula",
        "competing",
        "formula_oracle_rr",
        "outside_brier",
    )
    out = {name: np.zeros(len(scores)) for name in keys}
    for start in range(0, len(scores), 2048):
        sl = slice(start, start + 2048)
        target = labels.target[sl]
        slot = np.where(hit[sl], target, 0)
        q = np.arange(len(slot))
        group = menu.groups[sl]
        price = np.asarray(scores[sl], np.float64)
        match = group == group[q, slot, None]
        rival = menu.valid[sl] & ~match
        mass = np.logaddexp.reduce(np.where(match, price, -np.inf), axis=1)
        total = np.logaddexp.reduce(price, axis=1)
        norm = np.logaddexp(total, outside[sl])
        out["within_nll"][sl] = mass - price[q, slot]
        out["formula_nll"][sl] = total - mass
        out["outside_nll"][sl] = norm - np.where(hit[sl], total, outside[sl])
        out["prior_outside"][sl] = np.exp(outside[sl] - norm)
        out["outside_brier"][sl] = (out["prior_outside"][sl] - (~hit[sl])) ** 2
        out["correct_formula"][sl] = match[q, np.argmax(price, axis=1)]
        out["competing"][sl] = rival.any(1)
        above, tied = metric.place(price, price[q, slot, None])
        out["formula_oracle_rr"][sl] = hit[sl] * metric.expected_rr(
            (above & match).sum(1), (tied & match).sum(1) - 1
        )
    return rr, out


def cluster_summary(delta, family):
    _, inverse = np.unique(family, return_inverse=True)
    n = len(delta)
    mean = delta.mean()
    deviations = np.bincount(inverse, weights=delta - mean)
    k = len(deviations)
    se = np.sqrt((deviations @ deviations) * k / (k - 1)) / n
    return [float(mean), float(mean - 1.96 * se), float(mean + 1.96 * se)]


def check_native(menu, bank, truth):
    """Compare all retained supplied-group scores with the independent OOF tape."""
    _, layout = rel_bank.open_bank()
    reference, _ = fit_structure_issue.tape()
    first = bank.rep_start[bank.group]
    count = equal = 0
    peak = 0.0
    for start in range(0, len(menu.sid), 4096):
        s = slice(start, start + 4096)
        local, col = np.nonzero(menu.groups[s] == truth[s, None])
        owner = start + local
        row = menu.sid[owner, col] - first[owner]
        slot = layout.scores[owner] + row
        require(((row >= 0) & (slot < layout.scores[owner + 1])).all(), "wrong native offset")
        delta = np.abs(reference[slot] - menu.native[owner, col])
        count += len(delta)
        equal += int(np.count_nonzero(delta == 0))
        peak = max(peak, float(delta.max(initial=0)))
        fit_structure_issue.core.kernel.stream.release_pages(reference)
    require(count and peak < 1e-4, "different native score model")
    return dict(compared=count, identical=equal, maximum=peak)


def analyze(menu, labels):
    n = len(menu.owners)
    conditional = fit_structure_issue.load_fit()
    known = fit_structure_issue_grade.attach(conditional)
    require(
        np.array_equal(known.family, labels.family)
        and np.array_equal(known.indexed, labels.indexed)
        and np.array_equal(conditional.owners, menu.owners),
        "foreign conditional comparison",
    )
    former = fit_structure_issue_grade.credits(conditional, known)
    bank = conditional.bits.bank
    grid = fit_routes.observed_search.catalogue()
    first = bank.rep_start[bank.group]
    truth = np.searchsorted(grid.off, first)
    require(np.array_equal(grid.off[truth], first), "unresolved supplied compositions")
    physical = check_native(menu, bank, truth)
    mass = grid.mass[truth]
    raw = fit_routes_menu_issue.inputs()
    inc = np.repeat(np.arange(n, dtype=np.int32), raw["counts"])
    present = truth[inc] == raw["group"]
    branch = np.bincount(inc[present], minlength=n) > 0
    del raw, inc, present
    same = (truth[:, None] == menu.groups).any(1)
    hit = labels.target < menu.sid.shape[1]
    previous = former[:, 0] > 0
    require(np.all(~same | branch), "offered truth formula without physical support")
    signed = rel_bank.sids(bank, rel_bank.answers(bank))
    require(np.array_equal(signed >= 0, labels.indexed), "wrong bank coverage")
    assigned = ((signed[:, None] == menu.sid) & menu.valid).any(1)
    values = {arm: readout(menu, labels, arm) for arm in ("joint", "transfer")}
    raw_tail = menu.mass[:, 0].astype(np.float64) - np.logaddexp.reduce(
        np.where(menu.valid, menu.scores, -np.inf), axis=1
    )
    require(raw_tail.min() >= -1e-5, "negative omitted probability")
    # Conditional on catalogue support only. Real outside labels also
    # include compounds entirely absent from the indexed inventory.
    tail = -np.expm1(-np.maximum(raw_tail, 0))
    delta = values["joint"][0][:, 3] - values["transfer"][0][:, 3]
    oracle = values["joint"][1]["formula_oracle_rr"] - values["joint"][0][:, 3]
    all_owner = ("outside_nll", "prior_outside", "formula_oracle_rr", "outside_brier")
    lipid = (menu.flags & 16) > 0
    swapped = menu.offsets.transfer.argmax(1)
    fields = {}
    for key, mask in {
        "all": np.ones(n, bool),
        "heavy550": mass >= 550,
        "lighter": mass < 550,
        **{f"fold{i}": labels.folds == i for i in range(1, 5)},
    }.items():
        retained = hit & mask

        def count(x, mask=mask):
            return int((x & mask).sum())

        summaries = {}
        for arm, (rr, auxiliary) in values.items():
            means = {
                name: float(series[mask if name in all_owner else retained].mean())
                for name, series in auxiliary.items()
            }
            summaries[arm] = dict(credit=rr[mask].mean(0).tolist(), **means)
        exposed = mask & labels.indexed & branch
        fields[key] = dict(
            n=int(mask.sum()),
            indexed=count(labels.indexed),
            absent=count(~labels.indexed),
            missing_branch=count(labels.indexed & ~branch),
            lost_formula=count(labels.indexed & branch & ~same),
            lost_drawing=count(labels.indexed & same & ~assigned),
            alternate_witness=count(~assigned & hit),
            retained=count(hit),
            recovered=count(~previous & hit),
            displaced=count(previous & ~hit),
            conditional=former[mask].mean(0).tolist(),
            summaries=summaries,
            gate_lipid_slots=int(lipid[mask].sum()),
            gate_lipid_owners=count(lipid.any(1)),
            retained_lipid=int(lipid[retained, labels.target[retained]].sum()),
            truncated_log_mass=float(raw_tail[mask].mean()),
            outside_if_indexed=float((~hit[exposed]).mean()),
            expected_outside_if_indexed=float(tail[exposed].mean()),
            omitted_brier_if_indexed=float(np.square(tail[exposed] - (~hit[exposed])).mean()),
            top_disagreements=count(swapped != 0),
            top_formula_disagreements=count(menu.groups[np.arange(n), swapped] != menu.groups[:, 0]),
            joint_gain=cluster_summary(delta[mask], labels.family[mask]),
            formula_oracle_gain=cluster_summary(oracle[mask], labels.family[mask]),
            family_count=len(np.unique(labels.family[mask])),
        )
    return fields, physical


def main(pin, scope):
    labels = fit_routes_target.load(pin)
    menu = fit_routes_menu.load(labels.menu)
    result, physical = analyze(menu, labels)
    doc = dict(
        menu=menu.sha256,
        labels=pin,
        source=data.digest(__file__),
        cells=result,
        physical=physical,
        usage=usage.process(),
        scope=scope.report(),
    )
    path = fit_routes.ROOT / "grade.json"
    with path.open("x") as f:
        json.dump(doc, f, indent=2, allow_nan=False)
        f.write("\n")
    print(data.digest(path), result["all"], usage.process(), scope.report(), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("pin")
    args = cli.parse_args()
    with usage.Scope() as resources:
        main(args.pin, resources)
