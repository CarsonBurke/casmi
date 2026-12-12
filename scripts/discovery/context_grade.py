"""Precommitted comparison of issued context prices to the fixed physical reader."""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import cleavage_alias as alias
from scripts.discovery import cleavage_context as topology
from scripts.discovery import cleavage_grade as old
from scripts.discovery import cleavage_issue
from scripts.discovery import refit_model_data as data
from scripts.discovery import rel_live_grade as live
from scripts.discovery import transfer_grade_metrics as stats
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_context_grade_20261212")
ARMS = (
    "root",
    "donor",
    "context",
    "conditional",
    "erased_root",
    "erased_donor",
    "root_joint",
    "context_joint",
    "conditional_joint",
)
CONTROL = ("paired", "paired_joint")
REFERENCE = (*CONTROL, stats.CONTROL)
PAIR_METRICS = ("pair_auc", "class_nll", "class_rr25", "class_first", "margin")
REMAINDER = {"receiver": 244, "historical": 67}
OBSERVED = {
    "receiver": "2995b198b4f830b9da08c7df1707539c3882c2f4b9633e3eb8b15b83116339f9",
    "historical": "e040945b3dce33266dc66d22a0790050d17171d40130a6c53f92fc39143287d7",
}
ABSENT = {
    "receiver": "402548ee0e03dd6bed9fcaa10703142659bf56a08b6fbe53b86c378dff3007c7",
    "historical": "6978309704975b1492a8c34586cd4366fa5d9e895101b0900e17afdfbbd2d290",
}


def reference(role):
    ref = json.loads(old.rel_issue._read(old.ROOT / role / "grade.json", alias.PINS[role], 4 << 20))
    require(
        ref["role"] == role
        and ref["evaluator"] == data.digest(old.__file__)
        and ref["sources"][cleavage_issue.__name__] == data.digest(cleavage_issue.__file__)
        and ref["sources"][stats.__name__] == data.digest(stats.__file__),
        "changed reference sources",
    )
    return ref


def controls(tape, base, valid):
    """Verify common increments and unchanged outside odds without consulting outcomes."""
    require(set(tape.arms) == set(ARMS), "invalid context arms")
    scores = dict(zip(tape.arms, tape.logits, strict=True))
    outside = dict(zip(tape.arms, tape.miss, strict=True))
    out = {}
    eps = float(np.finfo(np.float32).eps)

    def check(name, diff, scale, steps):
        require(
            np.isfinite(diff).all() and np.all(np.abs(diff) <= steps * eps * np.maximum(1.0, scale)),
            f"changed {name}",
        )
        out[name] = float(np.abs(diff).max(initial=0))

    for name in ("root", "context", "conditional"):
        x, y, a, b = (
            z[valid].astype(float) for z in (scores[name], scores[name + "_joint"], base.transfer, base.joint)
        )
        check(name + "_offset", (x - a) - (y - b), np.abs(x) + np.abs(y) + np.abs(a) + np.abs(b), 4)
    for name in old.cleavage_base.ARMS:
        z = getattr(base, name)
        expected = old.null_odds(z, getattr(base, name + "_miss"))
        for arm, price in scores.items():
            if arm.endswith("_joint") != (name == "joint"):
                continue
            scale = np.maximum(np.abs(price.max(1)), np.abs(z.max(1))) + np.abs(expected)
            check(arm + "_outside", old.null_odds(price, outside[arm]) - expected, scale, 32)
    donor = scores["context"][valid] - scores["erased_donor"][valid]
    require((donor >= 0).all(), "negative donor evidence")
    out["donor_positive"] = int((donor > 0).sum())
    return out


def merge(tape, pin, previous, ref, base, valid):
    stats.verify_tape(tape, pin, ref["menu"], valid)
    stats.verify_tape(previous, ref["issue"], ref["menu"], valid)
    require(
        base.sha256 == ref["offsets"] and base.menu == ref["menu"] and set(previous.arms) == set(old.ARMS),
        "wrong physical control",
    )
    checks = controls(tape, base, valid)
    keep = [previous.arms.index(name) for name in CONTROL]
    merged = SimpleNamespace(
        arms=(*tape.arms, *CONTROL),
        logits=np.concatenate([tape.logits, previous.logits[keep]]),
        miss=np.concatenate([tape.miss, previous.miss[keep]]),
    )
    return merged, checks


def witnesses(role, bridge, sites, target, ref):
    """Partition every old full witness by the first new resolvable signal."""
    valid = bridge.index != 0
    words, flags = old.signatures(bridge, valid)
    require(
        data.sha(words) == ref["physical"]["counts"]["peak_sha"]
        and data.sha(flags) == ref["physical"]["counts"]["flag_sha"],
        "different event positions",
    )
    same, strata = old.support(words, flags, valid, target)
    row, col = np.nonzero(same)
    left = row * valid.shape[1] + target[row]
    right = row * valid.shape[1] + col
    kinds = alias.compare(bridge, sites, left, right)
    require(data.sha(kinds) == topology.CLASS[role], "different physical witnesses")
    full = kinds == alias.FULL
    x, y = left[full], right[full]
    b, g = topology.compact(bridge, sites, x, y)
    codes = next(v for k, v in topology.roots(b, g) if k == "r12")
    updated = alias.compare(b, codes, x, y)
    require(int((updated == alias.FULL).sum()) == REMAINDER[role], "changed rooted comparison")
    split = np.full(len(left), -1, np.int8)
    split[full] = updated
    masks = dict(
        same=np.ones(len(left), bool),
        exact=full,
        distinct=~full,
        observed_split=split == alias.DIFFERENT,
        absence_split=split == alias.OBSERVED,
        unresolved=split == alias.FULL,
    )
    require(
        data.sha(masks["observed_split"]) == OBSERVED[role]
        and data.sha(masks["absence_split"]) == ABSENT[role],
        "different source of bridge separation",
    )
    strata["exact_alias"] = np.bincount(row[full], minlength=len(target)) > 0
    strata["shared_only"] = strata["equal"] & ~strata["exact_alias"]
    return SimpleNamespace(left=left, right=right, masks=masks, strata=strata)


def labels(role, ref):
    if role == "receiver":
        menu = old.rel_issue.load_receiver()
        require(menu.sha256 == ref["menu"], "different receiver")
        truth = old.rel_issue_grade.attach(menu)
        require(truth.sha256 == ref["labels"], "different receiver labels")
        return truth.target
    history = live.inputs.load(ref["menu"])
    return old.previous.historical_labels(history, history.selected())[1]


def profile(role):
    ref = reference(role)
    b, g = alias.physical(role)
    require(ref["physical"]["bridge"] == b.sha256, "different bridge")
    target = labels(role, ref)
    require(data.sha(target) == ref["target"], "different answers")
    w = witnesses(role, b, g, target, ref)
    return {k: (int(v.sum()), data.sha(v)) for k, v in w.masks.items()}


def pair_metrics(row, difference, n):
    """Per-owner accuracy against one rival and loss against their full set.

    Difference is target minus rival. Half credit for equal comparisons.
    Rank, loss and margin here use only rivals belonging to this stratum.
    """
    require(
        row.shape == difference.shape
        and row.ndim == 1
        and row.dtype.kind == "i"
        and ((row >= 0) & (row < n)).all()
        and np.isfinite(difference).all(),
        "invalid matched rivals",
    )
    count = np.bincount(row, minlength=n)
    hit = count > 0
    above = np.bincount(row[difference < 0], minlength=n)
    tied = np.bincount(row[difference == 0], minlength=n)
    credit = stats.reader.round_grade.frozen.credit(above, tied)
    loss = np.zeros(n)
    np.logaddexp.at(loss, row, -difference)
    margin = np.full(n, np.inf)
    np.minimum.at(margin, row, difference)
    values = np.column_stack(
        (1 - (above + 0.5 * tied) / np.maximum(count, 1), loss, credit[:, 0], credit[:, 1], margin)
    )
    return hit, values[hit]


def pair_report(scores, family, left, right, draws):
    n, width = next(iter(scores.values())).shape
    require(
        n == len(family) and len(left) == len(right) > 0 and np.all(left // width == right // width),
        "invalid matched positions",
    )
    names = tuple(scores)
    row = left // width
    vectors, values = {}, []
    for name, z in scores.items():
        flat = z.reshape(-1)
        vectors[name] = d = flat[left].astype(float) - flat[right]
        active, v = pair_metrics(row, d, n)
        values.append(v)
    samples = np.stack(values, 1)
    out = stats.reader.concentration(family[active])
    out.update(pairs=len(left), scores={}, turnover={})
    for name, v in zip(names, values, strict=True):
        out["scores"][name] = dict(zip(PAIR_METRICS, v.mean(0), strict=True))
        if name in REFERENCE:
            continue
        incumbent = "paired_joint" if name.endswith("_joint") else "paired"
        before, after = vectors[incumbent], vectors[name]
        out["turnover"][name] = dict(
            wins=int(((before < 0) & (after > 0)).sum()),
            losses=int(((before > 0) & (after < 0)).sum()),
            ties=int(((before == 0) | (after == 0)).sum()),
            changed_margin=int((np.abs(after - before) > 1e-4).sum()),
            max_margin_change=float(np.max(np.abs(after - before))),
        )
    if draws:
        # Restrict bootstrap endpoints to the registered order/likelihood contrasts.
        out["matched"] = stats.paired(family[active], names, samples[:, :, :2], PAIR_METRICS[:2], draws=draws)
    return out


def turnover(metrics, weight, target, witnesses, width):
    """First-choice switches against the prior physical order at the same offset."""
    kind = np.zeros((len(weight), width), np.uint8)
    kind.flat[witnesses.right] = 1
    kind.flat[witnesses.right[witnesses.masks["exact"]]] = 2
    row = np.arange(len(weight))
    out = {}
    for arm in ARMS:
        old_name = "paired_joint" if arm.endswith("_joint") else "paired"
        a, b = (metrics.names.index(x) for x in (arm, old_name))
        new, previous = metrics.first[:, a], metrics.first[:, b]
        delta = metrics.rank[:, a, 0] - metrics.rank[:, b, 0]
        gain = (target == new) & (target != previous)
        loss = (target == previous) & (target != new)
        before, after = kind[row, previous], kind[row, new]
        out[arm] = dict(
            baseline=old_name,
            changed=int((new != previous).sum()),
            wins=int((delta > 0).sum()),
            losses=int((delta < 0).sum()),
            gains=weight @ np.maximum(delta, 0),
            cost=weight @ np.maximum(-delta, 0),
            rescued=int(gain.sum()),
            lost=int(loss.sum()),
            rescued_same=int((gain & (before > 0)).sum()),
            lost_same=int((loss & (after > 0)).sum()),
            rescued_exact=int((gain & (before == 2)).sum()),
            lost_exact=int((loss & (after == 2)).sum()),
        )
    return out


def summary(ref, tape, native, metrics, target, family, masks, weight, w, draws):
    """Only a small number of registered cells receive full contrast families."""
    require(
        ref["target"] == data.sha(target)
        and ref["family"] == data.sha(family)
        and int(np.isfinite(native).sum()) == ref["positions"],
        "different grade axes",
    )
    cells = {**masks, **w.strata}
    selected = ("all", "equal", "exact_alias", "unique")
    census = {k: stats.summarize(metrics, family, cells[k], draws=draws) for k in selected}
    series = dict(zip(metrics.names, (*tape.logits, native), strict=True))
    rivals = {}
    groups = w.masks.copy()
    if "c3" in masks:
        masked = masks["c3"][w.left // native.shape[1]]
        groups.update(same_c3=masked, exact_c3=masked & w.masks["exact"], same_members=~masked)
    for name, active in groups.items():
        rivals[name] = pair_report(
            series,
            family,
            w.left[active],
            w.right[active],
            draws if name in ("same", "exact", "observed_split", "absence_split", "same_c3") else 0,
        )
    for name in REFERENCE:
        for k, v in ref["cells"]["all"]["scores"][name].items():
            require(abs(census["all"]["scores"][name][k] - v) < 1e-12, "changed physical baseline")
        require(
            abs(
                rivals["same"]["scores"][name]["pair_auc"] - ref["rivals"]["same"]["scores"][name]["pair_auc"]
            )
            < 1e-12,
            "changed same-coverage AUC",
        )
    require(rivals["same"]["pairs"] == ref["rivals"]["same"]["pairs"], "wrong equal rival count")
    strata = {
        k: dict(n=int(v.sum()), rr25=dict(zip(metrics.names, metrics.rank[v, :, 0].mean(0), strict=True)))
        for k, v in cells.items()
        if v.any()
    }
    doc = dict(
        arms=metrics.names,
        draws=draws,
        positions=ref["positions"],
        ties=metrics.tied,
        family=ref["family"],
        target=ref["target"],
        cells=census,
        strata=strata,
        turnover=turnover(metrics, weight, target, w, native.shape[1]),
        rivals=rivals,
        witnesses={k: data.sha(v) for k, v in w.masks.items()},
        simultaneous="All 66 order pairs per endpoint and population. Mechanism slices are exploratory.",
    )
    return doc, cells


def receiver(tape, ref, bridge, sites):
    menu = old.rel_issue.load_receiver()
    require(
        menu.sha256 == ref["menu"] and np.array_equal(menu.valid, bridge.index != 0), "different receiver"
    )
    truth = old.rel_issue_grade.attach(menu)
    require(truth.sha256 == ref["labels"], "changed receiver labels")
    native = np.where(menu.valid, menu.scores, -np.inf)
    metrics = stats.evaluate(tape, truth.target, native)
    old.reader.verify_reference(menu, truth, metrics.rank[:, -1])
    w = witnesses("receiver", bridge, sites, truth.target, ref)
    fit = old.rel_issue.load_fit()
    require(ref["fitting_menu"] == fit.sha256, "changed FIT menu")
    masks = old.reader.strata(menu, truth, fit)
    n = len(truth.target)
    doc, _ = summary(
        ref, tape, native, metrics, truth.target, truth.family, masks, np.full(n, 1 / n), w, old.reader.DRAWS
    )
    doc.update(labels=truth.sha256, fit_menu=fit.sha256, primary="cells.all.matched.context - paired.rr25")
    return doc


def historical(tape, ref, bridge, sites):
    history = live.inputs.load(ref["menu"])
    selected = history.selected()
    valid = selected >= 0
    require(np.array_equal(bridge.index != 0, valid), "changed historical positions")
    raw, _ = live.issue.restore(tape.logits, tape.miss, valid, selected[valid])
    names = (*tape.arms, stats.CONTROL)
    start = np.flatnonzero(np.r_[True, np.diff(history.owner) != 0])
    order = {
        k: live.judge.order(start, history.keys, z)
        for k, z in zip(names, (*raw, history.prices), strict=True)
    }
    truth, target, family, masks, _ = old.previous.historical_labels(history, selected)
    rr = {k: live.judge.paid(q, truth) for k, q in order.items()}
    leaders = np.stack([((history.keys[selected] == q[:, :1]) & valid).argmax(1) for q in order.values()])
    native = np.where(valid, history.prices[selected], -np.inf)
    metrics = stats.evaluate(tape, target, native, lexical=np.stack(list(rr.values())), order=leaders)
    w = witnesses("historical", bridge, sites, target, ref)
    c3 = masks["c3"]
    weight = 0.85 * (~c3) / (~c3).sum() + 0.15 * c3 / c3.sum()
    doc, cells = summary(ref, tape, native, metrics, target, family, masks, weight, w, live.judge.DRAWS)
    pairs = list(combinations(names, 2))
    for name in ("full", "no_known_contact_family"):
        active = masks["all"] if name == "full" else masks[name]
        doc[name] = live.report(family, cells, rr, pairs, active)
        for k in REFERENCE:
            require(
                doc[name]["hits"][k] == ref[name]["hits"][k]
                and abs(doc[name]["scores"]["exact"][k] - ref[name]["scores"]["exact"][k]) < 1e-12,
                "changed mixed baseline",
            )
    live.verify(doc)
    doc["primary"] = "full.contrasts.context - paired.exact"
    return doc


def run(role, pin, fit):
    from scripts.discovery import context_issue

    require(role in alias.PINS, "invalid evaluation role")
    supplied = context_issue.load(pin, fit, role)
    ref = reference(role)
    previous = cleavage_issue.load(ref["issue"], ref["fit"], role)
    bridge, sites = alias.physical(role)
    require(
        ref["physical"]["bridge"] == bridge.sha256 and ref["menu"] == bridge.menu and role == bridge.role,
        "different bridge",
    )
    base = old.cleavage_base.load(role)
    scores, checks = merge(supplied, pin, previous, ref, base, bridge.index != 0)
    doc = (receiver if role == "receiver" else historical)(scores, ref, bridge, sites)
    doc.update(
        schema="casmi.discovery.context-grade.v1",
        role=role,
        issue=pin,
        fit=fit,
        menu=bridge.menu,
        bridge=bridge.sha256,
        offsets=base.sha256,
        reference=alias.PINS[role],
        checks=checks,
        evaluator=data.digest(__file__),
        allow_promotion=False,
        sources={
            m.__name__: data.digest(m.__file__)
            for m in (
                context_issue,
                old,
                alias,
                topology,
                topology.relational,
                cleavage_issue,
                old.cleavage_base,
                stats,
                old.previous,
                old.reader,
                old.reader.round_grade,
                old.reader.metric,
                old.rel_issue,
                old.rel_issue_grade,
                live,
                live.judge,
                live.issue,
                live.inputs,
            )
        },
    )
    return doc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", choices=alias.PINS, required=True)
    parser.add_argument("--issue", required=True)
    parser.add_argument("--fit", required=True)
    args = parser.parse_args()
    target = ROOT / args.role
    require(not target.exists() and not target.is_symlink(), "existing grade")
    with usage.Scope() as scope, threadpool_limits(limits=1):
        doc = run(args.role, args.issue, args.fit)
    doc.update(usage=usage.process(), scope=scope.report())
    ROOT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=ROOT) as tmp:
        stage = Path(tmp) / "grade"
        stage.mkdir()
        (stage / "grade.json").write_text(json.dumps(doc, allow_nan=False, indent=2) + "\n")
        stage.rename(target)
    print(data.digest(target / "grade.json"), doc["usage"], doc["scope"])
    if args.role == "receiver":
        block = doc["cells"]["all"]
        print({k: float(v["rr25"]) for k, v in block["scores"].items()})
        print(block["matched"]["context - paired"]["rr25"])
    else:
        print(doc["full"]["scores"]["exact"])
        print(doc["full"]["contrasts"]["context - paired"]["exact"])
    for key in ("same", "exact"):
        print(key, {k: float(v["pair_auc"]) for k, v in doc["rivals"][key]["scores"].items()})


if __name__ == "__main__":
    main()
