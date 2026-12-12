"""Grade a physical event trial after issuance on the original exposed menus.

Run python -m scripts.discovery.event_grade --trial ion_hazard_issue
    --role receiver --issue SHA256 --fit SHA256

The issuer declares ARMS and COMPARISONS. PRIMARY defaults to the first
contrast. An optional grade_checks(tape, base, valid) returns extra diagnostics
on signed decisions before any answers are attached.
"""

from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import cleavage_alias as alias
from scripts.discovery import cleavage_grade as old
from scripts.discovery import cleavage_issue, event_issue
from scripts.discovery import context_grade as context
from scripts.discovery import refit_model_data as data
from scripts.discovery import rel_live_grade as live
from scripts.discovery import transfer_grade_metrics as stats
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_event_grade_20261212")
ROLE = tuple(alias.PINS)


def declaration(trial):
    arms = trial.ARMS
    require(
        isinstance(arms, tuple)
        and arms
        and all(isinstance(k, str) and k.isidentifier() for k in arms)
        and len(arms) == len(set(arms))
        and not set(arms) & set(context.REFERENCE),
        "invalid trial arms",
    )
    for name in arms:
        if name.endswith("_joint"):
            require(name.removesuffix("_joint") in arms, "missing transfer counterpart")
    pairs = trial.COMPARISONS
    require(
        isinstance(pairs, tuple)
        and pairs
        and all(
            isinstance(pair, tuple)
            and len(pair) == 2
            and pair[0] in arms
            and pair[1] in (*arms, *context.CONTROL)
            and pair[0] != pair[1]
            for pair in pairs
        )
        and len(set(map(frozenset, pairs))) == len(pairs),
        "invalid registered comparisons",
    )
    primary = getattr(trial, "PRIMARY", pairs[0])
    require(primary in pairs, "primary not registered")
    return pairs, primary


def verify(trial, tape, pin, previous, ref, base, valid):
    """Reject any silent change to comparator, support, null odds or common corrections."""
    stats.verify_tape(tape, pin, ref["menu"], valid)
    stats.verify_tape(previous, ref["issue"], ref["menu"], valid)
    require(
        tape.arms == trial.ARMS
        and base.sha256 == ref["offsets"]
        and base.menu == ref["menu"]
        and set(previous.arms) == set(old.ARMS),
        "wrong trial or baseline",
    )
    controls = {}
    unit = float(np.finfo(np.float32).eps)

    def check(name, diff, scale, steps):
        require(
            np.isfinite(diff).all() and np.all(np.abs(diff) <= steps * unit * np.maximum(1.0, scale)),
            f"inconsistent {name}",
        )
        controls[name] = float(np.abs(diff).max(initial=0))

    odds = {k: old.null_odds(getattr(base, k), getattr(base, k + "_miss")) for k in old.cleavage_base.ARMS}
    prices = dict(zip(tape.arms, tape.logits, strict=True))
    for key, miss in zip(tape.arms, tape.miss, strict=True):
        joint = key.endswith("_joint")
        offset = "joint" if joint else "transfer"
        z = prices[key]
        if joint:
            counterpart = prices[key.removesuffix("_joint")]
            x, y, a, b = (s[valid].astype(float) for s in (counterpart, z, base.transfer, base.joint))
            check(key + "_offset", (x - a) - (y - b), np.abs(x) + np.abs(y) + np.abs(a) + np.abs(b), 4)
        scale = np.maximum(np.abs(z.max(1)), np.abs(getattr(base, offset).max(1))) + np.abs(odds[offset])
        check(key + "_null", old.null_odds(z, miss) - odds[offset], scale, 32)
    if hasattr(trial, "grade_checks"):
        controls["extra"] = trial.grade_checks(tape, base, valid)
        require(isinstance(controls["extra"], dict), "grade_checks must return a mapping")
    idx = [previous.arms.index(k) for k in context.CONTROL]
    return SimpleNamespace(
        arms=(*tape.arms, *context.CONTROL),
        logits=np.concatenate([tape.logits, previous.logits[idx]]),
        miss=np.concatenate([tape.miss, previous.miss[idx]]),
    ), controls


def opportunities(bridge, sites, target):
    """Answer-only physical diagnostics. Never feed these variables into a decision."""
    valid = bridge.index != 0
    n, width = valid.shape
    hits = target < width
    row = np.arange(n)
    col = np.where(hits, target, 0)
    require(
        target.shape == (n,)
        and np.all((target >= 0) & (target <= width))
        and valid[row[hits], col[hits]].all(),
        "invalid target axis",
    )
    draw = np.where(hits, bridge.index[row, col], 0)
    slot = row * width + col
    starts, stops = bridge.hit_off[slot], bridge.hit_off[slot + 1]
    amount = np.where(hits, stops - starts, 0)
    offsets = amount.cumsum() - amount
    owner = np.repeat(row, amount)
    indices = np.arange(len(owner)) + np.repeat(starts - offsets, amount)
    peaks = bridge.hits[indices, 0].astype(np.int32)
    x = bridge.values
    keep = x[..., 0] > 0
    require(keep.any(1).all() and keep[owner, peaks].all(), "missing measured ion")
    count = x[row, keep.argmax(1), 9].astype(np.int64)
    scan = x[..., 5].astype(np.int64)
    require(
        ((count[:, None] == x[..., 9]) | ~keep).all()
        and ((scan >= 0) & (scan < count[:, None]) | ~keep).all(),
        "invalid physical scan index",
    )
    ordered = np.sort(np.where(keep, scan, -1), axis=1)
    represented = (ordered[:, 0] >= 0).astype(int) + (ordered[:, 1:] != ordered[:, :-1]).sum(1)
    radix = count.max() + 1
    unique = np.unique(owner * radix + scan[owner, peaks])
    covered = np.bincount(unique // radix, minlength=n)
    require((covered <= represented).all() and (represented <= count).all(), "bad scan support")
    codes = sites[draw]
    alive = codes[..., 0] != 0
    size = codes[..., 3] & 15
    incomplete = np.empty(len(sites), bool)
    for start in range(0, len(sites), 32768):
        sl = slice(start, start + 32768)
        incomplete[sl] = ((sites[sl, :, 2] & 192) != 0).any(1)
    full = hits & ~incomplete[draw]
    connected = full & (bridge.whole[draw, 0] == 0)
    cuts = np.diff(bridge.cut_off)
    number = cuts[draw]
    rivals = valid & hits[:, None] & (np.arange(width) != col[:, None])
    compared = rivals.any(1)
    med = np.zeros(n)
    med[compared] = np.nanmedian(np.where(rivals, cuts[bridge.index], np.nan)[compared], axis=1)
    masks = dict(
        scan_single=count == 1,
        scan_multi=count > 1,
        scan_dropped=represented < count,
        scan_all_represented=represented == count,
        scan_unsupported=hits & (covered == 0),
        scan_one_supported=hits & (covered == 1),
        scan_many_supported=hits & (covered >= 2),
        scan_partial=hits & (covered < count),
        scan_complete=hits & (covered == count),
        scan_some_supported=hits & (covered > 0) & (covered < count),
        burden_0=hits & (amount == 0),
        burden_1_7=hits & (amount > 0) & (amount < 8),
        burden_8_31=hits & (amount >= 8) & (amount < 32),
        burden_32_plus=hits & (amount >= 32),
        cuts_above=compared & (number > med),
        cuts_equal=compared & (number == med),
        cuts_below=compared & (number < med),
        cutless=hits & (number == 0),
        incomplete_graph=hits & incomplete[draw],
        chain=connected & (number > 0) & ~(size > 0).any(1),
        large_ring=connected & (size >= 8).any(1),
        ring_rich=connected & (2 * (size > 0).sum(1) >= alive.sum(1)),
    )
    report = dict(
        scans=int(count.sum()),
        represented=int(represented.sum()),
        supported=int(covered.sum()),
        hit_events=int(amount.sum()),
        answer_cuts=int(number.sum()),
        incomplete_candidates=int(incomplete[bridge.index].sum()),
        positions=int(valid.sum()),
        groups={k: int(v.sum()) for k, v in masks.items()},
        mask_sha=data.sha(np.stack(list(masks.values()))),
    )
    return masks, report


def profile(role):
    ref = context.reference(role)
    bridge, sites = alias.physical(role)
    target = context.labels(role, ref)
    require(
        ref["physical"]["bridge"] == bridge.sha256 and data.sha(target) == ref["target"],
        "changed grade scope",
    )
    return opportunities(bridge, sites, target)[1]


OPPORTUNITY = {
    "receiver": "ca726c34f11ad05b80149eeacd9bcfe75931cf4fec07936ec854b106f7846bb0",
    "historical": "359d29253a1db79c7812d4cc80d078a19c6cbfa1e8f08478af47672aff85a33e",
}


def intervals(names, values, fields, family, pairs, draws):
    """Reuse the paired family procedure with exactly the registered contrasts."""
    if len(np.unique(family)) < 2:
        return {}
    x, y = np.array([(names.index(a), names.index(b)) for a, b in pairs]).T
    diffs = values[:, x] - values[:, y]
    means = diffs.mean(0)
    ci, bands = old.reader.round_grade.intervals(family, diffs, draws=draws)
    return {
        f"{a} - {b}": {
            name: dict(delta=means[i, j], bootstrap95=ci[i, j].tolist(), simultaneous95=bands[i, j].tolist())
            for j, name in enumerate(fields)
        }
        for i, (a, b) in enumerate(pairs)
    }


def cell(m, family, use, pairs, draws, *, primary=False):
    groups = family[use]
    out = old.reader.concentration(groups)
    scores = {}
    rank = m.rank[use]
    outside = m.outside[use]
    out["miss_frequency"] = outside.mean()
    for j, key in enumerate(m.names):
        score = dict(zip(stats.RANK, rank[:, j].mean(0), strict=True))
        if key != stats.CONTROL:
            risk = m.risk[use, j]
            miss = m.probability[use, j]
            score.update(
                dict(zip(stats.RISK, risk.mean(0), strict=True)),
                miss_probability=miss.mean(),
                miss_auc=stats.miss_auc(miss, outside),
                nll_given_hit=(risk[~outside, 0] - risk[~outside, 1]).mean() if (~outside).any() else None,
            )
        scores[key] = score
    out["scores"] = scores
    if draws:
        if primary:
            values = np.concatenate((rank[:, :-1], m.risk[use]), axis=-1)
            fields = (*stats.RANK, *stats.RISK)
        else:
            values, fields = rank[:, :-1, :1], stats.RANK[:1]
        out["matched"] = intervals(m.names[:-1], values, fields, groups, pairs, draws)
    return out


def turnover(m, weight, target, w, width, pairs):
    kind = np.zeros((len(target), width), np.uint8)
    kind.flat[w.right] = 1
    kind.flat[w.right[w.masks["exact"]]] = 2
    row = np.arange(len(target))
    result = {}
    for a, b in pairs:
        i, j = m.names.index(a), m.names.index(b)
        new, prev = m.first[:, i], m.first[:, j]
        delta = m.rank[:, i, 0] - m.rank[:, j, 0]
        gain = (new == target) & (prev != target)
        loss = (prev == target) & (new != target)
        x, y = kind[row, prev], kind[row, new]
        result[f"{a} - {b}"] = dict(
            gains=weight @ np.maximum(delta, 0),
            cost=weight @ np.maximum(-delta, 0),
            wins=int((delta > 0).sum()),
            losses=int((delta < 0).sum()),
            changed=int((new != prev).sum()),
            rescued=int(gain.sum()),
            lost=int(loss.sum()),
            rescued_same=int((gain & (x > 0)).sum()),
            lost_same=int((loss & (y > 0)).sum()),
            rescued_exact=int((gain & (x == 2)).sum()),
            lost_exact=int((loss & (y == 2)).sum()),
        )
    return result


def comparisons(prices, family, left, right, pairs, draws):
    n, width = next(iter(prices.values())).shape
    rows = left // width
    names = tuple(prices)
    margin = {}
    values = []
    for key, z in prices.items():
        v = z.reshape(-1)
        margin[key] = delta = v[left].astype(float) - v[right]
        active, statistics = context.pair_metrics(rows, delta, n)
        values.append(statistics)
    groups = family[active]
    out = old.reader.concentration(groups)
    out["pairs"] = len(rows)
    out["scores"] = {
        name: dict(zip(context.PAIR_METRICS, value.mean(0), strict=True))
        for name, value in zip(names, values, strict=True)
    }
    switches = {}
    for a, b in pairs:
        x, y = margin[a], margin[b]
        switches[f"{a} - {b}"] = dict(
            wins=int(((x > 0) & (y < 0)).sum()),
            losses=int(((x < 0) & (y > 0)).sum()),
            ties=int(((x == 0) | (y == 0)).sum()),
            changed=int(np.sum(np.abs(x - y) > 1e-4)),
        )
    out["turnover"] = switches
    if draws:
        out["matched"] = intervals(
            names, np.stack(values, 1)[:, :, :2], context.PAIR_METRICS[:2], groups, pairs, draws
        )
    return out


def population(role, tape, ref):
    """Reproduce original owner metrics, including the historical lexical tie rule."""
    if role == "receiver":
        menu = old.rel_issue.load_receiver()
        require(menu.sha256 == ref["menu"], "wrong physical menu")
        labels = old.rel_issue_grade.attach(menu)
        require(labels.sha256 == ref["labels"], "wrong labels")
        native = np.where(menu.valid, menu.scores, -np.inf)
        metrics = stats.evaluate(tape, labels.target, native)
        old.reader.verify_reference(menu, labels, metrics.rank[:, -1])
        fit = old.rel_issue.load_fit()
        require(fit.sha256 == ref["fitting_menu"], "different fitting support")
        return SimpleNamespace(
            native=native,
            metrics=metrics,
            target=labels.target,
            family=labels.family,
            masks=old.reader.strata(menu, labels, fit),
            weight=np.full(len(native), 1 / len(native)),
            draws=old.reader.DRAWS,
        )
    history = live.inputs.load(ref["menu"])
    selected = history.selected()
    valid = selected >= 0
    raw, _ = live.issue.restore(tape.logits, tape.miss, valid, selected[valid])
    names = (*tape.arms, stats.CONTROL)
    start = np.flatnonzero(np.r_[True, np.diff(history.owner) != 0])
    order = {
        k: live.judge.order(start, history.keys, z)
        for k, z in zip(names, (*raw, history.prices), strict=True)
    }
    truth, target, family, masks, _ = old.previous.historical_labels(history, selected)
    native = np.where(valid, history.prices[selected], -np.inf)
    rr = {k: live.judge.paid(q, truth) for k, q in order.items()}
    leaders = np.stack([((history.keys[selected] == q[:, :1]) & valid).argmax(1) for q in order.values()])
    metrics = stats.evaluate(tape, target, native, lexical=np.stack(list(rr.values())), order=leaders)
    c3 = masks["c3"]
    return SimpleNamespace(
        native=native,
        metrics=metrics,
        target=target,
        family=family,
        masks=masks,
        weight=0.85 * (~c3) / (~c3).sum() + 0.15 * c3 / c3.sum(),
        draws=live.judge.DRAWS,
        rr=rr,
    )


def summarize(role, tape, ref, p, bridge, sites, pairs):
    require(
        data.sha(p.family) == ref["family"]
        and data.sha(p.target) == ref["target"]
        and np.array_equal(np.isfinite(p.native), bridge.index != 0),
        "different target, family or active subset",
    )
    w = context.witnesses(role, bridge, sites, p.target, ref)
    opportunity, info = opportunities(bridge, sites, p.target)
    require(info["mask_sha"] == OPPORTUNITY[role], "different stratification")
    groups = {**p.masks, **w.strata, **opportunity}
    selected = (
        "all",
        "equal",
        "exact_alias",
        "unique",
        "scan_complete",
        "scan_partial",
        "cuts_above",
        "cuts_below",
        "large_ring",
        "chain",
        "ring_rich",
        "burden_1_7",
        "burden_8_31",
        "burden_32_plus",
        "np250",
        "v13_C1",
        "v13_C2",
        "c3",
        "reader_never",
        "unseen",
    )
    cells = {
        k: cell(p.metrics, p.family, v, pairs, p.draws if k in selected else 0, primary=k == "all")
        for k, v in groups.items()
        if v.any()
    }
    masks = w.masks.copy()
    if role == "historical":
        c3 = groups["c3"][w.left // p.native.shape[1]]
        masks.update(same_c3=c3, exact_c3=c3 & masks["exact"], same_members=~c3)
    prices = dict(zip(p.metrics.names, (*tape.logits, p.native), strict=True))
    rivals = {
        k: comparisons(
            prices,
            p.family,
            w.left[v],
            w.right[v],
            pairs,
            p.draws if k in ("same", "exact", "observed_split", "absence_split", "same_c3") else 0,
        )
        for k, v in masks.items()
        if v.any()
    }
    for name in context.REFERENCE:
        for key, value in ref["cells"]["all"]["scores"][name].items():
            require(abs(cells["all"]["scores"][name][key] - value) < 1e-12, "wrong baseline endpoint")
        for key in ("pair_auc", "margin"):
            require(
                abs(rivals["same"]["scores"][name][key] - ref["rivals"]["same"]["scores"][name][key]) < 1e-12,
                "different coverage rivals",
            )
    doc = dict(
        opportunity=info,
        labels=ref.get("labels"),
        family=ref["family"],
        target=ref["target"],
        positions=ref["positions"],
        draws=p.draws,
        arms=p.metrics.names,
        ties=p.metrics.tied,
        cells=cells,
        rivals=rivals,
        turnover=turnover(p.metrics, p.weight, p.target, w, p.native.shape[1], pairs),
    )
    if role == "historical":
        for name in ("full", "no_known_contact_family"):
            use = groups["all"] if name == "full" else groups[name]
            doc[name] = live.report(p.family, groups, p.rr, pairs, use)
            for key in context.REFERENCE:
                require(
                    doc[name]["hits"][key] == ref[name]["hits"][key]
                    and abs(doc[name]["scores"]["exact"][key] - ref[name]["scores"]["exact"][key]) < 1e-12,
                    "changed historical prices",
                )
        live.verify(doc)
    return doc


def trial_name(name):
    require(name.isidentifier() and name.endswith("_issue"), "expected a discovery issuer basename")
    return name.removesuffix("_issue")


def run(trial, pin, fit, role):
    pairs, primary = declaration(trial)
    tape = event_issue.load(trial, pin, fit, role)
    ref = context.reference(role)
    previous = cleavage_issue.load(ref["issue"], ref["fit"], role)
    base = old.cleavage_base.load(role)
    bridge, sites = alias.physical(role)
    require(
        bridge.role == role and bridge.menu == ref["menu"] and bridge.sha256 == ref["physical"]["bridge"],
        "different bridge",
    )
    scores, checks = verify(trial, tape, pin, previous, ref, base, bridge.index != 0)
    if hasattr(trial, "grade_checks"):
        stats.verify_tape(tape, pin, ref["menu"], bridge.index != 0)
    p = population(role, scores, ref)
    doc = summarize(role, scores, ref, p, bridge, sites, pairs)
    doc.update(
        schema="casmi.discovery.event-grade.v1",
        role=role,
        trial=trial.__name__,
        issue=pin,
        fit=fit,
        menu=tape.menu,
        offsets=base.sha256,
        reference=alias.PINS[role],
        bridge=bridge.sha256,
        checks=checks,
        comparisons=pairs,
        primary=" - ".join(primary),
        evaluator=data.digest(__file__),
        sources={
            m.__name__: data.digest(m.__file__)
            for m in (
                trial,
                trial.TRAIN,
                event_issue,
                old,
                context,
                alias,
                context.topology,
                context.topology.relational,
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
        allow_promotion=False,
    )
    return doc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", required=True)
    parser.add_argument("--role", choices=ROLE, required=True)
    parser.add_argument("--fit", required=True)
    parser.add_argument("--issue", required=True)
    args = parser.parse_args()
    target = ROOT / trial_name(args.trial) / args.role
    require(not target.is_symlink() and not target.exists(), "existing grade")
    trial = importlib.import_module("scripts.discovery." + args.trial)
    with usage.Scope() as scope, threadpool_limits(limits=1):
        doc = run(trial, args.issue, args.fit, args.role)
    doc.update(usage=usage.process(), scope=scope.report())
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        stage = Path(tmp) / "grade"
        stage.mkdir()
        (stage / "grade.json").write_text(json.dumps(doc, allow_nan=False, indent=2) + "\n")
        stage.rename(target)
    print(data.digest(target / "grade.json"), doc["usage"], doc["scope"])
    if args.role == "receiver":
        report = doc["cells"]["all"]
        print({k: float(v["rr25"]) for k, v in report["scores"].items()})
        print(report["matched"][doc["primary"]]["rr25"])
    else:
        print(doc["full"]["scores"]["exact"])
        print(doc["full"]["contrasts"][doc["primary"]]["exact"])
    for key in ("same", "exact"):
        print(key, {k: float(v["pair_auc"]) for k, v in doc["rivals"][key]["scores"].items()})


if __name__ == "__main__":
    main()
