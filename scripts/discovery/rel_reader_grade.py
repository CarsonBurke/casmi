"""Adjudicate a frozen 128-way molecular reader with a genuine outside event."""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import metric, usage
from scripts.discovery import (
    catalogue_replay,
    challenge_grade,
    isomer_support,
    join_decisions,
    panel_nested,
    read_depth,
    rel_bank,
    rel_bank_witness,
    rel_issue,
    rel_issue_grade,
    rel_issue_release,
    rotation_plan,
    rotation_support,
    round_grade,
)
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_rel_reader_grade_20261212")
READERS = ("joint", "ce", "prior", "sites", "scans")
ARMS = (*READERS, "structure")
RANK = ("rr25", "first", "paid")
RISK = ("nll", "miss_nll", "miss_brier")
DRAWS = round_grade.judge.DRAWS


def verify_tape(tape, pin, menu):
    """Authenticate the support and every mask before any answer attachment."""
    live = menu.valid
    require(
        menu.role == "receiver"
        and tape.menu == menu.sha256
        and tape.sha256 == pin
        and len(tape.arms) == len(READERS)
        and set(tape.arms) == set(READERS)
        and tape.logits.shape == (len(READERS), *live.shape)
        and tape.miss.shape == (len(READERS), len(live))
        and tape.logits.dtype == tape.miss.dtype == np.float32
        and live.any(1).all()
        and np.isfinite(tape.miss).all(),
        "changed reader release, arms or support",
    )
    for z in tape.logits:
        require(
            np.array_equal(np.isfinite(z), live) and np.isneginf(z[~live]).all(),
            "unpriced molecule or invalid padding",
        )


def positions(logits, target):
    """The outside slot never displaces a molecule. Return its credit as zero."""
    n, k = logits.shape
    hit = target < k
    require(
        target.shape == (n,) and target.dtype.kind == "i" and ((target >= 0) & (target <= k)).all(),
        "bad target",
    )
    price = logits[np.arange(n), np.where(hit, target, 0)]
    require(np.isfinite(price[hit]).all(), "target hidden in padding")
    above, tied = metric.place(logits, np.where(hit, price, 0)[:, None])
    higher = np.where(hit, above.sum(1), metric.MAX_RANK)
    equal = np.where(hit, tied.sum(1) - 1, 0)
    return round_grade.frozen.credit(higher, equal), equal


def posterior(logits, miss, target):
    """Factor log loss into a support decision and a conditional key decision."""
    n, k = logits.shape
    hit = target < k
    shifted = logits.astype(float) - logits.max(1).astype(float)[:, None]
    log_sum = np.log(np.exp(shifted).sum(1))
    odds = miss.astype(float) - logits.max(1) - log_sum
    probability = np.exp(-np.logaddexp(0, -odds))
    outside = np.logaddexp(0, np.where(hit, odds, -odds))
    exact = np.where(hit, log_sum - shifted[np.arange(n), np.where(hit, target, 0)], 0.0)
    return np.column_stack((outside + exact, outside, np.square(probability - ~hit))), probability


def evaluate(menu, labels, tape):
    require(
        labels.indexed.shape == labels.family.shape == labels.target.shape == (len(menu.sid),)
        and ((labels.target == menu.sid.shape[1]) | labels.indexed).all(),
        "invalid selection or answer axes",
    )
    rank, risks, probabilities, tied = [], [], [], {}
    for name in READERS:
        i = tape.arms.index(name)
        credit, equal = positions(tape.logits[i], labels.target)
        losses, prob = posterior(tape.logits[i], tape.miss[i], labels.target)
        rank.append(credit)
        risks.append(losses)
        probabilities.append(prob)
        tied[name] = int(np.count_nonzero(equal))
    control = np.where(menu.valid, menu.scores, -np.inf)
    credit, equal = positions(control, labels.target)
    tied["structure"] = int(np.count_nonzero(equal))
    rank.append(credit)
    return np.stack(rank, 1), np.stack(risks, 1), np.stack(probabilities, 1), tied


def verify_reference(menu, labels, control):
    """Reject even compensating changes that preserve an aggregate score."""
    ref, counts, order = join_decisions.control(read_depth.GRADE, len(menu.sid))
    require(
        np.array_equal(order[0], menu.sid[:, : metric.MAX_RANK])
        and np.array_equal(control, round_grade.frozen.credit(*counts[:, 0].T) * labels.indexed[:, None])
        and abs(control[:, 0].mean() - 0.5769721812504329) < 1e-12
        and ref["rotation"] == rotation_support.RECEIPT_SHA,
        "changed Structure order or per-owner credit",
    )


def verify_singletons(tape, singleton):
    """Moving peak-to-scan assignments is an identity when the sole scan is fixed."""
    joint, scan = (tape.arms.index(k) for k in ("joint", "scans"))
    require(
        singleton.any()
        and np.array_equal(tape.logits[joint, singleton], tape.logits[scan, singleton])
        and np.array_equal(tape.miss[joint, singleton], tape.miss[scan, singleton]),
        "scan intervention changed the one-scan negative control",
    )


def rotation_rows(fit):
    """Recover all sampled ordinals from the signed FIT witnesses, without touching fingerprints."""
    bank = fit.bits.bank
    source = {name: getattr(bank, name) for name in ("group", "formula", "off")}
    excluded = rel_bank_witness.exclusions(source, rel_bank.answers(bank))
    proof = round_grade.prior.entry(isomer_support.RELEASE, isomer_support.RECEIPT_SHA)
    path = isomer_support.ROOT / "layout.npz"
    require(
        proof["layout"] == data.digest(path)
        and proof["teacher"] == [0]
        and data.sha(excluded) == rotation_support.EXCLUDED_SHA,
        "different FIT exclusions or sampled formulas",
    )
    with np.load(path, allow_pickle=False) as f:
        base = SimpleNamespace(
            **{k: f[k] for k in ("address", "off", "rep_start", "formula", "native", "population")}
        )
    order, extra = rotation_plan.sample(base, excluded)
    require(
        data.sha(order) == rotation_support.ORDER_SHA and data.sha(extra) == rotation_support.ADDRESS_SHA,
        "changed sampled competitors",
    )
    return np.sort(base.address), extra


def contacts(rows, candidates):
    """Membership by physical ID. Neither catalogue absence nor padding is a contact."""
    upper = np.searchsorted(candidates, rows, side="right")
    lower = np.searchsorted(candidates, rows)
    return np.where(rows >= 0, upper - lower, 0)


def shared_support(group, target, reader, depth):
    """Require exposed and unexposed returned keys at the same composition and control rank band."""
    hit = target < depth
    stratum = 3 * group + (target > 0) + (target >= metric.MAX_RANK)
    eligible = np.bincount(stratum, weights=hit)
    exposed = np.bincount(stratum, weights=hit & reader)
    overlap = hit & (exposed[stratum] > 0) & (exposed[stratum] < eligible[stratum])
    return overlap & reader, overlap & ~reader


def strata(menu, labels, fit):
    bank = menu.bits.bank
    plan = panel_nested.Plan()
    owners, scans = np.unique(plan.rows(0)[:, 1], return_counts=True)
    require(
        plan.sha256 == data.PLAN
        and np.array_equal(owners, menu.owners)
        and scans.sum() == 106004
        and fit.role == "fit"
        and not np.isin(fit.owners, owners).any(),
        "changed physical roles",
    )
    source = fit.bits.bank
    slices = challenge_grade.training_slices(
        bank.formula[bank.group], source.formula, np.bincount(source.group), scans
    )
    rows = rel_bank.sids(bank, catalogue_replay.answers(bank))
    first, rest = rotation_rows(fit)
    fixed = contacts(rows, first) > 0
    rotation = fixed | (contacts(rows, rest) > 0)
    amount = contacts(rows, np.sort(fit.sid.ravel()))
    reader = amount > 0
    require(
        np.array_equal(labels.indexed, rows >= 0)
        and fixed.sum() == 309
        and rotation.sum() == 5003
        and slices["unseen"].sum() == 2931
        and not np.any((rotation | reader) & slices["unseen"]),
        "wrong projection exposure",
    )
    width = np.diff(bank.off)[bank.group]
    hit = labels.target < menu.sid.shape[1]
    common, uncommon = shared_support(bank.group, labels.target, reader, menu.sid.shape[1])
    return dict(
        all=width > 0,
        **slices,
        under128=width < 128,
        from128_to2047=(width >= 128) & (width < 2048),
        from2048_to9999=(width >= 2048) & (width < 10000),
        from10000=width >= 10000,
        indexed=labels.indexed,
        absent=~labels.indexed,
        pruned=labels.indexed & ~hit,
        retained=hit,
        outside=~hit,
        fixed=fixed,
        rotation=rotation,
        rotation_never=labels.indexed & ~rotation,
        reader=reader,
        reader_once=amount == 1,
        reader_repeated=amount > 1,
        reader_never=labels.indexed & ~reader,
        common_reader=common,
        common_never=uncommon,
        rotation_only=rotation & ~reader,
        reader_only=reader & ~rotation,
        both=reader & rotation,
        neither=labels.indexed & ~reader & ~rotation,
        native_first=labels.target == 0,
        native_2_to25=(labels.target > 0) & (labels.target < metric.MAX_RANK),
        native_26_to128=(labels.target >= metric.MAX_RANK) & hit,
    )


def concentration(family):
    sizes = np.unique(family, return_counts=True)[1]
    require(len(sizes) > 0, "empty family axis")
    return dict(
        owners=len(family),
        families=len(sizes),
        effective_families=len(family) ** 2 / float(sizes @ sizes),
        largest_family_share=float(sizes.max() / len(family)),
    )


def paired(family, rank, risks, *, draws=DRAWS):
    """Use one family draw for each comparison. Structure has no fitted null score."""
    pairs = tuple(combinations(range(len(ARMS)), 2))
    left, right = np.asarray(pairs).T
    delta = np.zeros((len(family), len(pairs), len(RANK) + len(RISK)))
    delta[:, :, : len(RANK)] = rank[:, left] - rank[:, right]
    trained = right < len(READERS)
    delta[:, trained, len(RANK) :] = risks[:, left[trained]] - risks[:, right[trained]]
    point, simultaneous = round_grade.intervals(family, delta, draws=draws)
    means = delta.mean(0)
    return {
        f"{ARMS[a]} - {ARMS[b]}": {
            name: dict(
                delta=means[i, j],
                bootstrap95=point[i, j].tolist(),
                simultaneous95=simultaneous[i, j].tolist(),
            )
            for j, name in enumerate((*RANK, *RISK) if trained[i] else RANK)
        }
        for i, (a, b) in enumerate(pairs)
    }


def calibration(probability, outside):
    """Calibration of probability mass reserved for a missing key."""
    groups = np.minimum(9, (probability * 10).astype(int))
    output = {}
    for j in np.unique(groups):
        mask = groups == j
        output[int(j)] = dict(
            owners=int(mask.sum()), probability=probability[mask].mean(), frequency=outside[mask].mean()
        )
    return output


def summarize(family, outside, rank, risks, probability, *, draws=DRAWS):
    result = concentration(family)
    result.update(
        miss_frequency=outside.mean(),
        scores={
            name: dict(zip(RANK, row, strict=True)) for name, row in zip(ARMS, rank.mean(0), strict=True)
        },
    )
    for i, name in enumerate(READERS):
        v = risks[:, i]
        result["scores"][name].update(
            dict(zip(RISK, v.mean(0), strict=True)),
            miss_probability=probability[:, i].mean(),
            nll_given_hit=(v[~outside, 0] - v[~outside, 1]).mean() if (~outside).any() else None,
        )
    result["matched"] = paired(family, rank, risks, draws=draws) if result["families"] >= 2 else {}
    return result


def turnover(rank):
    """Sum gains and losses on the original denominator, including censored observations."""
    result = {}
    for j, name in enumerate(READERS):
        d = rank[:, j, 0] - rank[:, -1, 0]
        result[name] = dict(
            wins=int((d > 0).sum()),
            losses=int((d < 0).sum()),
            gains=np.maximum(d, 0).mean(),
            cost=-np.minimum(d, 0).mean(),
            first_preserved=int(((rank[:, -1, 1] == 1) & (rank[:, j, 1] == 1)).sum()),
        )
    return result


def omit_family(family, rank):
    """Extremes of each reader's change vs Structure after leaving out one whole family."""
    _, index, counts = np.unique(family, return_inverse=True, return_counts=True)
    require(len(counts) >= 2, "no independent family")
    delta = rank[:, :-1, 0] - rank[:, -1:, 0]
    totals = np.column_stack([np.bincount(index, weights=x) for x in delta.T])
    values = (totals.sum(0) - totals) / (len(family) - counts[:, None])
    return {
        name: dict(low=v.min(), high=v.max(), equal_family_mean=(t / counts).mean())
        for name, v, t in zip(READERS, values.T, totals.T, strict=True)
    }


def run(pin, fit_pin):
    from scripts.discovery import rel_reader_issue

    tape = rel_reader_issue.load(pin, fit_pin)
    menu = rel_issue.load_receiver()
    verify_tape(tape, pin, menu)
    fit = rel_issue.load_fit()
    labels = rel_issue_grade.attach(menu)
    rank, risks, prob, ties = evaluate(menu, labels, tape)
    verify_reference(menu, labels, rank[:, -1])
    masks = strata(menu, labels, fit)
    verify_singletons(tape, masks["singleton"])
    outside = masks["outside"]
    return dict(
        schema="casmi.train.rel-reader-grade.v1",
        issued=pin,
        fit=fit_pin,
        menu=menu.sha256,
        labels=labels.sha256,
        fitting_menu=fit.sha256,
        control=read_depth.GRADE,
        arms=ARMS,
        scans=106004,
        positions=int(menu.valid.sum()),
        exact_singletons=int(masks["singleton"].sum()),
        ties=ties,
        bootstrap_draws=DRAWS,
        simultaneous="All arm pairs per endpoint and cell. The all-owner RR@25 family is primary.",
        turnover=turnover(rank),
        omit_family=omit_family(labels.family, rank),
        calibration={name: calibration(prob, outside) for name, prob in zip(READERS, prob.T, strict=True)},
        cells={
            name: summarize(labels.family[m], outside[m], rank[m], risks[m], prob[m])
            for name, m in masks.items()
            if m.any()
        },
        masks={name: data.sha(m) for name, m in masks.items()},
        code={
            mod.__name__: data.digest(mod.__file__)
            for mod in (
                metric,
                round_grade,
                round_grade.frozen,
                rel_issue,
                rel_issue_grade,
                rel_issue_release,
                rel_reader_issue,
                catalogue_replay,
                rotation_plan,
                rotation_support,
                rel_bank,
                rel_bank_witness,
                challenge_grade,
                join_decisions,
                read_depth,
            )
        },
        evaluator=data.digest(__file__),
        allow_promotion=False,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--issue", required=True)
    parser.add_argument("--fit", required=True)
    args = parser.parse_args()
    require(not ROOT.exists() and not ROOT.is_symlink(), "existing grade")
    with usage.Scope() as scope, threadpool_limits(limits=1):
        result = run(args.issue, args.fit)
    result.update(usage=usage.process(), scope=scope.report())
    with TemporaryDirectory(dir=ROOT.parent, prefix=".grade-") as temp:
        stage = Path(temp) / "grade"
        stage.mkdir()
        (stage / "grade.json").write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
        stage.rename(ROOT)
    print("Grade", data.digest(ROOT / "grade.json"), result["usage"], result["scope"])
    primary = result["cells"]["all"]
    print(primary["scores"])
    print({k: v["rr25"] for k, v in primary["matched"].items() if k.startswith("joint - ")})


if __name__ == "__main__":
    main()
