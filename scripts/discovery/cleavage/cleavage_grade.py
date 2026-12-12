"""Grade an issued physical reader against both fixed offsets, including peak-coverage aliases."""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from numba import njit
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import (
    cleavage_base,
    ion_bridge,
    ion_bridge_issue,
    ion_bridge_live,
    rel_issue,
    rel_issue_grade,
)
from scripts.discovery import refit_model_data as data
from scripts.discovery import rel_live_grade as live
from scripts.discovery import rel_reader_grade as reader
from scripts.discovery import transfer_grade as previous
from scripts.discovery import transfer_grade_metrics as stats
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_cleavage_grade_20261212")
REFERENCES = {
    "receiver": "f40d9b7ed7d84e425d28b66c90e1589f5dd8adaad714e0bc25be3a703a89f679",
    "historical": "48759ad44a588313c5a22f417ea809ab8ecfe29ac18c8150450469a87268143b",
}
ARMS = ("single", "paired", "paired_joint", "rewired", "rewired_joint")
NONEMPTY, MULTIPLE, BOTH, COSCAN, RAIL = 1, 2, 4, 8, 16
REPEATED, SELF_CROSS = 32, 64


@njit(cache=True)
def _signatures(off, hits, scan, width):
    """Stream physical events once. A multiply assigned peak cannot witness both ends."""
    words = np.zeros((len(off) - 1, 3), np.uint32)
    flags = np.zeros(len(words), np.uint8)
    # Epoch stamps avoid clearing an entire scan table on each of ~19M cuts.
    epoch = np.full(96, -1, np.int64)
    first_scan = np.zeros(96, np.uint8)
    directions = np.zeros(96, np.uint8)
    varied = np.zeros(96, np.bool_)
    peak_epoch = np.full(96, -1, np.int64)
    peak_side = np.zeros(96, np.uint8)
    for slot in range(len(words)):
        current, stamp, first_peak, sides, different = -1, -1, -1, 0, False
        for j in range(off[slot], off[slot + 1]):
            peak, cut, direction = hits[j, 0], hits[j, 1], hits[j, 2]
            if peak >= 96 or direction > 1 or cut < current:
                raise ValueError("invalid peak or unsorted cut")
            s = int(scan[slot // width, peak])
            if s < 0 or s >= 96:
                raise ValueError("missing represented scan")
            if cut != current:
                current, stamp, first_peak, sides, different = cut, j, peak, 0, False
            if peak_epoch[peak] == stamp:
                flags[slot] |= REPEATED
                if peak_side[peak] != direction:
                    flags[slot] |= SELF_CROSS
            else:
                peak_side[peak] = direction
                peak_epoch[peak] = stamp
            words[slot, peak // 32] |= np.uint32(1) << (peak % 32)
            flags[slot] |= NONEMPTY
            sides |= 1 << direction
            different |= first_peak != peak
            if different:
                flags[slot] |= MULTIPLE
                if sides == 3:
                    flags[slot] |= BOTH
            if epoch[s] != stamp:
                epoch[s] = stamp
                first_scan[s] = peak
                directions[s] = 0
                varied[s] = False
            directions[s] |= 1 << direction
            varied[s] |= peak != first_scan[s]
            if varied[s] and directions[s] == 3:
                flags[slot] |= COSCAN
            for col in (4, 6):
                value = int(hits[j, col]) + 256 * int(hits[j, col + 1])
                if 32767 <= value <= 32769:
                    flags[slot] |= RAIL
    return words, flags


def signatures(bridge, valid):
    """Three exact 32-bit words per slot, preserving distinct peaks across scans."""
    n, k = valid.shape
    off, hits = bridge.hit_off, bridge.hits
    require(
        off.shape == (n * k + 1,)
        and off.dtype == np.int32
        and off[0] == 0
        and off[-1] == len(hits)
        and (off[1:] >= off[:-1]).all()
        and hits.dtype == np.uint8
        and hits.shape == (len(hits), 8)
        and np.array_equal(bridge.index != 0, valid)
        and not np.diff(off).reshape(n, k)[~valid].any()
        and bridge.values.shape == (n, 96, 16),
        "invalid incidence axes or event on padding",
    )
    # A scan's physical index may exceed 95 when only a subset is represented.
    # Dense equality codes keep its occurrence relation without clipping identities.
    scans = np.where(bridge.values[..., 0] > 0, bridge.values[..., 5], -1).astype(np.int32)
    if scans.max() >= 96:
        for i in np.flatnonzero(scans.max(1) >= 96):
            keep = scans[i] >= 0
            scans[i, keep] = np.unique(scans[i, keep], return_inverse=True)[1]
    words, flags = _signatures(off, hits, scans, k)
    return words.reshape(n, k, 3), flags.reshape(n, k)


def population(bridge, valid, words, flags):
    # Sorting within a menu avoids forming a quadratic comparison cube.
    order = np.lexsort((*words.transpose(2, 0, 1), ~valid), axis=1)
    sorted_words = np.take_along_axis(words, order[..., None], axis=1)
    ordered = np.take_along_axis(valid, order, axis=1)
    same = (sorted_words[:, :-1] == sorted_words[:, 1:]).all(2) & ordered[:, 1:]
    repeated = np.zeros_like(valid)
    repeated[:, :-1] = same
    repeated[:, 1:] |= same
    return dict(
        owners=len(valid),
        positions=int(valid.sum()),
        events=len(bridge.hits),
        supported=int(np.count_nonzero(flags & NONEMPTY)),
        aliases=int(repeated.sum()),
        multiple_peaks_one_cut=int(np.count_nonzero(flags & MULTIPLE)),
        opposite_sides=int(np.count_nonzero(flags & BOTH)),
        opposite_sides_same_scan=int(np.count_nonzero(flags & COSCAN)),
        residual_rail=int(np.count_nonzero(flags & RAIL)),
        same_cut_repeated_peak=int(np.count_nonzero(flags & REPEATED)),
        both_sides_same_peak=int(np.count_nonzero(flags & SELF_CROSS)),
        peak_sha=data.sha(words),
        flag_sha=data.sha(flags),
    )


def support(words, flags, valid, target):
    """Partition reached truths by their exact coverage. A unique set need not contain a private peak."""
    n, k = valid.shape
    row = np.arange(n)
    reached = target < k
    col = np.where(reached, target, 0)
    require(
        ((target >= 0) & (target <= k)).all()
        and valid[row[reached], col[reached]].all()
        and words.shape == (n, k, 3)
        and flags.shape == valid.shape,
        "invalid truth or observation axis",
    )
    rival = valid & reached[:, None] & (np.arange(k) != col[:, None])
    key = words[row, col]
    same = (key[:, None] == words).all(-1) & rival
    equal = same.any(1)
    covered = reached & key.any(1)
    union = np.bitwise_or.reduce(words, axis=1, where=rival[..., None], initial=0)
    private = covered & (key & ~union).any(1)
    require(not (private & equal).any(), "exclusive peak shared with rival")
    state = flags[row, col]
    both = reached & ((state & BOTH) != 0)
    duplicate = ((flags & REPEATED) != 0).any(1)
    return same, dict(
        equal=equal,
        equal_nonempty=equal & covered,
        equal_empty=equal & ~covered,
        unique=reached & ~equal,
        unique_nonempty=covered & ~equal,
        private=private,
        no_private_unique=covered & ~private & ~equal,
        no_support=reached & ~covered,
        multiple=reached & ((state & MULTIPLE) != 0),
        bilateral=both,
        unilateral=covered & ~both,
        same_scan=reached & ((state & COSCAN) != 0),
        equal_bilateral=equal & both,
        equal_unilateral=equal & covered & ~both,
        repeated_peak_menu=duplicate,
        clean_menu=~duplicate,
        rail_menu=((flags & RAIL) != 0).any(1),
    )


def merge(base, tape, pin, role, menu, valid):
    """Extend the price axis with the two original controls, never mixing their scores."""
    stats.verify_tape(tape, pin, menu, valid)
    require(
        base.menu == menu and base.sha256 == cleavage_base.pin(role) and set(tape.arms) == set(ARMS),
        "different offset release or arms",
    )
    old = cleavage_base.ARMS
    logits = np.stack([getattr(base, name) for name in old])
    miss = np.stack([getattr(base, name + "_miss") for name in old])
    cleavage_base.validate(logits, miss, valid)
    return SimpleNamespace(
        arms=(*tape.arms, *old),
        logits=np.concatenate([tape.logits, logits]),
        miss=np.concatenate([tape.miss, miss]),
    )


def null_odds(logits, miss):
    """Log missing-key odds are invariant to the choice of conditional ranking scores."""
    top = logits.max(1).astype(float)
    return miss - top - np.log(np.exp(logits - top[:, None]).sum(1))


def invariants(tape, valid, fixed):
    """Constrain the two paths to the same learned increment and original outside odds."""
    scores = dict(zip(tape.arms, tape.logits, strict=True))
    out = {k: null_odds(z, miss) for k, z, miss in zip(tape.arms, tape.logits, tape.miss, strict=True)}
    require(fixed.shape == valid.shape and not fixed[~valid].any(), "invalid invariant mask")
    report = dict(fixed=int(fixed.sum()), fixed_rows=int((fixed | ~valid).all(1).sum()))
    unit = float(np.finfo(np.float32).eps)

    def check(name, diff, scale, steps):
        require(
            np.isfinite(diff).all() and np.all(np.abs(diff) <= steps * unit * np.maximum(1.0, scale)),
            f"inconsistent physical comparison {name}",
        )
        report[name] = float(np.abs(diff).max(initial=0))

    for key in ("paired", "rewired"):
        x, y, a, b = [scores[k][valid].astype(float) for k in (key, key + "_joint", "transfer", "joint")]
        check(key + "_offset", (x - a) - (y - b), np.abs(x) + np.abs(y) + np.abs(a) + np.abs(b), 4)
    for suffix in ("", "_joint"):
        x, y = (scores[k + suffix][fixed].astype(float) for k in ("paired", "rewired"))
        check("fixed" + suffix, x - y, np.abs(x) + np.abs(y), 128)
    for name in ARMS:
        ref = "joint" if name.endswith("_joint") else "transfer"
        scale = np.maximum(np.abs(scores[name].max(1)), np.abs(scores[ref].max(1)))
        check("null_" + name, out[name] - out[ref], scale + np.abs(out[ref]), 32)
    return report


def census(role, valid, tape, menu):
    bridge = ion_bridge.load(role) if role == "receiver" else ion_bridge_live.load()
    require(bridge.role == role and bridge.menu == menu, "different physical role")
    words, flags = signatures(bridge, valid)
    counts = population(bridge, valid, words, flags)
    expected = {
        "receiver": (
            "0a5e8fb12232e1e0d111725f4b1310d8c439a97e348a2b65bb937721c24e4a04",
            "cccc3d5fd33bd6d274abdbad605d7b1477eac3ecd3d71336dd364e29e9f22e5d",
        ),
        "historical": (
            "b10d9fc06f90fffc69a80e72ebdb64df599d88c017bdd5b76d41ef8d0da78160",
            "a61600685d0c85d72f11f7d9836d69577f2ccc89a338f18175661ce41e02e081",
        ),
    }
    require((counts["peak_sha"], counts["flag_sha"]) == expected[role], "changed physical events")
    cuts = np.diff(bridge.cut_off)[bridge.index]
    fixed = valid & ((cuts <= 1) | ((flags & NONEMPTY) == 0))
    return words, flags, dict(bridge=bridge.sha256, counts=counts, checks=invariants(tape, valid, fixed))


def turnover(m, family_weights, same, target):
    """Report gains and losses on the signed denominator. First identity uses issued tie order."""
    out = {}
    for name, ref in (
        ("single", "transfer"),
        ("paired", "transfer"),
        ("paired", "single"),
        ("paired", "rewired"),
        ("paired_joint", "joint"),
        ("paired_joint", "rewired_joint"),
    ):
        a, b = m.names.index(name), m.names.index(ref)
        delta = m.rank[:, a, 0] - m.rank[:, b, 0]
        new, old = m.first[:, a], m.first[:, b]
        row = np.arange(len(new))
        gain = (new == target) & (old != target)
        loss = (new != target) & (old == target)
        out[f"{name} - {ref}"] = dict(
            gains=family_weights @ np.maximum(delta, 0),
            cost=family_weights @ np.maximum(-delta, 0),
            wins=int((delta > 0).sum()),
            losses=int((delta < 0).sum()),
            changed=int((old != new).sum()),
            rescued=int(gain.sum()),
            lost=int(loss.sum()),
            rescued_equal=int((gain & same[row, old]).sum()),
            lost_equal=int((loss & same[row, new]).sum()),
        )
    return out


def archive(role, menu, base):
    path = previous.ROOT / role / "grade.json"
    ref = json.loads(rel_issue._read(path, REFERENCES[role], 3 << 20))
    require(ref["role"] == role and ref["issue"] == base.sha256 and ref["menu"] == menu, "wrong control")
    return ref


def confirm(doc, role, ref):
    """Match ordered receiver credits or deterministic historical ranks and both frozen offsets."""
    for name in ("transfer", "joint", "structure"):
        for k, v in ref["cells"]["all"]["scores"][name].items():
            require(abs(doc["cells"]["all"]["scores"][name][k] - v) < 1e-12, "changed baseline endpoint")
        if role == "historical":
            require(
                doc["full"]["hits"][name] == ref["full"]["hits"][name]
                and abs(doc["full"]["scores"]["exact"][name] - ref["full"]["scores"]["exact"][name]) < 1e-12,
                "different historical ordering",
            )
    require(all(doc[k] == ref[k] for k in ("family", "target", "positions")), "changed grade axes")


def report(tape, native, target, family, m, words, flags, masks, weights, draws, *, formula=None):
    valid = np.isfinite(native)
    same, strata = support(words, flags, valid, target)
    cells = {k: v for k, v in {**masks, **strata}.items() if v.any()}
    pair_masks = dict(
        same=same,
        same_nonempty=same & strata["equal_nonempty"][:, None],
        other_signature=valid & ~same,
    )
    if formula is not None:
        key = formula[np.arange(len(target)), np.minimum(target, valid.shape[1] - 1)]
        equal = (formula != "") & (formula == key[:, None])
        pair_masks.update(
            same_formula=valid & equal,
            same_signature_formula=same & equal,
            same_signature_c3=same & cells["c3"][:, None],
        )
    rivals = {"all": stats.comparisons(m.names, family, cells["all"], m.count, m.comparisons, draws=draws)}
    for name, mask in pair_masks.items():
        comparison = [stats.rivals(z, target, mask) for z in (*tape.logits, native)]
        values = np.stack([v for v, _ in comparison], 1)
        rivals[name] = stats.comparisons(m.names, family, cells["all"], comparison[0][1], values, draws=draws)
    require(
        rivals["same"]["pairs"] + rivals["other_signature"]["pairs"] == rivals["all"]["pairs"],
        "incomplete rival partition",
    )
    return dict(
        arms=m.names,
        draws=draws,
        positions=int(valid.sum()),
        family=data.sha(family),
        target=data.sha(target),
        ties=m.tied,
        cells={k: stats.summarize(m, family, v, draws=draws) for k, v in cells.items()},
        masks={k: data.sha(v) for k, v in cells.items()},
        turnover=turnover(m, weights, same, target),
        rivals=rivals,
    ), cells


def receiver(tape, base, pin):
    menu = rel_issue.load_receiver()
    valid = menu.valid
    scores = merge(base, tape, pin, "receiver", menu.sha256, valid)
    words, flags, physical = census("receiver", valid, scores, menu.sha256)
    labels = rel_issue_grade.attach(menu)
    native = np.where(valid, menu.scores, -np.inf)
    metrics = stats.evaluate(scores, labels.target, native)
    reader.verify_reference(menu, labels, metrics.rank[:, -1])
    fit = rel_issue.load_fit()
    strata = reader.strata(menu, labels, fit)
    keys = (
        "all",
        "retained",
        "outside",
        "pruned",
        "absent",
        "indexed",
        "unseen",
        "reader",
        "reader_never",
        "rotation",
        "neither",
        "singleton",
        "native_first",
        "native_2_to25",
        "native_26_to128",
    )
    doc, _ = report(
        scores,
        native,
        labels.target,
        labels.family,
        metrics,
        words,
        flags,
        {k: strata[k] for k in keys},
        np.full(len(valid), 1 / len(valid)),
        reader.DRAWS,
    )
    doc.update(
        labels=labels.sha256,
        fitting_menu=fit.sha256,
        physical=physical,
        primary="cells.all.matched.paired - transfer.rr25",
    )
    return doc


def historical(tape, base, pin):
    history = live.inputs.load(ion_bridge_live.HISTORY)
    selected = history.selected()
    valid = selected >= 0
    prices = merge(base, tape, pin, "historical", ion_bridge_live.HISTORY, valid)
    words, flags, physical = census("historical", valid, prices, ion_bridge_live.HISTORY)
    raw, _ = live.issue.restore(prices.logits, prices.miss, valid, selected[valid])
    names = (*prices.arms, stats.CONTROL)
    start = np.flatnonzero(np.r_[True, np.diff(history.owner) != 0])
    order = {
        name: live.judge.order(start, history.keys, z)
        for name, z in zip(names, (*raw, history.prices), strict=True)
    }
    formula = previous.transfer_exchange.historical_formula(history, selected)
    truth, target, family, masks, generated = previous.historical_labels(history, selected)
    rr = {name: live.judge.paid(x, truth) for name, x in order.items()}
    native = np.where(valid, history.prices[selected], -np.inf)
    leader = np.stack([((history.keys[selected] == q[:, :1]) & valid).argmax(1) for q in order.values()])
    m = stats.evaluate(prices, target, native, lexical=np.stack(list(rr.values())), order=leader)
    c3 = masks["c3"]
    weight = 0.85 * (~c3) / (~c3).sum() + 0.15 * c3 / c3.sum()
    doc, cells = report(
        prices,
        native,
        target,
        family,
        m,
        words,
        flags,
        masks,
        weight,
        live.judge.DRAWS,
        formula=formula,
    )
    pairs = list(combinations(names, 2))
    for key, use in (("full", masks["all"]), ("no_known_contact_family", masks["no_known_contact_family"])):
        doc[key] = live.report(family, cells, rr, pairs, use)
    live.verify(doc)
    prior = previous.transfer_prior.load("historical")
    require(prior.menu == tape.menu, "wrong public context")
    doc.update(
        public=prior.sha256,
        public_support=previous.public_support(prior.values.any(2), valid, generated, target, c3, m),
        physical=physical,
        primary="full.contrasts.paired - transfer.exact",
    )
    return doc


def run(role, pin, fit):
    from scripts.discovery import cleavage_issue

    require(role in REFERENCES, "invalid evaluation role")
    tape = cleavage_issue.load(pin, fit, role)
    base = cleavage_base.load(role)
    doc = (receiver if role == "receiver" else historical)(tape, base, pin)
    confirm(doc, role, archive(role, tape.menu, base))
    doc.update(
        schema="casmi.discovery.cleavage-grade.v1",
        role=role,
        issue=pin,
        fit=fit,
        menu=tape.menu,
        offsets=base.sha256,
        reference=REFERENCES[role],
        evaluator=data.digest(__file__),
        sources={
            m.__name__: data.digest(m.__file__)
            for m in (
                cleavage_issue,
                cleavage_base,
                previous,
                previous.transfer_exchange,
                previous.transfer_prior,
                stats,
                reader,
                reader.metric,
                reader.round_grade,
                ion_bridge,
                ion_bridge_issue,
                ion_bridge_live,
                rel_issue,
                rel_issue_grade,
                live,
                live.inputs,
                live.judge,
                live.issue,
                live.domains,
            )
        },
        simultaneous="All 28 arm pairs per population and endpoint. Support splits and AUC are diagnostic.",
        allow_promotion=False,
    )
    return doc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--issue", required=True)
    parser.add_argument("--fit", required=True)
    parser.add_argument("--role", choices=REFERENCES, required=True)
    args = parser.parse_args()
    target = ROOT / args.role
    require(not target.exists() and not target.is_symlink(), "existing grade")
    with usage.Scope() as scope, threadpool_limits(limits=1):
        result = run(args.role, args.issue, args.fit)
    result.update(scope=scope.report(), usage=usage.process())
    ROOT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=ROOT) as tmp:
        stage = Path(tmp) / "grade"
        stage.mkdir()
        (stage / "grade.json").write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
        stage.rename(target)
    print(data.digest(target / "grade.json"), result["usage"], result["scope"])
    print(result["physical"]["checks"])
    if args.role == "receiver":
        group = result["cells"]["all"]
        print({k: v["rr25"] for k, v in group["scores"].items()})
        print(group["matched"]["paired - transfer"]["rr25"])
    else:
        print(result["full"]["scores"]["exact"])
        print(result["full"]["contrasts"]["paired - transfer"]["exact"])


if __name__ == "__main__":
    main()
