"""Regrade fixed development interventions separately on the two masked populations."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import polars as pl

from casmi.eval.replay import paired, require, roster
from casmi.eval.screen import ANCHOR_SHA, anchors
from casmi.eval.transfer import checked
from casmi.metric import grouped_rr
from casmi.receipt import file_digest
from casmi.usage import process
from scripts.discovery import anchor
from scripts.discovery import arbitrate as arb
from scripts.discovery import incumbent_permutation as permutation
from scripts.discovery import incumbent_terms as terms
from scripts.discovery import incumbent_transfer as legacy
from scripts.discovery import leader_channel as policy
from scripts.discovery import leader_channel_eval as evaluator
from scripts.discovery import leader_channel_language as language
from scripts.discovery import leader_channel_matched as matched
from scripts.discovery.arbitrate_sensitivity import PRIMARY, exclusion
from scripts.discovery.choice_attribution import reconstruct
from scripts.posterior.domains import _design

OUTPUT = arb.ROOT / "leader_channel_split.json"
MATCHED = "eae4824170d76598bc8c1743628d7aec80cf49610826e8493037ba15882fbee9"
CELLS = ("v13_C1C2", "c3", "v13_C3")
SPLIT = ("v13_C1C2", "np97", "env141")


def cohorts(masks, pool):
    """The acquisition split is external to both fit and issuer."""
    cells = {key: masks[key] for key in CELLS}
    cells["np97"] = masks["c3"] & ~masks["e180"]
    cells["env141"] = masks["c3"] & masks["e180"]
    require(
        all(
            np.array_equal(cells[key], masks["c3"] & (pool == label))
            for key, label in (("np97", "np"), ("env141", "e180"))
        )
        and np.all(np.stack([cells[key] for key in SPLIT]).sum(axis=0) == 1),
        "changed masked populations",
    )
    return cells


def common_orders(base, history):
    """Remove nonshared distractors for *both* arms before truncating to 25."""
    shared = set(base).intersection(history)
    a = [key for key in base if key in shared]
    b = [key for key in history if key in shared]
    require(len(a) == len(shared) == len(b), "duplicate shared key")
    return a, b


def split_legacy(proposals, donors, odds, truth, fixed, groups, cells, archived, price_control):
    rr, flags = legacy.grade(proposals, donors, truth)
    require(np.array_equal(rr["v13"], fixed["v13"]), "wrong archived issuer")
    rr.update(fixed)
    extra = defaultdict(list)
    for proposal, hist, price, answer in zip(proposals, donors, odds, truth, strict=True):
        a, b = common_orders(proposal[0], hist.order)
        extra["common_base"].append(legacy.rr25(a, answer))
        extra["common_v13"].append(legacy.rr25(b, answer))
        for name, order in terms.reprice(proposal, price).items():
            if name != "base":
                extra[name].append(legacy.rr25(order, answer))
    rr.update({name: np.asarray(value) for name, value in extra.items()})
    require(np.array_equal(rr["history"], rr["odds"]), "historical odds changed")
    pairs = legacy.marginals(rr)
    pairs += [
        (name, "base")
        for name in (
            *legacy.SWITCH[1:],
            *legacy.CHANNELS,
            *legacy.COMPONENTS,
            "v13",
            "v13_no_write",
            "writer",
            "history",
            "lite",
        )
    ]
    pairs += [("v13", "v13_no_write"), ("common_v13", "common_base"), *permutation.PAIRS]
    out = paired(groups, cells, rr, pairs, draws=8192)
    for cell in (*CELLS, "exact"):
        for expected in (archived["scores"][cell], price_control["scores"][cell] if price_control else {}):
            require(
                all(abs(out["scores"][cell][name] - grade) < 1e-12 for name, grade in expected.items()),
                "changed historical replay",
            )
    out["support"] = {}
    for key in SPLIT:
        mask = cells[key]
        stats = legacy.decomposition(rr, flags, mask)
        both = mask & flags["recipient"] & flags["donor"]
        stats["both_conditioned"] = (
            {
                name: float(rr[name][both].mean())
                for name in ("base", "v13", "full", "pattern", "hyp", "history", "common_base", "common_v13")
            }
            if both.any()
            else {}
        )
        out["support"][key] = stats
    return out


def historical(plans, rows, qids, refs, folds, groups, cells):
    previous = json.loads(checked(arb.ROOT / "incumbent_transfer.json", terms.PRIMARY_TRANSFER).read_bytes())
    pricing = json.loads(checked(arb.ROOT / "incumbent_terms.json", permutation.PREVIOUS).read_bytes())
    primary = json.loads(checked(arb.ROOT / "arbiter.json", PRIMARY).read_bytes())
    proposals = legacy.modern(plans.ids, folds, primary)
    truth = rows["truth_key"].to_list()
    writer = np.array([legacy.rr25(v[0], y) for v, y in zip(proposals["writer"], truth, strict=True)])
    out = {}
    for (label, donors), (variant, odds, _) in zip(legacy.archive(qids), terms.terms(qids), strict=True):
        require(label == variant, "changed historical order")
        no_write = "rr_nw_raw" if label == "v13_raw_window" else "rr_nw_oracle"
        fixed = dict(v13=refs[label], v13_no_write=rows[no_write].to_numpy(), writer=writer)
        out[label] = {}
        for name in ("v32", "global"):
            out[label][name] = split_legacy(
                proposals[name],
                donors,
                odds,
                truth,
                fixed,
                groups,
                cells,
                previous[label][name],
                pricing[label] if name == "global" else None,
            )
    return out


def replay_adjustment(axis, odds, fit, arm, design):
    """Each row uses the already fitted model for its own held partition."""
    names, x, _ = design
    result = np.empty(len(axis))
    for label in np.unique(axis):
        model = fit[str(label)]["weights"][arm]
        beta = np.asarray(model["coef"])
        require(tuple(model["names"]) == names and len(beta) == x.shape[1] + 2, "wrong saved model columns")
        held = axis == label
        result[held] = beta[0] + (beta[1] - 1) * odds[held] + x[held] @ beta[2:]
    return result


def replay_native(plans, y, groups, cells, active, axis, weights, inputs, archives):
    rr, pairs = {}, []
    owner = plans.x.owner
    mixed = np.array([e.mixed for e in plans.evidence])
    for recipient in ("global", "direct"):
        raw = reconstruct(plans.x, axis, weights, recipient)
        odds = np.array([policy.head_odds(raw[sl], plans.generated[sl]) for sl in plans.slices])
        for archive, arms, prefix in archives:
            saved = archive["fits"][recipient]
            for arm in arms:
                if arm == "base":
                    score = raw
                else:
                    if arm in ("release", "geometric"):
                        shift = np.array([getattr(e, arm) for e in plans.evidence]) - odds
                    else:
                        design = inputs[arm if arm in inputs else "leaders"]
                        shift = replay_adjustment(axis, odds, saved, arm, design)
                    shift[~mixed] = 0
                    score = raw + plans.generated * shift[owner]
                original = f"{recipient}_{arm}"
                key = f"{recipient}_{prefix}{arm}"
                values = np.nan_to_num(grouped_rr(plans.x.start, y, score), nan=0)
                for cell in CELLS:
                    require(
                        abs(values[active & cells[cell]].mean() - archive["scores"][cell][original]) < 1e-12,
                        f"changed native replay {key} on {cell}",
                    )
                rr[key] = values[active]
                if arm != "base":
                    pairs.append((key, f"{recipient}_base"))
        pairs.append((f"{recipient}_joint", f"{recipient}_rotated"))
    pairs.extend([("direct_base", "global_base"), ("direct_matched", "global_base")])
    return paired(groups[active], {k: m[active] for k, m in cells.items()}, rr, pairs, draws=8192)


def native(plans, y, groups, axes, cells):
    first, _ = anchor.controls()
    leaders = json.loads(checked(evaluator.OUTPUT, language.CONTROL).read_bytes())
    reader = json.loads(checked(language.OUTPUT, matched.PREVIOUS).read_bytes())
    pairs = json.loads(checked(matched.OUTPUT, MATCHED).read_bytes())
    designs = evaluator.designs(plans) | language.language(plans)
    out = {}
    for subset, active in (("full", np.ones(len(groups), bool)), ("refit", ~exclusion(plans.ids, groups))):
        out[subset] = {}
        for name, axis in axes.items():
            archives = [
                (leaders[subset][name], ("base", "release", "geometric", *evaluator.designs(plans)), ""),
                (reader[subset][name], ("prior", "conditional", "lift", "joint", "rotated"), ""),
                (pairs[subset][name], ("recenter", "pooled", "matched"), ""),
                (pairs[subset][name], ("ranks", "joint", "lift", "rotated"), "matched_"),
            ]
            out[subset][name] = replay_native(
                plans, y, groups, cells, active, axis, first[subset]["fits"][name], designs, archives
            )
    return out


def run():
    plans = evaluator.construct()
    y, _, group, axes, masks = evaluator.judge_inputs(plans)
    panel, all_masks = roster(arb.DATA)
    frame, qids = _design(arb.DATA, panel, all_masks)
    keep = all_masks["v13_C1C2"] | all_masks["c3"]
    refs = {name: x[keep] for name, x in anchors(arb.DATA, panel).items()}
    rows = (
        pl.read_parquet(
            checked(legacy.ROOT / "per_query.parquet", ANCHOR_SHA),
            columns=["uid", "qid", "pool", "truth_key", "rr_nw_raw", "rr_nw_oracle"],
        )
        .sort("uid")
        .filter(pl.Series(keep))
    )
    require(
        rows["uid"].equals(plans.ids)
        and np.array_equal(rows["qid"].to_numpy(), qids)
        and np.array_equal(frame[qids]["family"].to_numpy(), group),
        "changed population",
    )
    cells = cohorts(masks, rows["pool"].to_numpy())
    require([cells[key].sum() for key in SPLIT] == [607, 97, 141], "wrong masked counts")
    history = historical(plans, rows, qids, refs, axes["panel"], group, cells)
    controls = native(plans, y, group, axes, cells)
    return dict(
        historical=history,
        native=controls,
        program=file_digest(Path(__file__)),
        allow_promotion=False,
        usage=process(),
    )


if __name__ == "__main__":
    result = run()
    with OUTPUT.open("x") as output:
        json.dump(result, output, indent=2, allow_nan=False)
    print(result["historical"]["v13_raw_window"]["global"]["counts"], result["usage"])
