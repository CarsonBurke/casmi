"""Paired sensitivities of frozen modern odds on the matched development populations."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.eval.replay import require
from casmi.eval.screen import ANCHOR_SHA
from casmi.eval.transfer import checked
from casmi.metric import grouped_rr
from casmi.receipt import file_digest
from casmi.usage import process
from scripts.discovery import anchor, choice
from scripts.discovery import leader_channel_eval as evaluator
from scripts.discovery import leader_channel_matched as matched
from scripts.discovery import leader_channel_split as split
from scripts.discovery import leader_channel_utility as utility
from scripts.discovery.arbitrate_sensitivity import exclusion

PREVIOUS = "91239ef15e4ae87c594f3d93a712584a32e2c8ee209d6aac2798194cbba35db0"
OUTPUT = choice.base.ROOT / "leader_channel_domains.json"
ARMS = ("base", "pooled", "both", "center")
CONTRASTS = [(f"{r}_{s}", f"{r}_base") for r in ("global", "direct") for s in ARMS[1:]] + [
    ("direct_pooled", "global_base"),
    ("direct_both", "direct_pooled"),
    ("direct_center", "direct_pooled"),
]


def aggregate(group, cells, grades, contrasts, *, draws=8192):
    """Use identical family counts for both sides and all matched populations."""
    names = list(grades)
    matrix = np.column_stack(list(grades.values()))
    require(len(group) == len(matrix) and np.all((matrix >= 0) & (matrix <= 1)), "bad owner scores")
    labels, inverse = np.unique(group, return_inverse=True)
    rng = np.random.default_rng(20261211)
    n = len(labels)
    counts = rng.multinomial(n, np.full(n, 1 / n), size=draws).astype(float)
    means = {}
    support = {}
    for key, mask in cells.items():
        cluster = np.zeros((n, len(names) + 1))
        np.add.at(cluster, inverse[mask], np.c_[matrix[mask], np.ones(mask.sum())])
        sums = np.vstack([cluster.sum(axis=0), counts @ cluster])
        require((sums[:, -1] > 0).all(), "empty owner sample")
        means[key] = sums[:, :-1] / sums[:, -1:]
        support[key] = dict(n=int(mask.sum()), groups=int(np.count_nonzero(cluster[:, -1])))
    for name, member, masked in (
        ("exact", "v13_C1C2", "c3"),
        ("np", "np99", "np97"),
        ("enveda", "env159", "env141"),
    ):
        means[name] = 0.85 * means[member] + 0.15 * means[masked]
    means["balanced"] = 0.5 * (means["np"] + means["enveda"])
    scores = {k: dict(zip(names, m[0].tolist(), strict=True)) for k, m in means.items()}
    result = {}
    for a, b in contrasts:
        label = f"{a} - {b}"
        result[label] = {}
        for key, m in means.items():
            delta = m[:, names.index(a)] - m[:, names.index(b)]
            result[label][key] = dict(
                delta=float(delta[0]), ci95=np.quantile(delta[1:], [0.025, 0.975]).tolist()
            )
    return dict(support=support, scores=scores, contrasts=result)


def evaluate(plans, y, physical, group, active, cells, axis, controls, previous, pooled):
    names, matrix, _ = evaluator.designs(plans)["leaders"]
    owner = plans.x.owner
    order = np.lexsort((plans.keys, owner))
    grades = {}
    for recipient in ("global", "direct"):
        raw = split.reconstruct(plans.x, axis, controls, recipient)
        h = utility.summarize(owner[order], plans.generated[order], raw[order], physical[order])
        both = (
            names + utility.CONCENTRATION + utility.INVERSE,
            np.column_stack((matrix, h.confidence, h.inverse)),
            None,
        )
        for arm in ARMS:
            score = raw
            if arm != "base":
                # Utility saved the coefficient map directly. Pooled saved
                # training support alongside it under the fold's weights key.
                source = (
                    pooled["fits"][recipient]
                    if arm == "pooled"
                    else {label: {"weights": row} for label, row in previous["fits"][recipient].items()}
                )
                design = (names, matrix, None) if arm == "pooled" else both
                correction = split.replay_adjustment(axis, h.odds, source, arm, design)
                score = raw + plans.generated * np.where(h.mixed, correction, 0.0)[owner]
            grades[f"{recipient}_{arm}"] = np.nan_to_num(grouped_rr(plans.x.start, y, score), nan=0)[active]
    out = aggregate(group[active], {k: mask[active] for k, mask in cells.items()}, grades, CONTRASTS)
    for k in (*cells, "exact"):
        for arm, value in out["scores"][k].items():
            require(abs(value - previous["scores"][k][arm]) < 1e-12, f"changed {arm} on {k}")
    return out


def run():
    previous = json.loads(checked(utility.OUTPUT, PREVIOUS).read_bytes())
    checked(Path(utility.__file__), previous["program"]["sha256"])
    pooled = json.loads(checked(matched.OUTPUT, split.MATCHED).read_bytes())
    controls, _ = anchor.controls()
    plans = evaluator.construct()
    with np.load(checked(choice.choice_observations.TARGET, choice.OBSERVED), allow_pickle=False) as data:
        require(
            data["slots"].item() == choice.choice_observations.slot_hash(plans.table["uid"], plans.keys),
            "wrong candidate slots",
        )
        physical = data["direct"][:, 3:6].astype(float)
    y, _, groups, axes, masks = evaluator.judge_inputs(plans)
    tab = (
        pl.read_parquet(checked(evaluator.ROOT / "per_query.parquet", ANCHOR_SHA), columns=["uid", "pool"])
        .filter(pl.col("uid").is_in(plans.ids.implode()))
        .sort("uid")
    )
    require(tab["uid"].equals(plans.ids), "bad cohort identities")
    pool = tab["pool"].to_numpy()
    cells = split.cohorts(masks, pool)
    del cells["v13_C3"]
    for key, which in (("np99", "np"), ("env159", "e180"), ("pub349", "pub")):
        cells[key] = masks["v13_C1C2"] & (pool == which)
    results = {}
    for subset, active in (("refit", ~exclusion(plans.ids, groups)), ("full", np.ones(len(groups), bool))):
        results[subset] = {
            name: evaluate(
                plans,
                y,
                physical,
                groups,
                active,
                cells,
                axis,
                controls[subset]["fits"][name],
                previous[subset][name],
                pooled[subset][name],
            )
            for name, axis in axes.items()
        }
    results.update(
        program=file_digest(Path(__file__)), previous=PREVIOUS, allow_promotion=False, usage=process()
    )
    return results


if __name__ == "__main__":
    result = run()
    with OUTPUT.open("x") as out:
        json.dump(result, out, indent=2, allow_nan=False)
    print(result["refit"]["libraries"]["contrasts"]["direct_pooled - direct_base"], result["usage"])
