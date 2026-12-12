"""Fit one channel offset, weighting each rival by the RR cost of crossing it.

The score transform never changes within-channel order. Training knows the key
only to pick positive comparisons. Feature construction uses all released ranks.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import expit, logsumexp

from casmi.eval.replay import paired, require
from casmi.eval.screen import ANCHOR_SHA
from casmi.eval.transfer import checked
from casmi.metric import grouped_rr
from casmi.receipt import file_digest
from casmi.usage import process
from scripts.discovery import anchor, choice
from scripts.discovery import leader_channel as policy
from scripts.discovery import leader_channel_eval as evaluator
from scripts.discovery import leader_channel_matched as matched
from scripts.discovery import leader_channel_split as split
from scripts.discovery.arbitrate_sensitivity import exclusion

OUTPUT = choice.base.ROOT / "leader_channel_utility.json"
CONCENTRATION = ("log_top", "entropy", "margin")
INVERSE = ("leader_agreement", "leader_precision", "leader_recall", "best_agreement")
K = policy.K


@dataclass(frozen=True)
class Heads:
    slots: np.ndarray
    odds: np.ndarray
    confidence: np.ndarray
    inverse: np.ndarray
    mixed: np.ndarray


def summarize(owner, generated, raw, physical):
    """Rows in owner order with canonical key ties resolved by input order."""
    n = int(owner[-1]) + 1
    require(
        raw.shape == generated.shape == owner.shape
        and generated.dtype == bool
        and physical.shape == (len(owner), 3)
        and np.isfinite(physical).all()
        and np.isfinite(raw).all()
        and owner[0] == 0
        and np.all(np.diff(owner) >= 0),
        "bad channel inputs",
    )
    group = 2 * owner + generated
    order = np.lexsort((-raw, group))
    size = np.bincount(group, minlength=2 * n)
    rank = np.arange(len(owner)) - np.repeat(size.cumsum() - size, size)
    slots = np.full((n, 2, K), -1, dtype=np.int64)
    head = rank < K
    slots.reshape(-1, K)[group[order[head]], rank[head]] = order[head]
    mixed = (slots[:, :, 0] >= 0).all(axis=1)
    # Empty channels are never issued. Give them finite working values to
    # avoid undefined arithmetic and zero their entire final descriptor.
    s = np.where(slots >= 0, raw[slots], -np.inf)
    s[~mixed] = 0
    scale = logsumexp(s, axis=2)
    odds = scale[:, 1] - scale[:, 0]
    logits = s - scale[:, :, None]
    entropy = -np.sum(np.exp(logits) * np.where(np.isfinite(logits), logits, 0.0), axis=2)
    gap = np.where(np.isfinite(s[:, :, 1]), s[:, :, 0] - s[:, :, 1], 0.0)
    confidence = np.stack((logits[:, :, 0], entropy, np.log1p(gap)), axis=2)
    best = np.full(2 * n, -np.inf)
    np.maximum.at(best, group, physical[:, 0])
    fp = np.concatenate((physical[slots[:, :, 0]], best.reshape(n, 2, 1)), axis=2)
    fp[~mixed] = 0
    return Heads(slots, odds, confidence[:, 1] - confidence[:, 0], 4 * (fp[:, 1] - fp[:, 0]), mixed)


@dataclass(frozen=True)
class Crossings:
    owner: np.ndarray
    sign: np.ndarray
    gap: np.ndarray
    cost: np.ndarray


def rivals(slots, raw, truth, target):
    """Construct only train comparisons, with owner in the training matrix."""
    require(slots.shape == (len(target), 2, K) and np.isin(target, [0, 1]).all(), "bad training target")
    at = np.arange(len(target))
    own = slots[at, target]
    other = slots[at, 1 - target]
    real = own >= 0
    match = np.zeros_like(real)
    match[real] = truth[own[real]]
    require((match.sum(axis=1) <= 1).all(), "duplicate answer")
    # i is one-based or K+1 if this channel cannot rank the answer in time.
    i = np.where(match.any(axis=1), 1 + match.argmax(axis=1), K + 1)
    before = i[:, None] + np.arange(K)
    u, j = np.nonzero((other >= 0) & (before <= K))
    r = before[u, j]
    cost = 1.0 / r - np.where(r < K, 1.0 / (r + 1), 0.0)
    sign = 2.0 * target[u] - 1.0
    gap = raw[own[u, i[u] - 1]] - raw[other[u, j]]
    return Crossings(u, sign, gap, cost)


def objective(beta, design, pairs, weight):
    """Logistic surrogate weighted by reciprocal-rank loss."""
    penalty = (design @ beta)[pairs.owner]
    delta = -(pairs.gap + pairs.sign * penalty)
    value = weight @ np.logaddexp(0.0, delta) + 0.5 * (beta @ beta)
    grad = np.bincount(pairs.owner, weights=-pairs.sign * weight * expit(delta), minlength=len(design))
    return value, design.T @ grad + beta


def fit(names, odds, x, target, pairs, prevalence=None):
    design = np.column_stack((np.ones(len(odds)), odds, x))
    require(
        x.shape == (len(odds), len(names))
        and set(np.unique(target)) == {0, 1}
        and len(pairs.cost)
        and np.isfinite(design).all(),
        "unsupported utility model",
    )
    weight = pairs.cost
    if prevalence is not None:
        rate = target.mean()
        weight = weight * np.where(target[pairs.owner], prevalence / rate, (1 - prevalence) / (1 - rate))
    solved = minimize(
        objective,
        np.zeros(design.shape[1]),
        args=(design, pairs, weight),
        jac=True,
        method="L-BFGS-B",
        bounds=[(None, None), (-1.0, None)] + [(None, None)] * len(names),
        options={"ftol": 1e-11},
    )
    require(solved.success and np.isfinite(solved.x).all(), f"utility fit failed {solved.message}")
    # Optimize the shift above. Serialize the absolute log odds like every other arm.
    coef = solved.x.copy()
    coef[1] += 1.0
    return policy.Allocator(names, tuple(coef.tolist()))


def fit_arms(heads, raw, truth, target, training, leaders):
    use = training & heads.mixed & (target >= 0)
    owners = target[use]
    base = heads.odds[use]
    pairs = rivals(heads.slots[use], raw, truth, owners)
    blocks = matched.pairs(np.zeros(len(base)), owners)
    names, features, _ = leaders
    designs = {
        "leaders": (names, features),
        "confidence": (names + CONCENTRATION, np.column_stack((features, heads.confidence))),
        "inverse": (names + INVERSE, np.column_stack((features, heads.inverse))),
        "both": (
            names + CONCENTRATION + INVERSE,
            np.column_stack((features, heads.confidence, heads.inverse)),
        ),
    }
    outputs = {}
    for key, (cols, matrix) in designs.items():
        model = fit(cols, base, matrix[use], owners, pairs)
        outputs[key] = (model, matrix)
        if key == "both":
            outputs["center"] = (
                matched.anchored(cols, np.asarray(model.coef[1:]), np.column_stack((base, matrix[use]))),
                matrix,
            )
            outputs["weighted"] = (fit(cols, base, matrix[use], owners, pairs, 0.15), matrix)
            outputs["pooled_both"] = (matched.fit(cols, base, matrix[use], blocks), matrix)
    return outputs


def evaluate(plans, physical, y, target, group, axis, cells, active, record, prior):
    leaders = evaluator.designs(plans)["leaders"]
    key_order = np.lexsort((plans.keys, plans.x.owner))
    owner = plans.x.owner
    gen = plans.generated
    kept = active[owner]
    start = np.flatnonzero(np.r_[True, np.diff(owner[kept]) != 0])
    rr, fits, contrasts = {}, {}, []
    for recipient in ("global", "direct"):
        saved = prior["fits"][recipient]
        x = plans.x.x[recipient]
        origin = plans.x.fallback
        by_arm = {}
        fits[recipient] = {}
        for label in np.unique(axis[active]):
            row = record[str(label)]
            train, held = evaluator.partition(group, axis, active, label, row)
            source = x @ np.array(row["weights"][recipient])[: x.shape[1]]
            raw = np.where(np.isfinite(origin), origin, source)
            heads = summarize(owner[key_order], gen[key_order], raw[key_order], physical[key_order])
            arms = fit_arms(heads, raw[key_order], y[key_order], target, train, leaders)
            fits[recipient][str(label)] = {k: asdict(model) for k, (model, _) in arms.items()}
            old = saved[str(label)]["weights"]["pooled"]
            require(tuple(old["names"]) == leaders[0], "old design changed")
            arms["pooled"] = (policy.Allocator(leaders[0], tuple(old["coef"])), leaders[1])
            terms = {"base": np.zeros(len(group))}
            for key, (model, matrix) in arms.items():
                beta = np.asarray(model.coef)
                shift = beta[0] + (beta[1] - 1) * heads.odds + matrix @ beta[2:]
                terms[key] = np.where(heads.mixed, shift, 0.0)
            take = held[owner]
            for key, shift in terms.items():
                if key not in by_arm:
                    by_arm[key] = np.full(len(raw), np.nan)
                by_arm[key][take] = raw[take] + gen[take] * shift[owner[take]]
        for key, score in by_arm.items():
            require(np.isfinite(score[kept]).all(), "unscored held candidate")
            rr[f"{recipient}_{key}"] = np.nan_to_num(grouped_rr(start, y[kept], score[kept]), nan=0)
            if key != "base":
                contrasts.append((f"{recipient}_{key}", f"{recipient}_base"))
            if key not in ("base", "pooled"):
                contrasts.append((f"{recipient}_{key}", f"{recipient}_pooled"))
        contrasts.extend(
            (f"{recipient}_both", f"{recipient}_{key}")
            for key in ("leaders", "confidence", "inverse", "pooled_both", "center", "weighted")
        )
    contrasts.extend(
        (f"direct_{key}", "global_base") for key in ("both", "center", "weighted", "pooled_both")
    )
    out = paired(group[active], {k: m[active] for k, m in cells.items()}, rr, contrasts, draws=8192)
    for key in (*split.CELLS, "exact"):
        for arm in ("direct_base", "direct_pooled", "global_base", "global_pooled"):
            require(abs(out["scores"][key][arm] - prior["scores"][key][arm]) < 1e-12, "control changed")
    out["fits"] = fits
    return out


def run():
    controls, _ = anchor.controls()
    previous = json.loads(checked(matched.OUTPUT, split.MATCHED).read_bytes())
    plans = evaluator.construct()
    with np.load(checked(choice.choice_observations.TARGET, choice.OBSERVED), allow_pickle=False) as data:
        require(
            data["slots"].item() == choice.choice_observations.slot_hash(plans.table["uid"], plans.keys),
            "wrong inverse observations",
        )
        physical = data["direct"][:, 3:6].astype(float)
    y, target, groups, axes, masks = evaluator.judge_inputs(plans)
    rows = (
        pl.read_parquet(checked(evaluator.ROOT / "per_query.parquet", ANCHOR_SHA), columns=["uid", "pool"])
        .filter(pl.col("uid").is_in(plans.ids.implode()))
        .sort("uid")
    )
    require(rows["uid"].equals(plans.ids), "bad pool roster")
    pool = rows["pool"].to_numpy()
    cells = split.cohorts(masks, pool)
    for key, label, count in (("np99", "np", 99), ("env159", "e180", 159), ("pub349", "pub", 349)):
        cells[key] = masks["v13_C1C2"] & (pool == label)
        require(cells[key].sum() == count, "wrong member split")
    results = {}
    for subset, active in (("refit", ~exclusion(plans.ids, groups)), ("full", np.ones(len(groups), bool))):
        results[subset] = {
            name: evaluate(
                plans,
                physical,
                y,
                target,
                groups,
                axis,
                cells,
                active,
                controls[subset]["fits"][name],
                previous[subset][name],
            )
            for name, axis in axes.items()
        }
    results.update(
        allow_promotion=False, program=file_digest(Path(__file__)), previous=split.MATCHED, usage=process()
    )
    return results


if __name__ == "__main__":
    result = run()
    with OUTPUT.open("x") as out:
        json.dump(result, out, indent=2, allow_nan=False)
    print(result["refit"]["libraries"]["scores"]["exact"], result["usage"])
