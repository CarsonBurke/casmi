"""Upper bounds conditional on the literal held-library orders. No fitting or policy export."""

from __future__ import annotations

import json
import math
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import metric, receipt, usage
from casmi.eval.replay import require
from casmi.eval.transfer import checked
from scripts.discovery import common_choice_grade as prior
from scripts.discovery import common_choice_grade_metrics as metrics
from scripts.discovery import density_grade, free_pricing
from scripts.discovery import rank_interaction_oracle as archive
from scripts.discovery import rank_objective_grade as objective

ROOT = Path("data/tmp/discovery_tail_bound_20261211")
READER = "7a07ca573071b4219d7640013950c646acac6ac87244c29fa6e4e2730d81b6a3"
SCALE = 0.31
SPLIT = "libraries"


@cache
def cost(r: int, t: int) -> float:
    """Infimum squared norm to move rank r to t, with position 1 frozen.

    Passing a larger initial margin cannot be cheaper than passing a smaller
    one. The cheapest r-t rivals thus occupy positions t..r-1. For fixed z_r,
    each rival receives min(0, z_r - required_margin). At the joint optimum
    z_r equals the average of the active margins plus one zero observation,
    so the entries already sum to zero. Equal-cost ties preserve old order.
    """
    require(2 <= t <= r <= metric.MAX_RANK, "invalid promotion")
    active = []
    c = 0.0
    for j in range(t, r):
        b = math.log(r / j) / SCALE
        if b <= c:
            break
        active.append(b)
        c += (b - c) / (1 + len(active))
    return c * c + math.fsum((b - c) ** 2 for b in active)


def ceiling(r: int, k: int) -> float:
    """Zero denotes any unpaid answer. A tied challenger cannot pass."""
    require(0 <= r <= k <= metric.MAX_RANK, "invalid paid position")
    if r < 2:
        return float(r)
    return 1.0 / next(t for t in range(2, r + 1) if cost(r, t) < k)


def bounds(rank, size, hit, weights, views):
    require(
        rank.shape == size.shape == hit.shape == weights.shape
        and rank.ndim == 1
        and rank.dtype.kind in "iu"
        and size.dtype.kind in "iu"
        and hit.dtype == bool
        and (weights >= 0).all()
        and abs(weights.sum() - 1.0) < 1.0e-12
        and (hit | (rank == 0)).all(),
        "invalid roster",
    )
    paid = rank > 0
    base = paid / np.maximum(1, rank)
    any_tail = 0.5 * (paid.astype(int) + (rank == 1))

    def log_limit(sizes):
        return np.array([ceiling(int(r), int(k)) for r, k in zip(rank, sizes, strict=True)])

    bounded = log_limit(size)
    generous = log_limit(np.full_like(size, metric.MAX_RANK))
    terms = {
        "base": base,
        "log_gain": bounded - base,
        "short_list_cost": generous - bounded,
        "position_cost": any_tail - generous,
        "frozen_first": paid.astype(int) - any_tail,
        "unpaid": (hit & ~paid).astype(float),
        "missing": (~hit).astype(float),
    }
    require(
        np.min(list(terms.values())) >= 0 and np.allclose(sum(terms.values()), 1.0, rtol=0, atol=1.0e-14),
        "invalid bound nesting",
    )
    measures = {
        **terms,
        "log_bound": bounded,
        "full_budget": generous,
        "free_tail": any_tail,
        "paid": paid,
        "retained": hit,
        "any_membership_locked_first": 0.5 * (1 + (rank == 1)),
    }

    def report(keep, mix):
        w = weights[keep]
        local = w if mix else np.full(len(w), 1 / len(w))
        return dict(
            n=len(w),
            counts=np.bincount(rank[keep], minlength=26).tolist(),
            absent=int((~hit[keep]).sum()),
            beyond=int((hit & ~paid)[keep].sum()),
            short=int((size[keep] < metric.MAX_RANK).sum()),
            metrics={k: float(local @ v[keep]) for k, v in measures.items()},
            contribution={k: float(w @ v[keep]) for k, v in terms.items()},
        )

    return {
        "exact": report(np.ones_like(hit), True),
        **{k: report(v, False) for k, v in views.items() if v.any()},
    }


def run():
    from scripts.discovery import rank_objective, rival_ions
    from scripts.v35 import common_forward

    checked(Path(archive.__file__), READER)
    checked(Path(objective.__file__), archive.JUDGE)
    doc = prior.archived(objective.ROOT / "receipt.json", archive.OLD)
    bindings = doc["bindings"]
    for module in (
        prior,
        metrics,
        objective.arbitrate,
        objective.common_choice,
        objective.common_e_neutral,
        objective.common_e_neutral.channel,
        rank_objective,
        rival_ions,
        common_forward,
    ):
        checked(Path(module.__file__), bindings["programs"][module.__name__])
    ids, keys, menu, design, codes, _, meta = prior.prepare(objective.Native(rank_objective), prior.V8)
    require(
        meta == doc["prepared"] and bindings["slots"] == prior.system_grade.SLOTS,
        "different observation or key axis",
    )
    old, native, *_ = prior.references(ids, meta)
    target, truth, families, axes, modes, cells = free_pricing.population(ids, keys, menu)
    active = modes["refit"]
    views = {k: v[active] for k, v in cells.items() if v[active].any()}
    weights, _ = metrics.contribution_masks(views)
    present = np.add.reduceat(truth.astype(int), menu.start)[active]
    require(
        active.sum() == 839
        and len(np.unique(families[active])) == 578
        and views["v13_C1C2"].sum() == 604
        and present.max() == 1
        and present.sum() == 787
        and not np.isin(families[active], families[~active]).any(),
        "invalid family support",
    )
    size = np.minimum(np.diff(np.r_[menu.start, len(keys)]), metric.MAX_RANK)[active]
    history = doc["report"]["splits"][SPLIT]
    axis, fits = axes[SPLIT], history["fits"]
    scores = {"full": archive.reconstruct(design, axis, active, fits)["full"]}
    for name, ctrl in zip(metrics.CONTROLS, (old, native), strict=True):
        table = ctrl["refit"]["fits"][SPLIT]
        density_grade.check_splits(table, fits, axis, families, active)
        scores[name] = prior.choice_attribution.reconstruct(menu, axis, table, name)
    same = density_grade.formula_mask(menu, truth, codes)
    credit, ranks, orders = metrics.ranking_outcomes(menu, target, keys, truth, same, active, scores)
    require(
        all(d == history["orders"][k] for k, d in orders.items()) and prior.freeze(design) == meta["design"],
        "changed historical order",
    )
    results = {}
    for arm in ("full", metrics.DIRECT):
        ranks_arm = ranks[arm]
        rr = (ranks_arm > 0) / np.maximum(ranks_arm, 1)
        require(
            np.allclose(rr, credit[arm].rr[active], rtol=0, atol=1.0e-12)
            and all(
                abs(rr[v].mean() - history["arms"][arm][k]["literal_rr"]) < 1.0e-12 for k, v in views.items()
            ),
            "tie mismatch or changed historical grade",
        )
        results[arm] = bounds(ranks_arm, size, present.astype(bool), weights, views)
    return dict(
        schema="casmi.discovery.tail-bound.v1",
        allow_promotion=False,
        archive=archive.OLD,
        reader=READER,
        scorer=receipt.file_digest(Path(__file__)),
        orders=orders,
        axis=SPLIT,
        scale=SCALE,
        results=results,
    )


def main():
    require(not ROOT.exists() and not ROOT.is_symlink(), "receipt already exists")
    with usage.Scope() as scope, threadpool_limits(limits=1):
        report = run()
    report["cost"] = dict(process=usage.process(), scope=scope.report())
    with TemporaryDirectory(dir=ROOT.parent, prefix=".tail-bound-") as temp:
        stage = Path(temp)
        receipt.write(stage / "receipt.json", report)
        stage.rename(ROOT)
    print(json.dumps(dict(cost=report["cost"], receipt=receipt.file_digest(ROOT / "receipt.json"))))


if __name__ == "__main__":
    main()
