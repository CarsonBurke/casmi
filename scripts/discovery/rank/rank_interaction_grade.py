"""Score only the registered nonlinear comparisons against the signed v8 controls."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import receipt, usage
from casmi.eval.replay import require
from casmi.eval.transfer import checked
from scripts.discovery import arbitrate, common_choice, density_grade, free_pricing, system_grade
from scripts.discovery import common_choice_grade as prior
from scripts.discovery import common_choice_grade_metrics as metrics
from scripts.discovery import rank_objective_grade as objective

ROOT = Path("data/tmp/discovery_rank_interaction_grade_20261211")
JUDGE = "9183a671f677ebf6fa74dbcfc4f62f23e0014610e2c09b7c3c57865054967830"
ARMS = ("conditional", "one_product", "all_products", "reliability", "isomers")
PAIRS = (
    *((arm, "conditional") for arm in ARMS[1:]),
    ("isomers", "reliability"),
    ("isomers", "all_products"),
    ("reliability", "all_products"),
)
PRIMARY = "libraries/isomers - libraries/conditional"


class Native:
    """Accept only the registered arms, trained on the 29 original prices and their interactions."""

    def __init__(self, model):
        require(
            model.PRIMARY == "isomers"
            and tuple(model.ARMS) == ARMS
            and len(model.PAIRS) == 7
            and set(model.PAIRS) == set(PAIRS),
            "wrong interactions",
        )
        self.model = model

    def design(self, menu, tape, raw):
        design = self.model.design(menu, tape, raw["v8"])
        base = design.x["conditional"]
        require(base.shape == (len(menu.owner), 29), "wrong base width")
        for name, width in zip(ARMS, (29, 30, 464, 49, 69), strict=True):
            x = design.x[name]
            require(
                x.shape == (len(base), width) and np.array_equal(x[:, :29], base) and np.isfinite(x).all(),
                "different base observations",
            )
        return design


def grade(
    model, design, menu, keys, target, truth, same, family, axes, active, cells, direct, native, previous
):
    views = {k: v[active] for k, v in cells.items() if v[active].any()}
    hit = np.logical_or.reduceat(truth, menu.start)[active]
    require(set(axes) == {"libraries", "panel"}, "changed partitions")
    scores, pairs, splits = {}, [], {}
    for split, axis in axes.items():
        z, fits = prior.fit_partitioned(
            model, design, menu, truth, family, axis, active, direct["fits"][split], native["fits"][split]
        )
        rr, detail = metrics.readout(menu, keys, target, truth, same, active, views, z, PAIRS)
        detail["fits"] = fits
        objective.verify_split(split, detail, previous)
        detail["loss"] = objective.opportunity(views, hit, rr, detail["arms"], PAIRS)
        detail["same_formula_exact"] = {
            arm: 0.85 * groups["v13_C1C2"]["same_formula"] + 0.15 * groups["c3"]["same_formula"]
            for arm, groups in detail["arms"].items()
        }
        require(
            all(
                detail["loss"]["exact"]["arms"][a]["rr"] - 1e-12
                <= same_rr
                <= detail["loss"]["exact"]["ceiling"] + 1e-12
                for a, same_rr in detail["same_formula_exact"].items()
            ),
            "invalid formula diagnostic",
        )
        scores.update({f"{split}/{arm}": value for arm, value in rr.items()})
        pairs.extend((f"{split}/{a}", f"{split}/{b}") for a, b in PAIRS)
        splits[split] = detail
    paired = system_grade.intervals(family[active], views, scores, pairs)
    objective.verify_controls(paired, previous)
    for split, detail in splits.items():
        for a, b in PAIRS:
            delta = paired["contrasts"][f"{split}/{a} - {split}/{b}"]["exact"]["delta"]
            roles = detail["contributions"][f"{a} - {b}"].values()
            gross = detail["loss"]["exact"]["gross"][f"{a} - {b}"]
            require(
                abs(delta - gross["net"]) < 1e-12 and abs(delta - sum(v["delta"] for v in roles)) < 1e-12,
                "disjoint gains do not reconcile",
            )
    return dict(paired=paired, splits=splits)


def run(model, model_sha):
    pins = {
        model: model_sha,
        prior: objective.JUDGE,
        metrics: objective.AUDIT,
        common_choice: objective.CONTROL,
        objective: JUDGE,
        arbitrate: "04a839587d7a4295660b47653605685fecccfe45d28e68847b531e1f23c54f7b",
    }
    for module, sha in pins.items():
        checked(Path(module.__file__), sha)
    ids, keys, menu, design, codes, _, meta = prior.prepare(Native(model), prior.V8)
    previous = objective.verify_previous(meta)
    direct, native, *_ = prior.references(ids, meta)
    target, truth, family, axes, modes, cells = free_pricing.population(ids, keys, menu)
    active = modes["refit"]
    require(
        active.sum() == 839
        and len(np.unique(family[active])) == 578
        and truth[active[menu.owner]].sum() == 787,
        "changed support",
    )
    same = density_grade.formula_mask(menu, truth, codes)
    report = grade(
        model,
        design,
        menu,
        keys,
        target,
        truth,
        same,
        family,
        axes,
        active,
        cells,
        direct["refit"],
        native["refit"],
        previous,
    )
    require(prior.freeze(design) == meta["design"], "mutated design")
    for module, sha in pins.items():
        checked(Path(module.__file__), sha)
    return dict(
        schema="casmi.discovery.rank-interaction-grade.v1",
        allow_promotion=False,
        scope="Repeated development on 839 owners. Frozen v8 evidence and composition axes.",
        primary=report["paired"]["contrasts"][PRIMARY]["exact"],
        prepared=meta,
        report=report,
        bindings=dict(
            judge=receipt.file_digest(Path(__file__)),
            previous=objective.PREVIOUS,
            raw=prior.V8,
            slots=system_grade.SLOTS,
            programs={m.__name__: sha for m, sha in pins.items()},
        ),
    )


def main():
    from scripts.discovery import rank_interaction

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-sha", required=True)
    args = parser.parse_args()
    require(not ROOT.exists() and not ROOT.is_symlink(), "already issued")
    with usage.Scope() as scope, threadpool_limits(limits=1):
        result = run(rank_interaction, args.model_sha)
    result["cost"] = dict(process=usage.process(), scope=scope.report())
    json.dumps(result, allow_nan=False)
    with TemporaryDirectory(dir=ROOT.parent, prefix=".rank-interaction-") as tmp:
        staged = Path(tmp)
        receipt.write(staged / "receipt.json", result)
        staged.rename(ROOT)
    print(
        json.dumps(
            dict(
                cost=result["cost"],
                primary=result["primary"],
                receipt=receipt.file_digest(ROOT / "receipt.json"),
            )
        )
    )


if __name__ == "__main__":
    main()
