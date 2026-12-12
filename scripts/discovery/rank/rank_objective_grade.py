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
from scripts.discovery import (
    arbitrate,
    common_choice,
    common_e_neutral,
    density_grade,
    free_pricing,
    system_grade,
)
from scripts.discovery import common_choice_grade as prior
from scripts.discovery import common_choice_grade_metrics as metrics

ROOT = Path("data/tmp/discovery_rank_objective_grade_20261211")
PREVIOUS = "3fc2351ba6ae56b7fae9edd21266969cbae0e67af5f35b3b90d7caeac86da2ea"
JUDGE = "c4d6c17d3031b1c80ae1a59a1a1b751b0c690feb5bbccafa2dc45c32b2812d7c"
AUDIT = "0b3731475701d8f7a162515abe251a2c354c9f8cd2fd6f18438b2a02390229ed"
CONTROL = "b24fb686a2369b4607962b5463114e57726018fd8de71bd35fa318ac31be3ada"
NEUTRAL = "d9d17c7d89505cf912487ce211badafde5405688871c698fc07dbf62194c6335"
BASE = "conditional"
ARMS = (
    BASE,
    "retained",
    "rr",
    "context",
    "ions",
    "full",
    "full_rr",
    "without_origin",
    "neutral_e",
    "full_retained",
    "unranked",
    "unpriced",
)
PAIRS = (
    *((arm, BASE) for arm in ARMS[1:]),
    ("rr", "retained"),
    ("full_rr", "full"),
    ("full", "context"),
    ("full", "ions"),
    ("full", "without_origin"),
    ("full", "neutral_e"),
    ("full_rr", "full_retained"),
    ("full", "unranked"),
    ("full", "unpriced"),
)
PRIMARY = "libraries/full - libraries/conditional"
UTILITY = ("rr", "full_rr")


class Native:
    def __init__(self, model):
        require(
            model.PRIMARY == "full"
            and len(model.ARMS) == len(ARMS)
            and set(model.ARMS) == set(ARMS)
            and len(model.PAIRS) == len(PAIRS)
            and set(model.PAIRS) == set(PAIRS),
            "wrong objective registry",
        )
        self.model = model

    def design(self, menu, tape, raw):
        return self.model.design(menu, tape, raw["v8"])


def verify_previous(prepared):
    previous = prior.archived(prior.ROOT / "receipt.json", PREVIOUS)
    pins = previous["bindings"]
    require(
        pins["raw"] == prior.V8
        and pins["slots"] == system_grade.SLOTS
        and pins["trainer"] == CONTROL
        and pins["judge"] == receipt.file_digest(Path(prior.__file__))
        and pins["metrics"] == receipt.file_digest(Path(metrics.__file__))
        and all(prepared[k] == previous["prepared"][k] for k in prepared if k != "design"),
        "changed 37958 inputs",
    )
    return previous["reports"]["refit"]


def verify_split(split, report, previous):
    saved = previous["splits"][split]
    require(
        all(report["orders"][arm] == saved["orders"][arm] for arm in (*metrics.CONTROLS, BASE))
        and report["fits"].keys() == saved["fits"].keys(),
        "changed 37958 orders or folds",
    )
    for label, fold in report["fits"].items():
        old = saved["fits"][label]
        require(
            all(
                fold[key] == old[key] for key in ("train", "test", "purged", "train_missing", "train_writer")
            ),
            "changed 37958 receiver or fit population",
        )
        observed, expected = fold["params"][BASE], old["params"]["v8"][BASE]
        require(
            all(observed[k] == expected[k] for k in ("slopes", "outside")),
            "conditional refit differs from 37958",
        )


def verify_controls(paired, previous):
    old = previous["paired"]
    require(
        paired["counts"] == old["counts"] and paired["scores"].keys() == old["scores"].keys(),
        "different 37958 slices",
    )
    for cell, values in paired["scores"].items():
        for axis in ("libraries", "panel"):
            for arm in (*metrics.CONTROLS, BASE):
                key = f"{axis}/{arm}"
                require(abs(values[key] - old["scores"][cell][key]) < 1.0e-12, f"control drift {cell}/{key}")


def rank_only(detail):
    for arm in UTILITY:
        for group in detail["arms"][arm].values():
            for key in (
                "conditional_writer_mass",
                "conditional_nll",
                "margin_vs_native_rival",
                "margin_change",
            ):
                del group[key]


def opportunity(views, hit, rr, arms, pairs):
    weights, _ = metrics.contribution_masks(views)
    require(hit.dtype == bool and hit.shape == weights.shape and "exact" not in views, "invalid support")
    require(
        all(
            z.shape == hit.shape and np.isfinite(z).all() and (z >= 0).all() and (z <= hit + 1.0e-12).all()
            for z in rr.values()
        ),
        "credit outside answer support",
    )

    def paid_rate(arm, cell):
        return arms[arm][cell]["expected_paid"] / views[cell].sum()

    details = {}
    for name, use in [*views.items(), ("exact", None)]:
        w = weights if use is None else use / use.sum()
        reach = float(w @ hit)
        rows, gross = {}, {}
        for arm, z in rr.items():
            paid = float(
                0.85 * paid_rate(arm, "v13_C1C2") + 0.15 * paid_rate(arm, "c3")
                if use is None
                else paid_rate(arm, name)
            )
            value = float(w @ z)
            require(value <= paid + 1.0e-12 and paid <= reach + 1.0e-12, "paid credit outside reach")
            rows[arm] = dict(
                rr=value,
                outside_25=max(0.0, reach - paid),
                within_25=max(0.0, paid - value),
                ranking_loss=max(0.0, reach - value),
            )
        for left, right in pairs:
            change = rr[left] - rr[right]
            gain = float(w @ np.maximum(change, 0.0))
            cost = float(w @ np.maximum(-change, 0.0))
            gross[f"{left} - {right}"] = dict(gain=gain, cost=cost, net=gain - cost)
        details[name] = dict(ceiling=reach, unavailable=max(0.0, 1.0 - reach), arms=rows, gross=gross)
    return details


def grade(
    model, design, menu, keys, target, truth, same, family, axes, active, cells, direct, native, previous
):
    views = {k: v[active] for k, v in cells.items() if v[active].any()}
    hit = np.logical_or.reduceat(truth, menu.start)[active]
    require(set(axes) == {"libraries", "panel"}, "different held partitions")
    scores, contrasts, splits = {}, [], {}
    for split, axis in axes.items():
        z, fits = prior.fit_partitioned(
            model, design, menu, truth, family, axis, active, direct["fits"][split], native["fits"][split]
        )
        rr, report = metrics.readout(menu, keys, target, truth, same, active, views, z, PAIRS)
        report["fits"] = fits
        rank_only(report)
        verify_split(split, report, previous)
        report["loss"] = opportunity(views, hit, rr, report["arms"], PAIRS)
        scores.update({f"{split}/{arm}": values for arm, values in rr.items()})
        contrasts.extend((f"{split}/{a}", f"{split}/{b}") for a, b in PAIRS)
        splits[split] = report
    paired = system_grade.intervals(family[active], views, scores, contrasts)
    verify_controls(paired, previous)
    for split, report in splits.items():
        for cell, ledger in report["loss"].items():
            for a, b in PAIRS:
                net = ledger["gross"][f"{a} - {b}"]["net"]
                delta = paired["contrasts"][f"{split}/{a} - {split}/{b}"][cell]["delta"]
                require(abs(net - delta) < 1.0e-12, "unexplained movement")
                if cell == "exact":
                    costs = report["contributions"][f"{a} - {b}"].values()
                    require(abs(sum(c["delta"] for c in costs) - delta) < 1.0e-12, "wrong cost weights")
    return dict(splits=splits, paired=paired)


def run(model, ion_reader, model_sha, ion_sha):
    from scripts.v35 import common_forward

    signed = {
        model: model_sha,
        ion_reader: ion_sha,
        prior: JUDGE,
        metrics: AUDIT,
        common_choice: CONTROL,
        common_e_neutral: "c2c26a56403054a6b71ac777f37784f19306bdcd8a450fae0d74157b6256fc21",
        common_e_neutral.channel: "dba226fd437d93f4af940dff7b09c8ec1a17f0f9575b095f8482f7e00abf791d",
        common_forward: "9ddbfbb2542cdfafae91cb5ad63c93523a58e286dc06b7843b991ea7c944444e",
        arbitrate: "6c523f512ef7c896483b196aa2c9227c071cb12d4cbe075014c23d8b597849c6",
    }
    require(model.NEUTRAL == NEUTRAL and ion_reader.FORWARD == prior.FORWARD, "wrong v8 interventions")
    for module, sha in signed.items():
        checked(Path(module.__file__), sha)
    ids, keys, menu, design, codes, live, prepared = prior.prepare(Native(model), prior.V8)
    previous = verify_previous(prepared)
    direct, native, *_ = prior.references(ids, prepared)
    target, truth, family, axes, modes, cells = free_pricing.population(ids, keys, menu)
    active = modes["refit"]
    require(
        active.sum() == 839
        and len(np.unique(family[active])) == 578
        and truth[active[menu.owner]].sum() == 787
        and (truth & ~live).sum() == 8,
        "different owner or support census",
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
    require(prior.freeze(design) == prepared["design"], "design changed")
    for module, sha in signed.items():
        checked(Path(module.__file__), sha)
    return dict(
        schema="casmi.discovery.rank-objective-grade.v1",
        allow_promotion=False,
        scope="Exposed 839 development refit, fixed proposals. No utility calibration.",
        primary=report["paired"]["contrasts"][PRIMARY]["exact"],
        prepared=prepared,
        report=report,
        bindings=dict(
            judge=receipt.file_digest(Path(__file__)),
            programs={m.__name__: sha for m, sha in signed.items()},
            previous=PREVIOUS,
            slots=system_grade.SLOTS,
            raw=prior.V8,
            forward=prior.FORWARD,
            neutral=NEUTRAL,
            direct=prior.choice_attribution.PRIMARY,
            canonical=prior.reference.GRADE,
        ),
    )


def main():
    from scripts.discovery import rank_objective, rival_ions

    parser = argparse.ArgumentParser()
    parser.add_argument("--model-sha", required=True)
    parser.add_argument("--ion-sha", required=True)
    args = parser.parse_args()
    require(not ROOT.exists() and not ROOT.is_symlink(), "already issued")
    with usage.Scope() as scope, threadpool_limits(limits=1):
        result = run(rank_objective, rival_ions, args.model_sha, args.ion_sha)
    result["cost"] = dict(process=usage.process(), scope=scope.report())
    json.dumps(result, allow_nan=False)
    with TemporaryDirectory(dir=ROOT.parent, prefix=".rank-objective-") as tmp:
        staged = Path(tmp)
        receipt.write(staged / "receipt.json", result)
        staged.rename(ROOT)
    print(
        json.dumps(
            dict(
                primary=result["primary"],
                cost=result["cost"],
                receipt=receipt.file_digest(ROOT / "receipt.json"),
            )
        )
    )


if __name__ == "__main__":
    main()
