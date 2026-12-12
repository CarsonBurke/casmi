"""Read-only 37744 density application on the archived Direct menus."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
from threadpoolctl import threadpool_limits

from casmi import metric, receipt, usage
from casmi.eval.replay import require
from casmi.eval.screen import PINS
from casmi.eval.transfer import checked
from scripts.discovery import (
    anchor,
    choice,
    choice_attribution,
    density_grade,
    free_grade,
    free_pricing,
    origin_density,
    origin_tilt,
    system_grade,
    system_reach,
)
from scripts.v34 import slate_prior

TAPE = "26ac702d98adb0474d953ea8f2e906ec199273a9e0742df03211f688d0014d5c"
DENSITY_GRADE = "edd9c5683cae1cd5c57272232f2ca7f39c6dde5459cf59beca39b76b42b9156a"
PINS_CODE = {
    origin_density: "e9c906d60f64b5ae72f82fdfb14bb944b64ba7a9a5eda2c7706e94c84a0b89b9",
    density_grade: "3af2df41343a857e794f056f828f5c0d714bc61962d818b06828e86daf5a24bd",
    origin_tilt: "73fb602135a2d17ce925c433376ea75c5c75db06262c0a14b10bc8d80d0631a6",
    system_grade: "bc072138c944e7847e92fd76646083fedbbaf3d12161bfb9c942c454b444138e",
    free_pricing: density_grade.POPULATION,
    free_grade: "e080c9a72e8ecfb480f60eb2ae6eff06794fabcafea207698f3f884bef317051",
    slate_prior: "fd1b7b8e91a413dc0e18c70af79a892a9dcdc35481f503b9dc2c973fbb028b36",
}
OUT = Path("data/tmp/discovery_origin_density_20261211/receipt.json")
PRIMARY = "libraries/route_lift - libraries/direct"
COMPARE = [
    *((f"{s}_{name}", "direct") for s in origin_density.SOURCES for name in origin_density.TERMS),
    *((f"{s}_lift", f"{s}_{name}") for s in origin_density.SOURCES for name in ("prior", "native")),
    ("route_lift", "nomination_lift"),
]
WITHIN = [(f"{s}_{name}", f"{s}_direct") for s in origin_density.SOURCES for name in origin_density.TERMS]


def prepare(sha):
    """Build fresh likelihood contrasts without answer, calibration or roster fields."""
    require(sha == TAPE, "unexpected score release")
    for module, digest in PINS_CODE.items():
        checked(Path(module.__file__), digest)
    tape, proof = density_grade.read(sha)
    density_grade.verify_token_axis(tape["length"])
    ids, keys, menu = choice.numerical_menu()
    slots = pl.DataFrame({"uid": ids.gather(menu.owner), "mk": keys})
    require(
        len(ids) == 845 and len(keys) == 34615 and system_reach.slot_digest(slots) == system_grade.SLOTS,
        "candidate support mismatch",
    )
    prior = slate_prior.load(system_grade.PRIOR)
    require(
        np.array_equal(menu.start, prior["start"])
        and np.array_equal(menu.owner, prior["owner"])
        and np.array_equal(menu.x["direct"][:, :6], prior["origin"]),
        "prior and Direct source mismatch",
    )
    # The signed 36301 metadata includes multiple primary spellings on some
    # canonical keys. Bind the disjunction rather than the best spelling only.
    path = choice.base.DATA / "tmp/reach_vs_order_20261211/v32_rows.parquet"
    metadata = (
        pl.scan_parquet(checked(path, PINS["issued_keys"]))
        .filter((pl.col("is_alt_precursor_hyp") == 0) & pl.col("uid").is_in(ids.implode()))
        .select("uid", "mk", "is_c3")
        .collect()
    )
    generated = origin_density.canonical_route(slots, metadata, prior["is_search"])
    d = origin_density.design(menu, tape, generated)
    require(
        np.array_equal(d.origins["nomination"], prior["channel"]) and prior["generated"][generated].all(),
        "route inconsistency",
    )
    support = dict(
        owners=len(ids),
        slots=len(keys),
        supported=int((tape["length"] > 0).sum()),
        eligible=int(d.valid.sum()),
        catalogue=int((~generated).sum()),
        generated=int(generated.sum()),
        catalogue_alias_generated_winner=int((prior["generated"] & ~generated).sum()),
        nomination=np.bincount(d.origins["nomination"]).tolist(),
    )
    return ids, keys, menu, d, support, proof, tape["length"] > 0


def movements(menu, keys, target, truth, d, scores, active, group, cells, expected=None):
    """Post-score truth-origin read. A missing truth gets zero in every view."""
    direct = scores["direct"]
    full, within, rank, orders, loss = {}, {}, {}, {}, {}
    represented = np.logical_or.reduceat(truth, menu.start)
    for source, origin in d.origins.items():
        cls = np.maximum.reduceat(np.where(truth, origin, -1), menu.start)
        same = origin == cls[menu.owner]
        for term in ("direct", *origin_density.TERMS):
            name = f"{source}_{term}"
            arm = "direct" if term == "direct" else name
            z = scores[arm]
            result = density_grade.credit(menu, truth, same, z)
            within[name] = result.same[active]
            if arm in full:
                require(np.array_equal(full[arm], result.rr[active]), "partition affected baseline")
                continue
            full[arm] = result.rr[active]
            paid = system_grade.order(menu.start, keys, z)[active]
            if arm == "direct" and expected is not None:
                require(np.array_equal(expected, paid), "historical ranking changed")
            right = paid == target[active, None]
            rank[arm] = np.where(right.any(axis=1), right.argmax(axis=1) + 1, 0)
            orders[arm] = system_grade.sha(paid.astype("S14").tobytes())
            # Conservation makes this the NLL change under the full posterior
            # including any fixed outside alternative and inside the true origin.
            loss[arm] = np.add.reduceat(np.where(truth, direct - z, 0.0), menu.start)[active]
    views = {k: m[active] for k, m in cells.items() if m[active].any()}
    points = free_pricing.summary(group[active], views, full, rank)
    for name, mask in views.items():
        eligible = mask & represented[active]
        points[name]["represented"] = int(eligible.sum())
        for arm, values in loss.items():
            points[name]["arms"][arm]["delta_nll"] = (
                float(values[eligible].mean()) if eligible.any() else None
            )
    return full, within, dict(changes=points, orders=orders)


def judge(menu, keys, target, truth, d, group, cells, axes, active, previous, issued, prior_scores):
    views = {k: m[active] for k, m in cells.items() if m[active].any()}
    all_scores, same_scores, full_pairs, within_pairs, details = {}, {}, [], [], {}
    for split, axis in axes.items():
        predicted, fits = origin_density.nest(
            menu, truth, group, axes["panel"], axis, active, d, previous["fits"][split]
        )
        error = origin_density.preservation(menu.owner, d, predicted)
        expected = issued["direct" if split == "panel" else "direct_library"] if issued is not None else None
        rr, local, sub = movements(menu, keys, target, truth, d, predicted, active, group, cells, expected)
        all_scores.update({f"{split}/{k}": v for k, v in rr.items()})
        same_scores.update({f"{split}/{k}": v for k, v in local.items()})
        full_pairs.extend((f"{split}/{a}", f"{split}/{b}") for a, b in COMPARE)
        within_pairs.extend((f"{split}/{a}", f"{split}/{b}") for a, b in WITHIN)
        details[split] = dict(**sub, fits=fits, max_mass_drift=error)
    paired = system_grade.intervals(group[active], views, all_scores, full_pairs)
    conditional = system_grade.intervals(group[active], views, same_scores, within_pairs)
    for split, control in (("panel", "direct"), ("libraries", "transfer_direct")):
        name = f"{split}/direct"
        for key, archive in previous["scores"].items():
            value = (
                0.85 * paired["scores"]["v13_C1C2"][name] + 0.15 * paired["scores"]["v13_C3"][name]
                if key == "v13cond"
                else paired["scores"][key][name]
            )
            require(abs(value - archive[control]) < 1e-12, "36169 Direct control drift")
        for key, archived in prior_scores.items():
            require(abs(paired["scores"][key][name] - archived[name]) < 1e-12, "37753 Direct control drift")
    return dict(paired=paired, within=conditional, splits=details)


def run(sha):
    ids, keys, menu, d, support, proof, supported = prepare(sha)
    # The observer has finished. Open the historical controls and targets only now.
    old, _ = anchor.controls()
    path = density_grade.ROOT / f"grade_{sha}.json"
    previous = json.loads(
        system_grade.verified_bytes(path, DENSITY_GRADE), object_pairs_hook=system_grade.unique
    )
    bindings = previous["bindings"]
    require(
        previous["allow_promotion"] is False
        and bindings["receipt"] == sha
        and bindings["scores"] == proof["scores"]
        and bindings["slots"] == system_grade.SLOTS
        and bindings["judge"] == PINS_CODE[density_grade]
        and bindings["controls"] == choice_attribution.PRIMARY
        and bindings["prices"] == system_reach.POLICY,
        "density read does not match",
    )
    _, uid, issued = system_grade.read_release(system_reach.POLICY)
    require(np.array_equal(uid, ids), "changed Direct owner order")
    target, truth, group, axes, variants, cells = free_pricing.population(ids, keys, menu)
    route = d.origins["route"]
    represented = np.logical_or.reduceat(truth, menu.start)
    cells.update(
        all_supported=np.logical_and.reduceat(supported, menu.start),
        all_eligible=np.logical_and.reduceat(d.valid, menu.start),
        eligible_answer=np.logical_or.reduceat(truth & d.valid, menu.start),
        unsupported_answer=np.logical_or.reduceat(truth & ~supported, menu.start),
        missing_answer=~represented,
        generated_answer=np.logical_or.reduceat(truth & (route == 1), menu.start),
        catalogue_answer=np.logical_or.reduceat(truth & (route == 0), menu.start),
    )
    reports = {}
    for variant, active in variants.items():
        archived = previous["reports"][variant]["paired"]["scores"]
        # The other reader additionally sliced repaired context. Compare every
        # shared cell under its own original spelling-only availability rule.
        controls = {k: v for k, v in archived.items() if k == "exact" or k in cells}
        reports[variant] = judge(
            menu,
            keys,
            target,
            truth,
            d,
            group,
            cells,
            axes,
            active,
            old[variant],
            issued if variant == "full" else None,
            controls,
        )
    return dict(
        schema="casmi.discovery.origin-density.v1",
        allow_promotion=False,
        scope="Exposed development. Nested Direct and tilt only. Frozen upstream receipts.",
        primary=reports["refit"]["paired"]["contrasts"][PRIMARY]["exact"],
        reports=reports,
        support=support,
        source=dict(
            tape=sha,
            grade=DENSITY_GRADE,
            scores=proof["scores"],
            slots=system_grade.SLOTS,
            prior=system_grade.PRIOR,
            roles=choice.audit.MASK,
            archive=choice_attribution.PRIMARY,
            controls=system_reach.POLICY,
            primary_routes=PINS["issued_keys"],
            programs={
                m.__name__: receipt.file_digest(Path(m.__file__))
                for m in (
                    *PINS_CODE,
                    choice,
                    choice.choice_model,
                    choice.base,
                    choice.audit,
                    anchor,
                    free_pricing.domains,
                    metric,
                )
            },
            judge=receipt.file_digest(Path(__file__)),
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sha", choices=[TAPE], required=True)
    args = parser.parse_args()
    require(not OUT.parent.exists() and not OUT.parent.is_symlink(), "refuse replacement")
    with usage.Scope() as scope, threadpool_limits(limits=1, user_api="blas"):
        doc = run(args.sha)
    doc["usage"] = dict(process=usage.process(), scope=scope.report())
    json.dumps(doc, allow_nan=False)
    OUT.parent.mkdir(parents=True, exist_ok=False)
    receipt.write(OUT, doc)
    print(json.dumps(dict(receipt=receipt.file_digest(OUT), primary=doc["primary"], usage=doc["usage"])))
    for key in ("exact", "v13_C1C2", "c3", "NP97", "masked_e180", "writer_only"):
        print(
            key,
            {
                k: round(v, 6)
                for k, v in doc["reports"]["refit"]["paired"]["scores"][key].items()
                if k.startswith("libraries/")
            },
        )


if __name__ == "__main__":
    main()
