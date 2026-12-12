from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.receipt import file_digest
from scripts.discovery import (
    anchor,
    canonical,
    canonical_grade,
    choice,
    choice_attribution,
    density,
    density_grade,
    density_inputs,
    free_pricing,
    origin_density,
    origin_tilt,
    rival_field,
    system_policy,
    system_reach,
    uniform_grade,
    uniform_spelling,
)
from scripts.discovery import (
    system_grade as grade,
)

ROOT = Path("data/tmp/discovery_rival_field_20261211")
PIN = "ca167e72a6cd71b6d768377784df023a71e19a33be02e142debab4f47b22949a"
GRADE = "65767b5454664d21f0e9242ee1b06a4b123c4ebec91d83ed0401db34f85cd739"
PRIMARY = "libraries/field - libraries/direct"
PINS = {
    free_pricing: density_grade.POPULATION,
    canonical: "478475a7bda3931959ae16e90fb38cefe9f820d389f3837933d09ab486a72beb",
    canonical_grade: "88ca0011e8f5c2dba6ce2e8d53e8649ec51a2a851b5ba04adb89df0be0e779ee",
    uniform_grade: "0bc280564bfa3c741a7f8261927d293021656f67f954bdb24441feb02fdb3ad6",
    origin_density: "19887fe7f38e1ce0f0e680fb12675e7a7cfa1e1f1e1ed5216c9e1bf1f6b684df",
    origin_tilt: "72bdbc8f43072d7ae8478e6bb72692c7657ad661ba3031a38f1bce99f3496544",
    choice_attribution: "1afef7252cb5c73e5ac925e1ca35a7fd8283dd570313fcc7c4418fc705fa08ae",
    grade: "98b2df2274445ff46a93f8112dc3b8cd4f313965911cf2a8c7cb38dede5e25c2",
}


def prepare():
    for module, digest in PINS.items():
        checked(Path(module.__file__), digest)
    triples, _, _, health, meta = canonical_grade.read(PIN)
    ids, keys, base = choice.numerical_menu()
    projected = uniform_spelling._base()
    _, order, _ = density_inputs._manifest()
    require(
        projected.slot_sha
        == choice.choice_observations.slot_hash(ids.gather(base.owner), keys)
        == grade.SLOTS
        and np.array_equal(projected.owner, system_policy.align(ids, order)[base.owner])
        and np.array_equal(
            projected.length[triples[0]["length"] > 0] - 1, triples[0]["length"][triples[0]["length"] > 0]
        )
        and health["supported"] == 34452,
        "wrong projection",
    )
    inputs = triples[2]
    formula = projected.formula
    designs = rival_field.fields(base, formula, inputs)
    _, codes = np.unique(formula, axis=0, return_inverse=True)
    codes = codes.ravel().astype(np.int64)
    codes[projected.length == 0] = np.arange((projected.length == 0).sum()) + len(codes)
    menu, _ = canonical_grade.build(base, triples)
    summary = dict(
        owners=len(ids),
        slots=len(keys),
        supported=health["supported"],
        groups=len(designs[0][0].start),
        competing=len(designs[0][0].slots),
        same_formula_edges=len(designs[0][0].partners),
        all_edges=len(designs[1][0].partners),
        tape=meta["scores"],
    )
    return ids, keys, menu, designs, codes, summary


def comparisons(split):
    base = [(a, "direct") for a in rival_field.ARMS]
    primary = [("field", b) for b in (*rival_field.ARMS[1:], "canonical/native")]
    return [(f"{split}/{a}", f"{split}/{b}") for a, b in base + primary]


def judge(menu, designs, keys, truth, same, family, axes, active, cells, old, prior, order, cache):
    credits, fits, per_arm, pairs = {}, {}, {}, []
    use = {k: m & active for k, m in cells.items() if (m & active).any()}
    for split, axis in axes.items():
        predictions, params = rival_field.crossfit(
            menu, designs, truth, family, axes["panel"], axis, active, old["fits"][split], cache
        )
        predictions["canonical/native"] = choice_attribution.reconstruct(
            menu, axis, prior["fits"][split], "canonical/native"
        )
        direct = predictions["direct"]
        if order is not None:
            key = "direct" if split == "panel" else "direct_library"
            require(
                np.array_equal(grade.order(menu.start, keys, direct), order[key]), "archive ranking mismatch"
            )
        fits[split] = params
        for k, z in predictions.items():
            name = f"{split}/{k}"
            credits[name] = density_grade.credit(menu, truth, same, z)
            if k in rival_field.ARMS:
                delta = np.add.reduceat(np.where(truth, direct - z, 0.0), menu.start)
                norm = np.logaddexp.reduceat(z, menu.start) - np.logaddexp.reduceat(direct, menu.start)
                require(abs(norm[active]).max() < 1e-10, "changed owner mass")
                per_arm[name] = dict(
                    delta_nll_per_owner={label: float(delta[mask].mean()) for label, mask in use.items()},
                    changed=int(((z != direct) & active[menu.owner]).sum()),
                    max_log_partition_error=float(abs(norm[active]).max()),
                )
        pairs.extend(comparisons(split))
    views = {k: m[active] for k, m in use.items()}
    scores = {k: r.rr[active] for k, r in credits.items()}
    report = grade.intervals(family[active], views, scores, pairs)
    uniform_grade.verify_controls(report["scores"], old["scores"])
    for label, values in report["scores"].items():
        for split in axes:
            for k in ("direct", "canonical/native"):
                name = f"{split}/{k}"
                require(
                    abs(values[name] - prior["paired"]["scores"][label][name]) < 1e-12, "37820 control drift"
                )
    changes = {
        f"{a} - {b}": {k: density_grade.contrast(credits[a], credits[b], m) for k, m in use.items()}
        for a, b in pairs
    }
    return dict(
        paired=report,
        fits=fits,
        stats=per_arm,
        summary=density_grade.summary(credits, use, active),
        changes=changes,
    )


def run():
    ids, keys, menu, designs, codes, summary = prepare()
    previous = json.loads(
        grade.verified_bytes(canonical.ROOT / f"grade_{PIN}.json", GRADE), object_pairs_hook=grade.unique
    )
    require(previous["bindings"]["receipt"] == PIN and previous["allow_promotion"] is False, "changed grade")
    old, _ = anchor.controls()
    _, uids, order = grade.read_release(system_reach.POLICY)
    require(np.array_equal(uids, ids), "owner drift")
    _, truth, family, axes, modes, cells = free_pricing.population(ids, keys, menu)
    same = density_grade.formula_mask(menu, truth, codes)
    cache = {}
    reports = {}
    for name in ("refit", "full"):
        reports[name] = judge(
            menu,
            designs,
            keys,
            truth,
            same,
            family,
            axes,
            modes[name],
            cells,
            old[name],
            previous["reports"][name],
            order if name == "full" else None,
            cache,
        )
    return dict(
        schema="casmi.discovery.rival-field.v1",
        allow_promotion=False,
        primary=reports["refit"]["paired"]["contrasts"][PRIMARY]["exact"],
        reports=reports,
        prepared=summary,
        distinct_base_fits=len(cache),
        binding=dict(
            receipt=PIN,
            grade=GRADE,
            projection=uniform_spelling.PREP_SHA,
            archive=choice_attribution.PRIMARY,
            slots=grade.SLOTS,
            policy=system_reach.POLICY,
            code=file_digest(Path(__file__)),
            model=file_digest(Path(rival_field.__file__)),
            programs={k.__name__: v for k, v in PINS.items()},
        ),
    )


def main():
    require(not ROOT.exists() and not ROOT.is_symlink(), "already issued")
    with usage.Scope() as scope, threadpool_limits(limits=1):
        doc = run()
    doc["cost"] = dict(process=usage.process(), scope=scope.report())
    with TemporaryDirectory(dir=ROOT.parent, prefix=".rival-field-") as tmp:
        p = Path(tmp)
        pin = density._publish(p / "receipt.json", doc)
        p.rename(ROOT)
    print(json.dumps(dict(sha=pin, primary=doc["primary"], support=doc["prepared"], cost=doc["cost"])))


if __name__ == "__main__":
    main()
