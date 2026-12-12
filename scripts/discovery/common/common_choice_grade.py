from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import fields, is_dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import metric, receipt, usage
from casmi.eval import replay
from casmi.eval.replay import require
from casmi.eval.transfer import checked
from scripts.discovery import (
    anchor,
    canonical_grade,
    choice,
    choice_attribution,
    choice_model,
    common_e,
    density_grade,
    density_inputs,
    free_pricing,
    inverse_mechanism,
    source_mask_grade,
    system_grade,
    system_policy,
    system_reach,
    uniform_grade,
    uniform_spelling,
)
from scripts.discovery import common_choice_grade_metrics as metrics
from scripts.discovery import rival_field_grade as reference

ROOT = Path("data/tmp/discovery_common_choice_grade_20261211")
PRIMARY = "libraries/conditional - libraries/direct"
FIELD = "93f37a467566975bbb2574e0896d71949e46fa35388ef06265498f1c14e52da7"
MASK = "2531a7ad5b4cf99c87419854c742f91fb2b74ec255e5b4c96559544c96980291"
V8 = "fa6c32786fac5e2382060c31311d3e5e04e9f3c33f98c6a604714c54b66cace2"
V10 = "0c073975f09571d381103ade8ac6a9c41f97d79c9615b6b53659468ba7d80ab5"
FORWARD = "879662f99ef89d5bc97ae2bd9610f17425f9c43c2f7aec994bd74a6dbc5c30ea"
PINS = {
    common_e: "ecaaaf58b07b7bcc879b69da49bc770c6b34eb6850f9defed3ce6d2332fb0298",
    reference: "0dd53bc9fe827562e0737c9d6f68fd7578a6c4180361feb07e6d0a0aa8210fa1",
    source_mask_grade: "a7bf9299477980620f30231a8c8ece57533633332c9cafa7f919e49aaa39dc18",
    **reference.PINS,
    **source_mask_grade.PINS,
    choice: "c6d1ac12819d99eaade69d50860a94d6e6d6ab4c140f949b1112cc4378e2569e",
    choice.audit: "6ffe5a8bc0bd52b1f1b2534e971cc48a2594406fcbe54131d3a6436f39c670b3",
    choice.choice_inputs: "d7289c9c7cd7ed111a926960cf5a095e31b4a9898e9c177ee487b0d150d09d05",
    choice_model: "dcb6290626bff4c86af4445db133bda87164f6737228e078e09111172aad7f5b",
    choice.choice_observations: "a9b591ffffb2cb40c8672258c6240ad3b5126a4be6da558b7b9247e5a6f88515",
    uniform_spelling: "6af16ac6e570d68176cf4a84dd4e1938a6a3795ad77c0185ffa93d7510c3eb99",
    uniform_spelling.archive: "bddcdead2f93fd19bc0f67e74a8dd79c7949dbdcb515287ae605541888622fe2",
    density_inputs: "41fd888a6c8a3f63d44e9626f4c98083fac5194bfaea3e267779069ad6f1a760",
    density_grade: "ebf6c01f70ba1a65bd0c6b6197887396beeffa17f8701f1d7574a57a6d30aa2a",
    system_policy: "68f4efe2ce327eb96da814a96f2b042a59a25472af31bbd7a946d6ff3659307b",
    system_reach: "6822b5b2b5d82dfad176dadc0bae6271d950d1bbc194614442542f4e63159961",
    anchor: "30cc31b8aa971d6425da12dd67448078382ab55cd077e119e31e9ec8b7c95427",
    inverse_mechanism: "ddb7c14f439746b42735512f6c7dfd234f30ffc26a63ad23e76bef16a7749d3d",
    free_pricing.domains: "2c01582ea8524a08fb2f5bb213735148670219848c66927825aa3fc4a6e6894e",
    replay: "9e908820a1376fc02331a231cf3e658f80ae11a5df2a85d4b2246ea8714f83a4",
    metric: "5851dbe1d2c8feb650d43ed66c7fc96605ccebd165000fa653b4073f6239852a",
}


class Matched:
    def __init__(self, model):
        arms = set(model.ARMS)
        require(
            arms == {"physical", "neutral", "additive", "no_physics", "conditional", "anchor"}
            and len(model.ARMS) == len(arms),
            "wrong model policies",
        )
        self.model = model
        self.PRIMARY = model.PRIMARY
        self.secondary = {k: f"v10_48/{k}" for k in model.ARMS if k != "no_physics"}
        self.ARMS = (*model.ARMS, *self.secondary.values())
        other = [(self.secondary.get(a, a), self.secondary.get(b, b)) for a, b in model.PAIRS]
        self.PAIRS = (*model.PAIRS, *other, *self.secondary.items())
        require(len(metrics.comparisons(self)) == 36, "unregistered contrasts")

    def design(self, menu, tape, raw):
        return {arm: self.model.design(menu, tape, values) for arm, values in raw.items()}

    def fit_partition(self, design, train, truth):
        primary, fit8 = self.model.fit_partition(design["v8"], train, truth)
        other, fit10 = self.model.fit_partition(design["v10_48"], train, truth)
        require(
            set(primary) == set(other) == set(self.model.ARMS)
            and np.array_equal(primary["no_physics"], other["no_physics"]),
            "inconsistent no_physics control",
        )
        pred = {**primary, **{v: other[k] for k, v in self.secondary.items()}}
        return pred, dict(v8=fit8, v10_48=fit10)


def freeze(value):
    h = hashlib.sha256()

    def visit(v):
        if isinstance(v, np.ndarray):
            require(v.dtype.kind in "biuf", "nonnumeric projection")
            v.flags.writeable = False
            h.update(repr((v.shape, v.dtype.str)).encode())
            h.update(np.ascontiguousarray(v))
        elif is_dataclass(v):
            visit({f.name: getattr(v, f.name) for f in fields(v)})
        elif isinstance(v, dict):
            h.update(repr(tuple(v.keys())).encode())
            for item in v.values():
                visit(item)
        elif isinstance(v, (list, tuple)):
            h.update(repr(len(v)).encode())
            for item in v:
                visit(item)
        else:
            h.update(json.dumps(v, allow_nan=False).encode())
        h.update(b"\x00")

    visit(value)
    return h.hexdigest()


def numerical_menu(base, canonical):
    direct = base.x[metrics.DIRECT]
    native = uniform_grade.transform(canonical, base.owner, base.start)[0]["native"]
    extended = np.column_stack((direct, 0.5 * (canonical["length"] == 0), native))
    require(
        direct.shape == (len(base.owner), 16)
        and extended.shape == (len(base.owner), 19)
        and np.isfinite(extended).all()
        and base.outside[metrics.DIRECT].shape == (len(base.start), 3),
        "wrong Direct features",
    )
    return choice_model.Menu(
        base.owner,
        base.start,
        {metrics.DIRECT: direct, metrics.NATIVE: extended},
        dict.fromkeys(metrics.CONTROLS, base.outside[metrics.DIRECT]),
        base.fallback,
    )


def prepare(model, raw_sha):
    for module, pin in PINS.items():
        checked(Path(module.__file__), pin)
    require(
        common_e.SLOTS == system_grade.SLOTS == system_policy.SLOTS
        and common_e.PROJECTION == uniform_spelling.GRAPH_SHA
        and common_e.OBSERVATIONS == system_grade.OBSERVATIONS == choice.OBSERVED
        and reference.PIN == source_mask_grade.PIN
        and reference.GRADE == source_mask_grade.GRADE,
        "unmatched observation releases",
    )
    require(raw_sha == V8, "wrong primary issue")
    raw = {"v8": common_e.load(V8), "v10_48": common_e.load(V10, arm="v10_48")}
    require(
        archived(common_e.ROOT / "v8/receipt.json", V8)["forward"] == FORWARD, "unexpected v8 Forward release"
    )
    triples, _, _, health, meta = canonical_grade.read(reference.PIN)
    ids, keys, base = choice.numerical_menu()
    menu = numerical_menu(base, triples[2])
    projection = uniform_spelling._base()
    _, offered, _ = density_inputs._manifest()
    live = triples[0]["length"] > 0
    require(
        len(ids) == 845
        and len(keys) == common_e.N == 34615
        and choice.choice_observations.slot_hash(ids.gather(menu.owner), keys)
        == projection.slot_sha
        == system_grade.SLOTS
        and np.array_equal(projection.owner, system_policy.align(ids, offered)[menu.owner])
        and np.array_equal(projection.length[live] - 1, triples[0]["length"][live])
        and int(live.sum()) == health["supported"] == 34452,
        "changed issued support",
    )
    codes = metrics.composition(projection.formula, projection.length > 0)
    tape = {k: triples[2][k] for k in ("length", "native", "free")}
    tape["formula"] = projection.formula
    payload = menu, tape, raw
    digest = freeze(payload)
    design = model.design(*payload)
    require(freeze(payload) == digest, "input mutated")
    return (
        ids,
        keys,
        menu,
        design,
        codes,
        live,
        dict(
            owners=len(ids),
            slots=len(keys),
            supported=int(live.sum()),
            unknown_formula=int((projection.length == 0).sum()),
            native=meta["scores"],
            raw_e={arm: common_e.digest(values["log_L_E"]) for arm, values in raw.items()},
            payload=digest,
            design=freeze(design),
        ),
    )


def archived(path, pin):
    doc = json.loads(system_grade.verified_bytes(path, pin), object_pairs_hook=system_grade.unique)
    require(doc["allow_promotion"] is False, "wrong archival scope")
    return doc


def references(ids, prepared):
    old, _ = anchor.controls()
    native = archived(canonical_grade.ROOT / f"grade_{reference.PIN}.json", reference.GRADE)
    field = archived(reference.ROOT / "receipt.json", FIELD)
    mask = archived(source_mask_grade.ROOT / "receipt.json", MASK)
    bindings = native["bindings"]
    _, issued, orders = system_grade.read_release(system_reach.POLICY)
    require(
        np.array_equal(issued, ids)
        and bindings["receipt"] == reference.PIN
        and bindings["scores"] == prepared["native"]
        and bindings["slots"] == system_grade.SLOTS
        and bindings["controls"] == choice_attribution.PRIMARY
        and bindings["contacts"] == choice.audit.MASK
        and field["binding"]["grade"] == mask["bindings"]["controls"] == reference.GRADE
        and field["binding"]["projection"] == uniform_spelling.PREP_SHA,
        "control artifact mismatch",
    )
    return old, native["reports"], field["reports"], mask["orders"], orders


def fit_partitioned(model, design, menu, truth, family, axis, active, old, native):
    owner = menu.owner
    require(
        truth.shape == owner.shape
        and truth.dtype == bool
        and (np.add.reduceat(truth.astype(int), menu.start) <= 1).all()
        and family.shape == axis.shape == active.shape == menu.start.shape
        and active.dtype == bool
        and active.any()
        and not np.isin(family[active], family[~active]).any(),
        "invalid roles",
    )
    density_grade.check_splits(old, native, axis, family, active)
    scores = {
        a: choice_attribution.reconstruct(menu, axis, weights, a)
        for a, weights in ((metrics.DIRECT, old), (metrics.NATIVE, native))
    }
    scores.update({a: np.zeros(len(owner)) for a in model.ARMS})
    fits = {}
    seen = np.zeros(len(active), bool)
    fallback = np.isfinite(menu.fallback)
    for label in np.unique(axis[active]):
        held = active & (axis == label)
        train = active & ~np.isin(family, family[held])
        require(not seen[held].any() and not (held & train).any(), "repeated receiving owner")
        seen |= held
        y = truth & train[owner]
        train.flags.writeable = y.flags.writeable = False
        pred, info = model.fit_partition(design, train, y)
        require(set(pred) == set(model.ARMS) and isinstance(info, dict), "changed registered outputs")
        for name, z in pred.items():
            require(
                isinstance(z, np.ndarray)
                and z.shape == truth.shape
                and z.dtype == np.float64
                and np.isfinite(z).all()
                and np.array_equal(z[fallback], menu.fallback[fallback]),
                "invalid output or changed fallback",
            )
            scores[name][held[owner]] = z[held[owner]]
        fits[str(label)] = dict(
            train=int(train.sum()),
            test=int(held.sum()),
            purged=int((active & ~held & ~train).sum()),
            train_missing=int(train.sum() - y.sum()),
            train_writer=int((y & (menu.x[metrics.DIRECT][:, 2] == 1)).sum()),
            params=info,
        )
    require(np.array_equal(seen, active), "incomplete delivery")
    return scores, fits


def judge(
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
    old,
    native,
    field,
    mask_hashes,
    full_orders,
):
    views = {k: v[active] for k, v in cells.items() if v[active].any()}
    pairs = metrics.comparisons(model)
    details, scores, comparisons = {}, {}, []
    for split, axis in axes.items():
        z, fits = fit_partitioned(
            model, design, menu, truth, family, axis, active, old["fits"][split], native["fits"][split]
        )
        if full_orders is not None:
            label = "direct" if split == "panel" else "direct_library"
            require(
                np.array_equal(system_grade.order(menu.start, keys, z[metrics.DIRECT]), full_orders[label]),
                "published Direct order mismatch",
            )
        rr, detail = metrics.readout(menu, keys, target, truth, same, active, views, z, pairs)
        if split == "libraries" and mask_hashes is not None:
            require(
                all(detail["orders"][a] == mask_hashes[a] for a in metrics.CONTROLS), "37868 order mismatch"
            )
        details[split] = dict(**detail, fits=fits)
        scores.update({f"{split}/{a}": v for a, v in rr.items()})
        comparisons.extend((f"{split}/{a}", f"{split}/{b}") for a, b in pairs)
    paired = system_grade.intervals(family[active], views, scores, comparisons)
    uniform_grade.verify_controls(paired["scores"], old["scores"])
    for k, values in paired["scores"].items():
        for split in axes:
            for arm in metrics.CONTROLS:
                name = f"{split}/{arm}"
                for baseline in (native, field):
                    require(
                        abs(values[name] - baseline["paired"]["scores"][k][name]) < 1.0e-12,
                        f"baseline drift {k}/{name}",
                    )
        if k == "exact":
            for name, comparison in paired["contrasts"].items():
                split = name.split("/", 1)[0]
                key = name.replace(split + "/", "")
                parts = details[split]["contributions"][key]
                require(
                    abs(comparison[k]["delta"] - sum(x["delta"] for x in parts.values())) < 1.0e-12,
                    "weighted contribution mismatch",
                )
    return dict(paired=paired, splits=details)


def run(model, raw_sha, model_sha):
    trainer = checked(Path(model.__file__), model_sha)
    model = Matched(model)
    ids, keys, menu, design, codes, live, prepared = prepare(model, raw_sha)
    old, native, field, mask_orders, full_orders = references(ids, prepared)
    target, truth, family, axes, modes, cells = free_pricing.population(ids, keys, menu)
    prepared["retained"] = int(truth.sum())
    prepared["canonical_unsupported_answer"] = int((truth & ~live).sum())
    refit = modes["refit"]
    require(
        refit.sum() == 839
        and len(np.unique(family[refit])) == 578
        and (cells["writer_only"] & refit).sum() == 31
        and (cells["np_shared"] & refit).sum() == 69
        and (cells["NP97"] & refit).sum() == 94
        and (cells["c3"] & refit).sum() == 235
        and truth[refit[menu.owner]].sum() == 787,
        "held roster drift",
    )
    same = density_grade.formula_mask(menu, truth, codes)
    reports = {}
    for tag in ("refit", "full"):
        reports[tag] = judge(
            model,
            design,
            menu,
            keys,
            target,
            truth,
            same,
            family,
            axes,
            modes[tag],
            cells,
            old[tag],
            native[tag],
            field[tag],
            mask_orders if tag == "refit" else None,
            full_orders if tag == "full" else None,
        )
    require(freeze(design) == prepared["design"], "design mutated during fitting")
    checked(trainer, model_sha)
    return dict(
        schema="casmi.discovery.common-choice-grade.v1",
        allow_promotion=False,
        scope="Exposed development prices conditional on the signed upstream proposals and measurements.",
        primary=reports["refit"]["paired"]["contrasts"][PRIMARY]["exact"],
        reports=reports,
        prepared=prepared,
        bindings=dict(
            canonical=reference.PIN,
            canonical_grade=reference.GRADE,
            field=FIELD,
            source_mask=MASK,
            contacts=choice.audit.MASK,
            direct=choice_attribution.PRIMARY,
            orders=system_reach.POLICY,
            slots=system_grade.SLOTS,
            composition=uniform_spelling.PREP_SHA,
            raw=raw_sha,
            secondary=V10,
            arm="v8",
            trainer=model_sha,
            judge=receipt.file_digest(Path(__file__)),
            metrics=receipt.file_digest(Path(metrics.__file__)),
            reader=receipt.file_digest(Path(common_e.__file__)),
            programs={m.__name__: v for m, v in PINS.items()},
        ),
    )


def main():
    from scripts.discovery import common_choice

    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-sha", required=True)
    parser.add_argument("--model-sha", required=True)
    args = parser.parse_args()
    require(not ROOT.exists() and not ROOT.is_symlink(), "already issued")
    with usage.Scope() as scope, threadpool_limits(limits=1):
        result = run(common_choice, args.raw_sha, args.model_sha)
    result["cost"] = dict(process=usage.process(), scope=scope.report())
    json.dumps(result, allow_nan=False)
    with TemporaryDirectory(dir=ROOT.parent, prefix=".common-choice-") as tmp:
        staged = Path(tmp)
        receipt.write(staged / "receipt.json", result)
        staged.rename(ROOT)
    print(
        json.dumps(
            dict(
                result=result["primary"],
                cost=result["cost"],
                report=receipt.file_digest(ROOT / "receipt.json"),
            )
        )
    )


if __name__ == "__main__":
    main()
