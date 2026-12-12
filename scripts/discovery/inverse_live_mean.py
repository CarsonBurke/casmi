"""Prespecified all-seven means and refits on the frozen development shortlists."""

import hashlib
import inspect
import json

import numpy as np
import polars as pl

from casmi import usage
from casmi.eval.replay import paired, require, roster
from casmi.eval.screen import PINS
from casmi.eval.transfer import checked
from scripts.discovery import arbitrate_sensitivity as contacts
from scripts.discovery import choice, choice_model, choice_observations, common_e, round_diversity
from scripts.discovery import inverse_live_grade as base
from scripts.discovery import system_grade as judge
from scripts.posterior import domains

MEAN = "2f2792d5346d4467bcfabec97d9f1ca3497ce79c48fcaa9c99e25ddae3d5b788"
PRIMARY = "476ae63b21a14b9936b677365f033c63a2b521c7199cd5b34df0e34840f59bf9"
ROOT = base.src.ROOT
STANDALONE = [("all_seven", name) for name in ("catalogue", "spec2fp")]
CONDITIONAL = [("replacement", "old_scalar"), ("replacement", "direct"), ("augmented", "direct")]


def all_seven(rows):
    """Use the signed TRAIN extension policy, preserving float64 accumulation."""
    require(
        hashlib.sha256(inspect.getsource(round_diversity.extend).encode()).hexdigest() == MEAN
        and tuple(round_diversity.grade.ARMS) == base.ARMS
        and tuple(rows) == base.ARMS
        and set(round_diversity.MIXES["all"]) == set(rows),
        "wrong averaging policy",
    )
    arrays = np.stack(list(rows.values()))
    require(
        arrays.ndim == 2 and arrays.dtype == np.float32 and np.isfinite(arrays).all(),
        "invalid inverse scores",
    )
    extended = round_diversity.extend(arrays)
    return extended[round_diversity.ARMS.index("all")]


def substitute(menu, energy):
    """Replace just the three score terms on matched designs, holding provenance and physics fixed."""
    x = menu.x["direct"]
    require(
        x.shape == (len(menu.owner), 16)
        and energy.shape == menu.owner.shape
        and np.isfinite(energy).all()
        and choice_model.DIRECT
        == (
            "retrieval",
            "embedding",
            "bit_score",
            "agreement",
            "evidence",
            "ppm",
            "isotope",
            "new_retrieval",
            "both_retrieval",
            "both_evidence",
        ),
        "invalid input or covariate order",
    )
    # The old retrieval scalar uses the same arcsinh scale and two source interactions.
    v = energy.astype(float)
    relative = 0.5 * np.arcsinh((v - np.maximum.reduceat(v, menu.start)[menu.owner]) / 4.0)
    terms = np.column_stack((relative, relative[:, None] * x[:, [2, 4]]))
    constant = x[:, [0, 1, 2, 3, 4, 5, 10, 11, 12, 15]]
    design = dict(
        direct=x,
        old_scalar=np.column_stack((constant, x[:, [6, 13, 14]])),
        replacement=np.column_stack((constant, terms)),
        augmented=np.column_stack((x, terms)),
    )
    return choice_model.Menu(
        menu.owner, menu.start, design, {name: menu.outside["direct"] for name in design}, menu.fallback
    )


def project():
    doc = json.loads(checked(ROOT / "scores.json", base.PIN).read_bytes())
    require(
        doc["fit"] == round_diversity.FIT and doc["slots"] == judge.SLOTS and doc["allow_promotion"] is False,
        "incompatible input release",
    )
    with np.load(checked(ROOT / "scores.npz", doc["sha256"]), allow_pickle=False) as z:
        require(tuple(z.files) == base.ARMS, "wrong roster")
        values = dict(z)
    ids, keys, direct = choice.numerical_menu()
    require(choice_observations.slot_hash(ids.gather(direct.owner), keys) == judge.SLOTS, "wrong slots")
    mean = all_seven(values)
    rankings = {
        "catalogue": judge.order(direct.start, keys, values["catalogue"]),
        "all_seven": judge.order(direct.start, keys, mean),
    }
    with np.load(checked(choice_observations.TARGET, judge.OBSERVATIONS), allow_pickle=False) as z:
        rankings["spec2fp"] = judge.order(direct.start, keys, z["direct"][:, 0])
    return ids, keys, substitute(direct, mean), rankings


def run():
    ids, keys, menu, ranking = project()
    data = base.src.base.DATA
    panel, masks = roster(data)
    frame, qids = domains._design(data, panel, masks)
    exact = masks["v13_C1C2"] | masks["c3"]
    pop = panel.filter(pl.Series(exact))
    require(pop["uid"].equals(ids), "different development census")
    truth = pop["truth_key"].to_numpy()
    family = frame[qids]["family"].to_numpy()
    library = frame[qids]["library"].to_numpy()
    meta = json.loads(
        checked(
            data / "tmp/v32_full_run_20261211/slates/eval_1012_v13cond/panel_meta.json", PINS["panel_meta"]
        ).read_bytes()
    )
    folds = np.array([meta["uid_to_fold"][uid] for uid in ids])
    reference = json.loads(checked(base.src.base.ROOT / "choice.json", PRIMARY).read_bytes())
    fixed = {name: judge.paid(order, truth) for name, order in ranking.items()}
    labels = keys == truth[menu.owner]
    keep = ~contacts.exclusion(ids, family)
    require(keep.sum() == 839 and len(np.unique(family)) == 581, "different exclusions")
    out = {}
    for name, active in (("full", np.ones(len(ids), bool)), ("refit", keep)):
        cells = {k: masks[k][exact][active] for k in contacts.VIEWS}
        fits, conditional, pairs = {}, {}, []
        for prefix, axis in (("ordinary", folds), ("library", library)):
            rr, fit = choice_model.crossfit(menu, labels, family, axis, active, arms=tuple(menu.x))
            fits[prefix] = fit
            conditional.update({f"{prefix}/{arm}": value for arm, value in rr.items()})
            pairs.extend((f"{prefix}/{a}", f"{prefix}/{b}") for a, b in CONDITIONAL)
        active_fixed = {k: v[active] for k, v in fixed.items()}
        primary = paired(family[active], cells, active_fixed, STANDALONE, draws=judge.DRAWS)
        result = paired(family[active], cells, conditional, pairs, draws=judge.DRAWS)
        for cell, values in reference[name]["scores"].items():
            if cell not in result["scores"]:
                continue
            for a, b in (("ordinary/direct", "direct"), ("library/direct", "transfer_direct")):
                require(abs(result["scores"][cell][a] - values[b]) < 1e-11, "changed Direct control")
        out[name] = dict(
            standalone=primary,
            conditional=result,
            fits=fits,
            hits={
                k: dict(first=int((v == 1).sum()), paid=int((v > 0).sum()))
                for k, v in {**active_fixed, **conditional}.items()
            },
        )
    return out


def main():
    with usage.Scope() as scope:
        result = run()
    result.update(
        grade=common_e.sha(__file__),
        mean=MEAN,
        issue=base.PIN,
        controls=PRIMARY,
        allow_promotion=False,
        draws=judge.DRAWS,
        scope=scope.report(),
        usage=usage.process(),
    )
    path = ROOT / "mean.json"
    with path.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(common_e.sha(path), result["scope"], result["usage"])
    for name in ("full", "refit"):
        for panel in ("standalone", "conditional"):
            grade = result[name][panel]
            print(name, panel, grade["scores"]["exact"])
            for key, contrast in grade["contrasts"].items():
                if name == "full" and panel == "standalone" or name == "refit" and panel == "conditional":
                    print(key, contrast["exact"])


if __name__ == "__main__":
    main()
