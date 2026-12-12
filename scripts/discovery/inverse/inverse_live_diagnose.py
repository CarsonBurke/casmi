"""Account for losses on fixed development predictions. No rescoring or new fits."""

import json

import numpy as np
import polars as pl

from casmi import usage
from casmi.eval.replay import require
from casmi.eval.transfer import checked
from scripts.discovery import choice_inputs, choice_observations, common_e
from scripts.discovery import inverse_live_grade as grade
from scripts.discovery import panel_capacity_cohort as cohort
from scripts.discovery import system_grade as judge
from scripts.v33.masked_policy import population
from scripts.v34 import slate_prior

ROOT = grade.src.ROOT
GRADE = "58529acc93bdbe43f5a2a97ba481c641c7a8ddbc09afe26c4f935991dfc5ba39"


def fixed():
    original = json.loads(checked(ROOT / "grade.json", GRADE).read_bytes())
    require(
        original["issue"] == grade.PIN and original["grade"] == common_e.sha(grade.__file__), "changed grade"
    )
    release = json.loads(checked(ROOT / "scores.json", grade.PIN).read_bytes())
    projection = json.loads(checked(ROOT / "features.json", release["features"]).read_bytes())
    d = slate_prior.load(judge.PRIOR)
    with np.load(checked(ROOT / "scores.npz", release["sha256"]), allow_pickle=False) as z:
        scores = {"catalogue": z["catalogue"]}
    with np.load(checked(choice_observations.TARGET, judge.OBSERVATIONS), allow_pickle=False) as z:
        require(z["slots"].item() == projection["slots"] == judge.SLOTS, "different slots")
        scores["spec2fp"] = z["direct"][:, 0]
    ids, ragged, mk, tab, _ = choice_inputs.inputs()
    keys = mk[ragged.retain]
    require(choice_observations.slot_hash(tab["uid"], keys) == judge.SLOTS, "changed development menu")
    error = np.max(np.abs((scores["spec2fp"] - tab["s_ret"].to_numpy())[d["is_search"]]))
    require(error < 3e-5, "production score reconstruction failed")
    with np.load(checked(ROOT / "features.npz", projection["sha256"]), allow_pickle=False) as z:
        require(np.array_equal(z["owner"], d["owner"]), "misaligned inputs")
        raw = z["bits"]
        omitted = raw[:, :256] & ~(raw[:, 256:512] | raw[:, 512:768])
        bits = raw[z["drawing"], :256].copy().view(np.uint64)
    out = dict(folded_morgan_inconsistencies=int(omitted.any(1).sum()), max_s_ret_error=float(error))
    formulas = tab.select(pl.coalesce("formula", "writer_formula")).to_series().fill_null("").to_numpy()
    return original["full"], ids, keys, scores, d, bits, formulas, out


def diagnostics():
    original, ids, keys, scores, d, bits, formula, out = fixed()
    pop = population(cohort.DATA).sort("uid")
    require(ids.equals(pop["uid"]), "changed census")
    owner, start = d["owner"], d["start"]
    n = len(ids)
    truth = keys == pop["truth_key"].to_numpy()[owner]
    present = np.logical_or.reduceat(truth, start)
    target = start.copy()
    target[owner[truth]] = np.flatnonzero(truth)
    require(np.array_equal(truth[target], present) and truth.sum() == present.sum() == 792, "invalid truth")
    canonical = cohort._bits(pop["smiles"])
    equal = np.all(canonical == bits[target], axis=1)
    out["equal_target_bits"] = int((equal & present).sum())
    out["missing_formula"] = int((formula == "").sum())
    out["missing_target_formula"] = int(((formula[target] == "") & present).sum())
    c3 = pop["masked_c3"].to_numpy()
    weight = 0.85 * (~c3) / (~c3).sum() + 0.15 * c3 / c3.sum()
    support = present[owner] & ~truth

    def rivals(x):
        return (x == x[target[owner]]) & support

    partner = bits[target[owner]]
    sim = np.bitwise_count(bits & partner).sum(1) / np.bitwise_count(bits | partner).sum(1)
    maximum = np.maximum.reduceat(np.where(support, sim, -1.0), start)
    modes = dict(
        all=support,
        formula=rivals(formula) | (support & ((formula == "") | (formula[target[owner]] == ""))),
        origin=rivals(d["channel"]),
        generated=rivals(d["generated"]),
        over65=support & (sim >= 0.65),
        over80=support & (sim >= 0.80),
    )
    cohorts = dict(
        all=np.ones(n, bool),
        supported=present,
        matching=present & equal,
        different=present & ~equal,
        far=present & (maximum < 0.65),
        close=present & (maximum >= 0.65),
        near=present & (maximum >= 0.80),
        colliding=present & (maximum == 1),
        members=~c3,
        masked=c3,
        **{k: present & (d["channel"][target] == j) for j, k in enumerate(slate_prior.SOURCES)},
    )
    ranks = {}
    for name, score in scores.items():
        reference = score[target][owner]
        ahead = (score > reference) | ((score == reference) & (keys < keys[target][owner]))
        ranks[name] = {}
        for mode, rivals_mask in modes.items():
            rank = 1 + np.add.reduceat((rivals_mask & ahead).astype(int), start)
            rr = np.where(present & (rank <= judge.DEPTH), 1 / rank, 0)
            if mode == "all":
                require(abs(float(weight @ rr) - original["scores"]["exact"][name]) < 1e-11, "wrong order")
            ranks[name][mode] = rr
    out["panels"] = {}
    for key, active in cohorts.items():
        if not active.any():
            continue
        result = dict(n=int(active.sum()))
        for mode, rivals_mask in modes.items():
            sizes = np.add.reduceat(rivals_mask.astype(int), start)
            detail = dict(owners_with_rivals=int((sizes[active] > 0).sum()), rivals=int(sizes[active].sum()))
            for name, data in ranks.items():
                rr = data[mode]
                detail[name] = dict(
                    mrr=float(rr[active].mean()),
                    head=int((rr[active] == 1).sum()),
                    contribution=float(weight[active] @ rr[active]),
                )
            result[mode] = detail
        out["panels"][key] = result
    return out


def main():
    with usage.Scope() as scope:
        doc = diagnostics()
    doc.update(
        grade=GRADE,
        issuer=common_e.sha(__file__),
        allow_promotion=False,
        usage=usage.process(),
        scope=scope.report(),
    )
    target = ROOT / "diagnostic.json"
    with target.open("x") as f:
        json.dump(doc, f, allow_nan=False, indent=2)
        f.write("\n")
    print(common_e.sha(target), {k: v for k, v in doc.items() if k != "panels"})
    for key, row in doc["panels"].items():
        print(
            key,
            row["n"],
            *[
                (
                    mode,
                    tuple(
                        round(row[mode][arm]["mrr" if key != "all" else "contribution"], 5)
                        for arm in ("catalogue", "spec2fp")
                    ),
                )
                for mode in ("all", "formula", "origin", "generated")
            ],
        )


if __name__ == "__main__":
    main()
