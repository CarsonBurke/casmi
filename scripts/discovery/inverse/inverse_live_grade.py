"""Aggregate-only comparison of fixed inverse energies on exposed development slates.

The controls and the top 25 for each query are reconstructed before answer
access. No roster label, proposal origin, composition or fit evidence enters
the inverse score. The incumbent stack is descriptive context only.
"""

import json

import numpy as np
import polars as pl

from casmi import usage
from casmi.eval.replay import paired, require, roster
from casmi.eval.transfer import checked
from scripts.discovery import arbitrate_sensitivity as contacts
from scripts.discovery import choice_observations, common_e
from scripts.discovery import inverse_live_inputs as src
from scripts.discovery import inverse_live_issue as issue
from scripts.discovery import system_grade as judge
from scripts.posterior import domains
from scripts.v34 import slate_prior

PIN = "e01d023823ab3359a6120dce0d0c16a6b9e7776f6db27e76623819cb299a5e9f"
LOADER = "6aff2e84ef99f70acb4933164de070062c2acc13082a224465a4e564444b609d"
ARMS = ("catalogue", "pair", "local", "smooth", "views", "regular", "combined")
CONTRASTS = [(k, "spec2fp") for k in ARMS] + [(k, "catalogue") for k in ARMS[1:]]


def predictions():
    doc = json.loads(checked(src.ROOT / "scores.json", PIN).read_bytes())
    require(
        doc["features"] == issue.FEATURES
        and doc["slots"] == judge.SLOTS == common_e.SLOTS
        and doc["fit"] == issue.FIT
        and doc["control"] == issue.CONTROL
        and doc["issuer"] == common_e.sha(issue.__file__)
        and doc["loader"] == LOADER
        and doc["allow_promotion"] is False,
        "wrong score release",
    )
    with np.load(checked(src.ROOT / "scores.npz", doc["sha256"]), allow_pickle=False) as z:
        require(tuple(z.files) == ARMS, "wrong score menu")
        scores = {k: z[k].astype(float) for k in ARMS}
    ids, owner, tab = src.offers()
    keys = tab["mk"].to_numpy()
    start = np.flatnonzero(np.r_[True, np.diff(owner) != 0])
    with np.load(checked(choice_observations.TARGET, judge.OBSERVATIONS), allow_pickle=False) as z:
        require(z["slots"].item() == judge.SLOTS, "wrong Spec2FP slots")
        scores["spec2fp"] = z["direct"][:, 0].astype(float)
    d = slate_prior.load(judge.PRIOR)
    require(np.array_equal(start, d["start"]) and np.array_equal(owner, d["owner"]), "invalid groups")
    scores.update({k: d[k] for k in judge.CONTROLS})
    ordered = {name: judge.order(start, keys, score) for name, score in scores.items()}
    for matrix in ordered.values():
        judge.validate_rankings(matrix, judge.N)
    composition = (
        tab.filter(pl.col("formula") != "")
        .group_by("uid")
        .agg(pl.col("formula").n_unique().alias("count"))
        .filter(pl.col("count") > 1)["uid"]
    )
    multi = ids.is_in(composition.implode()).to_numpy()
    require(multi.sum() == 759, "unexpected composition count")
    return ids, owner, keys, ordered, multi


def movements(rr, active):
    """Describe head errors and rank shifts without dropping any zero-credit answers."""
    out = {}
    for a, b in CONTRASTS:
        new, old = rr[a][active], rr[b][active]
        out[f"{a} - {b}"] = dict(
            wins=int((new > old).sum()),
            losses=int((new < old).sum()),
            head_gained=int(((new == 1) & (old < 1)).sum()),
            head_lost=int(((new < 1) & (old == 1)).sum()),
            gained_at_25=int(((new > 0) & (old == 0)).sum()),
            lost_at_25=int(((new == 0) & (old > 0)).sum()),
        )
    return out


def grade():
    ids, owner, keys, ranking, multi = predictions()
    panel, masks = roster(src.base.DATA)
    frame, qids = domains._design(src.base.DATA, panel, masks)
    exact = masks["v13_C1C2"] | masks["c3"]
    pop = panel.filter(pl.Series(exact))
    truth = pop["truth_key"].to_numpy()
    family = frame[qids]["family"].to_numpy()
    require(ids.equals(pop["uid"]) and len(np.unique(family)) == 581, "wrong development roster")
    keep = ~contacts.exclusion(ids, family)
    require(keep.sum() == 839, "wrong exposure exclusion")
    rr = {k: judge.paid(prediction, truth) for k, prediction in ranking.items()}
    support = np.bincount(owner[keys == truth[owner]], minlength=len(ids))
    require(np.all(support <= 1), "repeated metric key in retained slate")
    rr["retained_ceiling"] = support.astype(float)
    cells = {k: masks[k][exact] for k in contacts.VIEWS}
    cells.update(multiple_reported_compositions=multi, retained=support == 1)
    out = {}
    for name, active in (("full", np.ones(judge.N, bool)), ("six_excluded", keep)):
        result = paired(
            family[active],
            {k: v[active] for k, v in cells.items()},
            {k: r[active] for k, r in rr.items()},
            CONTRASTS,
            draws=judge.DRAWS,
        )
        result["movements"] = movements(rr, active)
        result["hits"] = {
            k: dict(head=int((r[active] == 1).sum()), top25=int((r[active] > 0).sum())) for k, r in rr.items()
        }
        out[name] = result
    return out


def main():
    output = src.ROOT / "grade.json"
    require(not output.exists(), "already graded")
    with usage.Scope() as scope:
        result = grade()
    result.update(
        issue=PIN,
        grade=common_e.sha(__file__),
        prior=judge.PRIOR,
        observations=judge.OBSERVATIONS,
        draws=judge.DRAWS,
        exposure=contacts.MASK,
        allow_promotion=False,
        scope=scope.report(),
        process=usage.process(),
    )
    with output.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(output, common_e.sha(output), result["process"], result["scope"])
    for label in ("full", "six_excluded"):
        print(label, result[label]["scores"]["exact"])
    for k, contrast in result["full"]["contrasts"].items():
        print(k, contrast["exact"])


if __name__ == "__main__":
    main()
