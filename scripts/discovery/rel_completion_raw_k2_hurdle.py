"""Post-issuance diagnostic on the source prior and physical pricing of retained leaves."""

import json

import numpy as np
from scipy.special import logit, logsumexp

from casmi import usage
from casmi.eval.transfer import checked
from casmi.inverse.completion_raw_rank import PRIORS
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import rel_completion_raw_k2_grade as grade
from scripts.discovery.frontier_real import require

PIN = "5d8c9a4cebf6b8c490d5e8575c21315dbdba357a6b0a474f1db3acf4c33bc363"
issue = grade.issue
ROOT = issue.ROOT


def openings():
    doc = json.loads(checked(ROOT / "grade.json", PIN).read_bytes())
    require(doc["pin"] == grade.PIN and doc["reader"] == grammar.digest(grade.__file__), "different grade")
    with np.load(checked(ROOT / "grade.npz", doc["sha"]), allow_pickle=False) as f:
        return dict(f), doc


def attribution(db, prior, novel, at_p15, increments, correct, target, group, known):
    """Remove the actual retained source offset on both arms of a fixed-support counterfactual."""
    live = np.isfinite(novel)
    old = np.where(np.isfinite(db), prior, -np.inf)
    before = novel - increments
    mass = logsumexp(before, axis=1)
    offset = np.zeros(len(mass))
    served = np.isfinite(mass)
    require(np.isfinite(old[served]).any(1).all(), "unsupported new price")
    offset[served] = mass[served] - logsumexp(old[served], axis=1)
    relative = before - offset[:, None]
    equal = relative + increments
    indexed = target[:, None] == np.arange(db.shape[1])
    truth = np.column_stack([indexed, correct])
    result = {}
    for name, left, right in (
        ("actual", db, novel),
        ("p15", db, at_p15),
        ("train", db, equal + logit(PRIORS[0])),
        ("equal", db, equal),
        ("before", old, before),
        ("before_equal", old, relative),
        ("catalogue", db, np.full_like(novel, -np.inf)),
        ("writer", np.full_like(db, -np.inf), novel),
        ("writer_before", np.full_like(db, -np.inf), before),
    ):
        result[name] = grade.decompose(np.column_stack([left, right]), truth, group, known)[0]
    truth_h = (live & correct).any(1)
    i = np.flatnonzero(truth_h)
    at = (live & correct)[i].argmax(1)
    rawgap = relative[i, at] - np.max(old[i], axis=1)
    finalgap = equal[i, at] - np.max(db[i], axis=1)
    own = result["writer"][i, 1] == 1
    suppress = own & (result["actual"][i, 1] < 1)
    observed = finalgap + offset[i]

    def summarize(mask):
        value = {}
        for key, x in dict(
            rawgap=rawgap,
            physical_shift=finalgap - rawgap,
            offset=offset[i],
            equal_gap=finalgap,
            actual_gap=observed,
        ).items():
            value[key] = np.percentile(x[mask], [10, 50, 90]).tolist() if mask.any() else None
        value.update(
            n=int(mask.sum()),
            neutral_base_first=int((mask & (rawgap > 0)).sum()),
            neutral_physical_first=int((mask & (finalgap > 0)).sum()),
            physical_reversal=int((mask & (rawgap > 0) & (finalgap < 0)).sum()),
            physical_rescue=int((mask & (rawgap < 0) & (finalgap > 0)).sum()),
        )
        return value

    stats = {}
    for mask, name in ((truth_h, "retained"), (target < db.shape[1], "indexed_kept")):
        stats[name] = {k: y[mask].sum(0).tolist() for k, y in result.items()}
    stats.update(
        margins=summarize(np.ones(len(i), bool)), writer_wins=summarize(own), suppressed=summarize(suppress)
    )
    return stats, result


def run():
    facts, archive = openings()
    rows = issue.load(grade.PIN)
    effects, _ = issue.price.load(issue.EFFECTS)
    refs = issue.references()
    result = {}
    for role in issue.price.ROLES:
        f = {k.removeprefix(role + "_"): v for k, v in facts.items() if k.startswith(role + "_")}
        d = {k.removeprefix(role + "_"): v for k, v in rows.items() if k.startswith(role + "_")}
        m = refs[role][0]
        train, p15 = (d["logits"][issue.ARMS.index("independent.free." + k)] for k in ("train", "p15"))
        info, counters = attribution(
            d["db"][0],
            m.scores,
            train,
            p15,
            effects[role][0],
            f["correct"],
            f["target"],
            np.column_stack([m.groups, d["group"]]),
            f["known"],
        )
        require(np.array_equal(counters["actual"], f["results"][:, 3]), "incorrect frozen counterfactual")
        all_rr = {k: dict(rr=y[:, 0]) for k, y in counters.items()}
        masks = {k.removeprefix("cell_"): v for k, v in f.items() if k.startswith("cell_")}
        points, _ = grade.control.compare(role, f["family"], masks, all_rr, [("equal", "actual")])
        require(
            abs(points["actual"] - archive["results"][role]["points"]["independent.free.train"]) < 1e-12,
            "different factual score",
        )
        info["points"] = points
        result[role] = info
        print(role, points, info["suppressed"])
    return dict(grade=PIN, reader=grammar.digest(__file__), results=result, allow_promotion=False)


if __name__ == "__main__":
    with usage.Scope() as scope:
        doc = run()
    doc.update(scope=scope.report(), usage=usage.process())
    print(doc["usage"], doc["scope"])
    grammar.stamp(ROOT / "hurdle.json", doc)
