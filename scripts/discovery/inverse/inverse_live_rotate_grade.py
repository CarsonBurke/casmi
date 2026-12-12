"""Frozen rotation transfer and score-direction diagnostic against unused real proposals."""

import json

import numpy as np
import polars as pl

from casmi import usage
from casmi.eval.replay import paired, require, roster
from casmi.eval.transfer import checked
from scripts.discovery import arbitrate_sensitivity as contacts
from scripts.discovery import choice_observations, common_e
from scripts.discovery import inverse_live_grade as base
from scripts.discovery import inverse_live_mean as mean
from scripts.discovery import inverse_live_rotate as rotate
from scripts.discovery import system_grade as judge
from scripts.posterior import domains

ROOT = rotate.ROOT
PIN = "05da7772f15fd5e576afa5f864df8f0ef7647bb52ad1e2763ecd867e34f81920"
PRIOR = "1c079a255ead24bf6ba92799bcb9cf5150e44adf45d2e5861469546bc34918b6"
PAIRS = [
    ("rot_catalogue", "catalogue"),
    ("rot_pair", "pair"),
    ("all_nine", "all_seven"),
    ("all_nine", "spec2fp"),
]


def menu():
    doc = json.loads(checked(ROOT / "rotation.json", PIN).read_bytes())
    require(
        doc["fit"] == rotate.FIT
        and doc["tail"] == rotate.TAIL
        and doc["features"] == rotate.fixed.FEATURES
        and doc["slots"] == common_e.SLOTS
        and doc["issuer"] == common_e.sha(rotate.__file__)
        and doc["loader"] == rotate.LOADER
        and doc["allow_promotion"] is False,
        "invalid rotation release",
    )
    old = json.loads(checked(ROOT / "scores.json", base.PIN).read_bytes())
    with np.load(checked(ROOT / "scores.npz", old["sha256"]), allow_pickle=False) as z:
        prices = dict(z)
    with np.load(checked(ROOT / "rotation.npz", doc["sha256"]), allow_pickle=False) as z:
        rotated = dict(z)
    require(tuple(rotated) == ("rot_catalogue", "rot_pair"), "invalid rotations")
    ids, owner, table = base.src.offers()
    keys = table["mk"].to_numpy()
    tail = json.loads(checked(ROOT / "tail.json", rotate.TAIL).read_bytes())
    with np.load(rotate.load_tail(), allow_pickle=False) as z:
        group = z["owner"]
        unused = z["keys"]
        require(
            choice_observations.slot_hash(ids.gather(group), unused) == tail["slots"],
            "different unused offers",
        )
        with np.load(checked(choice_observations.TARGET, judge.OBSERVATIONS), allow_pickle=False) as archive:
            expanded = {**rotated, "spec2fp": np.r_[archive["direct"][:, 0], z["spec2fp"]]}
    n = len(owner)
    retained = {k: v[:n] for k, v in expanded.items()}
    retained.update(catalogue=prices["catalogue"], pair=prices["pair"], all_seven=mean.all_seven(prices))
    summed = np.zeros(n, np.float64)
    for k in mean.round_diversity.MIXES["all"]:
        summed += prices[k]
    for v in rotated.values():
        summed += v[:n]
    retained["all_nine"] = (summed / 9).astype(np.float32)
    start = np.flatnonzero(np.r_[True, np.diff(owner) != 0])
    kept = {k: judge.order(start, keys, v) for k, v in retained.items()}
    full = np.r_[owner, group]
    perm = np.argsort(full, kind="stable")
    sortkeys = np.r_[keys, unused][perm]
    first = np.flatnonzero(np.r_[True, np.diff(full[perm]) != 0])
    orders = {k: judge.order(first, sortkeys, v[perm]) for k, v in expanded.items()}
    return ids, owner, keys, group, kept, orders, expanded


def judge_direction(scores, owner, keys, group, truth, active):
    true = keys == truth[owner]
    t = owner[true]
    count = np.bincount(group, minlength=len(truth))
    require(len(t) == 792 and np.all(count > 0), "missing paired rivals")
    use = active[t]
    result = {}
    for k, values in scores.items():
        reference = np.zeros(len(truth))
        reference[t] = values[: len(owner)][true]
        delta = reference[group] - values[len(owner) :]
        wins = np.bincount(group, weights=(delta > 0) + 0.5 * (delta == 0), minlength=len(truth))
        rate = wins[t][use] / count[t][use]
        result[k] = dict(
            n=len(rate),
            mean=float(rate.mean()),
            median=float(np.median(rate)),
            slots=int(count[t][use].sum()),
            below_half=int((rate < 0.5).sum()),
            wins_all=int((rate == 1).sum()),
        )
    return result


def grade():
    prior = json.loads(checked(ROOT / "mean.json", PRIOR).read_bytes())
    require(prior["grade"] == common_e.sha(mean.__file__), "changed seven policy")
    ids, owner, keys, group, kept, larger, scores = menu()
    panel, masks = roster(base.src.base.DATA)
    frame, qids = domains._design(base.src.base.DATA, panel, masks)
    exact = masks["v13_C1C2"] | masks["c3"]
    pop = panel.filter(pl.Series(exact))
    require(ids.equals(pop["uid"]), "different owner order")
    truth = pop["truth_key"].to_numpy()
    family = frame[qids]["family"].to_numpy()
    keep = ~contacts.exclusion(ids, family)
    require(keep.sum() == 839, "exclusion policy changed")
    rr = {k: judge.paid(r, truth) for k, r in kept.items()}
    rr.update({"expanded/" + k: judge.paid(r, truth) for k, r in larger.items()})
    out = {}
    for name, active in (("full", np.ones(len(ids), bool)), ("refit", keep)):
        cells = {k: masks[k][exact][active] for k in contacts.VIEWS}
        result = paired(
            family[active], cells, {k: r[active] for k, r in rr.items()}, PAIRS, draws=judge.DRAWS
        )
        for key, values in prior[name]["standalone"]["scores"].items():
            for k, v in values.items():
                require(result["scores"][key][k] == v, "changed prior arm")
        result["direction"] = judge_direction(scores, owner, keys, group, truth, active)
        result["hits"] = {
            k: dict(head=int((r[active] == 1).sum()), paid=int((r[active] > 0).sum())) for k, r in rr.items()
        }
        out[name] = result
    return out


def main():
    with usage.Scope() as scope:
        result = grade()
    result.update(
        grade=common_e.sha(__file__),
        issue=PIN,
        prior=PRIOR,
        scope=scope.report(),
        usage=usage.process(),
        allow_promotion=False,
    )
    path = ROOT / "rotation_grade.json"
    with path.open("x") as f:
        json.dump(result, f, allow_nan=False, indent=2)
    print(common_e.sha(path), result["scope"], result["usage"])
    for k in ("full", "refit"):
        print(k, result[k]["scores"]["exact"], result[k]["direction"])
    for k, item in result["full"]["contrasts"].items():
        print(k, item["exact"])


if __name__ == "__main__":
    main()
