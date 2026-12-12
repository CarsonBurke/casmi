"""Paired historical transfer of the optimizer-only Structure changes."""

import argparse
import json

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from casmi.eval.replay import require, roster
from casmi.eval.transfer import checked
from scripts.discovery import common_e, system_grade
from scripts.discovery import mass_live_grade as judge
from scripts.discovery import trajectory_live as issue
from scripts.discovery.trajectory_grade import ARMS, DELTA
from scripts.posterior import domains
from scripts.v33.masked_policy import population


def release(pin, fit):
    require(
        common_e.sha(judge.__file__) == "44719fe0b3bb1602cb92eebcdc2f4c9d8642856312c3b1d6cdad1346443dc9e3"
        and common_e.sha(judge.previous.__file__)
        == "6764c3096979664d15e2fdac963dd82e9aa9d6ac5e79dbaa7d8164f0a7cf50aa"
        and issue.AXES == judge.AXES
        and (judge.CONTROL, *issue.ARMS) == ARMS,
        "changed historical treatment",
    )
    signed = json.loads(checked(issue.ISSUE / "receipt.json", pin).read_bytes())
    require(signed["binding"] == issue.binding(fit), "wrong fit, input or scoring policy")
    prior = issue.adapter.ROOT / "issue"
    old = json.loads(checked(prior / "receipt.json", judge.reference.RELEASE).read_bytes())
    require(
        old["binding"] == issue.adapter.binding()
        and old["binding"]["fit"] == signed["binding"]["reference_fit"]
        and old["binding"]["modes"][judge.CONTROL] == "original",
        "wrong Structure reference",
    )
    index = old["binding"]["arms"].index(judge.CONTROL)
    p, s = judge.arrays(prior, old)
    entries = {judge.CONTROL: (p[index].copy(), s[index].copy())}
    del p, s
    entries.update(zip(issue.ARMS, zip(*judge.arrays(issue.ISSUE, signed), strict=True), strict=True))
    scores = {
        k if j == 0 else k + "/" + term: p[j]
        for k, (p, _) in entries.items()
        for j, term in enumerate(issue.AXES)
    }
    return scores, {k: s for k, (_, s) in entries.items()}


def summarize(family, masked, active, rr, cohorts, *, draws=system_grade.DRAWS):
    """Recompute all pairwise differences and interaction in common family draws."""
    _, group = np.unique(family[active], return_inverse=True)
    n = group.max() + 1
    weights = np.random.default_rng(20261211).multinomial(n, np.full(n, 1 / n), size=draws).astype(float)
    result = {}
    for menu, values in rr.items():
        valid = {k: v[active] for k, v in values.items()}
        data = np.column_stack(list(valid.values()))
        report = {}
        sampled = np.zeros((draws + 1, len(values)))
        for label, use, scale in (("members", ~masked[active], 0.85), ("masked", masked[active], 0.15)):
            totals = np.zeros((n, len(values) + 1))
            np.add.at(totals, group[use], np.c_[data[use], np.ones(use.sum())])
            x = np.vstack([totals.sum(axis=0), weights @ totals])
            require((x[:, -1] > 0).all(), "missing bootstrap class")
            parts = x[:, :-1] / x[:, [-1]]
            report[label] = dict(zip(valid, parts[0].tolist(), strict=True))
            sampled += scale * parts
        report["mixed"] = dict(zip(valid, sampled[0].tolist(), strict=True))
        primary = sampled[:, [list(valid).index(k) for k in ARMS]]
        report["effects"] = judge.contrasts({k: primary @ coeff for k, coeff in DELTA.items()})
        ref = valid[judge.CONTROL]
        report["hits"] = {
            k: dict(
                first=int((v == 1).sum()),
                top25=int((v > 0).sum()),
                wins=int((v > ref).sum()),
                losses=int((v < ref).sum()),
            )
            for k, v in valid.items()
        }
        report["retained_cohorts"] = {
            k: dict(
                n=int((active & m).sum()),
                scores={name: float(x[active & m].mean()) for name, x in values.items()},
            )
            for k, m in cohorts.items()
        }
        result[menu] = report
    return result


def run(pin, fit):
    scores, stats = release(pin, fit)
    ids, owner, tab, group, orders = judge.menus(scores)
    keys = tab["mk"].to_numpy()
    origin = judge.source.base.DATA
    panel, masks = roster(origin)
    frame, qids = domains._design(origin, panel, masks)
    family = frame[qids]["family"].to_numpy()
    pop = population(origin).sort("uid")
    require(ids.equals(pop["uid"]), "different owner order")
    truth = pop["truth_key"].to_numpy()
    masked = pop["masked_c3"].to_numpy()
    outside = judge.previous.origin.untouched(pop, family)
    cohorts = judge.previous.nearest(owner, keys, truth)
    rr = {
        menu: {k: system_grade.paid(order, truth) for k, order in outputs.items()}
        for menu, outputs in orders.items()
    }
    alignment, pairs, _ = judge.alignment(owner, tab, truth, scores, stats)
    doc = dict(alignment=alignment, pairs=pairs)
    for tag, active in (("full", np.ones(len(ids), bool)), ("no_known_contact_family", outside)):
        result = summarize(family, masked, active, rr, cohorts)
        result.update(
            n=int(active.sum()),
            families=len(np.unique(family[active])),
            masked=int(masked[active].sum()),
            tail=judge.previous.reference.judge_direction(scores, owner, keys, group, truth, active),
        )
        doc[tag] = result
    judge.verify(doc)
    return doc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", required=True)
    parser.add_argument("--issue", required=True)
    args = parser.parse_args()
    path = issue.ROOT / "live-grade.json"
    require(not path.exists(), "already graded")
    with usage.Scope() as scope, threadpool_limits(limits=1):
        doc = run(args.issue, args.fit)
    doc.update(
        issuer=common_e.sha(__file__),
        release=args.issue,
        fit=args.fit,
        reference=judge.reference.RELEASE,
        prior_grade=judge.partition.PIN,
        draws=system_grade.DRAWS,
        usage=usage.process(),
        scope=scope.report(),
        allow_promotion=False,
    )
    with path.open("x") as f:
        json.dump(doc, f, indent=2, allow_nan=False)
    print(common_e.sha(path), doc["usage"], doc["scope"])
    for tag in ("full", "no_known_contact_family"):
        for menu in ("retained", "expanded"):
            print(tag, menu, {k: doc[tag][menu]["mixed"][k] for k in ARMS})
    print(doc["full"]["retained"]["effects"])


if __name__ == "__main__":
    main()
