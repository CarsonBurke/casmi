"""Historical paired family comparisons with a frozen seven-effect analysis."""

import argparse
import json

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from casmi.eval.replay import require, roster
from casmi.eval.transfer import checked
from scripts.discovery import common_e, system_grade
from scripts.discovery import mass_live_grade as judge
from scripts.discovery import trajectory_live_grade as baseline
from scripts.discovery import trajectory_tied_grade as protocol
from scripts.discovery import trajectory_tied_live as issue
from scripts.posterior import domains
from scripts.v33.masked_policy import population


def release(pin, fit):
    require(
        common_e.sha(baseline.__file__) == "89c624efdd88b9890e2f84eb7c1b41f32ef38cf869a17b47c442a734530d90ad"
        and common_e.sha(protocol.previous.__file__) == protocol.PRIOR
        and common_e.sha(judge.__file__) == "44719fe0b3bb1602cb92eebcdc2f4c9d8642856312c3b1d6cdad1346443dc9e3"
        and common_e.sha(judge.previous.__file__)
        == "d0286d5d94a768ba79a967db793745351feaa56a615d2682247b8abd8a768a79"
        and issue.AXES == judge.AXES
        and (judge.CONTROL, *issue.ARMS) == protocol.ARMS,
        "changed transfer comparison",
    )
    signed = json.loads(checked(issue.ISSUE / "receipt.json", pin).read_bytes())
    require(signed["binding"] == issue.binding(fit), "wrong fit or input")
    prior = issue.adapter.ROOT / "issue"
    old = json.loads(checked(prior / "receipt.json", judge.reference.RELEASE).read_bytes())
    require(
        old["binding"] == issue.adapter.binding()
        and old["binding"]["fit"] == signed["binding"]["reference_fit"]
        and old["binding"]["modes"][judge.CONTROL] == "original",
        "wrong Structure reference",
    )
    idx = old["binding"]["arms"].index(judge.CONTROL)
    p, s = judge.arrays(prior, old)
    entries = {judge.CONTROL: (p[idx].copy(), s[idx].copy())}
    del p, s
    entries.update(zip(issue.ARMS, zip(*judge.arrays(issue.ISSUE, signed), strict=True), strict=True))
    scores = {
        k if j == 0 else k + "/" + term: p[j]
        for k, (p, _) in entries.items()
        for j, term in enumerate(issue.AXES)
    }
    return scores, {k: s for k, (_, s) in entries.items()}


def rename(values, old, new):
    labels = dict(zip(old, new, strict=True))
    out = {}
    for key, value in values.items():
        name, sep, term = key.partition("/")
        out[labels[name] + sep + term] = value
    require(len(out) == len(values), "label collision")
    return out


def summarize(family, masked, active, rr, cohorts, *, draws=system_grade.DRAWS):
    """Bind trial names only outside the fixed statistical procedure."""
    old, new = baseline.ARMS, protocol.ARMS
    values = {k: rename(x, new, old) for k, x in rr.items()}
    report = baseline.summarize(family, masked, active, values, cohorts, draws=draws)
    for menu in report.values():
        menu["effects"] = protocol.factors(menu["effects"])
        for k in ("members", "masked", "mixed", "hits"):
            menu[k] = rename(menu[k], old, new)
        for part in menu["retained_cohorts"].values():
            part["scores"] = rename(part["scores"], old, new)
    return report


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
            print(tag, menu, {k: doc[tag][menu]["mixed"][k] for k in protocol.ARMS})
    print(doc["full"]["retained"]["effects"])


if __name__ == "__main__":
    main()
