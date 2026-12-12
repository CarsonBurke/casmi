"""Control-by-control held and production-prefix decision assay for cyclic detectors."""

import sys
from types import SimpleNamespace

import numpy as np
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits

from casmi import metric, usage
from scripts.discovery import atom_challenge_grade as grade
from scripts.discovery import atom_dynamic_grade as dynamic
from scripts.discovery import atom_transport_assay as stats
from scripts.discovery import detector_issue as issue
from scripts.discovery.refit_model_data import digest, require, sha
from scripts.discovery.rotation_grade_issue import read_receipt


def rankings(tape, y, valid):
    score = np.where(valid, tape.astype(float), -np.inf)
    z = score[:, np.arange(len(y)), y, None]
    require(np.isfinite(z).all(), "unavailable truth")
    ahead, ties = metric.place(score, z)
    count = ahead.sum(-1)
    tie = ties.sum(-1)
    first = (count == 0) / tie
    rr = metric.expected_rr(count, tie - 1)
    stable = 1 / (1 + ((score > z) | ((score == z) & (np.arange(score.shape[2]) < y[:, None]))).sum(-1))
    return dict(rr=rr, first=first, stable=stable, nll=logsumexp(score, -1) - z[..., 0])


def summarize(tape, y, valid, family, cohorts, names):
    keep = y >= 0
    results = rankings(tape[:, keep], y[keep], valid[keep])
    out = {}
    for label, subset in cohorts.items():
        mask = subset[keep]
        n = int(mask.sum())
        if n == 0:
            continue
        f = family[keep][mask]
        x = {k: v[:, mask] for k, v in results.items()}
        out[label] = dict(
            n=n,
            owners=int(subset.sum()),
            mean={k: v.mean(1).tolist() for k, v in x.items()},
            vs_donor={
                name: stats.estimates(v - x["rr"][-1], f) for name, v in zip(names, x["rr"], strict=True)
            },
        )
    return out


def held(tape, names):
    menu, labels = issue.base.menus.fit()
    ids = np.flatnonzero(labels.validation)
    pos = issue.rivals.positions(menu, labels)[labels.validation[labels.train | labels.validation]]
    record = issue.prior.inputs()["held"]
    hit = pos == ((ids * 128 + labels.target[ids])[:, None])
    y = hit.argmax(1)
    score = menu.price[ids]
    actual = score[np.arange(len(ids)), labels.target[ids], None]
    better = (score > actual) | ((score == actual) & (np.arange(128) < labels.target[ids, None]))
    count = (better & menu.valid[ids]).sum(1)
    forced = count >= 15
    require(
        len(ids) == 4008
        and forced.sum() == 477
        and (pos >= 0).all()
        and (hit.sum(1) == 1).all()
        and np.array_equal(np.minimum(count, 14), y)
        and sha(pos) == record["pos"]
        and sha(ids) == record["owner"],
        "changed held roster",
    )
    return summarize(
        tape,
        y,
        pos >= 0,
        labels.family[ids],
        dict(all=np.ones(len(y), bool), natural=~forced, forced=forced),
        names,
    )


def read(pin):
    doc = read_receipt(issue.ROOT / "issue.json", pin)
    proof = doc["binding"]
    require(
        not doc["allow_evaluation"]
        and not doc["allow_promotion"]
        and proof == issue.binding(proof["spec"]["fit"]),
        "untrusted scores",
    )
    arrays = vars(issue.io.load(issue.ROOT / "prices.npz", doc["sha256"]))
    require(
        set(doc["panels"]) == set(issue.source.PANELS) and set(arrays) == set(doc["panels"]) | {"held"},
        "incomplete panels",
    )
    for v in arrays.values():
        require(np.isfinite(v).all() and v.shape[0] == len(issue.NAMES), "bad scores")
        for a, b in ((v[2], (v[4] + v[5]) * 0.5), (v[8], v[2] - v[6]), (v[9], v[2] - v[1])):
            require(np.max(abs(a - b)) < 2e-5, "inconsistent detector contrasts")
    return doc, arrays


def evaluate(doc, arrays, names, model):
    internal = held(arrays["held"], names)
    require(abs(internal["all"]["mean"]["stable"][-1] - 0.84986) < 0.00001, "changed raw grade")
    print("held", internal["all"], flush=True)
    reports = {}
    menus = issue.source.axes()
    for role in issue.source.PANELS:
        tape = arrays[role]
        if role in menus:
            menu = menus[role]
            pos, _ = issue.source.layout.data.axes(menu)
            ref = grade.contest.products(role, menu, pos)
            if role == "w1":
                ref[3]["O4_no_N"] = dynamic.oxygen_group(menu.owners)
        else:
            native = issue.source.literal.incumbent(role)
            pos = native.positions
            ref = grade.contest.native(role, native)
        target, before, family, cells, anchor, _ = ref
        require(doc["panels"][role] == issue.source.panel_identity(pos, anchor), "changed panel")
        current = grade.measure(model, role, tape, pos, *ref)
        cohorts = dict(all=np.ones(len(target), bool))
        if role == "prospective":
            e = cells["enveda-180"]
            require(e.sum() == 700, "changed E180")
            cohorts["enveda-180"] = e
        current["raw"] = summarize(tape, target, pos >= 0, family, cohorts, names)
        reports[role] = current
        print(role, current["ci"]["joint - base"], current["ci"]["joint - donor"], flush=True)
    return internal, reports


def main(pin):
    modules = (
        __file__,
        grade.__file__,
        grade.contest.__file__,
        dynamic.__file__,
        stats.__file__,
        grade.contest.common.__file__,
        grade.contest.local.__file__,
    )
    code = list(map(digest, modules))
    model = SimpleNamespace(NAME=issue.recipe.NAME, CHALLENGE_CONTROLS=issue.NAMES[7:])
    names = issue.NAMES
    with usage.Scope() as scope, threadpool_limits(limits=1):
        doc, arrays = read(pin)
        internal, reports = evaluate(doc, arrays, names, model)
        require(
            code == list(map(digest, modules))
            and doc["binding"] == issue.binding(doc["binding"]["spec"]["fit"]),
            "grade drift",
        )
    issue.io.publish(
        issue.ROOT / "grade.json",
        scope,
        pin=pin,
        code=code,
        semantics=dict(zip(issue.source.names(model), names, strict=True)),
        internal=internal,
        reports=reports,
        allow_evaluation=False,
        allow_promotion=False,
    )


if __name__ == "__main__":
    main(sys.argv[1])
