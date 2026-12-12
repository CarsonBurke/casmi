"""Audit signed 40469 predictions against identical tie rules and within-formula supports."""

import json
from types import SimpleNamespace

import numpy as np

from casmi import usage
from scripts.discovery import enveda_anchor, fit_routes_target, observed_transfer_grade, route_training
from scripts.discovery import observed_innovation_grade as held
from scripts.discovery import reader_fit_gap as issue
from scripts.discovery.refit_model_data import digest, require, sha

FIT_PIN = "66528538df9249b5e820729ab915daceffba9600819b59585e2a62ce1c10336a"
HELD_PIN = "77d3531cc7a1d6cbdaecb7842d09243997ea63e0d42c8e7deaaed1fe09eb8296"


def load_fit():
    root = issue.ROOT
    path = root / "receipt.json"
    require(digest(path) == FIT_PIN, "invalid receipt")
    doc = json.loads(path.read_bytes())
    require(
        doc["fit"] == issue.FIT
        and doc["program"] == digest(issue.__file__)
        and digest(root / "scores.npz") == doc["tape"],
        "changed replay",
    )
    with np.load(root / "scores.npz", allow_pickle=False) as archive:
        scores = archive["scalar"]
    require(sha(scores) == doc["scalar"], "bad scores")
    m = route_training.extras(doc["policy"]["menu"], ("sid", "groups"))
    return SimpleNamespace(**m), scores, doc


def compare(m, scores, target, select):
    row = np.arange(len(target))
    reached = target < m.sid.shape[1]
    slot = np.minimum(target, m.sid.shape[1] - 1)
    same = (m.sid >= 0) & (m.groups == m.groups[row, slot, None])
    k = same.sum(1)
    menu = SimpleNamespace(sid=np.where(same, m.sid, -1), groups=m.groups)
    stats = observed_transfer_grade.outcome(menu, target, np.where(same, scores, 0))
    loss = np.logaddexp.reduce(np.where(same, scores, -np.inf), axis=1, dtype=np.float64) - scores[row, slot]

    def summarize(mask):
        used = select & reached & mask
        if not used.any():
            return dict(n=0)
        return dict(
            n=int(used.sum()),
            rr=float(stats["rr"][used].mean()),
            first=float(stats["first"][used].mean()),
            nll=float(loss[used].mean()),
        )

    out = dict(
        n=int(select.sum()),
        zero_missing=float(stats["rr"][select].mean()),
        retained=summarize(reached),
        multiple=summarize(k > 1),
        single=summarize(k == 1),
        small=summarize((k > 1) & (k <= 16)),
        mid=summarize((k > 16) & (k <= 64)),
        large=summarize(k > 64),
    )
    return out


def run():
    menu, z, doc = load_fit()
    labels = fit_routes_target.load(doc["policy"]["target"])
    require(labels.menu == doc["policy"]["menu"], "off-menu labels")
    result = {"fit": compare(menu, z, labels.target, np.ones(len(z), bool))}
    del menu, z, labels
    views, proof = held.issued.load(HELD_PIN)
    require(proof["fit"] == issue.FIT, "wrong model")
    for role in ("prospective", "history"):
        menus, scores, owners = views[role]
        m, z = menus["products"], scores["products"]["scalar"]
        if role == "prospective":
            labels, cells, _ = enveda_anchor.authorized(owners, len(z))
            y = labels["target"]
            anchor, _, _ = enveda_anchor.offers()
            require(
                np.array_equal(anchor.sid, m.sid) and np.array_equal(anchor.groups, m.groups),
                "different product order",
            )
            result["e180"] = compare(m, z, y, cells["all"])
        else:
            _, labels, _, _ = held.orders(role, views[role])
            y = held.matched.ladder.target_slots(m, labels)
        result[role] = compare(m, z, y, np.ones(len(y), bool))
    return result


if __name__ == "__main__":
    with usage.Scope() as scope:
        report = run()
    report.update(fit_pin=FIT_PIN, held_pin=HELD_PIN, scope=scope.report(), process=usage.process())
    with (issue.ROOT / "grade.json").open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(report)
