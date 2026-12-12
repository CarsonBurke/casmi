"""Grade sealed de novo physical competition, preserving the authenticated catalogue comparison."""

import json

import numpy as np

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import observed_issue_grade as judge
from scripts.discovery import observed_physical_early_grade as control
from scripts.discovery import observed_transfer_grade as score
from scripts.discovery import rel_completion_raw_ceiling as opportunity
from scripts.discovery import rel_completion_raw_hazard_rank as issue
from scripts.discovery import unified_grade as metric
from scripts.discovery.frontier_real import require

PIN = "527ee1c5858dcc2ed2989229547db26d7819ebdc37e9747740c60aa11dfd95dd"
GRADE = dict(
    history="e8228676e9e6daec4c68417982820a5905de0d5920a0351463ea9481de0b83cf",
    prospective="1cd34f5e35157c805ea63ff242328509dfa2016d5b7a2d7c067582264927f737",
)


def decisions(db, target, logits, hit):
    """Ignore unavailable prices, including unadmitted aliases of a correct database key."""
    n, m = db.shape
    require(len(target) == n and hit.shape == logits.shape and len(hit) == n, "unaligned hit slots")
    counts = np.zeros((n, 2), np.int64)
    for i in range(n):
        truth = np.r_[np.arange(m) == target[i], hit[i]]
        full = np.r_[db[i], logits[i]]
        keep = np.isfinite(full)
        require(truth[keep].sum() <= 1, "aliased answer survived")
        counts[i] = metric.rank(full[keep], truth[keep])
    return metric.credit(counts)


def evaluate(role, rows, ref, original):
    m, control_db, owner = ref
    bank, layout, z, menus = control.rank.open_all(role, *judge.closure()[role])
    require(grammar.sha(bank.ids) == owner and np.array_equal(rows["sid"], m.sid), "changed products")
    del z
    labels = judge.labels(bank, layout, menus)
    del bank, layout, menus
    trial = issue.price.observed_event.trial("ion_hazard_issue")
    old = json.loads(checked(trial.root / (role + "_grade.json"), GRADE[role]).read_bytes())
    require(
        old["owners"] == owner
        and old["family"] == control.data.sha(labels.family)
        and old["truth"] == control.data.sha(labels.truth_key)
        and np.array_equal(rows["db"], np.where(m.valid[None], control_db, -np.inf)),
        "changed product control",
    )
    target = score.target_slots(m, labels)
    slots = rows["slots"]
    correct = np.isin(slots, original["hits"]) & (slots >= 0)
    masks = dict(labels.cells)
    masks.update(
        visible=labels.visible,
        unindexed=~labels.indexed,
        indexed_kept=target < 128,
        blocked=~labels.visible,
        proposed=correct.any(1),
        kept_absent=~labels.visible & correct.any(1),
    )
    if role == "history":
        masks.update(
            np=labels.cells["c3"] & ~labels.cells["e180"],
            enveda=labels.cells["c3"] & labels.cells["e180"],
            clear_indexed=labels.visible & labels.cells["outside"],
        )
    else:
        masks.update(
            natural_enveda=~labels.indexed & labels.cells["enveda-180"],
            clear_indexed=labels.indexed & labels.cells["train_and_v13_clear"],
        )
    credits = {}
    controls = {}
    writer_only = {}
    pairs = []
    for i, label in enumerate(issue.price.ARMS):
        old_values = score.outcome(m, target, control_db[i])
        baseline = np.column_stack([old_values[k] for k in ("rr", "first", "paid")])
        credits[label] = baseline
        controls[label] = label
        for k, arm in enumerate(issue.ARMS):
            if arm.split(".")[0] != label:
                continue
            raw = rows["logits"][k]
            credits[arm] = decisions(rows["db"][i], target, raw, correct)
            writer_only[arm] = decisions(np.empty((len(target), 0)), np.full_like(target, -1), raw, correct)
            controls[arm] = label
            pairs.append((arm, label))
    compare = {k: dict(rr=x[:, 0]) for k, x in credits.items()}
    points, conf = control.compare(role, labels.family, masks, compare, pairs)
    for label in issue.price.ARMS:
        require(
            abs(points[label] - old["prices"]["products." + label]) < 1e-12, "incorrect 128-slot baseline"
        )
    details = {}
    for k, v in masks.items():
        if not v.any():
            continue
        table = {}
        for arm, val in credits.items():
            y = val[v]
            baseline = credits[controls[arm]][v]
            d = y[:, 0] - baseline[:, 0]
            table[arm] = dict(
                mean=y.mean(0).tolist(),
                totals=y.sum(0).tolist(),
                delta=float(d.mean()),
                wins=int((d > 0).sum()),
                losses=int((d < 0).sum()),
                gross=float(np.maximum(0, d).sum()),
                loss=float(np.maximum(0, -d).sum()),
                rescued=int(((baseline[:, 1] == 0) & (y[:, 1] == 1)).sum()),
                spoiled=int(((baseline[:, 1] == 1) & (y[:, 1] == 0)).sum()),
                writer_only=writer_only[arm][v].sum(0).tolist() if arm in writer_only else None,
            )
        details[k] = dict(n=int(v.sum()), admitted=int(correct[v].any(1).sum()), table=table)
    strict = masks["outside"] if role == "history" else masks["train_and_v13_clear"]
    subset = {k: x[strict] for k, x in masks.items()}
    small = {k: dict(rr=x[strict, 0]) for k, x in credits.items()}
    qualified, secondary = control.compare(role, labels.family[strict], subset, small, pairs)
    print(role, points, flush=True)
    return dict(
        points=points, confidence=conf, strict=qualified, strict_confidence=secondary, detail=details
    ), dict(
        target=target,
        correct=correct,
        results=np.stack(list(credits.values()), 1),
        family=labels.family,
        **{"cell_" + k: v for k, v in masks.items()},
    )


def run():
    rows = issue.load(PIN)
    ref = issue.price.controls()
    original = opportunity.read()
    results = {}
    saved = {}
    for role in issue.supply.ROLES:
        selected = {k.removeprefix(role + "_"): v for k, v in rows.items() if k.startswith(role + "_")}
        results[role], values = evaluate(role, selected, ref[role], original)
        saved.update({role + "_" + k: x for k, x in values.items()})
    path = issue.ROOT / "grade.npz"
    with path.open("xb") as f:
        np.savez(f, **saved)
    return dict(
        pin=PIN,
        reader=grammar.digest(__file__),
        sha=grammar.digest(path),
        results=results,
        prior_grade=opportunity.GRADE,
        reference=GRADE,
        allow_promotion=False,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        doc = run()
    doc.update(scope=scope.report(), usage=usage.process())
    print(doc["scope"], doc["usage"])
    grammar.stamp(issue.ROOT / "grade.json", doc)
