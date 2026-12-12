"""Grade sealed novel competition and attribute RR loss to missing, within and cross-formula rivals."""

import json

import numpy as np

from casmi import metric, usage
from casmi.eval.transfer import checked
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import observed_issue_grade as judge
from scripts.discovery import observed_physical_early_grade as control
from scripts.discovery import observed_transfer_grade as score
from scripts.discovery import rel_completion_raw_ceiling as opportunity
from scripts.discovery import rel_completion_raw_k2_rank as issue
from scripts.discovery import unified_grade
from scripts.discovery.frontier_real import require

PIN = "cd60390690ef57c1a3e931f895f5c7bb205f4550c9c341c8930e1b79cde908ad"
GRADE = dict(
    history="1fe7677796a80ddcfdc38e7b3941d234760a968383c79671f4066cccfb5cf671",
    prospective="28b4a1ca26be0b7b47a154397e570475d2bd5fa34ec798ef453874a8fb3be46e",
)
PARTS = ("no_formula", "no_structure", "within", "cross", "alias_formula", "cross_winner", "within_winner")


def decompose(logits, truth, group, known):
    """Attribute admitted keys to their physical formula, including alternate valid charge states."""
    require(
        logits.shape == truth.shape == group.shape
        and len(logits) == len(known)
        and not np.isnan(logits).any()
        and not np.isposinf(logits).any(),
        "invalid assignment",
    )
    live = np.isfinite(logits)
    right = truth & live
    hit = right.any(1)
    require((right.sum(1) <= 1).all() and (group[live] >= 0).all(), "ambiguous paid key")
    i = np.arange(len(hit))
    slot = right.argmax(1)
    retained = np.where(hit, group[i, slot], known)
    same = group == retained[:, None]
    covered = (live & same).any(1)
    price = logits[i, slot, None]
    above, tie = metric.place(logits, price)

    def credit(scope):
        rivals = scope & live & ~right
        higher = np.where(hit, (rivals & above).sum(1), metric.MAX_RANK)
        equal = np.where(hit, (rivals & tie).sum(1), 0)
        return unified_grade.credit(np.column_stack([higher, equal]))

    y = credit(True)
    within = credit(same)
    top = same[i, np.argmax(logits, axis=1)]
    failed = hit & (y[:, 1] < 1)
    loss = np.column_stack(
        [
            ~covered,
            covered & ~hit,
            hit - within[:, 0],
            within[:, 0] - y[:, 0],
            hit & (retained != known),
            failed & ~top,
            failed & top,
        ]
    )
    require(np.allclose(loss[:, :4].sum(1) + y[:, 0], 1) and np.min(loss) > -1e-10, "nonadditive losses")
    return y, loss


def labels_for(role, ref):
    m, control_db, owners = ref
    bank, layout, z, menus = control.rank.open_all(role, *judge.closure()[role])
    require(grammar.sha(bank.ids) == owners, "changed product owners")
    del z
    labels = judge.labels(bank, layout, menus)
    del bank, layout, menus
    trial = issue.price.observed_event.trial("path_reader_issue")
    old = json.loads(checked(trial.root / (role + "_grade.json"), GRADE[role]).read_bytes())
    require(
        old["owners"] == owners
        and old["family"] == control.data.sha(labels.family)
        and old["truth"] == control.data.sha(labels.truth_key),
        "changed catalogue grade",
    )
    return labels, old, score.target_slots(m, labels)


def subsets(role, labels, target, correct):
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
            np=masks["c3"] & ~masks["e180"],
            enveda=masks["c3"] & masks["e180"],
            clear_indexed=labels.visible & masks["outside"],
        )
    else:
        masks.update(
            natural_enveda=~labels.indexed & masks["enveda-180"],
            clear_indexed=labels.indexed & masks["train_and_v13_clear"],
        )
    return masks


def summarize(role, labels, masks, correct, credits, losses, controls, writers):
    pairs = [(a, b) for a, b in controls.items() if a != b]
    scores = {k: dict(rr=x[:, 0]) for k, x in credits.items()}
    points, conf = control.compare(role, labels.family, masks, scores, pairs)
    strict = masks["outside"] if role == "history" else masks["train_and_v13_clear"]
    subset = {k: x[strict] for k, x in masks.items()}
    small = {k: dict(rr=x[strict, 0]) for k, x in credits.items()}
    qualified, secondary = control.compare(role, labels.family[strict], subset, small, pairs)
    detail = {}
    for k, v in masks.items():
        if not v.any():
            continue
        table = {}
        for arm, y in credits.items():
            y = y[v]
            base = credits[controls[arm]][v]
            d = y[:, 0] - base[:, 0]
            table[arm] = dict(
                totals=y.sum(0).tolist(),
                delta=float(d.mean()),
                wins=int((d > 0).sum()),
                losses=int((d < 0).sum()),
                gross=float(np.maximum(0, d).sum()),
                loss=float(np.maximum(0, -d).sum()),
                rescued=int(((base[:, 1] == 0) & (y[:, 1] == 1)).sum()),
                spoiled=int(((base[:, 1] == 1) & (y[:, 1] == 0)).sum()),
                writer_only=writers[arm][v].sum(0).tolist() if arm in writers else None,
                decomposition=dict(zip(PARTS, losses[arm][v].sum(0).tolist(), strict=True)),
            )
        detail[k] = dict(n=int(v.sum()), admitted=int(correct[v].any(1).sum()), table=table)
    return dict(points=points, confidence=conf, strict=qualified, strict_confidence=secondary, detail=detail)


def evaluate(role, rows, ref, original):
    m, catalogue, _ = ref
    labels, old, target = labels_for(role, ref)
    require(
        np.array_equal(rows["sid"], m.sid)
        and np.array_equal(rows["db"], np.where(m.valid[None], catalogue, -np.inf)),
        "different physical support",
    )
    slots = rows["slots"]
    correct = np.isin(slots, original["hits"]) & (slots >= 0)
    masks = subsets(role, labels, target, correct)
    indexed = np.arange(m.sid.shape[1]) == target[:, None]
    full = np.column_stack([indexed, correct])
    groups = np.column_stack([m.groups, rows["group"]])
    credits, losses, controls, writers = {}, {}, {}, {}
    for a, label in enumerate(issue.price.ARMS):
        db = rows["db"][a]
        credits[label], losses[label] = decompose(db, indexed, m.groups, labels.known)
        controls[label] = label
        for j, arm in enumerate(issue.ARMS):
            if arm.split(".")[0] != label:
                continue
            novel = rows["logits"][j]
            values = np.column_stack([db, novel])
            credits[arm], losses[arm] = decompose(values, full, groups, labels.known)
            controls[arm] = label
            writers[arm] = decompose(novel, correct, rows["group"], labels.known)[0]
    report = summarize(role, labels, masks, correct, credits, losses, controls, writers)
    for label in issue.price.ARMS:
        require(
            abs(report["points"][label] - old["prices"]["products." + label]) < 1e-12,
            "catalogue control changed",
        )
    print(role, report["points"], flush=True)
    return report, dict(
        target=target,
        correct=correct,
        results=np.stack(list(credits.values()), 1),
        known=labels.known,
        losses=np.stack(list(losses.values()), 1),
        family=labels.family,
        **{"cell_" + k: v for k, v in masks.items()},
    )


def run():
    rows = issue.load(PIN)
    controls = issue.references()
    original = opportunity.read()
    results, saved = {}, {}
    for role in issue.price.ROLES:
        selected = {k.removeprefix(role + "_"): v for k, v in rows.items() if k.startswith(role + "_")}
        results[role], values = evaluate(role, selected, controls[role], original)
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
