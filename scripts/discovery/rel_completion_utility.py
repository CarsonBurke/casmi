"""Historical-only closed retrospective diagnostic of the value of a source shift.

No models, per-receiver scores or parameters are exported. Nothing in this
module is a production score or an independently fresh evaluation.
"""

import numpy as np
from scipy.special import logsumexp

from casmi import usage
from casmi.eval.transfer import checked
from casmi.inverse import completion_utility as crossing
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import join_proposals as source
from scripts.discovery import rel_completion_omission_issue as tested
from scripts.discovery import rel_completion_raw_shift_witness as retrospective
from scripts.discovery.frontier_real import require

ROOT = tested.bank.ROOT / "utility"
base = retrospective.grade.baseline


def history(path, pin):
    doc = source.read_receipt(path / "grade.json", pin)
    with np.load(checked(path / "grade.npz", doc["sha"]), allow_pickle=False) as f:
        return {k.removeprefix("history_"): f[k] for k in f.files if k.startswith("history_")}


def inputs():
    root = tested.bank.ROOT / "source"
    doc = source.read_receipt(root / "receipt.json", tested.INPUT)
    require(doc["binding"] == tested.bank.binding(), "changed omission bank")
    control = doc["reports"]["history"]
    with np.load(checked(root / "history.npz", control["sha"]), allow_pickle=False) as f:
        rows = dict(f)
    tested.examples(rows, control["owners"], "history")
    facts = history(tested.bank.order.base.ROOT, tested.CUSTODY)
    novel = history(retrospective.ROOT, retrospective.GRADE)
    require(
        len(facts["family"]) == len(rows["db"]) == 845 and grammar.sha(novel["owners"]) == control["owners"],
        "changed historical custody",
    )
    return rows, facts, novel


def summaries(d):
    db, h = d["db"], d["issued"]
    require(np.isfinite(db).any(1).all() and np.isfinite(h).any(1).all(), "empty historical source")
    winner = d["negative"][np.arange(len(h)), h.argmax(1)]
    stats = []
    for scores in (db, h):
        maximum = scores.max(1)
        row = scores - logsumexp(scores, axis=1, keepdims=True)
        p = np.exp(row)
        entropy = -(np.where(np.isfinite(row), row, 0) * p).sum(1)
        stats.extend((row.max(1), entropy, maximum - np.partition(scores, -2, axis=1)[:, -2]))
    common = np.column_stack([*stats, h.max(1) - db.max(1)])
    core = np.column_stack([common, winner[:, : len(tested.CORE)]])
    all_fields = np.column_stack([common, winner])
    return core, all_fields


def details(credit, masks):
    baseline = credit["contact"]
    result = {}
    for key, mask in masks.items():
        if not mask.any():
            continue
        stats = {}
        for label, x in credit.items():
            y = x[mask]
            ref = baseline[mask]
            gain = y - ref
            stats[label] = dict(
                mean=y.mean(0).tolist(),
                total=y.sum(0).tolist(),
                wins=int((gain[:, 0] > 0).sum()),
                losses=int((gain[:, 0] < 0).sum()),
                new_firsts=int((gain[:, 1] > 0).sum()),
                lost_firsts=int((gain[:, 1] < 0).sum()),
            )
        result[key] = dict(n=int(mask.sum()), arms=stats)
    return result


def run():
    d, facts, obs = inputs()
    db, h = d["db"], d["issued"]
    family = facts["family"]
    masks = {k.removeprefix("cell_"): v for k, v in facts.items() if k.startswith("cell_")}
    masks.update(retained=obs["distinct"].any(1))
    c3 = masks["c3"]
    known = facts["known"]
    gt = np.arange(db.shape[1]) == facts["target"][:, None]
    correct = obs["correct"]
    truth = np.column_stack([gt, correct])
    groups = np.column_stack([d["groups"], d["novel_groups"]])
    events = crossing.events(db, h, gt, correct)
    core, all_fields = summaries(d)
    configs = dict(
        intercept=(core[:, :0], 0.15, "rr"),
        rr=(core, 0.15, "rr"),
        aligned=(all_fields, 0.15, "rr"),
        first=(core, 0.15, "first"),
        train=(core, tested.P[1], "rr"),
    )

    def grade(logits):
        return base.decompose(np.column_stack([db, logits]), truth, groups, known)[0]

    credit = dict(contact=grade(h))
    require(
        np.array_equal(credit["contact"], obs["results"][:, 1 + retrospective.order.ARMS.index("contact")]),
        "changed H grade",
    )
    for name, (x, prior, utility) in configs.items():
        shifts = np.zeros(len(h))
        assigned = np.zeros(len(h), bool)
        for fold in range(tested.FOLDS):
            held = family % tested.FOLDS == fold
            fit = tested.ratio.permitted(family, d["groups"], family[held], d["groups"][held])
            require(not (fit & held).any() and fit.sum() >= 500, "held examples reused")
            shifts[held] = crossing.evaluate(x, events, fit, held, c3, prior, utility)
            assigned[held] = True
        require(assigned.all() and np.isfinite(shifts).all(), "incomplete diagnostic")
        credit[name] = grade(h + shifts[:, None])
    oracle_db = base.decompose(db, gt, d["groups"], known)[0]
    oracle_h = base.decompose(h, correct, d["novel_groups"], known)[0]
    credit["oracle"] = np.maximum(oracle_db, oracle_h)
    pairs = [(arm, "contact") for arm in configs]

    def score(keep):
        return base.control.compare(
            "history",
            family[keep],
            {k: v[keep] for k, v in masks.items()},
            {k: dict(rr=y[keep, 0]) for k, y in credit.items()},
            pairs,
        )

    values, intervals = score(masks["all"])
    strict, strict_intervals = score(masks["outside"])
    by_cell = details(
        credit,
        {
            k: masks[k]
            for k in ("c3", "np", "enveda", "visible", "outside", "heavy550_notwin", "v13_C1C2", "retained")
        },
    )
    print(values, strict, intervals["rr - contact"], flush=True)
    return dict(
        source=tested.INPUT,
        role="history",
        exposed=True,
        allow_promotion=False,
        labels=retrospective.GRADE,
        code=grammar.digest(__file__),
        loss=grammar.digest(crossing.__file__),
        terms=len(events),
        positive=int(events["h"].sum()),
        values=values,
        intervals=intervals,
        strict=strict,
        strict_intervals=strict_intervals,
        cells=by_cell,
    )


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    with usage.Scope() as scope:
        doc = run()
    doc.update(usage=usage.process(), scope=scope.report())
    print(doc["usage"], doc["scope"])
    grammar.stamp(ROOT / "historical.json", doc)
