"""Score the locked joint scalar reader and attribute generated positions by source."""

from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import analog_memory_presence_grade as prev
from scripts.discovery import analog_memory_scalar_issue as issue
from scripts.discovery import inverse_writer as io
from scripts.discovery.frontier_real import require
from scripts.discovery.rotation_grade_issue import read_receipt

PIN = "5c1911ac144c5b2385b0efbe88edb5ae93209d88a0c93f5e9866ff12361e4678"
MATCH = dict(
    history="c49aee7184b4815d8867f06c87d3e609ed6135ed437e3ca3d72500608e245363",
    prospective="042b3df856c79a0840557faa31a223a2ac46cb1f6da7bd4393d8b772a647d64d",
)
ROOT = issue.ROOT
ARMS = issue.ARMS
PAIRS = (
    ("external", "db"),
    ("external", "c"),
    ("external", "paths"),
    ("external", "early"),
    ("early", "db"),
    ("early", "c"),
    ("cw", "c"),
    ("paths", "raw"),
    ("paths", "free"),
    ("missing", "c"),
    ("external", "missing"),
    ("c", "db"),
    ("raw", "db"),
    *((f"{k}{n}", k) for n in (32, 64) for k in ("c", "raw", "paths", "external", "early")),
    *((f"early{n}", "db") for n in (32, 64)),
    *((f"early{n}", "external") for n in (32, 64)),
)


def binding():
    return dict(
        lock=PIN,
        contract=issue.binding(),
        matched=MATCH,
        label=prev.GRADE,
        source=prev.binding(),
        arms=list(ARMS),
        pairs=[list(p) for p in PAIRS],
        grader=io.digest(__file__),
        promotion=False,
    )


def summarize(role, y, groups, target, rows, pairs):
    masks = prev.judge.split(y, "mask_")
    clear = masks["outside" if role == "history" else "train_and_v13_clear"]
    outcomes = {}
    for name, z in rows:
        points, loss = prev.base.decompose(z, target, groups, y["known"])
        first = np.where(np.isfinite(z).any(1), z.argmax(1), -1)
        offers = np.column_stack(((np.isfinite(z) & target).any(1), np.isfinite(z[:, 128:]).sum(1)))
        outcomes[name] = (points, loss, first, offers)
    names = tuple(outcomes)
    credits, losses, top, offers = (np.stack(a) for a in zip(*outcomes.values(), strict=True))
    scores = {name: dict(rr=outcomes[name][0][:, 0]) for name in names}
    points, conf = prev.base.control.compare(role, y["family"], masks, scores, pairs)
    eligible, band = prev.base.control.compare(
        role,
        y["family"][clear],
        {k: v[clear] for k, v in masks.items()},
        {k: dict(rr=v["rr"][clear]) for k, v in scores.items()},
        pairs,
    )
    detail = {}
    for cell, mask in masks.items():
        if not mask.any():
            continue
        q = credits[:, mask]
        db = q[names.index("db")]
        win = top[:, mask] // 128
        detail[cell] = dict(
            n=int(mask.sum()),
            totals=q.sum(1).tolist(),
            decomposition=losses[:, mask].sum(1).tolist(),
            offers=offers[:, mask].sum(1).tolist(),
            won=((q[:, :, 1] == 1) & (db[:, 1] == 0)).sum(1).tolist(),
            lost=((q[:, :, 1] == 0) & (db[:, 1] == 1)).sum(1).tolist(),
            first_by_source=np.stack(
                [((win == i) & (q[:, :, 1] == 1)).sum(1) for i in range(4)], axis=1
            ).tolist(),
        )
    return (
        dict(
            arms=list(names),
            points=points,
            confidence=conf,
            clear=eligible,
            clear_confidence=band,
            detail=detail,
        ),
        dict(credits=credits, loss=losses, top=top, offers=offers),
    )


def run():
    t = perf_counter()
    scores, arrays = {}, {}
    for role, x, locked in issue.load(PIN):
        y, _ = prev.openings(role, x)
        d = read_receipt(issue.issued.ROOT / (role + "_grade.json"), MATCH[role])
        require(
            d["reference"] == prev.MATCH[role]
            and d["owner"] == io.sha(x.owners)
            and d["grade_pin"] == issue.PRICES,
            "wrong comparison",
        )
        target = np.column_stack((np.arange(128) == y["target"][:, None], y["physical"]))
        summary, values = summarize(role, y, x.group, target, issue.read(locked), PAIRS)
        require(
            tuple(summary["arms"]) == ARMS
            and abs(summary["points"]["db"] - d["prices"]["products.scalar"]) < 1e-12,
            "different DB",
        )
        scores[role] = summary
        arrays.update({role + "_" + k: v for k, v in values.items()})
        print(role, {k: round(v, 6) for k, v in summary["points"].items()}, flush=True)
    path = ROOT / "scalar_grade.npz"
    with path.open("xb") as f:
        np.savez(f, **arrays)
    return dict(binding=binding(), scores=scores, sha=io.digest(path), elapsed=perf_counter() - t)


def load(pin):
    d = prev.read_report(ROOT / "scalar_grade.json", pin)
    require(d["binding"] == binding(), "changed scalar protocol")
    with np.load(checked(ROOT / "scalar_grade.npz", d["sha"]), allow_pickle=False) as f:
        return d, dict(f)


if __name__ == "__main__":
    with usage.Scope() as scope, threadpool_limits(limits=1):
        doc = run()
    doc.update(scope=scope.report(), process=usage.process())
    print(doc["elapsed"], doc["process"])
    io.stamp(ROOT / "scalar_grade.json", doc)
