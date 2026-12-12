"""Matched deployment-width roster grades with independent family intervals."""

from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import analog_memory_presence_grade as prev
from scripts.discovery import analog_memory_writer_issue as issue
from scripts.discovery import inverse_writer as io
from scripts.discovery.frontier_real import require

PIN = "1270e5b6a605f6065c86c4f4254ac4fcfc0462832cfb06002444be16c9fef034"
GRADE = "25ee553a8cb9aa1500a41dbcf8576e1f379289be455b91c9f521fdc12801ef2d"
ROOT = issue.ROOT
ARMS = issue.ARMS
PAIRS = (
    ("paths", "db"),
    ("paths", "c"),
    ("paths", "raw"),
    ("paths", "chw"),
    ("paths", "free"),
    ("c", "db"),
    ("w", "db"),
    ("cw", "c"),
    ("raw", "db"),
    ("raw", "c"),
    ("raw", "chw"),
    ("raw", "cw"),
    ("missing", "c"),
    ("external", "paths"),
    ("free", "raw"),
    *((f"{k}{n}", k) for k in ("raw", "paths") for n in issue.PREFIX[:-1]),
    *((cost + "_" + k, k) for cost in issue.CHARGE for k in issue.PRICED),
    *((cost + "_" + k, cost + "_db") for cost in issue.CHARGE for k in ("paths", "raw")),
)


def binding():
    return dict(
        scores=PIN,
        prior=GRADE,
        history=prev.binding(),
        recipe=issue.binding(),
        order=list(ARMS),
        comparisons=[list(p) for p in PAIRS],
        issuer=io.digest(__file__),
        promotion=False,
    )


def run(role, x, locked, original):
    start = perf_counter()
    y, _ = prev.openings(role, x)
    target = np.column_stack((np.arange(128) == y["target"][:, None], y["physical"]))
    masks = prev.judge.split(y, "mask_")
    stats = {}
    active = {}
    top = {}
    restored = {"db": "db", "c": "c", "w": "w", "cw": "cw", "chw": "raw"}
    for name, z in issue.read(x, locked):
        valid = np.isfinite(z)
        q, b = prev.base.decompose(z, target, x.group, y["known"])
        stats[name] = q, b
        active[name] = np.column_stack([(valid & target).any(1), valid[:, 128:].sum(1)])
        top[name] = np.where(valid.any(1), z.argmax(1), -1)
        if name in restored:
            key = prev.POLICIES.index(restored[name])
            require(np.array_equal(q, original[key]), "changed outcome " + name)
    require(tuple(stats) == ARMS, "missing contrast")
    credits = np.stack([v[0] for v in stats.values()])
    losses = np.stack([v[1] for v in stats.values()])
    heads = np.stack(list(top.values()))
    offered = np.stack(list(active.values()))
    rows = {k: dict(rr=v[0][:, 0]) for k, v in stats.items()}
    clear = masks["outside" if role == "history" else "train_and_v13_clear"]
    point, conf = prev.base.control.compare(role, y["family"], masks, rows, PAIRS)
    restricted, bands = prev.base.control.compare(
        role,
        y["family"][clear],
        {k: v[clear] for k, v in masks.items()},
        {k: dict(rr=v["rr"][clear]) for k, v in rows.items()},
        PAIRS,
    )
    detail = {}
    for name, mask in masks.items():
        if not mask.any():
            continue
        q = credits[:, mask]
        db = q[ARMS.index("db")]
        winner = heads[:, mask] // 128
        detail[name] = dict(
            n=int(mask.sum()),
            totals=q.sum(1).tolist(),
            decomposition=losses[:, mask].sum(1).tolist(),
            offers=offered[:, mask].sum(1).tolist(),
            won=((q[:, :, 1] == 1) & (db[:, 1] == 0)).sum(1).tolist(),
            lost=((q[:, :, 1] == 0) & (db[:, 1] == 1)).sum(1).tolist(),
            first_by_source=np.stack(
                [((winner == i) & (q[:, :, 1] == 1)).sum(1) for i in range(4)], axis=1
            ).tolist(),
        )
    print(role, {k: round(v, 6) for k, v in point.items()}, flush=True)
    return (
        dict(
            points=point,
            confidence=conf,
            clear=restricted,
            clear_confidence=bands,
            detail=detail,
            elapsed=perf_counter() - start,
        ),
        dict(credits=credits, loss=losses, top=heads, offers=offered),
    )


def assess():
    _, ref = prev.load(GRADE)
    results, arrays = {}, {}
    for role, x, locked in issue.load(PIN):
        results[role], data = run(role, x, locked, ref[role + "_credits"][issue.SELECT])
        arrays.update({role + "_" + k: v for k, v in data.items()})
    path = ROOT / "writer_grade.npz"
    with path.open("xb") as f:
        np.savez(f, **arrays)
    return dict(binding=binding(), sha=io.digest(path), scores=results)


def load(pin):
    doc = prev.read_report(ROOT / "writer_grade.json", pin)
    require(doc["binding"] == binding(), "changed scoring")
    with np.load(checked(ROOT / "writer_grade.npz", doc["sha"]), allow_pickle=False) as f:
        return doc, dict(f)


if __name__ == "__main__":
    with usage.Scope() as scope, threadpool_limits(limits=1):
        doc = assess()
    doc.update(scope=scope.report(), process=usage.process())
    print(doc["process"])
    io.stamp(ROOT / "writer_grade.json", doc)
