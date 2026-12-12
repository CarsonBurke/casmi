"""Matched physical grading after all three writer offers are sealed on a common key axis."""

from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import analog_memory_closure_issue as issue
from scripts.discovery import inverse_writer as io
from scripts.discovery import novel_physical_grade as grade
from scripts.discovery import rel_completion_raw_shift_witness as hydrogen
from scripts.discovery.frontier_real import require

PIN = "e70aceae98e406e60e2d4ed5c0d0ab429c6363b9564890d58291244dce977332"
WIDE = "f517de8bbcd44ceb7fbaf208288a36425966d141d28b2cb69856b0aa733a1dc6"


def evaluate(role, menu, c, h, w):
    require(
        np.array_equal(menu["owners"], h["owners"])
        and np.array_equal(menu["owners"], w["owners"])
        and np.array_equal(c["family"], w["family"]),
        "wrong owner order",
    )
    family, known = c["family"], c["known"]
    physical = np.column_stack([v["correct"] for v in (c, h, w)])
    alias = menu["alias"]
    active = alias > 0
    effective = active & physical
    row = np.flatnonzero(effective.any(1))
    paid = alias[row, effective[row].argmax(1)]
    require(
        np.array_equal(alias[row] == paid[:, None], effective[row]),
        "prior grade contradicts current cross-route identity",
    )
    target = c["target"][:, None] == np.arange(128)
    offered = np.column_stack((target, physical))
    groups = np.column_stack((menu["db_groups"], menu["groups"]))
    credits, losses, writers = {}, {}, {}
    credits["db"], losses["db"] = grade.base.decompose(menu["db"], target, menu["db_groups"], known)
    controls = dict(db="db")
    available = {}
    for k, z in zip(issue.ARMS, menu["logits"], strict=True):
        controls[k] = "db" if k in ("c", "h", "w") else "c"
        available[k] = (physical & np.isfinite(z)).any(1)
        credits[k], losses[k] = grade.base.decompose(np.column_stack((menu["db"], z)), offered, groups, known)
        writers[k] = grade.base.decompose(z, physical, menu["groups"], known)[0]
    require(
        np.array_equal(credits["db"], c["results"][:, 0])
        and np.array_equal(credits["c"], c["results"][:, 3])
        and np.array_equal(credits["h"], h["results"][:, 1 + issue.plans.old.ARMS.index("preserve")])
        and np.array_equal(credits["w"], w["integrated"][:, grade.ARMS.index("preserve")])
        and np.array_equal(available["all"], effective.any(1)),
        "prior control grade changed",
    )
    masks = grade.split(c, "cell_")
    masks.update(
        no_formula=known < 0,
        novel=available["all"] & ~available["c"],
        extra_w=available["w"] & ~available["ch"],
        extra_h=available["h"] & ~available["cw"],
        several=(np.column_stack([available[k] for k in ("c", "h", "w")]).sum(1) >= 2),
    )
    if role == "history":
        masks.update(
            np_clear=masks["np"] & masks["outside"],
            np_new=masks["np"] & masks["extra_w"],
            e180_clear=masks["enveda"] & masks["outside"],
        )
    else:
        masks.update(
            unindexed_clear=masks["unindexed"] & masks["train_and_v13_clear"],
            novel_unindexed=masks["novel"] & masks["unindexed"],
            unindexed_known=masks["unindexed"] & (known >= 0),
            unindexed_unknown=masks["unindexed"] & (known < 0),
        )
    results = grade.base.summarize(
        role, SimpleNamespace(family=family), masks, effective, credits, losses, controls, writers
    )
    for key, mask in masks.items():
        if not mask.any():
            continue
        results["detail"][key].update(
            support={k: int(m[mask].sum()) for k, m in available.items()},
            rescue={
                k: dict(
                    first=int((mask & (credits[k][:, 1] > 0) & (credits["db"][:, 1] == 0)).sum()),
                    spoiled=int((mask & (credits[k][:, 1] == 0) & (credits["db"][:, 1] > 0)).sum()),
                    paid=int((mask & (credits[k][:, 2] > 0) & (credits["db"][:, 2] == 0)).sum()),
                    evicted=int((mask & (credits[k][:, 2] == 0) & (credits["db"][:, 2] > 0)).sum()),
                )
                for k in issue.ARMS
            },
        )
    outcomes = dict(
        credits=np.stack(list(credits.values()), axis=1),
        owners=menu["owners"],
        family=family,
        physical=effective,
        known=known,
        target=c["target"],
        writers=np.stack(list(writers.values()), axis=1),
        **{"mask_" + k: v for k, v in masks.items()},
    )
    return results, outcomes


def assess():
    c, _ = grade.fixed.openings()
    h, _ = hydrogen.openings()
    doc, w = grade.load(WIDE)
    require(
        doc["binding"]["order"] == issue.wide.ORDER and hydrogen.ORDER == issue.plans.EARLIER,
        "changed measured sources",
    )
    results, outputs = {}, {}
    for role, menu in issue.load(PIN):
        results[role], arrays = evaluate(role, menu, *(grade.split(pack, role + "_") for pack in (c, h, w)))
        outputs.update({role + "_" + k: v for k, v in arrays.items()})
        print(role, results[role]["points"], results[role]["confidence"]["all - c"])
    path = issue.ROOT / "grade.npz"
    with path.open("xb") as f:
        np.savez(f, **outputs)
    return dict(
        binding=dict(
            order=PIN,
            c=grade.fixed.PIN,
            h=hydrogen.GRADE,
            w=WIDE,
            arms=list(issue.ARMS),
            operator=io.digest(__file__),
            reader=io.digest(grade.base.__file__),
            promotion=False,
        ),
        results=results,
        sha=io.digest(path),
    )


if __name__ == "__main__":
    with usage.Scope() as scope, threadpool_limits(limits=1):
        doc = assess()
    doc.update(scope=scope.report(), process=usage.process())
    print(doc["scope"], doc["process"])
    io.stamp(issue.ROOT / "grade.json", doc)
