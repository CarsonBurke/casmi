"""Compare fixed hypergraph support priors on 39914's published measured product set."""

from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import analog_memory_quartets as issue
from scripts.discovery import inverse_writer as io
from scripts.discovery import novel_physical_grade as control
from scripts.discovery import round_grade
from scripts.discovery.frontier_real import require

PIN = "c51906cd9120eb481709e017ba492edd3364daeedbeef2cce93936fa7acb148d"
OUTCOMES = "f517de8bbcd44ceb7fbaf208288a36425966d141d28b2cb69856b0aa733a1dc6"


def compare(role, updated, h, ref, archive):
    family = archive["family"]
    require(
        np.array_equal(h["owners"], archive["owners"])
        and np.array_equal(family, ref["family"])
        and len(family) == updated.shape[1],
        "unmatched grading rows",
    )
    indexed = np.arange(128) == ref["target"][:, None]
    hits = archive["correct"]
    full = np.column_stack((indexed, hits))
    groups = np.column_stack((h["db_groups"], h["groups"]))
    masks = control.split(ref, "cell_")
    if role == "history":
        masks.update(
            np_clear=masks["np"] & masks["outside"],
            np_novel=masks["np"] & archive["support_novel"],
            np_novel_clear=masks["np"] & archive["support_novel"] & masks["outside"],
        )
    else:
        masks.update(
            unindexed_clear=masks["unindexed"] & masks["train_and_v13_clear"],
            no_formula=masks["unindexed"] & (ref["known"] < 0),
        )
    available = dict(pair=h["logits"][issue.CONTROL], preserve=h["logits"][issue.PRESERVE])
    available.update(zip(issue.ARMS, updated, strict=True))
    book = {"db": "db"}
    known = ref["known"]
    db, lost = control.base.decompose(h["db"], indexed, h["db_groups"], known)
    require(np.array_equal(db, archive["integrated"][:, 0]), "catalogue control drift")
    writes, combined, losses = {}, dict(db=db), dict(db=lost)
    for key, price in available.items():
        require(
            np.array_equal((np.isfinite(price) & hits).any(1), archive["distinct"].any(1)),
            "changed candidate admission",
        )
        writes[key] = control.base.decompose(price, hits, h["groups"], known)[0]
        combined[key], losses[key] = control.base.decompose(
            np.column_stack((h["db"], price)), full, groups, known
        )
        if key in ("pair", "preserve"):
            i = control.ARMS.index(key)
            require(
                np.array_equal(combined[key], archive["integrated"][:, i])
                and np.array_equal(writes[key], archive["writer"][:, i - 1]),
                "published policy changed",
            )
            book[key] = "db"
        else:
            book[key] = "pair" if key == "free" else "preserve"
    result = control.base.summarize(
        role, SimpleNamespace(family=family), masks, archive["distinct"], combined, losses, book, writes
    )
    contrasts = [(a, b) for a, b in book.items() if b != "db"]
    result["contrasts"] = contrasts
    for k, mask in masks.items():
        if mask.sum() < 2 or len(np.unique(family[mask])) < 2:
            continue
        rows = np.stack(
            [
                np.column_stack(
                    [
                        combined[a][mask, 0] - combined[b][mask, 0],
                        writes[a][mask, 0] - writes[b][mask, 0],
                    ]
                )
                for a, b in contrasts
            ],
            axis=1,
        )
        _, simultaneous = round_grade.intervals(family[mask], rows, draws=8192)
        result["detail"][k]["simultaneous"] = simultaneous.tolist()
    return result


def assess():
    orders, scores = issue.load(PIN)
    document, outcomes = control.load(OUTCOMES)
    require(document["binding"]["order"] == issue.ORDER, "different control scores")
    ref, _ = control.fixed.openings()
    data = {}
    for role, h in zip(issue.order.ROLES, issue.panels(orders), strict=True):
        data[role] = compare(
            role,
            scores[role],
            h,
            control.split(ref, role + "_"),
            control.split(outcomes, role + "_"),
        )
        print(role, data[role]["points"], data[role]["confidence"]["joint - preserve"])
    return dict(
        binding=dict(order=PIN, base=OUTCOMES, code=io.digest(__file__), promotion=False),
        results=data,
    )


if __name__ == "__main__":
    with usage.Scope() as scope, threadpool_limits(limits=1):
        doc = assess()
    doc.update(scope=scope.report(), process=usage.process())
    print(doc["process"], doc["scope"])
    io.stamp(issue.ROOT / "comparison.json", doc)
