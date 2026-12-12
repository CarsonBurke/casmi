"""Grade only the locked physical alternatives, preserving original exposed cohorts."""

from __future__ import annotations

import hashlib
import json
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import analog_memory_presence_isolate as issue
from scripts.discovery import analog_memory_presence_late as late
from scripts.discovery import inverse_writer as io
from scripts.discovery import novel_physical_grade as judge
from scripts.discovery.frontier_real import require
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = issue.ROOT
PIN = "36e1c834c03df1a39798459f2635979b3f572284c733a44cfa43d0cbc212d89b"
GRADE = "5609c346875163a49f81cbe70265e9813944b4c8756ff4dcfa82360a6695045e"
LATE = "881e3561705e22592b53b6868d0127b79101f8c84acf067e5debefa40f99f220"
MATCH = dict(
    history="1fdea6d0ca595aabd7ea19fbf2902b15d403c3a39efab7db7888081f659ef9fc",
    prospective="04dcfb01dcd282ac51d7ac726a15d1e595db525d4e7cbe73f43c392cab60be92",
)
PAIRS = (
    ("c", "db"),
    ("w", "db"),
    ("cw", "c"),
    ("all", "c"),
    ("split", "all"),
    ("raw", "c"),
    ("raw", "db"),
    ("shared", "c"),
    ("shared", "db"),
    ("shared", "raw"),
    ("conditional", "shared"),
    ("free", "shared"),
    ("db_measure", "db"),
    ("measure", "db_measure"),
    ("measure", "shared"),
    ("capped", "raw"),
    ("measured_free", "raw"),
    ("shared", "measured_free"),
    ("free", "measured_free"),
)
ARMS, POLICIES = issue.ARMS, issue.POLICIES
base = judge.base
source = issue.issued.source


def read_report(path, pin):
    """Large per-subset outcome table. Small proof manifests retain their own stricter bound."""
    require(path.is_file() and not path.is_symlink() and path.stat().st_size <= 8 * 2**20, "invalid report")
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == pin, "untrusted report")
    return json.loads(raw)


def binding():
    return dict(
        lock=PIN,
        late=LATE,
        verified=late.binding(),
        permissions=GRADE,
        matched=MATCH,
        orders=issue.binding(),
        code=io.digest(__file__),
        grader=io.digest(base.__file__),
        pairs=[list(p) for p in PAIRS],
        readers=list(ARMS),
        policies=list(POLICIES),
        promotion=False,
    )


def openings(role, x):
    root = source.frozen.ROOT
    doc = read_report(root / "grade.json", GRADE)
    require(
        doc["binding"]["order"] == source.layout.AUTHORITY
        and doc["binding"]["reader"] == io.digest(base.__file__),
        "changed label authority",
    )
    with np.load(checked(root / "grade.npz", doc["sha"]), allow_pickle=False) as f:
        y = {k.removeprefix(role + "_"): f[k] for k in f.files if k.startswith(role + "_")}
    dob = read_receipt(source.priced.TRIAL.root / (role + "_grade.json"), MATCH[role])
    require(
        np.array_equal(y["owners"], x.owners)
        and io.sha(x.owners) == dob["owners"]
        and io.sha(y["family"]) == dob["family"]
        and dob["pin"] == source.priced.PRIOR
        and dob["fit"] == source.priced.FIT,
        "different benchmark",
    )
    return y, dob


def evaluation(role, x, sealed):
    altered, variants = late.locked(LATE, role, x)
    y, previous = openings(role, x)
    masks = judge.split(y, "mask_")
    correct = y["physical"]
    target = np.column_stack((np.arange(128) == y["target"][:, None], correct))
    credit = np.empty((len(ARMS), len(POLICIES), len(target), 3))
    loss = np.empty((*credit.shape[:-1], len(base.PARTS)))
    top = np.empty(credit.shape[:-1], np.int16)
    seen = np.zeros(credit.shape[:2], bool)
    mechanisms = np.where(correct, np.arange(384) // 128 + 1, 0)
    for name, sl in zip(("c", "h", "w"), np.split(mechanisms, 3, axis=1), strict=True):
        masks["offer_" + name] = sl.any(1)
    for arm, name, z in issue.read(x, sealed):
        a, p = ARMS.index(arm), POLICIES.index(name)
        require(not seen[a, p], "repeated physical contrast")
        seen[a, p] = True
        credit[a, p], loss[a, p] = base.decompose(z, target, x.group, y["known"])
        top[a, p] = np.where(np.isfinite(z).any(1), z.argmax(1), -1)
    require(seen.all(), "unreported physical contrast")
    strict = masks["outside" if role == "history" else "train_and_v13_clear"]
    summary = {}
    for a, arm in enumerate(ARMS):
        alternative = {}
        for name, z in variants.get(arm, {}).items():
            p = POLICIES.index(name)
            corrected, corrected_loss = base.decompose(
                z, target[altered], x.group[altered], y["known"][altered]
            )
            delta = corrected - credit[a, p, altered]
            alternative[name] = dict(
                changed=int((delta != 0).any(1).sum()),
                delta=delta.sum(0).tolist(),
                decomposition=(corrected_loss - loss[a, p, altered]).sum(0).tolist(),
            )
        scores = {k: dict(rr=credit[a, p, :, 0]) for p, k in enumerate(POLICIES)}
        points, conf = base.control.compare(role, y["family"], masks, scores, PAIRS)
        clear, cconf = base.control.compare(
            role,
            y["family"][strict],
            {k: v[strict] for k, v in masks.items()},
            {k: dict(rr=v["rr"][strict]) for k, v in scores.items()},
            PAIRS,
        )
        require(
            abs(points["db"] - previous["prices"]["products." + arm]) < 1e-12, "different catalogue price"
        )
        detail = {}
        for cell, take in masks.items():
            if not take.any():
                continue
            q = credit[a][:, take]
            routes = top[a][:, take] // 128
            conflict = loss[a][:, take]
            highest = q[:, :, 1]
            detail[cell] = dict(
                n=int(take.sum()),
                totals=q.sum(1).tolist(),
                first_won=((highest == 1) & (highest[0] == 0)).sum(1).tolist(),
                first_lost=((highest == 0) & (highest[0] == 1)).sum(1).tolist(),
                routes=np.stack([(routes == k).sum(1) for k in range(4)], axis=1).tolist(),
                generated_correct=np.stack(
                    [((routes == k) & (highest == 1)).sum(1) for k in (1, 2, 3)], axis=1
                ).tolist(),
                decomposition=conflict.sum(1).tolist(),
            )
        summary[arm] = dict(
            alternative=alternative,
            points=points,
            confidence=conf,
            clear=clear,
            clear_confidence=cconf,
            detail=detail,
        )
        print(role, arm, {k: round(v, 6) for k, v in points.items()}, flush=True)
    return summary, dict(credits=credit, loss=loss, top=top)


def run():
    t = perf_counter()
    summary, arrays = {}, {}
    for role, x, control in issue.load(PIN):
        summary[role], d = evaluation(role, x, control)
        arrays.update({role + "_" + k: v for k, v in d.items()})
    path = ROOT / "presence_grade.npz"
    with path.open("xb") as f:
        np.savez(f, **arrays)
    return dict(binding=binding(), sha=io.digest(path), scores=summary, total_s=perf_counter() - t)


def load(pin):
    doc = read_report(ROOT / "presence_grade.json", pin)
    require(doc["binding"] == binding(), "different grade protocol")
    with np.load(checked(ROOT / "presence_grade.npz", doc["sha"]), allow_pickle=False) as f:
        return doc, dict(f)


if __name__ == "__main__":
    with usage.Scope() as scope, threadpool_limits(limits=1):
        doc = run()
    doc.update(scope=scope.report(), process=usage.process())
    print(doc["total_s"], doc["process"])
    io.stamp(ROOT / "presence_grade.json", doc)
