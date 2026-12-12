"""Verify whether the registered elemental offsets could change a charged spelling."""

import numpy as np

from casmi import usage
from scripts.discovery import analog_memory_presence_isolate as issue
from scripts.discovery import inverse_writer as io
from scripts.discovery.frontier_real import require
from scripts.discovery.rotation_grade_issue import read_receipt

PIN = "36e1c834c03df1a39798459f2635979b3f572284c733a44cfa43d0cbc212d89b"
ROOT = issue.ROOT
model = issue.issued.policy


def binding():
    return dict(frozen=PIN, sources=issue.binding(), operator=io.digest(__file__), promotion=False)


def mixed(x):
    cross = model.Classes.build(x.alias, x.alias.shape[1])
    code = x.index[:, 128:].ravel()[cross.repeated]
    different = np.maximum.reduceat(code, cross.starts) != np.minimum.reduceat(code, cross.starts)
    row = np.unique(cross.repeated[cross.starts[different]] // x.alias.shape[1])
    return row, dict(mixed=int(different.sum()), unique=len(different), owners=len(row))


def alternatives(p, db, delta):
    w = p.w
    physical = p.before + delta
    after = p.within.distinct(physical)
    mass = p.volume - model._sum(after.reshape(p.n, 3, w), 2) + model._sum(db, 1)[:, None]
    free = physical + p.anchor[:, None]
    original = physical + np.repeat(mass, w, axis=1)
    original[:, :w] = free[:, :w]
    # Keep every legal charged spelling up to the two final transformations.
    raw = np.where(p.measured, free + p.budget[p.index[:, w:]], original)
    raw[:, 2 * w :] += p.gain
    key = p.cross.distinct(raw)
    volume = model._grouped(db, p.index[:, :w], p.size)
    denominator = model._grouped(np.column_stack((db, key)), p.index, p.size)
    change = np.zeros(p.size)
    mask = p.present
    change[mask] = volume[mask] - denominator[mask]
    for name, offset in (("conditional", change[p.index[:, w:]]), ("measure", p.increment[:, w:])):
        yield name, key + offset, p.cross.distinct(raw + offset)


def check(x):
    ix, report = mixed(x)
    report["orders"] = {}
    if len(ix):
        p = model.Inventory(x.prior[ix], x.before[ix], x.alias[ix], x.index[ix], x.gain[ix], x.increment)
        for arm, db, delta in zip(issue.ARMS, x.db, x.delta, strict=True):
            changes = {}
            for name, before, late in alternatives(p, db[ix], delta[ix]):
                valid = np.isfinite(before)
                key = np.isfinite(late)
                require(np.array_equal(before[valid & key], late[valid & key]), "changed winning price")
                changes[name] = int((key & ~valid).sum())
            report["orders"][arm] = changes
    return report


def load(pin):
    doc = read_receipt(ROOT / "charge.json", pin)
    require(doc["binding"] == binding(), "missing ambiguity audit")
    return doc["reports"]


if __name__ == "__main__":
    with usage.Scope() as scope:
        doc = dict(binding=binding(), reports={r: check(x) for r, x, _ in issue.load(PIN)})
    doc.update(scope=scope.report(), process=usage.process())
    print(doc["reports"], doc["process"])
    io.stamp(ROOT / "charge.json", doc)
