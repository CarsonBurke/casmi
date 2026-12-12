"""Second and third corners of source volume × evidence freedom, prior to opening outcomes."""

import numpy as np

from casmi import usage
from scripts.discovery import analog_memory_presence_issue as issued
from scripts.discovery import inverse_writer as io
from scripts.discovery.frontier_real import require
from scripts.discovery.rotation_grade_issue import read_receipt

PIN = "7f3d9a973a608498738fea5b6a347fabba1dcec760bdf16f165dfc85fc1ccf24"
ROOT = issued.ROOT
ARMS = issued.ARMS
CONTROL = ("capped", "measured_free")
POLICIES = (*issued.POLICIES, *CONTROL)


def binding():
    return dict(
        prices=PIN,
        source=issued.binding(),
        policies=list(POLICIES),
        operator=io.digest(__file__),
        promotion=False,
    )


def controls(x):
    p = issued.prepare(x)
    n, w = p.n, p.w
    offset = p.budget[p.index[:, w:]]
    for arm, db, delta in zip(ARMS, x.db, x.delta, strict=True):
        physical = x.before + delta
        after = p.within.distinct(physical)
        relative = (
            p.volume - issued.policy._sum(after.reshape(n, 3, w), 2) + issued.policy._sum(db, 1)[:, None]
        )
        free = physical + p.anchor[:, None]
        preserved = physical + np.repeat(relative, w, axis=1)
        preserved[:, :w] = free[:, :w]
        for name, z in zip(CONTROL, (preserved + offset, np.where(p.measured, free, preserved)), strict=True):
            z[:, 2 * w :] += p.gain
            yield arm, name, np.column_stack((db, p.cross.distinct(z)))


def issue():
    reports = {}
    for role, x, _ in issued.load(PIN):
        rows = {arm: {} for arm in ARMS}
        for arm, name, z in controls(x):
            rows[arm][name] = issued.active(z)
        reports[role] = rows
        print(role, rows[ARMS[0]])
    return dict(binding=binding(), reports=reports)


def load(pin):
    doc = read_receipt(ROOT / "isolated.json", pin)
    require(doc["binding"] == binding(), "different control")
    for role, x, prices in issued.load(PIN):
        yield role, x, (prices, doc["reports"][role])


def read(x, control):
    prices, corners = control
    yield from issued.read(x, prices)
    for arm, name, z in controls(x):
        require(io.sha(z) == corners[arm][name]["scores"], "unverified supplementary arm")
        yield arm, name, z


if __name__ == "__main__":
    with usage.Scope() as scope:
        doc = issue()
    doc.update(scope=scope.report(), process=usage.process())
    print(doc["process"])
    io.stamp(ROOT / "isolated.json", doc)
