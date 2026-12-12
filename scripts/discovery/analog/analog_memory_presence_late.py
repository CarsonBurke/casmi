"""Let competing charge states both receive full formula information before key collapse."""

from __future__ import annotations

import numpy as np

from casmi import usage
from scripts.discovery import analog_memory_presence_charges as audit
from scripts.discovery import inverse_writer as io
from scripts.discovery.frontier_real import require
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = audit.ROOT
PIN = "f551fc876b78105c8de7bfaf1a3984977ee78aabec67cbfdb864267aa619bdf5"
SOURCE = audit.PIN
issue = audit.issue
model = audit.model
NAMES = ("conditional", "measure")


def binding():
    return dict(audit=PIN, source=audit.binding(), operator=io.digest(__file__), promotion=False)


def conditional(p, db, raw):
    """Condition within formula, collapse cross-formula keys, restore the exact formula volumes."""
    ids = p.index[:, p.w :]
    anchor = model._grouped(db, p.index[:, : p.w], p.size)

    def reweight(key):
        scores = np.column_stack((db, key))
        total = model._grouped(scores, p.index, p.size)
        shift = np.zeros(p.size)
        shift[p.present] = anchor[p.present] - total[p.present]
        return scores + shift[p.index]

    within = p.cross.conditioned(ids).distinct(raw)
    provisional = reweight(within)[:, p.w :]
    keep = np.isfinite(p.cross.distinct(provisional))
    final = reweight(np.where(keep, within, -np.inf))
    total = model._grouped(final, p.index, p.size)
    require(np.allclose(total[p.present], anchor[p.present], rtol=0, atol=1e-10), "different formula budget")
    return final


def resolve(p, db, delta):
    w = p.w
    physical = p.before + delta
    after = p.within.distinct(physical)
    mass = p.volume - model._sum(after.reshape(p.n, 3, w), 2) + model._sum(db, 1)[:, None]
    free = physical + p.anchor[:, None]
    original = physical + np.repeat(mass, w, axis=1)
    original[:, :w] = free[:, :w]
    raw = np.where(p.measured, free + p.budget[p.index[:, w:]], original)
    raw[:, 2 * w :] += p.gain
    joint = conditional(p, db, raw)
    measured = np.column_stack((db + p.increment[:, :w], p.cross.distinct(raw + p.increment[:, w:])))
    return dict(conditional=joint, measure=measured)


def edits(x):
    i, info = audit.mixed(x)
    outputs = {}
    if len(i):
        p = model.Inventory(x.prior[i], x.before[i], x.alias[i], x.index[i], x.gain[i], x.increment)
        for arm, db, delta in zip(issue.ARMS, x.db, x.delta, strict=True):
            expected = resolve(p, db[i], delta[i])
            earlier = {k: z for k, z in p.price(db[i], delta[i]) if k in NAMES}
            outputs[arm] = expected
            info[arm] = {
                k: dict(
                    scores=io.sha(z),
                    switched=int((np.isfinite(z) & ~np.isfinite(earlier[k])).sum()),
                    changed_first=int((z.argmax(1) != earlier[k].argmax(1)).sum()),
                )
                for k, z in expected.items()
            }
    return i, outputs, info


def issue_receipt():
    checks = audit.load(PIN)
    reports = {}
    for role, x, _ in issue.load(SOURCE):
        _, _, info = edits(x)
        require(all(info[k] == checks[role][k] for k in ("mixed", "unique", "owners")), "wrong ambiguity")
        reports[role] = info
        print(role, info.get("like", {}))
    return dict(binding=binding(), reports=reports)


def locked(pin, role, x):
    doc = read_receipt(ROOT / "late.json", pin)
    require(doc["binding"] == binding(), "unknown late update")
    i, outputs, info = edits(x)
    require(info == doc["reports"][role], "unbound late price")
    return i, outputs


if __name__ == "__main__":
    with usage.Scope() as scope:
        doc = issue_receipt()
    doc.update(scope=scope.report(), process=usage.process())
    print(doc["process"])
    io.stamp(ROOT / "late.json", doc)
