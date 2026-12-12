"""Audit every molecular and measured input for all shared numeric checks."""

from __future__ import annotations

import json

import numpy as np

from casmi import usage
from scripts.discovery import selection_physical_issue as original
from scripts.discovery.refit_model_data import digest, require, sha

inputs = original.inputs


def flat(v, row, col):
    inverse = np.full(v.source.index.size, -1, np.int32)
    ids = np.flatnonzero(v.position.ravel() >= 0)
    inverse[v.position.ravel()[ids]] = ids
    source_index = row * v.source.index.shape[1] + col
    target = inverse[source_index]
    require(
        (target >= 0).all() and np.array_equal(v.position.ravel()[target], source_index),
        "missing numerical witness",
    )
    return target


def gather(offset, idx):
    width = offset[idx + 1] - offset[idx]
    selected = np.repeat(offset[idx] + width - width.cumsum(), width) + np.arange(width.sum())
    return width, selected


def audit(old, old_k, a, new, new_k, b):
    report = {}

    def check(name, x, y):
        require(x.dtype == y.dtype and np.array_equal(x, y), "different " + name)
        report[name] = sha(x)

    def same_columns(source, target, first, second, names):
        for name in names:
            check(name, getattr(source, name)[first], getattr(target, name)[second])

    def csr(label, so, to, first, second, fields):
        left, ix = gather(so, first)
        right, jx = gather(to, second)
        check(label + "_count", left, right)
        for name, x, y in fields:
            check(label + "_" + name, x[ix], y[jx])
        return len(ix)

    x = old.index.ravel()[a]
    y = new.index.ravel()[b]
    same_columns(old, new, x, y, ("sid", "sites", "whole"))
    same_columns(old_k, new_k, x, y, ("exposure",))
    same_columns(old, new, a // old.index.shape[1], b // new.index.shape[1], ("values", "channel", "heavy"))
    csr("cuts", old.cut_off, new.cut_off, x, y, [("cut", old.cuts, new.cuts), ("mask", old.mask, new.mask)])
    csr(
        "ring",
        old_k.ring_off,
        new_k.ring_off,
        x,
        y,
        [("ring", old_k.ring, new_k.ring), ("group", old_k.group, new_k.group)],
    )
    k1 = csr(
        "k1",
        old.hit_off,
        new.hit_off,
        a,
        b,
        [("hits", old.hits, new.hits), ("isotope", old.isotope, new.isotope)],
    )
    k2 = csr(
        "k2",
        old_k.off,
        new_k.off,
        a,
        b,
        [("hits", old_k.hits, new_k.hits), ("isotope", old_k.isotope, new_k.isotope)],
    )
    return dict(k1=k1, k2=k2, features=report)


def check():
    request = inputs.admission.load(inputs.ISSUE)
    new, dual, owner, slot = inputs.load(original.run.PIN)
    o, s, sid, effects = original.run.load(original.PIN)
    require(
        np.array_equal(owner, o)
        and np.array_equal(slot, s)
        and np.array_equal(sid, new.sid[new.source.index]),
        "misaligned sparse exposure",
    )
    offset = 0
    audits = {}
    for role in inputs.ROLES:
        (menu, prior, _, _), fresh, _ = request[role]
        take = inputs.admission.offers.ext.alignment(menu, fresh)
        active = (owner >= offset) & (owner < offset + len(menu.sid))
        i, j = np.nonzero((slot >= 0) & active[:, None])
        local = owner[i] - offset
        previous = take[local, slot[i, j]]
        keep = previous >= 0
        i, j, local, previous = (x[keep] for x in (i, j, local, previous))
        old = inputs.witness.resolve.load(role)["products"]
        old_k = inputs.witness.load(role, "products", bridge=old)
        a = flat(old, local, previous)
        b = flat(new, i, j)
        info = audit(old, old_k, a, new, dual, b)
        del old, old_k
        ref = prior[:, local, previous]
        test = effects[:, i, j]
        diff = np.abs(ref - test)
        info.update(
            n=len(i),
            stable=sha(ref),
            projected=sha(test),
            changed=(diff > 0).sum(1).tolist(),
            max=diff.max(1).tolist(),
            mean=diff.mean(1).tolist(),
            faulty_questions=int((diff != 0).any(0).sum()),
        )
        audits[role] = info
        offset += len(menu.sid)
        print(role, {k: v for k, v in info.items() if k != "features"})
    return dict(audits=audits, inputs=original.run.PIN, effects=original.PIN, script=digest(__file__))


if __name__ == "__main__":
    with usage.Scope() as scope:
        report = check()
    path = inputs.ROOT / "parity.json"
    with path.open("x") as f:
        json.dump(
            dict(report=report, scope=scope.report(), usage=usage.process()), f, indent=2, allow_nan=False
        )
    print(digest(path), usage.process(), scope.report())
