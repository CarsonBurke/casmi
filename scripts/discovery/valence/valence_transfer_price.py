"""Preserve each eligible formula volume or every eligible C score position."""

import argparse

import numpy as np

from casmi import usage
from scripts.discovery import valence_transfer as source
from scripts.discovery.refit_model_data import require
from scripts.discovery.rotation_grade_issue import read_receipt

ARMS = ("db", "external", "chemistry", "product", "both", "half", "slots")
PAIRS = tuple((name, "external") for name in ARMS[2:]) + (("both", "chemistry"), ("both", "product"))


def reprice(price, group, increments):
    """Normalize inside the supported subset. No mass flows between chemical compositions."""
    n, width = price.shape
    require(group.shape == price.shape and increments.shape == (3, n, width), "changed input geometry")
    valid = np.isfinite(increments[0])
    require(
        np.array_equal(np.broadcast_to(valid, increments.shape), np.isfinite(increments))
        and np.isfinite(price[valid]).all()
        and (group[valid] >= 0).all(),
        "different eligible subsets",
    )
    r, c = np.nonzero(valid)
    key = r.astype(np.int64) * (int(group.max()) + 1) + group[r, c]
    order = np.argsort(key, kind="stable")
    r, c, key = r[order], c[order], key[order]
    outputs = np.broadcast_to(price, (5, n, width)).copy()
    if not len(r):
        return outputs
    start = np.r_[0, np.flatnonzero(key[1:] != key[:-1]) + 1]
    which = np.repeat(np.arange(len(start)), np.diff(np.r_[start, len(key)]))
    old = price[r, c]
    trial = old + np.vstack((increments[:, r, c], 0.5 * increments[2, r, c]))
    target = np.logaddexp.reduceat(old, start)
    normal = np.logaddexp.reduceat(trial, start, axis=1)
    current = trial + (target - normal)[:, which]
    require(
        np.max(np.abs(np.logaddexp.reduceat(current, start, axis=1) - target)) < 1e-10, "lost source mass"
    )
    outputs[:4, r, c] = current
    ordered = np.lexsort((-old, key))
    reranked = np.lexsort((-trial[2], key))
    outputs[4, r[reranked], c[reranked]] = old[ordered]
    return outputs


def run(pin):
    doc = read_receipt(source.ROOT / "projection.json", pin)
    require(doc["binding"] == source.binding(), "foreign C projection")
    result = {}
    for role in source.writer.ROLES:
        inputs = source.writer.load(source.ROOT / (role + ".npz"), doc["reports"][role]["payload"])
        db, x, p = source.incumbent.sealed(role, source.PRICES)
        win = slice(128, 256)
        before = p.external[:, win]
        require(
            np.array_equal(db.owners, inputs.owners)
            and np.array_equal(inputs.index, np.where(np.isfinite(before), x.index[:, :128], 0)),
            "shifted C positions",
        )
        out = reprice(before, p.group[:, win], inputs.increments)
        heads = p.external.argmax(1)
        changed = []
        for row in out:
            adjusted = p.external.copy()
            adjusted[:, win] = row
            changed.append(int((adjusted.argmax(1) != heads).sum()))
        print(role, changed, flush=True)
        digest = source.writer.save(source.ROOT / (role + "_prices.npz"), owners=db.owners, values=out)
        result[role] = dict(payload=digest, changed_first=changed)
    return dict(
        reports=result,
        projection=pin,
        source=source.IO.digest(__file__),
        binding=source.binding(),
        arms=list(ARMS),
        comparisons=[list(p) for p in PAIRS],
    )


def load(role, pin):
    doc = read_receipt(source.ROOT / "prices.json", pin)
    require(
        doc["binding"] == source.binding()
        and doc["source"] == source.IO.digest(__file__)
        and doc["arms"] == list(ARMS)
        and doc["comparisons"] == [list(p) for p in PAIRS],
        "wrong policy",
    )
    inputs = source.writer.load(source.ROOT / (role + "_prices.npz"), doc["reports"][role]["payload"])
    db, x, p = source.incumbent.sealed(role, source.PRICES)
    require(np.array_equal(db.owners, inputs.owners), "role or owner mismatch")
    return db, x, p, inputs.values


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("projection")
    with usage.Scope() as scope:
        doc = run(parser.parse_args().projection)
    doc.update(scope=scope.report(), process=usage.process())
    print(doc["process"])
    source.IO.stamp(source.ROOT / "prices.json", doc)
