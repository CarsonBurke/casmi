"""Exact original candidate ordering at several inventory depths."""

import json

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import catalogue_replay, rel_issue, rel_issue_grade
from scripts.discovery import trajectory_tied_grade as grade
from scripts.discovery.refit_model_data import require

PIN = "3e765de76bd861403f4cec4ebac5d6fd218ede9fc07bd0e71d33ee55fd47c397"
CUT = (25, 64, 128, 256)


def stable(scores, offset, ordinal):
    """Zero-based rank at exact FP32 prices. Absent targets never qualify."""
    require(offset[-1] == len(scores) and len(offset) == len(ordinal) + 1, "mismatched bank")
    rank = np.full(len(ordinal), np.iinfo(np.int32).max, np.int32)
    for i in np.flatnonzero(ordinal >= 0):
        row = scores[offset[i] : offset[i + 1]]
        j = ordinal[i]
        value = row[j]
        rank[i] = np.count_nonzero(row > value) + np.count_nonzero(row[:j] == value)
    return rank


def run():
    lab = grade.lab
    signed = lab.prior.entry(grade.issuer.ROOT / "grade/grade.json", PIN)
    rows, proof, _ = grade.release(signed["issued"], signed["fit"])
    require(signed["binding"] == proof and tuple(signed["arms"]) == grade.ARMS, "changed prices")
    c = catalogue_replay.prepare(lab.judge.CONTROL)
    baseline = rel_issue.load_receiver()
    labels = rel_issue_grade.attach(baseline)
    require(np.array_equal(baseline.owners, c.bank.owners), "changed owner order")
    ordinal = c.answers - c.bank.off[c.bank.group]
    ranks = np.column_stack([stable(x, c.layout.scores, ordinal) for x in rows])
    require(
        np.array_equal(np.minimum(ranks[:, 0], rel_issue.DEPTH), labels.target)
        and np.array_equal(labels.family, c.family)
        and (ranks[c.answers < 0] >= max(CUT)).all(),
        "original 128 support changed",
    )
    success = ranks[:, :, None] < CUT
    delta = success[:, 1:].astype(float) - success[:, :1]
    point, bands = lab.intervals(c.family, delta.reshape(len(ranks), -1, 1))
    report = {}
    for i, arm in enumerate(grade.ARMS):
        report[arm] = {}
        for j, k in enumerate(CUT):
            z = success[:, i, j]
            cell = dict(n=int(z.sum()), recall=float(z.mean()))
            if i:
                dx = delta[:, i - 1, j]
                m = len(CUT) * (i - 1) + j
                cell.update(
                    improved=int((dx > 0).sum()),
                    lost=int((dx < 0).sum()),
                    delta=float(dx.mean()),
                    ci=point[m, 0].tolist(),
                    simultaneous=bands[m, 0].tolist(),
                )
            report[arm][k] = cell
    return report


if __name__ == "__main__":
    with usage.Scope() as scope, threadpool_limits(limits=1):
        doc = run()
    print(json.dumps(doc), flush=True)
    print(usage.process(), scope.report())
