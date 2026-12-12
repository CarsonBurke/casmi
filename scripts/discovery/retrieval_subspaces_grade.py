"""Grade issued TRAIN prices and carry every training negative exposure in the denominator."""

import argparse
import json

import numpy as np

from casmi import usage
from scripts.discovery import (
    adaptive_issue,
    catalogue_replay,
    join_issue,
    rel_bank,
    rel_issue,
    rel_reader_grade,
    rotation_grade,
)
from scripts.discovery import retrieval_subspaces_issue as issue
from scripts.discovery import round_grade as lab
from scripts.discovery.refit_model_data import digest, require

REFERENCE = "7c281b00b9a57b41fc7ced5066d4c9c1d3e2a8038f509707439d4dd49a660755"
ARMS = ("structure", *issue.NAMES)
PAIRS = tuple((k, ARMS[0]) for k in issue.NAMES)


def control():
    root = adaptive_issue.ROOT / "grade"
    prior = lab.prior.entry(root / "grade.json", REFERENCE)
    path = root / "counts.i32"
    require(
        prior["fit"] == join_issue.ADAPTIVE_FIT
        and prior["issued"] == join_issue.ADAPTIVE_ISSUE
        and prior["catalogue"] == catalogue_replay.RECEIPT_SHA
        and prior["answers"] == catalogue_replay.ANSWER_SHA
        and prior["payload_shapes"]["counts"] == [2, 18038, 6, 2]
        and prior["arms"][4] == ARMS[0]
        and prior["counts"] == digest(path),
        "mismatched previous grade",
    )
    return np.fromfile(path, dtype="<i4").reshape(2, 18038, 6, 2)[0, :, 4], prior["cells"]["all"]["scores"][
        "structure"
    ]


def credit(counts, found):
    values = lab.frozen.credit(*counts.reshape(-1, 2).T).reshape(*counts.shape[:2], 3)
    above, tied = counts.transpose(2, 0, 1)
    recall = np.clip((128 - above) / (1.0 + tied), 0, 1) * found[:, None]
    return dict(zip((*lab.judge.METRICS, "recall128"), (*values.transpose(2, 0, 1), recall), strict=True))


def run(pin, fit):
    tape, binding = issue.tape(pin, fit)
    old, expected = control()
    c = catalogue_replay.prepare(lab.judge.CONTROL)
    displaced = lab.frozen.rotate(c.keys, c.bank.group)
    counts = [old]
    for row in tape:
        counts.append(lab.ranks(c, row, displaced)[0][0])
        issue.kernel.stream.release_pages(tape)
    found = c.answers >= 0
    metrics = credit(np.stack(counts, axis=1), found)
    require(
        (~found).sum() == 446
        and all(abs(metrics[k][:, 0].mean() - v) < 1e-12 for k, v in expected.items())
        and all((v[~found] == 0).all() for v in metrics.values()),
        "changed control credit or missing answers",
    )
    ids = rel_bank.sids(c.bank, c.answers)
    fixed, extra = rel_reader_grade.rotation_rows(rel_issue.load_fit())
    neg = (rel_reader_grade.contacts(ids, fixed) > 0) | (rel_reader_grade.contacts(ids, extra) > 0)
    require(neg.sum() == 5003 and found[neg].all(), "wrong exposure")
    cells = {}
    for key, use in dict(
        all=np.ones_like(neg), rotation=neg, unexposed=~neg, close=c.edges.best >= 0.65
    ).items():
        vals = {k: v[use] for k, v in metrics.items()}
        cells[key] = dict(
            owners=int(use.sum()),
            families=int(len(np.unique(c.family[use]))),
            scores={name: {k: float(v[:, i].mean()) for k, v in vals.items()} for i, name in enumerate(ARMS)},
            matched=rotation_grade.contrast(ARMS, PAIRS, c.family[use], vals, bootstrap=True),
        )
    rotation_grade.check_matches(PAIRS, cells)
    return dict(
        issued=pin,
        fit=fit,
        binding=binding,
        reference=REFERENCE,
        answers=catalogue_replay.ANSWER_SHA,
        evaluator=digest(__file__),
        cells=cells,
        allow_promotion=False,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fit", required=True)
    p.add_argument("--issue", required=True)
    args = p.parse_args()
    with usage.Scope() as scope:
        report = run(args.issue, args.fit)
    report.update(process=usage.process(), scope=scope.report())
    path = issue.trainer.ROOT / "grade.json"
    with path.open("x") as f:
        json.dump(report, f, allow_nan=False, indent=2)
    print(path, digest(path), report["cells"]["all"], report["scope"])
