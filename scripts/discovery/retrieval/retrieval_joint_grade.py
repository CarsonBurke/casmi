"""Compare catalogue rank, retention, and direct native-energy transfer on a frozen reader."""

import argparse
import json
from itertools import combinations

import numpy as np

from casmi import usage
from scripts.discovery import (
    catalogue_replay,
    rel_bank,
    rel_issue,
    rel_issue_grade,
    rel_reader_grade,
    retrieval_amplitude_issue,
    retrieval_subspaces_grade,
    retrieval_transfer,
    rotation_grade,
)
from scripts.discovery import round_grade as lab
from scripts.discovery.refit_model_data import digest, require


def summarize(arms, family, metrics):
    pairs = tuple((a, b) for b, a in combinations(arms, 2))
    row = dict(
        owners=len(family),
        families=len(np.unique(family)),
        scores={arm: {k: float(v[:, i].mean()) for k, v in metrics.items()} for i, arm in enumerate(arms)},
        matched=rotation_grade.contrast(arms, pairs, family, metrics, bootstrap=True),
    )
    rotation_grade.check_matches(pairs, {"selected": row})
    return row


def masks(c):
    ids = rel_bank.sids(c.bank, c.answers)
    fixed, extra = rel_reader_grade.rotation_rows(rel_issue.load_fit())
    neg = (rel_reader_grade.contacts(ids, fixed) > 0) | (rel_reader_grade.contacts(ids, extra) > 0)
    require(neg.sum() == 5003 and (c.answers[neg] >= 0).all(), "changed negative exposure")
    return dict(all=np.ones_like(neg), rotation=neg, unexposed=~neg, close=c.edges.best >= 0.65)


def run(trial, pin, fit):
    arms = ("structure", *trial.NAMES)
    # Authenticate both issuances and fix every repricing before opening answers.
    tape, binding = trial.tape(pin, fit)
    menu, values, scale = retrieval_transfer.project(trial, pin, fit)
    old, expected = retrieval_subspaces_grade.control()
    c = catalogue_replay.prepare(lab.judge.CONTROL)
    labels = rel_issue_grade.attach(menu)
    require(
        np.array_equal(c.family, labels.family) and np.array_equal(c.bank.owners, menu.owners),
        "changed menu owners or family",
    )
    found = c.answers >= 0
    displaced = lab.frozen.rotate(c.keys, c.bank.group)
    counts = [old]
    for row in tape:
        counts.append(lab.ranks(c, row, displaced)[0][0])
        trial.kernel.stream.release_pages(tape)
    metrics = retrieval_subspaces_grade.credit(np.stack(counts, axis=1), found)
    require(
        (~found).sum() == 446
        and all(abs(metrics[k][:, 0].mean() - v) < 1e-12 for k, v in expected.items())
        and all((v[~found] == 0).all() for v in metrics.values()),
        "changed control credit or miss",
    )
    reader = np.stack([rel_reader_grade.positions(z, labels.target)[0] for z in values], axis=1)
    require(abs(reader[:, 0, 0].mean() - 0.7845393657948135) < 1e-12, "different physical reader")
    combined = {**metrics, **{f"reader_{k}": reader[:, :, i] for i, k in enumerate(lab.judge.METRICS)}}
    cells = {
        k: summarize(arms, c.family[use], {name: v[use] for name, v in combined.items()})
        for k, use in masks(c).items()
    }
    return dict(
        issued=pin,
        fit=fit,
        binding=binding,
        reference=retrieval_subspaces_grade.REFERENCE,
        answers=catalogue_replay.ANSWER_SHA,
        physical=retrieval_transfer.READER,
        scale=scale,
        menu=menu.sha256,
        labels=labels.sha256,
        code={
            m.__name__: digest(m.__file__)
            for m in (lab, rotation_grade, retrieval_subspaces_grade, retrieval_transfer)
        },
        evaluator=digest(__file__),
        cells=cells,
        allow_promotion=False,
    )


def main(trial):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fit", required=True)
    p.add_argument("--issue", required=True)
    args = p.parse_args()
    with usage.Scope() as scope:
        report = run(trial, args.issue, args.fit)
    report.update(process=usage.process(), scope=scope.report())
    path = trial.trainer.ROOT / "grade.json"
    with path.open("x") as f:
        json.dump(report, f, allow_nan=False, indent=2)
    print(path, digest(path), report["cells"]["all"]["scores"], report["scope"])


if __name__ == "__main__":
    main(retrieval_amplitude_issue)
