"""Judge new retrieval treatments against signed Duplex and unchanged Structure."""

import argparse
import json
from types import SimpleNamespace

import numpy as np

from casmi import usage
from scripts.discovery import (
    catalogue_replay,
    rel_issue_grade,
    rel_reader_grade,
    retrieval_occupancy_issue,
    retrieval_response_issue,
    retrieval_subspaces_grade,
    retrieval_transfer,
    rotation_grade,
)
from scripts.discovery import retrieval_amplitude_issue as reference
from scripts.discovery import retrieval_joint_grade as paired
from scripts.discovery import round_grade as lab
from scripts.discovery.refit_model_data import digest, require
from scripts.discovery.rotation_grade_issue import read_receipt

PREVIOUS = "f0b0bf59d5268389767cd2ef3c955c7ef6f7fb4e33afec4236c2c91774a6c2b9"


def freeze(source, pin, fit, start):
    tape, binding = source.tape(pin, fit)
    selected = tape[start:]

    def read(issue, origin):
        require((issue, origin) == (pin, fit), "wrong price request")
        return selected, binding

    menu, values, scale = retrieval_transfer.project(
        SimpleNamespace(tape=read, kernel=source.kernel), pin, fit
    )
    return selected, binding, menu, values, scale


def run(trial, pin, fit):
    prior = read_receipt(reference.trainer.ROOT / "grade.json", PREVIOUS)
    old, previous, original, baseline, scale = freeze(reference, prior["issued"], prior["fit"], 1)
    tape, binding, menu, values, offset = freeze(trial, pin, fit, 0)
    require(
        previous["arms"] == ["broad", "duplex"]
        and binding["arms"] == list(trial.NAMES)
        and menu.sha256 == original.sha256 == prior["menu"]
        and scale == offset == prior["scale"]
        and np.array_equal(baseline[0], values[0]),
        "different baseline",
    )
    structure, _ = retrieval_subspaces_grade.control()
    c = catalogue_replay.prepare(lab.judge.CONTROL)
    labels = rel_issue_grade.attach(menu)
    require(
        np.array_equal(c.family, labels.family)
        and np.array_equal(c.bank.owners, menu.owners)
        and prior["labels"] == labels.sha256
        and prior["answers"] == catalogue_replay.ANSWER_SHA,
        "changed owner, family or label",
    )
    displaced = lab.frozen.rotate(c.keys, c.bank.group)
    counts = [structure]
    for matrix in (old, tape):
        for row in matrix:
            counts.append(lab.ranks(c, row, displaced)[0][0])
            trial.kernel.stream.release_pages(matrix)
    found = c.answers >= 0
    metrics = retrieval_subspaces_grade.credit(np.stack(counts, axis=1), found)
    require((~found).sum() == 446 and all((v[~found] == 0).all() for v in metrics.values()), "wrong misses")
    reader = np.stack(
        [rel_reader_grade.positions(z, labels.target)[0] for z in baseline + values[1:]], axis=1
    )
    metrics.update({f"reader_{k}": reader[:, :, i] for i, k in enumerate(lab.judge.METRICS)})
    arms = ("duplex", *trial.NAMES)
    cells = {}
    for k, use in paired.masks(c).items():
        for i, arm in enumerate(("structure", "duplex")):
            check = prior["cells"][k]["scores"][arm]
            require(
                all(abs(v[use, i].mean() - check[name]) < 1e-12 for name, v in metrics.items()),
                "changed control",
            )
        cells[k] = paired.summarize(arms, c.family[use], {name: v[use, 1:] for name, v in metrics.items()})
    return dict(
        issued=pin,
        fit=fit,
        binding=binding,
        reference=PREVIOUS,
        answers=catalogue_replay.ANSWER_SHA,
        physical=retrieval_transfer.READER,
        scale=scale,
        menu=menu.sha256,
        labels=labels.sha256,
        code={
            m.__name__: digest(m.__file__)
            for m in (lab, rotation_grade, retrieval_subspaces_grade, retrieval_transfer, paired)
        },
        evaluator=digest(__file__),
        cells=cells,
        allow_promotion=False,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trial", choices=("occupancy", "response"), default="occupancy")
    p.add_argument("--fit", required=True)
    p.add_argument("--issue", required=True)
    args = p.parse_args()
    trial = retrieval_occupancy_issue if args.trial == "occupancy" else retrieval_response_issue
    with usage.Scope() as scope:
        report = run(trial, args.issue, args.fit)
    report.update(process=usage.process(), scope=scope.report())
    path = trial.trainer.ROOT / "grade.json"
    with path.open("x") as f:
        json.dump(report, f, allow_nan=False, indent=2)
    print(path, digest(path), report["cells"]["all"]["scores"], report["scope"])
