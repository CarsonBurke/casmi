"""Read weak-observation transfer using signed catalogue and physical budgets."""

import argparse
import json

import numpy as np

from casmi import usage
from scripts.discovery import (
    catalogue_replay,
    panel_nested,
    refit_spectra,
    rel_issue_grade,
    rel_reader_grade,
    retrieval_frame_issue,
    retrieval_occupancy_grade,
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


def weak(owners):
    x = refit_spectra.load().for_fit(panel_nested.Plan().rows(0))
    require(np.array_equal(owners, x.owners), "changed observations")
    n = np.diff(x.indptr)
    weights = x.values
    total = np.add.reduceat(weights, x.indptr[:-1], dtype=np.float64)
    power = np.add.reduceat(np.square(weights), x.indptr[:-1], dtype=np.float64)
    require((n > 0).all() and np.max(np.abs(power - 1)) < 1e-5, "invalid observation power")
    return {"sparse": n <= 320, "weak": total**2 / power <= 32}


def run(trial, pin, fit, *, include_standard=False, additional=None):
    prior = read_receipt(reference.trainer.ROOT / "grade.json", retrieval_occupancy_grade.PREVIOUS)
    old, previous, original, baseline, scale = retrieval_occupancy_grade.freeze(
        reference, prior["issued"], prior["fit"], 1
    )
    tape, binding, menu, values, offset = retrieval_occupancy_grade.freeze(trial, pin, fit, 0)
    require(
        previous["arms"] == ["broad", "duplex"]
        and binding["arms"] == list(trial.NAMES)
        and menu.sha256 == original.sha256 == prior["menu"]
        and scale == offset == prior["scale"]
        and np.array_equal(baseline[0], values[0]),
        "changed treatment or baseline",
    )
    extra_names = ()
    matrices = [old, tape]
    if additional is not None:
        source, previous_pin, previous_fit = additional
        prices, proof, axis, physical, scale2 = retrieval_occupancy_grade.freeze(
            source, previous_pin, previous_fit, 0
        )
        require(
            proof["arms"] == ["free", "tied"]
            and axis.sha256 == menu.sha256
            and scale == scale2
            and np.array_equal(baseline[0], physical[0]),
            "changed ion decoder baseline",
        )
        matrices.insert(1, prices[:1])
        extra_names = ("free",)
        baseline = [*baseline, physical[1]]
        binding = dict(binding, additional=dict(issue=previous_pin, fit=previous_fit, binding=proof))
    masks = weak(menu.owners)
    structure, _ = retrieval_subspaces_grade.control()
    c = catalogue_replay.prepare(lab.judge.CONTROL)
    labels = rel_issue_grade.attach(menu)
    require(
        np.array_equal(c.family, labels.family)
        and np.array_equal(c.bank.owners, menu.owners)
        and prior["labels"] == labels.sha256
        and prior["answers"] == catalogue_replay.ANSWER_SHA,
        "wrong grade labels",
    )
    displaced = lab.frozen.rotate(c.keys, c.bank.group)
    counts = [structure]
    for matrix in matrices:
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
    arms = ("duplex", *extra_names, *trial.NAMES)
    standard = paired.masks(c)
    cells = {}
    for k, use in standard.items():
        for i, arm in enumerate(("structure", "duplex")):
            check = prior["cells"][k]["scores"][arm]
            require(
                all(abs(v[use, i].mean() - check[name]) < 1e-12 for name, v in metrics.items()),
                "changed control",
            )
        if include_standard or trial is retrieval_frame_issue:
            cells[k] = paired.summarize(
                arms, c.family[use], {name: v[use, 1:] for name, v in metrics.items()}
            )
    for name, mask in masks.items():
        for suffix, use in (("", mask), ("_clear", mask & standard["unexposed"])):
            start = int(include_standard)
            row = paired.summarize(
                ("structure", *arms)[start:], c.family[use], {k: v[use, start:] for k, v in metrics.items()}
            )
            row.update(absent=int((use & ~found).sum()))
            cells[name + suffix] = row
    return dict(
        issued=pin,
        fit=fit,
        binding=binding,
        reference=retrieval_occupancy_grade.PREVIOUS,
        answers=catalogue_replay.ANSWER_SHA,
        physical=retrieval_transfer.READER,
        scale=scale,
        menu=menu.sha256,
        labels=labels.sha256,
        spectra=refit_spectra.RECEIPT_SHA,
        code={
            m.__name__: digest(m.__file__)
            for m in (
                lab,
                rotation_grade,
                retrieval_subspaces_grade,
                retrieval_transfer,
                paired,
                retrieval_occupancy_grade,
                refit_spectra,
            )
        },
        evaluator=digest(__file__),
        cells=cells,
        allow_promotion=False,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", required=True)
    parser.add_argument("--issue", required=True)
    parser.add_argument("--trial", choices=("frame", "response"), required=True)
    args = parser.parse_args()
    trial = retrieval_frame_issue if args.trial == "frame" else retrieval_response_issue
    with usage.Scope() as scope:
        result = run(trial, args.issue, args.fit)
    result.update(process=usage.process(), scope=scope.report())
    path = trial.trainer.ROOT / ("grade.json" if args.trial == "frame" else "support.json")
    with path.open("x") as f:
        json.dump(result, f, allow_nan=False, indent=2)
    print(path, digest(path), result["process"], result["scope"])
    for name, row in result["cells"].items():
        print(name, row["owners"], [round(v["rr25"], 5) for v in row["scores"].values()])
