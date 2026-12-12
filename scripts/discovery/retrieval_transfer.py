"""Exchange native energy on the original 128 Structure slots with the physical reader frozen."""

import argparse
import json

import numpy as np

from casmi import usage
from scripts.discovery import (
    cleavage_base,
    rel_issue,
    rel_issue_grade,
    rel_reader_grade,
    rotation_grade,
    trajectory_site_issue,
    transfer_fit,
)
from scripts.discovery import retrieval_subspaces_issue as subspaces
from scripts.discovery.refit_model_data import digest, require
from scripts.discovery.rotation_grade_issue import read_receipt

READER = "09184b98d394c4dfc1d73aa355baca493cef1969a9a1b73f3b6490fb31369327"
FIT = "2e6af9ede669b2a94ffc6892d96e2a1525c1256a37de34c1784bd66a4b7b1b50"


def project(trial, pin, fit):
    tape, binding = trial.tape(pin, fit)
    bank, layout = trial.kernel.open_bank()
    menu = rel_issue.load_receiver()
    require(
        np.array_equal(menu.owners, bank.owners) and binding["adaptive_issue"] == rel_issue.RELEASE,
        "changed queries or control",
    )
    local = menu.sid - bank.rep_start[bank.group, None]
    valid = menu.valid
    require(
        ((~valid) | ((local >= 0) & (local < np.diff(layout.scores)[:, None]))).all(),
        "wrong candidate identity",
    )
    address = (layout.scores[:-1, None] + local)[valid]
    coeff = read_receipt(transfer_fit.ROOT / "fit/fit.json", cleavage_base.FIT)["reports"]["joint"]
    require(coeff["columns"][0] == "energy", "different offset")
    scale = coeff["coefficients"][0]
    reader = trajectory_site_issue.load(READER, FIT, "receiver")
    require(reader.menu == menu.sha256, "wrong physical reader")
    original = reader.logits[reader.arms.index("geodesic_joint")]
    values = [original]
    for row in tape:
        z = original.copy()
        z[valid] += scale * (row[address] - menu.scores[valid])
        require(np.array_equal(np.isfinite(z), valid), "wrong candidate mask")
        values.append(z)
        trial.kernel.stream.release_pages(tape)
    return menu, values, scale


def run(trial, pin, fit):
    menu, values, scale = project(trial, pin, fit)
    labels = rel_issue_grade.attach(menu)
    arms = ("structure", *trial.NAMES)
    pairs = tuple((k, arms[0]) for k in trial.NAMES)
    scores = np.stack([rel_reader_grade.positions(z, labels.target)[0] for z in values], axis=1)
    require(abs(scores[:, 0, 0].mean() - 0.784539) < 0.00000051, "changed prior outcome")
    metrics = {key: scores[:, :, i] for i, key in enumerate(("rr25", "first", "recall25"))}
    result = dict(
        scores={name: {k: float(v[:, i].mean()) for k, v in metrics.items()} for i, name in enumerate(arms)},
        matched=rotation_grade.contrast(arms, pairs, labels.family, metrics),
    )
    rotation_grade.check_matches(pairs, {"all": result})
    return dict(
        reader=READER,
        menu=menu.sha256,
        fit=fit,
        issue=pin,
        labels=labels.sha256,
        scale=scale,
        owner_count=len(labels.target),
        evaluator=digest(__file__),
        allow_promotion=False,
        **result,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fit", required=True)
    p.add_argument("--issue", required=True)
    args = p.parse_args()
    with usage.Scope() as scope:
        report = run(subspaces, args.issue, args.fit)
    report.update(process=usage.process(), scope=scope.report())
    path = subspaces.trainer.ROOT / "transfer.json"
    with path.open("x") as f:
        json.dump(report, f, allow_nan=False, indent=2)
    print(path, digest(path), report["scores"], report["scope"])
