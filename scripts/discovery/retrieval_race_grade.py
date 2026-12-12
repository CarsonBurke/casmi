"""Grade the complete supplied TRAIN role, including direct and inherited exposure strata."""

import argparse
import json

import numpy as np

from casmi import usage
from scripts.discovery import (
    catalogue_replay,
    crossfit_mass_grade,
    fit_structure_bank,
    fit_structure_issue_release,
    ion_decoder_issue,
    rel_bank,
    rel_issue_grade,
    rel_reader_grade,
    retrieval_occupancy_grade,
    retrieval_subspaces_grade,
    retrieval_support_grade,
)
from scripts.discovery import retrieval_joint_grade as paired
from scripts.discovery import retrieval_race as trainer
from scripts.discovery import retrieval_race_issue as issue
from scripts.discovery import round_grade as lab
from scripts.discovery.refit_model_data import digest, require

REFERENCE = "e9a4bd12d24ea66f555eb07c95fc9f7cc57047067f4fcecba78839af32da603d"
FIT = "c71d6c48eef3817af3f32a3e897ae2ba31bb59d7e34ca398831d26aab57a78b0"


def strata(c):
    masks = paired.masks(c)
    native, _ = rel_bank.open_bank()
    target = crossfit_mass_grade.compact(native, rel_bank.sids(c.bank, c.answers))
    ancestor = np.zeros(len(target), bool)
    for i in range(2):
        parent = fit_structure_bank.read(i, fit_structure_issue_release.SUPPORT)
        ancestor |= crossfit_mass_grade.touched(parent.slots, target)
    table = trainer.bank.load(trainer.BANK)
    slots = table["slots"]
    touch = crossfit_mass_grade.touched(slots, target)
    pos = np.searchsorted(slots, target)
    sampled = []
    for index in table["index"]:
        positive = np.zeros(len(slots) + 1, bool)
        positive[index[:, 0, 0]] = True
        require(not np.any(touch & positive[pos]), "held target admitted as a FIT label")
        used = np.zeros_like(positive)
        used[index[:, :, 1:]] = True
        sampled.append(touch & used[pos])
    require(
        np.array_equal(sampled[0] | sampled[1], touch) and not np.any((touch | ancestor) & (c.answers < 0)),
        "bad negative contact",
    )
    clear = ~(masks["rotation"] | touch | ancestor)
    depth = retrieval_support_grade.weak(c.bank.owners)
    return dict(
        **masks,
        **depth,
        clear=clear,
        clear_indexed=clear & (c.answers >= 0),
        outside_fit_inventory=clear & (target < 0) & (c.answers >= 0),
        clear_in_fit_inventory=clear & (target >= 0) & (c.answers >= 0),
        clear_close=clear & masks["close"],
        clear_sparse=clear & depth["sparse"],
        both=sampled[0] & sampled[1],
        rank_only=sampled[0] & ~sampled[1],
        adaptive_only=sampled[1] & ~sampled[0],
        ancestor=ancestor,
        broad=np.diff(c.layout.scores) >= 10000,
    )


def run(pin, fit):
    freeze = retrieval_occupancy_grade.freeze
    prices, proof, menu, values, scale = freeze(issue, pin, fit, 0)
    original, prior, old, baseline, offset = freeze(ion_decoder_issue, REFERENCE, FIT, 0)
    require(
        proof["arms"] == list(issue.NAMES)
        and prior["arms"] == ["free", "tied"]
        and menu.sha256 == old.sha256
        and scale == offset
        and np.array_equal(baseline[0], values[0]),
        "changed baseline",
    )
    c = catalogue_replay.prepare(lab.judge.CONTROL)
    labels = rel_issue_grade.attach(menu)
    require(
        np.array_equal(c.family, labels.family) and np.array_equal(menu.owners, c.bank.owners), "changed axes"
    )
    displaced = lab.frozen.rotate(c.keys, c.bank.group)
    counts = []
    for matrix in (original[:1], prices):
        for row in matrix:
            counts.append(lab.ranks(c, row, displaced)[0][0])
            issue.kernel.stream.release_pages(matrix)
    found = c.answers >= 0
    metrics = retrieval_subspaces_grade.credit(np.stack(counts, axis=1), found)
    require(
        (~found).sum() == 446 and all((v[~found] == 0).all() for v in metrics.values()), "miss accounting"
    )
    reader = np.stack(
        [rel_reader_grade.positions(z, labels.target)[0] for z in [baseline[1], *values[1:]]], axis=1
    )
    metrics.update({f"reader_{k}": reader[:, :, i] for i, k in enumerate(lab.judge.METRICS)})
    require(
        abs(metrics["rr25"][:, 0].mean() - 0.61326) < 5.1e-6
        and abs(metrics["reader_rr25"][:, 0].mean() - 0.79355) < 5.1e-6,
        "41180 reproduction",
    )
    arms = ("free", *issue.NAMES)
    cells = {}
    for k, use in strata(c).items():
        block = {name: v[use] for name, v in metrics.items()}
        if len(np.unique(c.family[use])) >= 30:
            result = paired.summarize(arms, c.family[use], block)
        else:
            result = dict(owners=int(use.sum()), families=len(np.unique(c.family[use])))
        cells[k] = dict(**result, absent=int((use & ~found).sum()))
    return dict(
        code=digest(__file__),
        reference=REFERENCE,
        issued=pin,
        fit=fit,
        binding=proof,
        answers=catalogue_replay.ANSWER_SHA,
        menu=menu.sha256,
        labels=labels.sha256,
        scale=scale,
        cells=cells,
        allow_promotion=False,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fit", required=True)
    p.add_argument("--issue", required=True)
    args = p.parse_args()
    with usage.Scope() as scope:
        result = run(args.issue, args.fit)
    result.update(process=usage.process(), scope=scope.report())
    path = trainer.ROOT / "grade.json"
    with path.open("x") as f:
        json.dump(result, f, allow_nan=False, indent=2)
    print(path, digest(path), result["process"], result["scope"])
    for k, v in result["cells"].items():
        print(k, v["owners"], [round(a["rr25"], 5) for a in v.get("scores", {}).values()])
