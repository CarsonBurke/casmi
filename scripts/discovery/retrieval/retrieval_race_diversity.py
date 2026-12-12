"""Measure complementarity of distinct training laws without fitting any mixture parameters."""

import argparse
import json

import numpy as np

from casmi import usage
from scripts.discovery import retrieval_race_grade as grade
from scripts.discovery.refit_model_data import digest, require

MIXES = {
    "free": (0,),
    "free_duplex": (0, 3),
    "free_tied": (0, 4),
    "old_three": (0, 3, 4),
    "all_five": (0, 1, 2, 3, 4),
    "all_three": (0, 1, 2),
}


def run(pin, fit):
    issue = grade.issue
    freeze = grade.retrieval_occupancy_grade.freeze
    prices, proof, menu, values, scale = freeze(issue, pin, fit, 0)
    original, prior, old, baseline, offset = freeze(grade.ion_decoder_issue, grade.REFERENCE, grade.FIT, 0)
    require(
        proof["arms"] == ["naive", "rank", "adaptive"]
        and prior["arms"] == ["free", "tied"]
        and menu.sha256 == old.sha256
        and scale == offset
        and np.array_equal(baseline[0], values[0]),
        "changed raw controls",
    )
    old_grade = grade.retrieval_occupancy_grade
    receipt = old_grade.read_receipt(old_grade.reference.trainer.ROOT / "grade.json", old_grade.PREVIOUS)
    extra, meta, original_menu, past, amount = freeze(
        old_grade.reference, receipt["issued"], receipt["fit"], 1
    )
    require(
        meta["arms"] == ["broad", "duplex"]
        and original_menu.sha256 == menu.sha256
        and amount == scale
        and np.array_equal(values[0], past[0]),
        "old mismatch",
    )
    c = grade.catalogue_replay.prepare(grade.lab.judge.CONTROL)
    labels = grade.rel_issue_grade.attach(menu)
    require(
        np.array_equal(c.family, labels.family) and np.array_equal(menu.owners, c.bank.owners), "owner order"
    )
    displaced = grade.lab.frozen.rotate(c.keys, c.bank.group)
    counts = []
    positions = []
    raw = np.empty(prices.shape[1], np.float32)
    rows = (original[0], prices[1], prices[2], extra[0], original[1])
    bank, layout = issue.kernel.open_bank()
    valid = menu.valid
    local = menu.sid - bank.rep_start[bank.group, None]
    require(((~valid) | ((local >= 0) & (local < np.diff(layout.scores)[:, None]))).all(), "literal bounds")
    address = (layout.scores[:-1, None] + local)[valid]
    for name, terms in MIXES.items():
        raw[:] = rows[terms[0]]
        for a in terms[1:]:
            raw += rows[a]
        raw /= len(terms)
        for matrix in (prices, original, extra):
            issue.kernel.stream.release_pages(matrix)
        counts.append(grade.lab.ranks(c, raw, displaced)[0][0])
        z = values[0].copy()
        z[valid] += scale * (raw[address] - menu.scores[valid])
        if name == "free":
            require(np.array_equal(z, baseline[1]), "wrong reader control")
        positions.append(grade.rel_reader_grade.positions(z, labels.target)[0])
    del raw
    found = c.answers >= 0
    metrics = grade.retrieval_subspaces_grade.credit(np.stack(counts, axis=1), found)
    require((~found).sum() == 446 and abs(metrics["rr25"][:, 0].mean() - 0.61326) < 5.1e-6, "old baseline")
    reader = np.stack(positions, axis=1)
    metrics.update({f"reader_{k}": reader[:, :, i] for i, k in enumerate(grade.lab.judge.METRICS)})
    cells = {}
    masks = grade.strata(c)
    for k in ("all", "clear", "outside_fit_inventory", "close"):
        use = masks[k]
        cells[k] = grade.paired.summarize(
            tuple(MIXES), c.family[use], {m: x[use] for m, x in metrics.items()}
        )
    return dict(
        cells=cells,
        duplex=old_grade.PREVIOUS,
        issue=pin,
        fit=fit,
        reference=grade.REFERENCE,
        code=digest(__file__),
        grader=digest(grade.__file__),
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
    path = grade.trainer.ROOT / "diversity.json"
    with path.open("x") as f:
        json.dump(result, f, allow_nan=False, indent=2)
    print(path, digest(path), result["process"], result["scope"])
