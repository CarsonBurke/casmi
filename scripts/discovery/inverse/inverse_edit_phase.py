"""Apply matched cross-fitted calibration to every physical transport control."""

import numpy as np

from casmi import usage
from scripts.discovery import inverse_edit_isomers as study
from scripts.discovery.refit_model_data import digest, require

g = study.g
GRADE = "5c21187902062984ae4ed6e4fad993abf4d5391407b932a27f4c5ecf8a5fa1bf"
ARMS = g.RAW[1:]
PAIRS = tuple(("transport", b) for b in ARMS if b != "transport")


def run():
    doc = g.read_receipt(g.ROOT / "grade.json", GRADE)
    pin = doc["binding"]["treatment"]
    require(doc["binding"] == g.contract(pin, study.issue), "changed design")
    raw, _ = study.issue.load(pin)
    h, _, active = g.layout()
    g.attached(h, raw)
    lock = g.read_receipt(g.ROOT / "lock.json", doc["lock"])
    require(
        lock["binding"] == doc["binding"] and lock["eligible"] == g.io.sha(active.row),
        "different calibration",
    )
    held = np.load(g.checked(g.ROOT / "held.npy", lock["files"]["held.npy"]), mmap_mode="r")
    _, truth = g.donors.load(g.mix.fit.labels.LABEL)
    _, y = g.mix.fit.labels.load(g.judge.TARGETS)
    labels = truth["labels"][active.row]
    axis, covered, use = g.compact(active, labels)
    positive = labels[use]
    layout = study.groups(axis.owner, h["target"][axis.row], h["shift"][axis.row], positive)
    native = h["native"][active.row]
    full = native + h["evidence"][active.row, 1]
    records = {}
    scores = []
    for arm in ARMS:
        inputs = np.column_stack((full, raw[arm][active.row].astype(float) - native))
        prediction, fit = g.crossfit(h, active, inputs, y, labels)
        require(
            np.array_equal(held[:, 0], prediction[:, 0])
            and (arm != "transport" or np.array_equal(held, prediction)),
            "changed grade",
        )
        records[arm] = dict(hash=g.io.sha(prediction), models=fit)
        scores.append(prediction[use, 1])
    outcomes = []
    for z in scores:
        _, metrics = g.parent_metrics(h, axis, positive, z)
        fixed = study.metrics(z, axis.owner, positive, layout, metrics)
        outcomes.append(np.column_stack((metrics[:, 3], metrics[:, 0], fixed)))
    table = np.stack(outcomes, 1)
    results = {}
    for name, mask in g.populations(h, y).items():
        keep = mask[covered]
        results[name] = dict(
            means=table[keep].mean(0).tolist(),
            effects=g.comparisons(ARMS, PAIRS, y["family"][covered[keep]], table[keep]),
        )
    return dict(
        grade=GRADE,
        code=digest(__file__),
        isomers=digest(study.__file__),
        fits=records,
        arms=ARMS,
        pairs=PAIRS,
        metrics=("nll", "rr", *study.METRICS),
        panels=results,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        result = run()
    result.update(process=usage.process(), scope=scope.report())
    g.io.stamp(g.ROOT / "phase.json", result)
    print(result["process"], result["scope"])
