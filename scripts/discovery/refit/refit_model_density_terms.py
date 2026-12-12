"""Measure cancellation in the previously sealed Stage-A score components."""

from __future__ import annotations

import json

import numpy as np

from casmi import metric, usage
from scripts.discovery import isomer_grade as judge
from scripts.discovery import isomer_grade_control as prior
from scripts.discovery import refit_model_catalogue as stream
from scripts.discovery import refit_model_data as data
from scripts.discovery import refit_model_density as trial
from scripts.discovery import refit_model_density_grade as grade
from scripts.discovery import refit_model_grade as frozen
from scripts.discovery import refit_model_history_grade as previous

GRADE = "25d394c18966ed9720fb2be6b56681ca2da116aa49533bef53e4a97ed411d71b"
NAMES = ("native", "centered", "cos", "nb", "count", "residual")
PAIRS = ((3, 2), (4, 5), (4, 2))


def recover(scores):
    native, centered, cosine = np.asarray(scores, np.float64)
    return np.stack((native, centered, cosine, native - cosine, native - centered, centered - cosine))


def geometry(gram):
    var = gram.diagonal(axis1=1, axis2=2)
    out = {}
    for a, b in PAIRS:
        keep = (var[:, a] > 0) & (var[:, b] > 0)
        product = var[keep, a] * var[keep, b]
        correlation = gram[keep, a, b] / np.sqrt(product)
        ratio = 1 + 2 * gram[keep, a, b] / (var[keep, a] + var[keep, b])
        out[NAMES[a] + "_and_" + NAMES[b]] = dict(
            owners=int(keep.sum()),
            correlation=np.quantile(correlation, [0.1, 0.5, 0.9]).tolist(),
            variance_ratio=np.quantile(ratio, [0.1, 0.5, 0.9]).tolist(),
        )
    return out


def reduce_rows(control, rows):
    n = len(control.answers)
    counts = np.zeros((n, len(NAMES), 2), dtype=np.int32)
    counts[..., 0] = metric.MAX_RANK
    gram = np.empty((n, len(NAMES), len(NAMES)))
    for i, target in enumerate(control.answers):
        lo, hi = control.layout.scores[i : i + 2]
        values = recover(rows[:, lo:hi])
        if target >= 0:
            ref = values[:, target - control.layout.starts[i], None]
            higher, level = metric.place(values, ref)
            counts[i, :, 0] = higher.sum(1)
            counts[i, :, 1] = level.sum(1) - 1
        values -= values.mean(1, keepdims=True)
        gram[i] = values @ values.T
    scores = frozen.credit(*counts.reshape(-1, 2).T).reshape(n, len(NAMES), 3)
    means = scores.mean(0)
    return dict(
        mean={
            k: dict(zip(judge.METRICS, row.tolist(), strict=True))
            for k, row in zip(NAMES, means, strict=True)
        },
        native_less_nb=frozen.curve(scores[:, 0, 0] - scores[:, 3, 0], control.family),
        within=geometry(gram),
    )


def main():
    output = trial.ROOT / "terms.json"
    data.require(not output.exists(), "already analyzed")
    with usage.Scope() as scope:
        reference = prior.entry(trial.ROOT / "grade" / "grade.json", GRADE)
        proof = prior.entry(trial.ROOT / "scores.json", grade.PIN)
        data.require(reference["issue"] == grade.PIN and reference["controls"] == judge.CONTROL, "bad pins")
        rows = previous.checked(trial.ROOT / "scores.f32", (6, stream.COMPARISONS), proof["scores"])
        control = prior.prepare(judge.CONTROL)
        data.require(proof["binding"] == trial.binding(control.bank, control.layout), "changed axis")
        result = {}
        for lo, name in ((0, "m2"), (3, "wide")):
            result[name] = reduce_rows(control, rows[lo : lo + 3])
            for metric_name, arm in zip(NAMES[:3], trial.ARMS[lo : lo + 3], strict=True):
                data.require(
                    result[name]["mean"][metric_name] == reference["cells"]["all"]["scores"][arm],
                    "different original grades",
                )
    report = dict(
        cells=result,
        grade=GRADE,
        script=data.digest(__file__),
        process=usage.process(),
        scope=scope.report(),
        allow_promotion=False,
    )
    with output.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    print("Terms", data.digest(output), report["process"], result)


if __name__ == "__main__":
    main()
