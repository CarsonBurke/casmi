"""Score the operator law only after every family-held half has been sealed."""

import numpy as np
from scipy.special import expit
from scipy.stats import rankdata

from casmi import usage
from scripts.discovery import inverse_writer as io
from scripts.discovery import novel_operator_fit as fit
from scripts.discovery import round_grade
from scripts.discovery.frontier_real import require

ROOT = fit.ROOT
PIN = "40bc3d024a4ea5866f3a45989ff64f1415c2bcbccc1b0ce559e190b4c1f26250"
ARMS = ("reference", *fit.law.ARMS)
PRIMARY = ARMS.index("product")
COMPARISONS = tuple((i, 0) for i in range(1, len(ARMS))) + tuple(
    (PRIMARY, ARMS.index(a)) for a in ("uniform", "event", "local", "natural", "omitted")
)


def ranking(family, values):
    pairs = np.array(COMPARISONS)
    contrast = values[:, pairs[:, 0]] - values[:, pairs[:, 1]]
    _, ci = round_grade.intervals(family, contrast, draws=4096)
    return dict(
        n=len(family),
        metrics=values.mean(0).tolist(),
        first=values[:, :, 3].sum(0).tolist(),
        paid=values[:, :, 4].sum(0).tolist(),
        delta=contrast.mean(0).tolist(),
        simultaneous=ci.tolist(),
    )


def calibration(family, truth, values, prior):
    z = np.column_stack((values, prior))
    p = expit(z)
    loss = np.logaddexp(0.0, z) - truth[:, None] * z
    width = values.shape[1]
    delta = loss[:, :width] - loss[:, width:]
    _, ci = round_grade.intervals(family, delta[..., None], draws=4096)
    n = int(truth.sum())
    rank = rankdata(z, method="average", axis=0)
    auc = (rank[truth].sum(0) - n * (n + 1) / 2) / (n * (len(truth) - n))
    return dict(
        n=len(truth),
        rate=truth.mean().item(),
        auc=auc.tolist(),
        predicted=p.mean(0).tolist(),
        brier=((p - truth[:, None]) ** 2).mean(0).tolist(),
        loss=loss.mean(0).tolist(),
        delta=delta.mean(0).tolist(),
        simultaneous=ci[:, 0, :].tolist(),
    )


def issue():
    doc, x = fit.load(PIN)
    _, q = fit.labels.physical.load(fit.labels.PIN)
    _, y = fit.labels.load(fit.TARGETS)
    assigned = y["assigned"]
    values = np.stack(
        [y["base"], *[fit.labels.evaluate(q, assigned, y["hit"], z) for z in x["score"]]], axis=1
    )
    require(np.isfinite(values).all(), "invalid measured values")
    support = assigned >= 0
    reports = {}
    for name, panel in dict(unlisted=~y["indexed"], omitted=y["indexed"]).items():
        row = panel & support
        reports[name] = dict(
            ranking=ranking(y["family"][row], values[row]),
            calibration=calibration(
                y["family"][panel], support[panel], x["reach"][:, panel].T, x["base"][:, panel].T
            ),
            isolated=(q["degree"][assigned[row]] == 1).sum().item(),
            by_degree={
                str(d): values[row & (np.minimum(3, q["degree"][assigned]) == d)].mean(0).tolist()
                for d in (1, 2, 3)
            },
        )
    path = ROOT / "values.npz"
    with path.open("xb") as f:
        np.savez(f, values=values)
    return dict(
        training=PIN,
        policy=fit.binding(),
        sha=io.digest(path),
        operator=io.digest(__file__),
        arms=list(ARMS),
        comparisons=[list(pair) for pair in COMPARISONS],
        reports=reports,
        worst_curvature=max(max(a["selection"]["trace"][2]) for a in doc["fits"]),
        mean_coefficient=x["theta"].mean(0).tolist(),
        coefficient_sd=x["theta"].std(0).tolist(),
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        result = issue()
    result.update(scope=scope.report(), process=usage.process())
    for name, report in result["reports"].items():
        print(name, "reached", report["ranking"]["n"], np.round(report["ranking"]["metrics"], 5))
        print("CI primary", np.round(report["ranking"]["simultaneous"][PRIMARY - 1], 6))
        print("calibration", report["calibration"])
    print(result["worst_curvature"], result["scope"], result["process"])
    io.stamp(ROOT / "read.json", result)
