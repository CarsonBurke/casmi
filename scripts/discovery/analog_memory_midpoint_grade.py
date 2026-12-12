"""Read already exposed outcomes on the exact, alias-resolved opportunity controls."""

from __future__ import annotations

import json

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import analog_memory_localization as prior
from scripts.discovery import analog_memory_midpoint as issue
from scripts.discovery import refit_model_data as data
from scripts.discovery import round_grade
from scripts.discovery.refit_model_data import require

PIN = "8138dd52841f4abfdd979873fc45617e561a506f018283e9d87c3bf39da33f8b"


def run(scope):
    x = issue.load(PIN)
    _, y = prior.grade.load(prior.GRADE)
    require(
        prior.grade.OUTPUT == issue.OUTPUT and issue.FACTORS == prior.FACTORS,
        "changed controls or decomposition",
    )
    by = {}
    for k in np.unique(x["codes"]):
        correct = np.isin(x[f"pos{k}"], y["hits"])
        by[k] = prior.grade.value.partial(x[f"off{k}"], x[f"price{k}"], correct)
    values = np.stack([by[j] for j in x["codes"]], axis=1)
    compare = [prior.grade.ARMS.index(k) for k in ("precursor", "opportunity")]
    require(np.array_equal(values[:, [0, 7]], y["writer"][:, compare]), "controls failed export check")
    rr = values[:, :, 0]
    eff = prior.attribution(rr)
    out = {}
    for role, names in (
        ("history", ("c3", "masked_np", "masked_e180", "v13_C1C2")),
        ("prospective", ("unindexed", "all")),
    ):
        for key in names:
            mask = y[role + "_subset_" + key]
            owner = y[role + "_owner"][mask]
            f = y[role + "_family"][mask]
            z = eff[owner]
            _, band = round_grade.intervals(f, z[:, :, None], draws=8192)
            delta = rr[owner, -1] - rr[owner, 0]
            result = dict(
                n=len(owner),
                families=len(np.unique(f)),
                mean=values[owner].mean(0).tolist(),
                mean_effect=z.mean(0).tolist(),
                sum_effect=z.sum(0).tolist(),
                joint=band[:, 0].tolist(),
                n_gain=int((delta > 0).sum()),
                n_loss=int((delta < 0).sum()),
                positive=z[delta > 0].sum(0).tolist(),
                negative=z[delta < 0].sum(0).tolist(),
                cross=float((rr[owner, 7] + rr[owner, 0] - rr[owner, 1] - rr[owner, 4]).mean()),
            )
            print(role, key, rr[owner][:, [0, 1, 4, 7]].mean(0), result["mean_effect"], result["joint"])
            out[role + "_" + key] = result
    summary = dict(
        issue=PIN,
        grade=prior.GRADE,
        controls=len(rr),
        code=data.digest(__file__),
        components=issue.FACTORS,
        output=out,
        promotion=False,
        scope=scope.report(),
        process=usage.process(),
    )
    path = issue.ROOT.parent / "midpoint.json"
    with path.open("x") as f:
        json.dump(summary, f, indent=2, allow_nan=False)
        f.write("\n")
    print(data.digest(path))


if __name__ == "__main__":
    with usage.Scope() as scope, threadpool_limits(limits=1):
        run(scope)
    print(usage.process(), scope.report())
