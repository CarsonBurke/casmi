"""Compare direct generated-graph prices to conditional site probabilities on held FIT."""

import numpy as np
from scipy.special import logsumexp

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import inverse_writer as io
from scripts.discovery import novel_absolute as energy
from scripts.discovery import novel_site_grade as conditional
from scripts.discovery.frontier_real import require
from scripts.discovery.rotation_grade_issue import read_receipt

PIN = "11e6dbc05a1f5e6ba824659a4eebe4d9e180e03ea36dad03b59137b9f1c1c3bd"
BASE = "3fab9eb47c71c996c2e9494dca8723f5b198c10f0ee0ec973e13279125288990"
ROOT = energy.ROOT
ARMS = (*energy.law.DIRECT, "primary", "reference")
CONTRASTS = tuple((i, j) for j in (5, 6) for i in range(5)) + ((1, 0), (2, 1), (3, 1), (3, 2))
mix = energy.mix


def evaluate(q, a, x, y):
    doc = read_receipt(conditional.ROOT / "read.json", BASE)
    require(
        doc["issue"] == conditional.ISSUE and doc["targets"] == conditional.TARGETS,
        "different support controls",
    )
    with np.load(checked(conditional.ROOT / "values.npz", doc["sha"]), allow_pickle=False) as prev:
        prior = prev["values"][:, [mix.PRIMARY, 0]]
    assigned = y["assigned"]
    values = np.zeros((len(assigned), len(ARMS), 4), float)
    values[:, -2:] = prior
    for u in range(0, len(assigned), 32):
        rows = slice(u, u + 32)
        ptr = q["boundary"][u : u + 33]
        start, end = ptr[0], ptr[-1]
        scores = energy.law.direct(a, x, q["degree"], q["reference"], start, end)
        ptr = ptr - start
        # Only reached rows require candidate ranks.
        for j in np.flatnonzero(assigned[rows] >= 0):
            sl = slice(*ptr[j : j + 2])
            scores[sl] -= logsumexp(scores[sl], axis=0)
        values[rows, :-2] = conditional.outcomes(dict(boundary=ptr), assigned[rows] - start, scores)
    return values


def issue():
    _, a = energy.load(PIN)
    _, q = mix.physical.load(mix.PHYSICAL)
    _, desc = mix.fit.inputs.load(mix.fit.FACTORS)
    _, y = mix.fit.labels.load(conditional.TARGETS)
    require(np.array_equal(desc["ptr"], q["ptr"]), "misaligned operation costs")
    values = evaluate(q, a, desc["features"], y)
    degree = q["degree"][y["assigned"]]
    deterministic = np.bincount(q["owner"][(q["width"] > 1) & (y["hit"] >= 0)], minlength=len(degree)) == 0
    reports = {}
    for name, indexed in (("unlisted", False), ("omitted", True)):
        selected = (y["indexed"] == indexed) & (y["assigned"] >= 0)
        r = conditional.summarize(values[selected], y["family"][selected], CONTRASTS)
        r["strata"] = conditional.strata(values, selected, degree, deterministic)
        reports[name] = r
    path = ROOT / "values.npz"
    with path.open("xb") as f:
        np.savez(f, values=values)
    return dict(
        energy=PIN,
        reference=BASE,
        arms=list(ARMS),
        contrasts=[list(t) for t in CONTRASTS],
        endpoints=list(conditional.ENDPOINTS),
        sha=io.digest(path),
        operator=io.digest(__file__),
        reports=reports,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        result = issue()
    result.update(scope=scope.report(), process=usage.process())
    for name, r in result["reports"].items():
        print(name, r["n"], np.round(r["means"], 6), np.round(np.array(r["simultaneous"])[:5, 1], 6))
        print("deterministic", np.round(np.array(r["strata"]["deterministic"]["means"])[:, 1], 5))
    print(result["scope"], result["process"])
    io.stamp(ROOT / "read.json", result)
