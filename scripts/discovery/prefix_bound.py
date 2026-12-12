"""Upper bounds on all monotone head-contrast merges. No policy can be selected."""

import json

import numpy as np

from casmi import usage
from scripts.discovery import ion_residual_oracle as oracle
from scripts.discovery import prefix_coverage as base
from scripts.discovery.frontier_real import require

PIN = "8578c1c3d85356d30f7440f4409643af5b340143a1e4af58ed1e9fc4ae848013"


def monotone(x, values):
    """Return the exact maximal value of a monotone binary decision on both inputs."""
    # Preserve input ties. The archived optimizer expects negative second
    # arguments for actionable interventions and increasing DB confidence.
    y = np.unique(x[:, 1], return_inverse=True)[1]
    return oracle.monotone(-x[:, 0], -1 - y, values)


def upper(outcomes, x, weights, depth):
    """Maximize each slot increment separately, a relaxation after rank one."""
    width = depth * (depth + 1) // 2
    local = np.diff(outcomes[:, width : width + depth + 1], axis=1) * weights[:, None]
    return sum(monotone(x, row) for row in local.T)


def measure(d):
    c = base.coverage(d["counts"], d["sizes"])
    db = base.grade.credit(d["counts"][:, 0])
    best = base.credit(c, d["oracle"])
    fill = base.credit(c, np.zeros_like(d["oracle"]))
    missing = d["missing"]
    x = d["x"]
    out = {}
    for name, p in base.PRIORS.items():
        w = np.where(missing, p / missing.sum(), (1 - p) / (~missing).sum())
        overflow = w @ (fill - db)
        report = {}
        for label, axes in dict(raw=[0, 0], concentration=[1, 1], joint=[0, 1]).items():
            v = np.array([upper(c, x[:, axes], w, k) for k in range(1, base.K + 1)])
            report[label] = dict(
                first=float(v[0] + overflow[1]),
                missing_first_equiv=float((v[0] + overflow[1]) * missing.sum() / p),
                rr=float(v @ base.WEIGHT + overflow[0]),
            )
        report["oracle"] = (w @ (best - db)).tolist()
        report["spill"] = overflow.tolist()
        require(
            all(
                report["joint"][key] + 1e-12 >= max(report[k][key] for k in ("raw", "concentration"))
                for key in ("first", "rr")
            )
            and report["joint"]["first"] <= report["oracle"][1] + 1e-12,
            "invalid relaxation",
        )
        out[name] = report
    return out


if __name__ == "__main__":
    with usage.Scope() as scope:
        doc = json.loads(base.grade.verified(base.ROOT / "grade.json", PIN).read_bytes())
        require(
            doc["code"] == base.grammar.digest(base.__file__)
            and doc["source"] == base.PARENT
            and doc["allow_promotion"] is False,
            "changed prefix controls",
        )
        with np.load(
            base.grade.verified(base.ROOT / "prefix.npz", doc["payload"]), allow_pickle=False
        ) as payload:
            result = measure(dict(payload))
    print(json.dumps(result, allow_nan=False))
    print(usage.process(), scope.report())
