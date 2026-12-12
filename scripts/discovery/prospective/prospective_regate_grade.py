"""Score authenticated conditional odds on two previously exposed raw controls."""

from __future__ import annotations

import argparse
import json

import numpy as np

from casmi import usage
from scripts.discovery import deployment_regate_grade as gate
from scripts.discovery import observed_context_grade as common
from scripts.discovery import observed_event_grade as previous
from scripts.discovery import prospective_native_grade as native
from scripts.discovery import prospective_regate_issue as issue
from scripts.discovery.prospective_frame import require, sha

PIN = "8378c12466740a5e84a10d6f59429505fd57aaeadff28d5ab259a62efae9ee1f"
CONTROL = {
    "history": "e99758615ca82d6ce109d98a00b7446dc47282bbe651f33e71e28ac316d3af6c",
    "prospective": "ea788c9abf99db8c9f45bdb8a5f999365eb382d5be403882276a805071ba06f8",
}


def variable_intervals(family, delta, kept, *, draws=8192):
    """Conditional-mean differences over different retained sets, sharing family draws."""
    require(
        delta.ndim == 2
        and kept.shape == delta.shape
        and len(family) == len(delta)
        and kept.dtype == bool
        and kept.any(0).all()
        and np.isfinite(delta).all()
        and not np.any(delta[~kept]),
        "invalid conditional sample",
    )
    cluster = np.unique(family, return_inverse=True)[1]
    n = int(cluster.max()) + 1
    total = np.column_stack([np.bincount(cluster, v) for v in delta.T])
    count = np.column_stack([np.bincount(cluster, v) for v in kept.T])
    means = total.sum(0) / count.sum(0)
    scores = np.empty((draws, len(means)))
    state = np.random.default_rng(38015)
    for i in range(0, draws, 64):
        m = min(64, draws - i)
        pick = state.integers(n, size=(m, n)) + n * np.arange(m)[:, None]
        weight = np.bincount(pick.ravel(), minlength=m * n).reshape(m, n).astype(float)
        denominator = weight @ count
        require((denominator > 0).all(), "empty bootstrap support")
        scores[i : i + m] = (weight @ total) / denominator
    scale = scores.std(0, ddof=1)
    z = np.zeros_like(scores)
    np.divide(np.abs(scores - means), scale, out=z, where=scale > 1e-14)
    radii = np.quantile(z.max(1), 0.95) * scale
    return (
        means,
        np.quantile(scores, [0.025, 0.975], axis=0).T,
        np.column_stack([means - radii, means + radii]),
    )


def attach(role, arrays):
    require(role in CONTROL, "unauthorized role")
    released, _, labels, anchor = gate.attach(role, issue.reader.support.ORDER)
    old = native.check(issue.reader.ROOT.parent / role / "report.json", CONTROL[role])
    require(
        old["truth"] == anchor["truth"]
        and old["family"] == anchor["family"]
        and old["owners"] == anchor["owners"]
        and old["issuer"] == issue.READER
        and old["density"] == issue.SHIFT
        and not old["allow_evaluation"],
        "changed earlier reader controls",
    )
    targets = {}
    for arm in issue.reader.ARMS:
        m = released[arm][0]["products"]
        require(issue.support(m) == issue.support(arrays[0][role][arm][0]["products"]), "misaligned slots")
        targets[arm] = previous.grade.target_slots(m, labels)
    return labels, targets, old


def evaluate(role, labels, targets, matrices, contrasts):
    rr, costs, reached, details, firsts = {}, {}, {}, {}, {}
    cells = {k: v for k, v in labels.cells.items() if v.any()}
    for name, m, prices in matrices:
        arm = name.split(".")[0]
        selected = targets[arm]
        live = selected < m.sid.shape[1]
        ref = targets["structure"] < m.sid.shape[1]
        outcome = previous.grade.outcome(m, selected, prices)
        rr[name] = value = outcome["rr"]
        firsts[name] = first = outcome["rank"] == 1
        require(not np.any(value[~live]), "unreachable target received credit")
        reached[name] = live
        costs[name] = np.zeros(len(selected))
        costs[name][live] = native.nll(m, selected, prices)
        cohort = dict(common=live & ref, new=live & ~ref, pruned=~live & ref, neither=~live & ~ref)
        details[name] = dict(
            first=int(first.sum()),
            kept=int(live.sum()),
            nll=float(costs[name][live].mean()),
            cells={k: float(value[v].mean()) for k, v in cells.items()},
            reach={k: dict(n=int(v.sum()), total_rr=float(value[v].sum())) for k, v in cohort.items()},
        )
    points, bars = common.intervals(role, labels.family, labels.cells, rr, contrasts)
    delta = np.column_stack([costs[a] - costs[b] for a, b in contrasts])
    require(all(np.array_equal(reached[a], reached[b]) for a, b in contrasts), "unequal likelihood support")
    kept = np.column_stack([reached[a] for a, b in contrasts])
    mean, ci, limits = variable_intervals(labels.family, delta, kept)
    for j, (a, b) in enumerate(contrasts):
        bars[f"{a} - {b}"].update(
            rescued=int((firsts[a] & ~firsts[b]).sum()),
            lost=int((~firsts[a] & firsts[b]).sum()),
            nll_delta=dict(delta=float(mean[j]), ci95=ci[j].tolist(), simultaneous95=limits[j].tolist()),
        )
    return dict(rr=points, contrasts=bars, arms=details, counts={k: int(v.sum()) for k, v in cells.items()})


def grade(role):
    cfg = native.check(issue.ROOT / "issue.json", PIN)
    require(cfg["binding"] == issue.binding() and set(cfg["reports"]) == set(CONTROL), "changed registration")
    arrays = issue.inputs()
    require(issue.describe(arrays, role) == cfg["reports"][role], "score digest mismatch")
    labels, targets, old = attach(role, arrays)
    pairs = []
    for prefix in issue.CONFIGS:
        tag = ".".join(prefix)
        pairs.extend((tag + "." + arm, tag + ".unchanged") for arm in ("half", "cross"))
    result = evaluate(role, labels, targets, issue.matrices(arrays, role), pairs)
    for arm, reader, offset in issue.CONFIGS:
        expected = old["shifts"][f"{arm}.{'raw' if offset == 'none' else offset}.{reader}"]
        require(
            abs(expected - result["rr"][f"{arm}.{reader}.{offset}.unchanged"]) < 1e-12, "different earlier RR"
        )
    return dict(role=role, pin=PIN, control=CONTROL[role], script=sha(__file__), **result, **issue.BOUNDS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=issue.ROLES)
    role = parser.parse_args().role
    path = issue.ROOT / (role + "_grade.json")
    require(not path.exists(), "existing grade")
    with usage.Scope() as scope:
        report = grade(role)
    report.update(scope=scope.report(), process=usage.process())
    with path.open("x") as f:
        f.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(
        sha(path), report["contrasts"]["balanced.like.D.half - balanced.like.D.unchanged"], report["process"]
    )
