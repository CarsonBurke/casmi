"""Open only the fixed FIT targets after graph probabilities have been issued."""

import numpy as np

from casmi import metric, usage
from scripts.discovery import inverse_writer as io
from scripts.discovery import novel_site_mix as mix
from scripts.discovery import round_grade
from scripts.discovery.frontier_real import require
from scripts.discovery.unified_grade import credit

ROOT = mix.ROOT
ISSUE = "179e6614504070857c6cc9af593d172f6843c536c994043cec6c66f481f3e419"
ARMS = mix.ARMS + (("uniform", "uniform"),)
TARGETS = mix.fit.TARGETS
REFERENCE = "515cf74c5c942fa7a66831b0523227fee7581b65e18f50d85b4c2e6bc75dc74d"
CONTRASTS = tuple((mix.PRIMARY, j) for j in range(len(ARMS)) if j != mix.PRIMARY)
ENDPOINTS = ("graph_nll", "expected_rr", "expected_first", "expected_paid")


def outcomes(q, assigned, z):
    n, m = len(assigned), z.shape[1]
    require(z.shape[0] == q["boundary"][-1], "different graph support")
    counts = np.zeros((n, m, 2), np.int32)
    counts[..., 0] = metric.MAX_RANK
    losses = np.zeros((n, m, 1), float)
    for i in np.flatnonzero(assigned >= 0):
        a, b = q["boundary"][i : i + 2]
        t = assigned[i]
        require(a <= t < b, "foreign product")
        full = z[a:b].astype(float)
        truth = full[t - a]
        better, tie = metric.place(full, truth)
        require(
            tie[t - a].all() and np.isfinite(full).all() and np.max(np.abs(np.exp(full).sum(0) - 1)) < 2e-6,
            "invalid distribution",
        )
        counts[i, :, 0] = better.sum(0)
        counts[i, :, 1] = tie.sum(0) - 1
        losses[i, :, 0] = -truth
    return np.concatenate((losses, credit(counts)), axis=2)


def summarize(values, family, contrasts):
    i, j = np.array(contrasts).T
    delta = values[:, i] - values[:, j]
    _, band = round_grade.intervals(family, delta, draws=4096)
    return dict(
        n=len(values),
        means=values.mean(0).tolist(),
        totals=values.sum(0).tolist(),
        delta=delta.mean(0).tolist(),
        simultaneous=band.tolist(),
    )


def strata(values, mask, degree, always_single):
    groups = dict(
        one=degree == 1,
        two=degree == 2,
        many=degree >= 3,
        deterministic=always_single,
        flexible=~always_single,
    )
    return {
        k: dict(n=int((mask & m).sum()), means=values[mask & m].mean(0).tolist())
        for k, m in groups.items()
        if (mask & m).any()
    }


def run():
    _, z = mix.load(ISSUE)
    _, q = mix.physical.load(mix.PHYSICAL)
    _, y = mix.fit.labels.load(TARGETS)
    assigned = y["assigned"]
    active = assigned >= 0
    prior = mix.read_receipt(mix.fit.ROOT / "read.json", REFERENCE)
    require(prior["training"] == mix.OPERATOR, "different parent reference")
    with np.load(mix.checked(mix.fit.ROOT / "values.npz", prior["sha"]), allow_pickle=False) as f:
        old = f["values"][:, prior["arms"].index("uniform"), 1:5]
    values = np.concatenate((outcomes(q, assigned, z), old[:, None, :]), axis=1)
    degree = q["degree"][assigned]
    choices = (q["width"] > 1) & (y["hit"] >= 0)
    deterministic = np.bincount(q["owner"][choices], minlength=len(assigned)) == 0
    reports = {}
    for name, indexed in (("unlisted", False), ("omitted", True)):
        selected = (y["indexed"] == indexed) & active
        reports[name] = summarize(values[selected], y["family"][selected], CONTRASTS)
        reports[name]["strata"] = strata(values, selected, degree, deterministic)
        win = values[:, mix.PRIMARY, 1] - values[:, 0, 1]
        reports[name]["vs_native"] = [int((selected & t).sum()) for t in (win > 0, win < 0)]
    path = ROOT / "values.npz"
    with path.open("xb") as f:
        np.savez(f, values=values)
    return dict(
        issue=ISSUE,
        targets=TARGETS,
        reference=REFERENCE,
        arms=[list(t) for t in ARMS],
        contrasts=[list(t) for t in CONTRASTS],
        endpoints=list(ENDPOINTS),
        sha=io.digest(path),
        primary=mix.PRIMARY,
        operator=io.digest(__file__),
        reports=reports,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        result = run()
    result.update(scope=scope.report(), process=usage.process())
    for role, report in result["reports"].items():
        print(role, report["n"], np.round(report["means"], 6), report["vs_native"], flush=True)
        print("vs measured x native", np.round(report["simultaneous"][0], 6))
    print(result["scope"], result["process"])
    io.stamp(ROOT / "read.json", result)
