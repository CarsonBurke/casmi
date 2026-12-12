"""Grade the preregistered fixed support partition on the existing released slots."""

from __future__ import annotations

import json

import numpy as np

from casmi import usage
from scripts.discovery import observed_innovation_grade as previous
from scripts.discovery import observed_support_innovation as issued
from scripts.discovery import selection_prior_grade as auth
from scripts.discovery.refit_model_data import digest, require

PIN = "d8c2dfac3215fe6fe728719bc4cf80c147e1ca7da6946fda30b9a0118f3f15ff"
CONTROL = {
    "history": "c49aee7184b4815d8867f06c87d3e609ed6135ed437e3ca3d72500608e245363",
    "prospective": "042b3df856c79a0840557faa31a223a2ac46cb1f6da7bd4393d8b772a647d64d",
}


def statistics(family, values):
    """Family intervals for every registered comparison, separately for each estimand."""
    n = len(family)
    if not n:
        return dict(n=0)
    means = {k: float(v.mean()) for k, v in values.items()}
    matrix = np.column_stack([values[a] - values[b] for a, b in issued.PAIRS])
    require(len(matrix) == n and np.isfinite(matrix).all(), "unpaired responses")
    paired = {}
    if len(np.unique(family)) > 1:
        point, sim = auth.intervals(family, matrix[..., None], draws=8192)
        for j, (a, b) in enumerate(issued.PAIRS):
            paired[a + " - " + b] = dict(
                delta=float(matrix[:, j].mean()), ci95=point[j, 0].tolist(), simultaneous95=sim[j, 0].tolist()
            )
    return dict(n=n, means=means, paired=paired)


def competition(m, signature, prices, target, clusters):
    i = np.flatnonzero(target < m.sid.shape[1])
    t = target[i]
    family = clusters[i]
    index = np.arange(len(i))
    active = m.valid[i]
    same = active & (m.groups[i] == m.groups[i, t, None])
    covered = same & (signature[i] == signature[i, t, None])
    require(covered[index, t].all(), "missing reference support")
    other = same.copy()
    other[index, t] = False
    contrasts = {}
    structure = {}
    within = {}
    classes = {}
    binary = {}
    for k, z in prices.items():
        gap = z[i] - z[i, t, None]
        structure[k] = np.logaddexp.reduce(np.where(same, gap, -np.inf), axis=1)
        within[k] = np.logaddexp.reduce(np.where(covered, gap, -np.inf), axis=1)
        classes[k] = structure[k] - within[k]
        binary[k] = np.logaddexp(0.0, gap)
        require((classes[k] >= -1.0e-10).all(), "negative class loss")
    for base, _, _ in issued.FAMILIES:
        require(
            np.allclose(within[base + "_class"], within[base + "_matched"], rtol=0, atol=1.0e-10)
            and np.allclose(classes[base + "_matched"], classes[base], rtol=0, atol=1.0e-10),
            "incorrect allocation of class probability",
        )
    for kind, v in (("structure", structure), ("within", within), ("classes", classes)):
        contrasts[kind] = statistics(family, v)

    def restrict(mask, scores):
        return statistics(family[mask], {k: x[mask] for k, x in scores.items()})

    for label, keep in (("same", covered & other), ("different", other & ~covered)):
        has = keep.any(1)
        count = keep.sum(1)
        pairs = {k: np.sum(np.where(keep, v, 0.0), axis=1) / np.maximum(count, 1) for k, v in binary.items()}
        strongest = np.where(keep, prices["scalar"][i], -np.inf).argmax(1)
        hardest = {k: v[index, strongest] for k, v in binary.items()}
        contrasts[label + "_mean_pair"] = restrict(has, pairs)
        contrasts[label + "_mean_pair"]["pairs"] = int(count.sum())
        contrasts[label + "_strongest_pair"] = restrict(has, hardest)
    for anchor, _, _ in issued.FAMILIES:
        s = prices[anchor][i]
        choice = np.where(other, s, -np.inf).argmax(1)
        eligible = other.any(1)
        tied = covered[index, choice]
        top = np.argsort(np.where(same, -s, np.inf), axis=1, kind="stable")[:, :2]
        both = eligible & (top == t[:, None]).any(1)
        strongest = {k: v[index, choice] for k, v in binary.items()}
        for label, mask in (("same", tied), ("different", ~tied)):
            prefix = anchor + "_" + label
            contrasts[prefix + "_structure"] = restrict(eligible & mask, structure)
            contrasts[prefix + "_within"] = restrict(eligible & mask, within)
            contrasts[prefix + "_classes"] = restrict(eligible & mask, classes)
            contrasts[prefix + "_top_two"] = restrict(both & mask, strongest)
    return contrasts


def assess(role, m, signature, scores, signed):
    path = issued.issued.ROOT / (role + "_grade.json")
    require(digest(path) == CONTROL[role], "changed exposed grade")
    ref = json.loads(path.read_bytes())
    require(ref["grade_pin"] == issued.PIN, "different prior release")
    target = signed["target"]
    family = signed["family"]
    masks = {k.removeprefix("cell_"): v for k, v in signed.items() if k.startswith("cell_")}
    masks["other"] = ~masks["tims"]
    rows = auth.common.outcomes(scores, m, target)
    rr = {k: v["rr"] for k, v in rows.items()}
    points, intervals = auth.common.intervals(role, family, masks, rr, issued.PAIRS)
    tests = competition(m, signature, scores, target, family)
    for k in ("scalar", "half", "conditional_scalar", "conditional"):
        require(
            abs(points[k] - ref["prices"]["products." + k]) < 1.0e-12
            and abs(
                tests["structure"]["means"][k] - ref["details"]["all"]["products"]["scores"][k]["structure"]
            )
            < 1.0e-10,
            "different exposed reference",
        )
    cells = {}
    for label, mask in masks.items():
        if mask.any():
            cells[label] = dict(n=int(mask.sum()), rr={k: float(v[mask].mean()) for k, v in rr.items()})
    print(role, points, intervals["scalar_class - scalar"], tests["structure"]["means"], flush=True)
    return dict(points=points, intervals=intervals, competition=tests, cells=cells)


def main():
    sealed = issued.load(PIN)
    require(tuple(sealed) == tuple(CONTROL), "incomplete issue")
    exposed = auth.grade_keys()
    results = {r: assess(r, *values, exposed[r][0]) for r, values in sealed.items()}
    return dict(
        pin=PIN,
        previous=CONTROL,
        judge=auth.JUDGE,
        program=digest(__file__),
        helpers={x.__name__: digest(x.__file__) for x in (previous, issued, auth, auth.common)},
        draws=8192,
        results=results,
        allow_promotion=False,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        report = main()
    report.update(usage=usage.process(), scope=scope.report())
    path = issued.ROOT / "grade.json"
    with path.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(digest(path), report["usage"], report["scope"])
