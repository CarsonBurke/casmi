"""Read-only diagnostic of eight pre-issued v10 response corrections."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.usage import Scope, process
from scripts.v33 import physical_correction_judge as pc_judge
from scripts.v33 import response_balance as rb
from scripts.v33 import response_judge as judge

LOCK = "af5df12bf4fdd5e5ba6efbdc6bd39d96e1a1d4f978e64d8832e61752f0139508"
CONTROL = "031a36f63b8c9b9393a4b51006739646b47e348b239b98b15c6700be066a7417"
REPORT = rb.ROOT / "report.json"
CONTRASTS = (
    ("balance", "conditional"),
    ("assignment", "conditional"),
    ("joint", "conditional"),
    ("joint", "assignment"),
    ("raw_graph", "raw"),
    ("conditional_graph", "conditional"),
    ("balance", "raw"),
    ("retain", "raw"),
    ("conditional", "raw"),
)
FIELDS = ("single", "both", "exchange", "abs_intercept", "nll", "assignment_nll", "intercept_penalty")


def describe(data, components):
    stats = {k: judge.measures(v) for k, v in data.items()}
    report = {"pairs": len(components), "scores": {}, "deltas": {}}
    for name, s in stats.items():
        d = report["scores"][name] = {k: float(x.mean()) for k, x in s.items()}
        d["positive_same_choice"] = int(((s["exchange"] == 1) & (s["both"] == 0)).sum())
        d["both_wrong"] = int(((data[name][:, 0] < 0) & (data[name][:, 1] > 0)).sum())
    values = np.column_stack([stats[k][m] - stats[b][m] for k, b in CONTRASTS for m in FIELDS])
    limits = iter(pc_judge.intervals(values, components))
    means = iter(values.mean(0))
    for k, b in CONTRASTS:
        trial, ref = stats[k], stats[b]
        d = report["deltas"][f"{k}_minus_{b}"] = {
            name: [float(next(means)), *next(limits).tolist()] for name in FIELDS
        }
        delta = np.stack([trial[row] - ref[row] for row in ("single_s", "single_t")])
        d["recovered"] = float(delta.clip(min=0).sum())
        d["damaged"] = float(-delta.clip(max=0).sum())
        retained = (trial["exchange"] == 1) & (ref["exchange"] == 1)
        d["net_directions_retaining_positive"] = float(delta[:, retained].sum())
        d["assignment_sign_changes"] = int((trial["exchange"] != ref["exchange"]).sum())
    return report


def run():
    from casmi.cache import release_random
    from casmi.molstore import MolStore, mol_cache
    from scripts.v33.ion_direction_read import strata

    receipt = json.loads(checked(rb.ROOT / "receipt.json", LOCK).read_bytes())
    checked(rb.ROOT / "frozen.json", receipt["frozen"])
    p = pl.read_parquet(checked(rb.base.PAIRS, rb.base.PAIR_SHA)).filter(pl.col("fold") == 0)
    require(judge.roster_sha256(p) == judge.ROSTER and p.height == 3204, "Wrong diagnostics")
    ref = json.loads(checked(pc_judge.REPORT, CONTROL).read_bytes())
    with np.load(
        checked(rb.ROOT / "diagnostic.npz", receipt["diagnostic"]["sha256"]), allow_pickle=False
    ) as a:
        require(set(a.files) == set(rb.ARMS), "Missing reader")
        predicted = {k: a[k] for k in rb.ARMS}
    require(
        all(x.shape == (3204, 2) and np.isfinite(x).all() for x in predicted.values()),
        "Misaligned predictions",
    )
    groups = strata(p, MolStore(mol_cache()))
    release_random()
    components = p["component"].to_numpy()
    result = {}
    for name, mask in groups.items():
        local = {k: v[mask] for k, v in predicted.items()}
        for key in rb.STARTS:
            for metric, values in pc_judge.measures(local[key]).items():
                expected = ref["cells"][name]["scores"][key][metric]
                require(abs(float(values.mean()) - expected) < 1e-12, "Control changed")
        result[name] = describe(local, components[mask])
    return dict(groups=result, receipt=LOCK, grader=rb.base.digest(Path(__file__)), allow_promotion=False)


if __name__ == "__main__":
    require(not REPORT.exists(), "Already graded")
    with Scope() as scope:
        report = run()
    report.update(scope=scope.report(), usage=process())
    with REPORT.open("x") as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write("\n")
    print(rb.base.digest(REPORT), report["usage"], report["scope"])
    for name, d in report["groups"].items():
        print(name, {k: round(v["single"], 5) for k, v in d["scores"].items()})
