"""Read one frozen family-disjoint verification cell after calibration was sealed."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np

from casmi import usage
from scripts.discovery import observed_transfer_grade as ranking
from scripts.discovery import prospective_calibrated_issue as issue
from scripts.discovery import prospective_calibrated_split as split
from scripts.discovery import refit_model_data as data
from scripts.discovery import round_grade
from scripts.discovery.prospective_frame import require, sha

PIN = "122c1103b7faf88f675b949013fbcefefa903a0429886a65d432aaf7cb551c74"


def pairs():
    return [
        (reader + "." + a, reader + "." + b)
        for reader in issue.physical.ARMS
        for a, b in (
            ("half", "unchanged"),
            ("no_public", "unchanged"),
            ("single", "unchanged"),
            ("single", "half"),
            ("triple", "unchanged"),
            ("triple", "half"),
        )
    ]


def verification():
    record = issue.read(issue.ROOT / "calibration.json", PIN)
    require(record["binding"] == issue.binding(), "changed calibration")
    menu, part, effects, receipt = issue.projection()
    held = part[part >= split.LEARN] == split.VERIFY
    scores = dict(issue.score(menu, effects, record["models"]))
    require(
        data.sha(menu.sid) == record["support"]
        and {k: data.sha(z) for k, z in scores.items()} == record["scores"],
        "wrong verification predictions",
    )
    target, family = issue.labels(part, split.VERIFY, receipt)
    require(
        len(target) == held.sum() and set(part[part == split.VERIFY]) == {split.VERIFY},
        "wrong validation axis",
    )
    m = SimpleNamespace(sid=menu.sid[held], groups=menu.groups[held])
    return m, target, family, {k: v[held] for k, v in scores.items()}


def outcomes(m, target, scores):
    row = np.flatnonzero(target < m.sid.shape[1])
    choice = target[row]
    own = m.groups[row] == m.groups[row, choice, None]
    results = {}
    for name, z in scores.items():
        value = ranking.outcome(m, target, z)
        mass = np.logaddexp.reduce(np.where(own, z[row], -np.inf), axis=1)
        all_mass = np.logaddexp.reduce(np.where(m.sid[row] >= 0, z[row], -np.inf), axis=1)
        value.update(nll=mass - z[row, choice], formula=all_mass - mass)
        results[name] = value
    for reader in issue.physical.ARMS:
        original = results[reader + ".unchanged"]
        for arm in ("half", *issue.MODELS):
            r = results[reader + "." + arm]
            require(
                np.allclose(original["formula"], r["formula"], rtol=0, atol=1e-10), "changed composition mass"
            )
    return results


def grade():
    m, target, family, scores = verification()
    hit = target < m.sid.shape[1]
    rows = outcomes(m, target, scores)
    estimates = {
        k: {field: float(r[field].mean()) for field in ("rr", "within", "nll", "formula", "first")}
        for k, r in rows.items()
    }
    contrasts = pairs()
    out = {}
    for a, b in contrasts:
        first, old = (rows[k]["rank"] == 1 for k in (a, b))
        out[a + " - " + b] = dict(
            rescued=int((first & ~old).sum()),
            lost=int((old & ~first).sum()),
            changed_top=int((rows[a]["top"] != rows[b]["top"]).sum()),
        )
    for metric in ("rr", "within", "nll"):
        d = np.column_stack([rows[a][metric] - rows[b][metric] for a, b in contrasts])
        ci, limits = round_grade.intervals(
            family[hit] if metric == "nll" else family, d[:, :, None], draws=8192
        )
        for j, (a, b) in enumerate(contrasts):
            out[a + " - " + b][metric] = dict(
                delta=float(d[:, j].mean()), ci95=ci[j, 0].tolist(), simultaneous95=limits[j, 0].tolist()
            )
    return dict(
        verification=len(family),
        retained=int(hit.sum()),
        families=len(np.unique(family)),
        scores=estimates,
        pairs=out,
        calibration=PIN,
        script=sha(__file__),
        **split.GRANTS,
    )


if __name__ == "__main__":
    path = issue.ROOT / "verification.json"
    require(not path.exists(), "already verified")
    with usage.Scope() as scope:
        result = grade()
    result.update(scope=scope.report(), process=usage.process())
    with path.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(sha(path), result["retained"], result["pairs"]["broad.half - broad.unchanged"], result["process"])
