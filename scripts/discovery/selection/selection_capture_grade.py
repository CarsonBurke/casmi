"""Score the fixed registry-omission treatment, preserving the sealed identity decision."""

from __future__ import annotations

import json

import numpy as np

from casmi import usage
from scripts.discovery import selection_capture as issue
from scripts.discovery import selection_chemistry_grade as stats
from scripts.discovery import selection_prior_grade as auth
from scripts.discovery.refit_model_data import digest, require

PIN = "711ab51f566c8c80fca67041a2f13f268eca95c5c9b23e8dc2b895c1c24a5de4"


def rare_groups():
    market = issue.market
    grid = market.observed_search.catalogue()
    flags = np.load(market.lookup.ISO / "flags.npy", mmap_mode="r", allow_pickle=False)
    counts = issue.model.omissions(grid.off, grid.reps, flags, market.observed_search.exclusions("history"))
    require(counts[:, 1].sum() == 52, "changed single-list witnesses")
    return np.flatnonzero(counts[:, 1] > 0)


def grade():
    inputs = issue.load(PIN)
    rare = rare_groups()
    results = {}
    judge = auth.grade_keys()
    for role in issue.market.ROLES:
        g, scores = inputs[role]
        uncommon = np.any(np.isfinite(scores["base"][:, 128:]) & np.isin(g[:, 128:], rare), axis=1)
        detail, previous = judge[role]
        masks = {k.removeprefix("cell_"): v[~uncommon] for k, v in detail.items() if k.startswith("cell_")}
        detail = dict(detail, cell_rare=uncommon, cell_without_rare=~uncommon)
        measurements = auth.assess(role, g, scores, (detail, previous))
        ans = np.column_stack((detail["target"][:, None] == np.arange(128), detail["correct"]))
        measurements["calibration"] = {mode: stats.calibration(x, ans) for mode, x in scores.items()}
        rr = {
            "writer." + k: auth.writer.decompose(scores[k], ans, g, detail["known"])[0][~uncommon, 0]
            for k in ("capture", "base")
        }
        clean = auth.common.intervals(role, detail["family"][~uncommon], masks, rr, [issue.PRIMARY])
        measurements["exclude_rare"] = dict(n=int((~uncommon).sum()), prices=clean[0], contrast=clean[1])
        results[role] = measurements
        print(role, measurements["prices"], measurements["contrasts"][" - ".join(issue.PRIMARY)], flush=True)
    return dict(
        issuer=PIN,
        reader=digest(__file__),
        judge=auth.JUDGE,
        results=results,
        helpers={m.__name__: digest(m.__file__) for m in (auth, stats)},
        allow_promotion=False,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        report = grade()
    report.update(scope=scope.report(), usage=usage.process())
    path = issue.ROOT / "grade.json"
    with path.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(digest(path), report["usage"], report["scope"])
