"""Composition losses on addresses retained under both admission policies."""

import json

import numpy as np

from casmi import usage
from scripts.discovery import selection_competition as analysis
from scripts.discovery import selection_cross_grade as cross
from scripts.discovery import selection_prior_grade as auth
from scripts.discovery.refit_model_data import digest, require

PIN = "37e11efd2ca46b544ab09e7f06309e040f94f7a008edb1ef5609dd8bfacc4891"
GRADE = "f39bd9ac749a62868b8e84b8b3f0bda85d39bffbe719dd42a860daa5f9fc376e"
PAIRS = (
    ("admitted", "post"),
    ("new_density", "density"),
    ("new_both", "both"),
    ("both", "activity"),
    ("density", "native"),
    ("post", "pre"),
)


def component(previous, current, native, integrated):
    delta = current["loss"] - previous["loss"]
    recovered = current["same"] + current["rival"] - previous["same"] - previous["rival"]
    require(
        np.allclose(delta, recovered, rtol=0, atol=1e-10)
        and np.allclose(native, previous["loss"], rtol=0, atol=1e-10)
        and np.allclose(integrated, current["loss"], rtol=0, atol=1e-10),
        "partition accounting changed",
    )


def summaries(block, mask):
    result = {}
    for name, (original, updated) in block.items():
        if not mask.any():
            continue
        part = {}
        for side, x in (("removed", original), ("added", updated)):
            active = x["rival"][mask]
            ranked = np.sort(active)
            total = ranked.sum()
            part[side] = dict(
                means={k: float(v[mask].mean()) for k, v in x.items()},
                total=float(total),
                largest=float(ranked[-1]),
                share_largest_two=float(ranked[-2:].sum() / total) if total else None,
                fraction={
                    k: float(v[mask].sum() / total) if total else None
                    for k, v in x.items()
                    if k not in {"loss", "shared", "same", "rival"}
                },
            )
        d = (updated["loss"] - original["loss"])[mask]
        part.update(
            delta=float(d.mean()), positive=float(d.clip(min=0).sum()), negative=float(d.clip(max=0).sum())
        )
        result[name] = part
    return result


def assess(role, controls, counts, signed, old_grade):
    old, fresh, fixed, changed, reverse, take, base, added = controls
    n, k = old.sid.shape
    target = signed["target"]
    mask = target < k
    hit = np.flatnonzero(mask)
    true = old.groups[hit, target[hit]]
    new = np.full(n, k)
    new[hit] = reverse[hit, target[hit]]
    require((new[hit] >= 0).all() and np.array_equal(take[hit, new[hit]], target[hit]), "target moved")
    family = signed["family"]
    cells = {k.removeprefix("cell_"): v for k, v in signed.items() if k.startswith("cell_")}
    if "tims" in cells:
        cells["other"] = ~cells["tims"]
    cells["both_retained"] = mask
    rows = {**auth.common.outcomes(fixed, old, target), **auth.common.outcomes(changed, fresh, new)}
    rr = {k: x["rr"] for k, x in rows.items()}
    means, contrasts = auth.common.intervals(role, family, cells, rr, PAIRS)
    # No newly reached owner is labelled here. This is an isolated pressure effect.
    previous = old_grade["cells"]["retained_both"]
    require(
        not old_grade["primary"]["lost"]
        and len(hit) == previous["n"]
        and all(abs(v[mask].mean() - previous["scores"][k]["rr"]) < 1e-12 for k, v in rr.items()),
        "original overlap mismatch",
    )
    pairs = {}
    aggregate = {}
    for j, (a, b) in enumerate(PAIRS[:3]):
        prior = analysis.increment(old.groups[mask], base[j][mask], reverse[mask] >= 0, true, counts)
        post = analysis.increment(fresh.groups[mask], added[j][mask], take[mask] >= 0, true, counts)
        for m, arm, price, idx in ((old, b, fixed, target), (fresh, a, changed, new)):
            z = np.where(m.valid, price[arm], -np.inf)
            aggregate[arm] = auth.losses(z, np.arange(k) == idx[:, None], m.groups)[:, 1]
        component(prior, post, aggregate[b][mask], aggregate[a][mask])
        pairs[analysis.STAGES[j]] = (prior, post)
    detail = {}
    for key, cell in cells.items():
        if not cell.any():
            continue
        use = cell & mask
        contrast = cross.intervals(family, dict(rr=rr), cell, PAIRS)
        nll = cross.intervals(family, dict(composition=aggregate), use, PAIRS[:3])
        result = dict(
            n=int(cell.sum()),
            kept=int(use.sum()),
            credited=contrast,
            cost=nll,
            contributions=summaries(pairs, cell[mask]),
        )
        result["leaders"] = {
            f"{a} - {b}": dict(
                fixed=int(((rows[a]["rank"] == 1) & (rows[b]["rank"] != 1) & use).sum()),
                spoilt=int(((rows[a]["rank"] != 1) & (rows[b]["rank"] == 1) & use).sum()),
            )
            for a, b in PAIRS
        }
        detail[key] = result
    focus = detail["all"]["contributions"]["integrated"]["added"]
    print(role, contrasts["new_both - both"], focus, flush=True)
    return dict(points=means, contrasts=contrasts, cells=detail)


def grade():
    prepared, counts = analysis.load(PIN)
    before = analysis.metadata(analysis.signed.ROOT / "grade.json", GRADE)
    labels = auth.grade_keys()
    results = {
        role: assess(role, bundle, counts, labels[role][0], before["results"][role])
        for role, bundle in prepared.items()
    }
    return dict(
        issuer=PIN,
        checker=digest(__file__),
        authority=auth.JUDGE,
        baseline=GRADE,
        results=results,
        allow_promotion=False,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        result = grade()
    result.update(usage=usage.process(), scope=scope.report())
    path = analysis.ROOT / "grade.json"
    with path.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(digest(path), result["usage"], result["scope"])
