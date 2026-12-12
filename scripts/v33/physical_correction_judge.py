"""One signed read of a frozen physical correction on training-only component fold zero."""

from __future__ import annotations

import json

import numpy as np

from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.usage import Scope, process
from scripts.v33 import physical_correction as pc
from scripts.v33 import physical_correction_fit as fit

MODEL_SHA = "82065f5997e7d04b5d74f5dca0d0a2ab6b3efaaccbb64a328a7fe96e2bf727eb"
REPORT = fit.ROOT / "held.json"
DRAWS = 4096


def measures(score):
    """Positive x-y is correct on s, negative on t. Neither side affects the other's call."""
    z = np.asarray(score).reshape(-1, 2) * np.array([1.0, -1.0])
    require(np.isfinite(z).all(), "nonfinite margin")
    credit = (z > 0) + 0.5 * (z == 0)
    return {
        "single": credit.mean(1),
        "both": (z > 0).all(1).astype(float),
        "exchange": (z.sum(1) > 0).astype(float),
        "ties": (z == 0).mean(1),
        "nll": np.logaddexp(0, -z).mean(1),
        "s": credit[:, 0],
        "t": credit[:, 1],
    }


def intervals(values, components, draws=DRAWS):
    """Sample formula-skeleton components with replacement, retaining all paired rows."""
    _, ids = np.unique(components, return_inverse=True)
    n = int(ids.max()) + 1
    sums = np.column_stack([np.bincount(ids, weights=x) for x in values.T] + [np.bincount(ids)])
    rng = np.random.default_rng(412)
    samples = []
    for start in range(0, draws, 128):
        b = min(128, draws - start)
        which = rng.integers(n, size=(b, n)) + np.arange(b)[:, None] * n
        total = np.bincount(which.ravel(), minlength=b * n).reshape(b, n) @ sums
        samples.append(total[:, :-1] / total[:, [-1]])
    return np.quantile(np.vstack(samples), [0.025, 0.975], axis=0).T


def grade(scores, counts, components, mask):
    sub = {a: measures(v.reshape(-1, 2)[mask]) for a, v in scores.items()}
    report = {
        "pairs": int(mask.sum()),
        "components": len(np.unique(components[mask])),
        "incidence": fit.incidence(counts, mask),
        "scores": {a: {k: float(v.mean()) for k, v in b.items()} for a, b in sub.items()},
    }
    # Primary contrast, treatment controls and within-model pathway checks
    # use the same bootstrap draws, preserving dependence across arms.
    row = sub["conditional"]
    changes = {}
    values = []
    for name, base in sub.items():
        if name == "conditional":
            continue
        credit = np.column_stack([row[k] - base[k] for k in ("s", "t")])
        effect = {"rescue": float(credit.clip(min=0).sum()), "damage": float(-credit.clip(max=0).sum())}
        changes[name] = effect
        values.extend(row[k] - base[k] for k in ("single", "both", "exchange"))
    delta = np.column_stack(values)
    ci = iter(intervals(delta, components[mask]))
    mean = iter(delta.mean(0))
    for data in changes.values():
        for key in ("single", "both", "exchange"):
            data[key] = [float(next(mean)), *next(ci).tolist()]
    report["conditional_minus"] = changes
    return report


def scores_and_removals(model, names, x):
    scores = pc.predict(model, names, x)
    idx = pc.arm_indices(names, "conditional")
    z = (x / np.asarray(model["scale"])).clip(-8, 8)[:, idx]
    beta = np.asarray(model["arms"]["conditional"]["beta"])
    cols = np.asarray(names)[idx]
    for group in ("shared", "unique"):
        keep = np.array([not k.startswith("conditional." + group + ".") for k in cols])
        scores["drop_" + group] = scores["raw"] + z[:, keep] @ beta[keep]
    return scores


def judge():
    from casmi.cache import release_random
    from casmi.molstore import MolStore, mol_cache
    from scripts.v33.ion_direction_read import strata

    require(not REPORT.exists(), "held report already issued")
    model = json.loads(checked(fit.MODEL, MODEL_SHA).read_bytes())
    require(model["bindings"] == fit.bindings() and model["fit_pairs"] == 13646, "changed model binding")
    pairs, obs, g, off = fit.read()
    p, idx = fit.split(pairs, True)
    require(
        len(p) == 3204 and p["component"].n_unique() == 1190 and (np.diff(off)[idx] > 0).all(),
        "changed local holdout",
    )
    names, x, counts, swaps = fit.extract(obs, g, off, idx)
    scores = scores_and_removals(model, names, x)
    # All predictions have been issued before computing retrospective strata.
    groups = strata(p, MolStore(mol_cache()))
    release_random()
    weak = counts["weak"].reshape(-1, 4).sum(1) > 0
    unique = counts["positive"].reshape(-1, 4).sum(1) > 0
    groups.update(near_weak=groups["near"] & weak, near_no_positive=groups["near"] & ~unique)
    cells = {
        k: grade(scores, counts, p["component"].to_numpy(), mask) for k, mask in groups.items() if mask.any()
    }
    return dict(model_sha=MODEL_SHA, swaps=swaps, cells=cells)


if __name__ == "__main__":
    with Scope() as scope:
        report = judge()
    report.update(usage=process(), scope=scope.report())
    with REPORT.open("x") as f:
        json.dump(report, f, allow_nan=False, indent=2)
        f.write("\n")
    print(json.dumps({"report": fit.digest(REPORT), "usage": report["usage"], "scope": report["scope"]}))
