"""Public diagnostic only. Questions are exposed, never used as training pairs."""

from __future__ import annotations

import json

import numpy as np
from scipy.special import logsumexp

from casmi import usage
from scripts.discovery import selection_chemistry_issue as issue
from scripts.discovery import selection_prior_grade as auth
from scripts.discovery.refit_model_data import digest, require

PIN = "8adb8a5c0a30693a153483c0259b898a01cdeacb04ce8fe256145f4f63fffc83"


def calibration(z, truth):
    """Probability of a written winner conditional on truth being offered."""
    reached = (truth & np.isfinite(z)).any(1)
    row = np.flatnonzero(reached)
    x = z[row]
    actual = (truth[row, 128:] & np.isfinite(x[:, 128:])).any(1)
    total = logsumexp(x, axis=1)
    writing = logsumexp(x[:, 128:], axis=1) - total
    catalogue = logsumexp(x[:, :128], axis=1) - total
    prob = np.exp(writing)
    logcost = -np.where(actual, writing, catalogue)
    require(
        np.isfinite(logcost).all() and np.allclose(prob + np.exp(catalogue), 1),
        "nonfinite or incomplete calibration",
    )

    def region(mask):
        if not mask.any():
            return dict(n=0)
        return dict(
            n=int(mask.sum()),
            observed=int(actual[mask].sum()),
            mass=prob[mask].sum(),
            brier=((prob[mask] - actual[mask]) ** 2).mean(),
            nll=logcost[mask].mean(),
        )

    edges = np.array([0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99])
    bins = np.searchsorted(edges, prob, side="right")
    return dict(
        all=region(np.ones(len(x), bool)),
        generated=region(actual),
        catalogue=region(~actual),
        split=region(np.isfinite(writing) & np.isfinite(catalogue)),
        edges=edges.tolist(),
        levels=[region(bins == j) for j in range(len(edges) + 1)],
    )


def similarity(features, a, b):
    """Matching exact local environment-count mass, ignoring identical formula counts."""
    out = np.empty(len(a))
    for j in range(0, len(a), 4096):
        sl = slice(j, j + 4096)
        x = features[a[sl], 16:]
        y = features[b[sl], 16:]
        out[sl] = np.minimum(x, y).sum(1) / np.maximum(x, y).sum(1)
    require((out >= 0).all() and (out <= 1).all(), "invalid local overlap")
    return out


def compare_rivals(scores, info, features, truth):
    g, take, pub, independent = info
    base = scores["writer.base"]
    use = (take >= 0) & np.isfinite(base)
    right = use & truth
    hit = right.any(1)
    gold = right.argmax(1)
    row = np.arange(len(gold))
    within = use & hit[:, None] & ~right & (g == g[row, gold, None])
    i, j = np.nonzero(within)
    k = gold[i]
    close = similarity(features, take[i, j], take[i, k])
    same_db = (k < 128) & (j < 128)
    pairs = {
        arm.removeprefix("writer."): x[i, k] - x[i, j]
        for arm, x in scores.items()
        if arm.startswith("writer.")
    }
    pairs["selection"] = pairs["full"] - pairs["base"]
    pairs["public"] = pub[i, k] - pub[i, j]
    top = np.where(within, base, -np.inf).argmax(1)

    def summary(mask):
        out = dict(n=int(mask.sum()))
        if not out["n"]:
            return out
        owner, inv, counts = np.unique(i[mask], return_inverse=True, return_counts=True)
        weight = 1 / (len(owner) * counts[inv])
        out["owners"] = len(owner)
        out["overlap"] = float(weight @ close[mask])
        out["margins"] = {}
        for label, values in pairs.items():
            if label == "public" and not same_db[mask].all():
                continue
            d = values[mask]
            out["margins"][label] = dict(
                acc=float(weight @ ((d > 1e-10) + 0.5 * (np.abs(d) <= 1e-10))),
                gap=float(weight @ d),
                nll=float(weight @ np.logaddexp(-d, 0)),
            )
        return out

    return dict(
        all=summary(np.ones_like(i, bool)),
        db=summary(same_db),
        close=summary(close >= 0.7),
        close_db=summary((close >= 0.7) & same_db),
        close_written=summary((close >= 0.7) & (k >= 128)),
        within_written=summary((k >= 128) & (j >= 128)),
        db_clean=summary(same_db & independent[i]),
        top_rival=summary(j == top[i]),
        contested=summary((j == top[i]) & (np.abs(pairs["base"]) < 2.0)),
    )


def assess(role, reference, scores, info, features):
    labels, previous = reference
    family = labels["family"]
    group, _, _, independent = info
    masks = {k.removeprefix("cell_"): v for k, v in labels.items() if k.startswith("cell_")}
    masks["independent_offers"] = independent
    target = labels["target"]
    truth = np.column_stack((target[:, None] == np.arange(128), labels["correct"]))
    credits, chain, cost, controls, cal = {}, {}, {}, {}, {}
    for arm, z in scores.items():
        prefix = arm.split(".")[0]
        width = issue.WIDTHS[prefix]
        g = group[:, :width]
        answer = truth[:, :width]
        controls[arm] = prefix + ".base"
        credits[arm], chain[arm] = auth.writer.decompose(z, answer, g, labels["known"])
        cost[arm] = auth.losses(z, answer, g)
        if prefix == "writer":
            cal[arm] = calibration(z, truth)
    pairs = [(a, b) for a, b in controls.items() if a != b]
    rr = {k: v[:, 0] for k, v in credits.items()}
    prices, contrasts = auth.common.intervals(role, family, masks, rr, pairs)
    require(
        abs(prices["writer.base"] - previous[auth.issue.WRITER]) < 1e-12
        and abs(prices["catalogue.base"] - previous["independent"]) < 1e-12,
        "wrong existing score",
    )
    # Include the original population weights and no filtering in primary reads.
    strict = {k: v[independent] for k, v in masks.items()}
    clean = auth.common.intervals(
        role, family[independent], strict, {k: v[independent] for k, v in rr.items()}, pairs
    )
    cells = {k: auth.summary(v, family, credits, cost, chain, controls) for k, v in masks.items() if v.any()}
    rivals = compare_rivals(scores, info, features, truth)
    return dict(
        prices=prices,
        contrasts=contrasts,
        details=cells,
        clean=dict(prices=clean[0], contrasts=clean[1]),
        rivals=rivals,
        calibration=cal,
    )


def grade():
    scores, details, features = issue.load(PIN)
    reference = auth.grade_keys()
    results = {}
    for role in issue.ROLES:
        report = assess(role, reference[role], scores[role], details[role], features)
        print(role, report["prices"], report["contrasts"][" - ".join(issue.PRIMARY)], flush=True)
        results[role] = report
    return dict(
        results=results,
        issued=PIN,
        judge=auth.JUDGE,
        reader=digest(__file__),
        helper=digest(auth.__file__),
        draws=8192,
        allow_training=False,
        allow_promotion=False,
        allow_evaluation=False,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        doc = grade()
    path = issue.ROOT / "grade.json"
    doc.update(usage=usage.process(), scope=scope.report())
    with path.open("x") as f:
        json.dump(doc, f, indent=2, allow_nan=False)
    print(digest(path), doc["usage"], doc["scope"])
