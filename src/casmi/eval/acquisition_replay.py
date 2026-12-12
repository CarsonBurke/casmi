"""Judge previously frozen input-only acquisition scenarios against archived outcomes."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import linprog

from casmi.eval import deltas, transfer
from casmi.eval.acquisition import CELL, ROOT, ess, host_design, normalize, opaque
from casmi.eval.replay import require
from casmi.usage import process
from scripts.kaggle.protocol_panel import BANDS

WEIGHTS_SHA = "550fa25ace10ff933793d4e2d9a01abbf5d5653e5ff2b23ce31314e571ce5bfe"
SCENARIOS = (
    "uniform",
    "sensor",
    "eligible",
    "host",
    "no_mean",
    "mean3",
    "mean35",
    "mean4",
    "visible_base",
    "visible_5",
    "visible_10",
    "visible_20",
    "visible_peaks",
)


def frozen(data, panel):
    """Require the pre-outcome receipt and exact row identity even for a known archive."""
    weights = pl.read_parquet(transfer.checked(data / ROOT / "weights.parquet", WEIGHTS_SHA))
    require(weights["molecule_id"].to_list() == [opaque(u) for u in panel["uid"]], "different source roster")
    return weights


def bounds(cells: pl.DataFrame, values: np.ndarray, mean=3.75, cap=10):
    """Min and max paired changes over common acquisition margins, per pair.

    Keep the observed conditional RR within each acquisition cell fixed.
    No held outcomes, family labels, or selected model inputs enter the LPs.
    """
    require(
        cells.height > 0
        and cells.height == len(values)
        and values.ndim == 2
        and values.shape[1] >= 2
        and np.all((values >= 0) & (values <= 1))
        and cap >= 1,
        "invalid conditional tape",
    )
    z = cells.select(CELL)
    require(set(z["band"]) <= set(BANDS) and not any(z.null_count().row(0)), "invalid cell labels")
    unique = z.unique().sort(CELL).with_row_index("group")
    ix = z.join(unique, on=CELL, how="left", maintain_order="left", validate="m:1")["group"].to_numpy()
    cnt = np.bincount(ix)
    scores = np.zeros((len(cnt), values.shape[1]))
    np.add.at(scores, ix, values)
    scores /= cnt[:, None]
    x, eq = host_design(unique["scans"].to_numpy(), (unique["band"] == BANDS[0]).to_numpy(), mean)
    config = dict(
        A_eq=np.vstack([np.ones(len(cnt)), x[:, :eq].T]),
        b_eq=np.r_[1.0, np.zeros(eq)],
        A_ub=x[:, eq:].T,
        b_ub=np.zeros(x.shape[1] - eq),
        bounds=np.c_[np.zeros(len(cnt)), cap * cnt / cnt.sum()],
        options={"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9},
    )

    def lower(delta):
        result = linprog(delta, **config)
        require(result.success, f"unsupported host LP: {result.message}")
        return result.fun

    i, j = np.triu_indices(values.shape[1], 1)
    changes = (scores[:, i] - scores[:, j]).T
    lo, hi = np.asarray([(lower(v), -lower(-v)) for v in changes]).T
    require(np.all(lo <= hi + 1e-8), "unordered change bounds")
    return lo, hi


def splits(family):
    i, j = np.triu_indices(len(family), 1)
    frontier = np.isin(family, ("writer", "modern"))
    return {
        "within": family[i] == family[j],
        "all": np.ones(len(i), bool),
        "frontier": frontier[i] & frontier[j],
    }


def paired(scores):
    i, j = np.triu_indices(len(scores), 1)
    return scores[i] - scores[j]


def compare(pred, truth, groups):
    # Don't count a roundoff difference between two scores as a decision.
    pred = np.where(abs(pred) < 1e-10, 0.0, pred)
    truth = np.where(abs(truth) < 1e-10, 0.0, truth)
    return {
        name: {
            **deltas.utility(truth[mask], pred[mask]),
            **transfer.errors(pred[mask], truth[mask]),
        }
        for name, mask in groups.items()
    }


def public(history, scores):
    """Pooled and held-family scores are separate retrospective diagnostics."""
    h = replace(history, x=scores[:, None])
    raw = paired(scores)
    actual = paired(h.public)
    held = raw * deltas.slopes(raw, h.family, h.public)
    groups = splits(h.family)
    absolute = transfer.backtest(h)
    return dict(
        scores=scores.tolist(),
        quarter=compare(0.25 * raw, actual, groups),
        held=compare(held, actual, groups),
        held_deltas=held.tolist(),
        absolute=absolute["held_family"],
        held_predictions=absolute["held_predictions"],
    )


def library(weights, values, groups, label):
    target = weights[f"{label}_target"].to_numpy()
    actual = paired(target @ values)
    frame = {"target": (target @ values).tolist(), "models": {}}
    family = weights["family"].to_numpy()
    for suffix in ("base", "5", "10", "20", "peaks"):
        w = weights[f"to_{label}_{suffix}"].to_numpy()
        require(not np.intersect1d(family[w > 0], family[target > 0]).size, "library family leakage")
        scores = w @ values
        frame["models"][suffix] = dict(scores=scores.tolist(), losses=compare(paired(scores), actual, groups))
    return frame


def evaluate(data):
    h, roster, masks, values, _ = deltas.archive(data)
    weights = frozen(data, roster)
    subsets = splits(h.family)
    i, j = np.triu_indices(len(h.names), 1)
    actual = paired(h.public)
    eligible = weights["eligible"].to_numpy() > 0
    lo, hi = bounds(weights.filter(pl.Series(eligible)), values[eligible])
    call = deltas.nearest_zero(lo, hi)
    call[(lo < 1e-8) & (hi > -1e-8)] = 0
    member = masks["v13_C1C2"]
    require(np.array_equal(~member, masks["c3"]), "changed class partition")
    owner = weights["family"].to_numpy()
    primary, sensitivity, support = {}, {}, {}
    for name in SCENARIOS:
        w = weights[name].to_numpy()
        require(np.isclose(w.sum(), 1) and w.min() >= 0, "unusable weights")
        primary[name] = public(h, w @ values)
        support[name] = {}
        for key, mask in (("member", member), ("masked", ~member)):
            if w[mask].sum() > 0:
                support[name][key] = {"share": float(w[mask].sum()), **ess(w[mask], owner[mask])}
        if len(support[name]) == 2:
            mixture = 0.85 * normalize(w * member) + 0.15 * normalize(w * ~member)
            sensitivity[name] = public(h, mixture @ values)
    primary["legacy"] = public(h, transfer.history(data, ("BoardClassMix_v13cond",)).x[:, 0])
    host_delta = paired(np.asarray(primary["host"]["scores"]))
    pairs = [dict(left=h.names[a], right=h.names[b]) for a, b in zip(i, j, strict=True)]
    return dict(
        weights_sha=WEIGHTS_SHA,
        names=h.names,
        conditions=h.conditions,
        family=h.family.tolist(),
        outcomes=h.public.tolist(),
        pair_order=pairs,
        primary=primary,
        sensitivity=sensitivity,
        support=support,
        no_change=compare(np.zeros_like(actual), actual, subsets),
        partial=dict(
            lower=lo.tolist(),
            upper=hi.tolist(),
            losses=compare(call * 0.25, actual, subsets),
            outside_cap=int(((host_delta < lo - 1e-8) | (host_delta > hi + 1e-8)).sum()),
            max_host_ratio=float(weights["host"].max() * int(eligible.sum())),
            median_width={k: float(np.median((hi - lo)[v])) for k, v in subsets.items()},
        ),
        held_library={k: library(weights, values, subsets, k) for k in ("e180", "np")},
    )


def deletion_scores(values, family, w, member=None):
    """Full score followed by deleting each positive-weight family once."""
    _, group = np.unique(family, return_inverse=True)
    active = np.bincount(group, weights=w) > 0

    def estimate(weight):
        # Keep the normalizer in the same reduction as every RR numerator.
        sums = np.zeros((len(active), values.shape[1] + 1))
        np.add.at(sums, group, np.c_[values, np.ones(len(values))] * weight[:, None])
        left = sums.sum(axis=0) - np.vstack([np.zeros(sums.shape[1]), sums[active]])
        require(np.all(left[:, -1] > 0), "a class depends on one connected family")
        return left[:, :-1] / left[:, -1:]

    if member is None:
        return estimate(w)
    return 0.85 * estimate(w * member) + 0.15 * estimate(w * ~member)


def held_predictions(h, scores):
    """Vectorized equivalent of 1D family-held-out History.predict."""
    pred = np.empty_like(scores, dtype=float)
    for lineage in np.unique(h.family):
        test = h.family == lineage
        y = h.public[~test]
        mean = scores[:, ~test].mean(axis=1, keepdims=True)
        x = scores[:, ~test] - mean
        den = (x**2).sum(axis=1)
        require((den > 0).all(), "constant source contrast")
        slope = (x @ (y - y.mean())) / den
        pred[:, test] = y.mean() + slope[:, None] * (scores[:, test] - mean)
    return pred


def leverage(h, scores):
    i, j = np.triu_indices(len(h.names), 1)
    local = h.family[i] == h.family[j]
    d = (scores[:, i] - scores[:, j])[:, local]
    d[abs(d) < 1e-10] = 0.0
    truth = paired(h.public)[local]
    flipped = np.any((d[1:] * d[0]) < 0, axis=0)
    regret = ((0.5 - 0.5 * np.sign(d * truth)) * np.abs(truth)).mean(axis=1)
    rmse = np.mean((held_predictions(h, scores) - h.public) ** 2, axis=1) ** 0.5
    return dict(
        total=len(d) - 1,
        sign_flips=np.flatnonzero(local)[flipped].tolist(),
        regret=regret.tolist(),
        rmse=rmse.tolist(),
    )


def stress(data):
    h, panel, masks, values, _ = deltas.archive(data)
    weights = frozen(data, panel)
    groups = splits(h.family)
    actual = paired(h.public)
    host = weights["host"].to_numpy()
    member = masks["v13_C1C2"]
    mix = 0.85 * normalize(host * member) + 0.15 * normalize(host * ~member)
    scans = weights["scans"].to_numpy()
    family = weights["family"].to_numpy()
    out = dict(
        weights_sha=WEIGHTS_SHA,
        normalized_margins=dict(
            **ess(mix, family),
            mean_scans=float(mix @ scans),
            low_mass=float(mix @ (weights["band"] == BANDS[0]).to_numpy()),
            below_three=float(mix @ (scans < 3)),
            above_three=float(mix @ (scans > 3)),
        ),
        raw=leverage(h, deletion_scores(values, family, host)),
        normalized=leverage(h, deletion_scores(values, family, host, member)),
    )
    eligible = host > 0
    rows = weights.filter(pl.Series(eligible))
    for name, cap in (("capped", 10), ("free", int(eligible.sum()))):
        lo, hi = bounds(rows, values[eligible], cap=cap)
        call = deltas.nearest_zero(lo, hi)
        call[(lo < 1e-8) & (hi > -1e-8)] = 0
        matched = {}
        for model in ("uniform", "sensor", "host"):
            signal = paired(weights[model].to_numpy() @ values)
            matched[model] = {}
            for scope, mask in groups.items():
                n = np.count_nonzero(call[mask])
                raw = signal[mask]
                pred = np.zeros_like(raw)
                ix = np.argsort(-abs(raw), kind="stable")[:n]
                pred[ix] = raw[ix]
                matched[model][scope] = deltas.utility(actual[mask], pred)
        out[name] = dict(
            lo=lo.tolist(),
            hi=hi.tolist(),
            decision=compare(0.25 * call, actual, groups),
            matched=matched,
        )
    return out


def pair_stress(weights, values, member):
    """Trial minus control for each frozen scenario, without using public scores."""
    require(values.shape == (weights.height, 2) and member.shape == (weights.height,), "incomplete pair")
    delta = values[:, 0] - values[:, 1]
    require(
        np.all((values >= 0) & (values <= 1)) and member.dtype == bool,
        "invalid paired RR or membership",
    )
    scenarios = {}
    for name in SCENARIOS:
        w = weights[name].to_numpy()
        mix = 0.85 * normalize(w * member) + 0.15 * normalize(w * ~member)
        scenarios[name] = dict(raw=float(w @ delta), sensitivity=float(mix @ delta))
    eligible = weights["eligible"].to_numpy() > 0
    rows = weights.filter(pl.Series(eligible))
    intervals = {}
    for label, cap in (("capped", 10), ("free", rows.height)):
        low, high = bounds(rows, values[eligible], cap=cap)
        intervals[label] = [float(low[0]), float(high[0])]
    return dict(scenarios=scenarios, conditional=intervals)


def pair(data, control, trial):
    from casmi.eval.screen import read_pair

    panel, cells, rr, bindings = read_pair(data, control, trial)
    exact, masks, keep = deltas.exact_roster(panel, cells)
    weights = frozen(data, exact)
    out = {}
    for name, suffix in (("full", ""), ("prior_cleared", "_clear")):
        values = np.column_stack([rr[model + suffix][keep] for model in ("trial", "control")])
        out[name] = pair_stress(weights, values, masks["v13_C1C2"])
    return dict(
        scope=(
            "Adaptive development RR changes, trial minus control. Visible weights target training copies. "
            "Host margins are scenarios for all scored data. Sensitivity resets the class mix to .85/.15. "
            "Conditional ranges cover supported cells only, with and without a 10x cell frequency bound."
        ),
        allow_promotion=False,
        weights_sha=WEIGHTS_SHA,
        bindings=bindings,
        **out,
        usage=process(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--stress", action="store_true", help="family leverage, coverage and cap diagnostics")
    mode.add_argument("--pair", nargs=2, type=Path, metavar=("CONTROL", "TRIAL"))
    args = parser.parse_args()
    data = Path("data")
    if args.pair:
        print(json.dumps(pair(data, *args.pair), allow_nan=False, indent=2))
        return
    report = stress(data) if args.stress else evaluate(data)
    report["usage"] = process()
    path = data / ROOT / ("stress.json" if args.stress else "replay.json")
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report["usage"]))


if __name__ == "__main__":
    main()
