"""Translate pairwise provenance AUC into issued reciprocal rank under explicit score models."""

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import linprog
from scipy.special import logit
from scipy.stats import qmc

from casmi import usage
from casmi.metric import MAX_RANK
from scripts.rerank.allocate import PUBLIC
from scripts.rerank.hierarchical import log_conditional, split_origins
from scripts.rerank.reader import MANIFEST, Lists, features, held_out, read_rows

AUCS = (.5, .6, .7, .75, .8, .85, .9, .95)
SCALES = (.5, 1., 2., 4.)
SETUP = "source_formula"


def within_origin(out, queries):
    rows = read_rows(queries)
    # Only the labelled formula contributes to this evaluation. Its scores use the full formula group.
    rows = rows.join(queries.select("qid", "formula"), on=["qid", "formula"], how="semi", maintain_order="left")
    lists = Lists.from_rows(rows)
    order, candidates, origins, _ = split_origins(rows, lists)
    x, names, slices = features(rows, lists.start, lists.group, lists.size, full=False)
    del rows
    width = slices["additive"].stop
    receipt = json.loads((out / "hierarchical_usage.json").read_text())
    models = receipt["models"]
    if names[:width] != receipt["within_features"]:
        raise ValueError("Feature order differs from the archived within-origin models")
    saved = np.empty(len(x), dtype=np.float64)
    _, parts = held_out(queries)
    for label, _, test_q in parts[SETUP]:
        take = test_q[candidates.qid]
        coef = np.asarray(models[f"{SETUP}/within/{label}"]["coefficients"])
        saved[take] = x[order[take], :width] @ coef
    v = log_conditional(saved, candidates)
    replay = np.empty_like(v)
    replay[order] = np.where(origins.truth[candidates.group], v, -np.inf)
    oracle = lists.rr(replay, len(queries))
    old = pl.read_parquet(out / "hierarchical_queries.parquet").sort("qid")
    if not np.allclose(oracle, old[f"{SETUP}_truth_origin_oracle"].to_numpy(), rtol=0, atol=1e-12):
        raise ValueError("Archived within-origin order did not replay")
    return candidates, origins, v, old


def posterior_logits(observation, delta):
    """Gumbel location-shift log density ratio, up to a shared constant."""
    return -np.expm1(delta) * np.exp(-observation)


def simulate(candidates, origins, values, qcount, power=9, *, calibrated=False):
    points = qmc.Sobol(d=5, scramble=False).random_base2(power + 1)[1 : 2**power + 1]
    # Use the same deterministic Gumbel draws for each AUC/scale and query. The surface is conditional on this model.
    noise = -np.log(-np.log(points))
    scales = (1.,) if calibrated else SCALES
    results = np.zeros((qcount, len(AUCS), len(scales)), dtype=np.float64)
    win = np.zeros((qcount, len(AUCS)), dtype=np.float64)
    roster = np.zeros(qcount, dtype=np.int8)
    for lo, size in zip(origins.start, origins.size, strict=True):
        indices = np.arange(lo, lo + size)
        positives = indices[origins.truth[indices]]
        if not len(positives):
            continue
        if len(positives) != 1:
            raise ValueError("Expected one truth provenance per query")
        t = int(positives[0])
        qid = origins.qid[t]
        roster[qid] = size
        lower = candidates.start[t]
        upper = lower + candidates.size[t]
        truth_score = values[lower:upper][candidates.truth[lower:upper]][0]
        nb = int(np.count_nonzero(values[lower:upper] > truth_score))
        ties = int(np.count_nonzero(values[lower:upper] == truth_score))
        first, last = candidates.start[lo], candidates.start[lo + size - 1] + candidates.size[lo + size - 1]
        slots = np.sort(candidates.slot[first:last])[:MAX_RANK]
        credit = np.where(slots <= MAX_RANK, 1. / slots, 0.)
        credit = np.r_[0., credit, np.zeros(MAX_RANK - len(credit))].cumsum()
        rival = [g for g in indices if g != t]
        for a, auc in enumerate(AUCS):
            # Standard Gumbel differences are logistic. This is P(logit_truth > logit_a_fixed_rival).
            delta = logit(auc)
            win[qid, a] = np.exp(delta) / (np.exp(delta) + len(rival))
            for j, scale in enumerate(scales):
                above = np.full(len(noise), nb, dtype=np.int32)
                tied = np.full(len(noise), ties, dtype=np.int32)
                for g in rival:
                    p = g - lo
                    obs_truth, obs_rival = noise[:, t - lo] + delta, noise[:, p]
                    if calibrated:
                        gap = posterior_logits(obs_truth, delta) - posterior_logits(obs_rival, delta)
                    else:
                        gap = noise[:, t - lo] - noise[:, p] + delta
                    start = candidates.start[g]
                    ranked = np.sort(values[start : start + candidates.size[g]])
                    cutoff = truth_score + scale * gap
                    after = np.searchsorted(ranked, cutoff, side="right")
                    before = np.searchsorted(ranked, cutoff, side="left")
                    above += len(ranked) - after
                    tied += after - before
                low = np.minimum(above, MAX_RANK)
                high = np.minimum(above + tied, MAX_RANK)
                results[qid, a, j] = np.mean((credit[high] - credit[low]) / tied)
    return results, win, roster


def public_moments(w1):
    spec = importlib.util.spec_from_file_location("astra_public510", PUBLIC.with_name("read.py"))
    astra = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(astra)
    q, matrix, rhs, _ = astra.history()
    ids = q["qid"].to_numpy()
    if not np.allclose(q["issued_w1"].to_numpy(), w1[ids], rtol=0, atol=1e-12):
        raise ValueError("Public responses have a different W1 baseline")
    return ids, matrix, rhs


def response_bounds(deltas, matrix, rhs, cap):
    bounds = []
    for sign in (1, -1):
        r = linprog(sign * deltas, A_eq=matrix, b_eq=rhs, bounds=(0, cap / len(deltas)), method="highs-ds")
        if not r.success or np.abs(matrix @ r.x - rhs).max() > 1e-8:
            raise ValueError("Public mixture did not satisfy its historical constraints")
        bounds.append(float(r.x @ deltas))
    return bounds


def extents(results, w1):
    ids, matrix, rhs = public_moments(w1)
    rows = []
    for a, auc in enumerate(AUCS):
        for j, scale in enumerate(SCALES):
            d = results[ids, a, j] - w1[ids]
            for cap in (4, 8):
                rows.append((auc, scale, cap, *response_bounds(d, matrix, rhs, cap)))
    return pl.DataFrame(rows, schema=["auc", "scale", "cap", "lower", "upper"], orient="row")


def run(out):
    q = pl.read_parquet(MANIFEST / "queries.parquet").sort("qid")
    candidates, origins, scores, frame = within_origin(out, q)
    draws, top, roster = simulate(candidates, origins, scores, len(q))
    w1 = frame["w1"].to_numpy()
    cells = {"all": np.ones(len(q), bool)}
    for field in ("pool", "cls"):
        for value in q[field].unique().sort():
            cells[value] = (q[field] == value).to_numpy()
    for pool, cls in q.select("pool", "cls").unique().sort("pool", "cls").iter_rows():
        cells[f"{pool}/{cls}"] = ((q["pool"] == pool) & (q["cls"] == cls)).to_numpy()
    weights = {"unweighted": np.ones(len(q)), "judge": frame["judge_weight"].fill_null(0).to_numpy(),
               "public_central": frame["central"].fill_null(0).to_numpy()}
    summary = []
    for cell, mask in cells.items():
        for lbl, w in weights.items():
            w = w * mask
            mass = w.sum()
            multi = w * (roster > 1)
            if not mass:
                continue
            for i, auc in enumerate(AUCS):
                for j, scale in enumerate(SCALES):
                    a = float(multi @ top[:, i] / multi.sum()) if multi.any() else None
                    summary.append((cell, lbl, auc, scale, a, float(w @ (draws[:, i, j] - w1) / mass),
                                    float(w @ (roster > 0) / mass)))
    cols = ["cell", "panel", "auc", "scale", "multisource_top1", "delta", "listed_weight"]
    pl.DataFrame(summary, schema=cols, orient="row").write_csv(out / "source_bar.csv")
    extents(draws, w1).write_csv(out / "source_bar_public_bounds.csv")
    return {"auc": AUCS, "logit_scale": SCALES, "qmc_draws": 512, "fit": SETUP,
            "listed": int(np.count_nonzero(roster)), "multisource": int(np.count_nonzero(roster > 1))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    with usage.Scope() as scope:
        receipt = run(args.out)
    receipt.update(scope=scope.report(), process=usage.process())
    (args.out / "source_bar_usage.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
