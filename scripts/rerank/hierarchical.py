"""Separate source probabilities from conditional ranking on the same candidate formulas."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import usage
from scripts.rerank.reader import (
    MANIFEST,
    SOURCES,
    SPECTRAL,
    Lists,
    features,
    fit,
    held_out,
    read_rows,
    summarize,
)

ARMS = ("uniform_origin", "evidence_origin", "calibrated_origin", "truth_origin_oracle")


def groups(qid, truth, slot, start):
    size = np.diff(np.r_[start, len(qid)])
    return Lists(qid, slot, truth, start, np.repeat(np.arange(len(start)), size), size)


def split_origins(rows, lists):
    names = (*SOURCES, "other")
    code = rows["origin"].replace_strict(dict(zip(names, range(len(names)), strict=True)), return_dtype=pl.UInt8)
    origin = code.to_numpy()
    order = np.lexsort((lists.slot, origin, lists.group))
    o, formula = origin[order], lists.group[order]
    start = np.flatnonzero(np.r_[True, (o[1:] != o[:-1]) | (formula[1:] != formula[:-1])])
    candidates = groups(lists.qid[order], lists.truth[order], lists.slot[order], start)
    formula_of_origin = formula[start]
    fstart = np.flatnonzero(np.r_[True, formula_of_origin[1:] != formula_of_origin[:-1]])
    origin_truth = np.logical_or.reduceat(candidates.truth, start)
    origins = groups(candidates.qid[start], origin_truth, o[start], fstart)
    if not np.array_equal(lists.qid[lists.start], origins.qid[fstart]):
        raise ValueError("Origin partition does not reproduce formula groups")
    return order, candidates, origins, origin[order[start]]


def log_conditional(values, lists):
    shift = np.maximum.reduceat(values, lists.start)[lists.group]
    centered = values - shift
    denom = np.add.reduceat(np.exp(centered), lists.start, dtype=np.float64)
    return centered - np.log(denom[lists.group])


def score_features(values, candidates):
    best = np.maximum.reduceat(values, candidates.start)
    tied = np.add.reduceat(values == best[candidates.group], candidates.start) > 1
    runner = np.maximum.reduceat(np.where(values < best[candidates.group], values, -np.inf), candidates.start)
    gap = np.where(tied | ~np.isfinite(runner), 0, best - runner)
    mean = np.add.reduceat(values, candidates.start, dtype=np.float64) / candidates.size
    return best, gap, mean


def source_features(x, names, candidates, source_class):
    """Only frozen scores and list shape enter the source model, avoiding nested first-stage fit leakage."""
    feature = {}
    for name in SPECTRAL:
        # Missing rows have neutral margins from the frozen feature transformation.
        values = x[:, names.index(name + "_margin")]
        for suffix, data in zip(("best", "gap", "mean"), score_features(values, candidates), strict=True):
            feature[f"{name}_{suffix}"] = data
    committee = np.mean(
        [x[:, names.index(f"{name}_margin")] for name in ("q_cond", "f0", "fwd_readout", "joint_mean")],
        axis=0,
    )
    for suffix, data in zip(("best", "gap", "mean"), score_features(committee, candidates), strict=True):
        feature["consensus_" + suffix] = data
    feature["reference_strength"] = np.maximum.reduceat(x[:, names.index("lib_sim_max_strength")], candidates.start)
    neutral = len(feature)
    feature["source_log_size"] = np.log1p(candidates.size) / 3
    for k, name in enumerate((*SOURCES, "other")):
        feature[name] = (source_class == k).astype(np.float32)
        feature[name + "_consensus"] = feature[name] * feature["consensus_best"]
    return np.asfortranarray(np.column_stack(tuple(feature.values())), dtype=np.float32), list(feature), neutral


def evaluate(x, columns, candidates, origins, sx, source_names, neutral, order, lists, queries):
    models, results = {}, {}
    within = x[:, columns]
    _, assignments = held_out(queries)
    for setup, partitions in assignments.items():
        candidate_score = np.full(len(x), np.nan, dtype=np.float64)
        source_score = {key: np.full(len(sx), np.nan, dtype=np.float64)
                        for key in ("evidence_origin", "calibrated_origin")}
        for label, train_q, test_q in partitions:
            coef, receipt = fit(within, candidates, train_q)
            mask = test_q[candidates.qid]
            candidate_score[mask] = within[mask] @ coef
            models[f"{setup}/within/{label}"] = receipt | {"coefficients": coef.tolist()}
            for key, scores in source_score.items():
                width = neutral if key == "evidence_origin" else sx.shape[1]
                coef, receipt = fit(sx[:, :width], origins, train_q)
                mask = test_q[origins.qid]
                scores[mask] = sx[mask, :width] @ coef
                models[f"{setup}/{key}/{label}"] = receipt | {
                    "coefficients": dict(zip(source_names[:width], coef.tolist(), strict=True))
                }
        if not np.isfinite(candidate_score).all() or any(not np.isfinite(s).all() for s in source_score.values()):
            raise ValueError("Origin model did not score every formula group")
        conditional = log_conditional(candidate_score, candidates)
        source_score["uniform_origin"] = np.zeros(len(origins.qid))
        source_score["truth_origin_oracle"] = np.where(origins.truth, 0., -np.inf)
        for key in ARMS:
            original_order = np.empty(len(x))
            original_order[order] = conditional + source_score[key][candidates.group]
            results[f"{setup}_{key}"] = lists.rr(original_order, len(queries))
    return results, models


def run(out):
    q = pl.read_parquet(MANIFEST / "queries.parquet").sort("qid")
    rows = read_rows(q)
    lists = Lists.from_rows(rows)
    order, candidates, origins, source_class = split_origins(rows, lists)
    # The within-origin model uses measurement and popularity columns, excluding constant source indicators.
    x, names, arms = features(rows, lists.start, lists.group, lists.size, full=False)
    del rows
    within_end = arms["spectral"].stop + 3
    sorted_x = np.empty((len(x), within_end), dtype=np.float32, order="F")
    for j in range(within_end):
        sorted_x[:, j] = x[order, j]
    del x
    sx, source_names, neutral = source_features(sorted_x, names, candidates, source_class)
    results, models = evaluate(sorted_x, slice(0, within_end), candidates, origins, sx, source_names, neutral,
                               order, lists, q)
    prior = pl.read_parquet(out / "reader_queries.parquet").sort("qid")
    w1 = lists.rr(-lists.slot.astype(np.float64), len(q))
    if not np.allclose(w1, prior["w1"].to_numpy(), rtol=0, atol=1e-12):
        raise ValueError("Hierarchical reader differs from parent list binding")
    filled = prior.with_columns(*[pl.Series(k, v) for k, v in results.items()])
    filled.select("qid", "formula", "pool", "cls", "tier", "judge_weight", "central", "w1", *results).write_parquet(
        out / "hierarchical_queries.parquet"
    )
    # The benchmark comparators are frozen from the original contrast.
    comparisons = ["formula_conditional", "source_formula_spectral", *results]
    summarize(filled, comparisons, contrasts=False).write_csv(out / "hierarchical.csv")
    return {"within_features": names[:within_end], "models": models, "origin_groups": len(origins.qid)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    receipt = {}
    try:
        with usage.Scope() as scope:
            receipt = run(args.out)
    finally:
        receipt.update(scope=scope.report(), process=usage.process())
        (args.out / "hierarchical_usage.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
