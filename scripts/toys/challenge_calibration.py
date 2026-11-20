"""Conditional calibration of the forward and inverse evidence on the archived S1 lists."""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize
from sklearn.model_selection import GroupKFold

from casmi.metric import expected_rr
from casmi.usage import Scope, process

FEATURES = ["F", "prior", "pmi"]


def margins(data):
    path = data / "tmp/aligned_20261116/agents/objective/member_rows.parquet"
    cols = FEATURES + [c + "_t" for c in FEATURES]
    pairs = pl.read_parquet(path, columns=["qid", "ik14", *cols])
    finite = pairs.filter(pl.all_horizontal(pl.col(c).is_finite() for c in cols))
    duplicate = finite.height - finite.unique(["qid", "ik14"]).height
    # Only identical stored observations can be safely merged as a single metric key.
    if finite.unique().height != finite.unique(["qid", "ik14"]).height:
        raise ValueError("Conflicting scores for a repeated key")
    finite = finite.unique().sort("qid", "ik14")
    keys = pl.read_parquet(data / "e2s/ksel/queries.parquet", columns=["qid", "formula"])
    q = finite.select("qid").unique().sort("qid").join(keys, on="qid", validate="1:1")
    assert q.height == finite["qid"].n_unique() and q["formula"].null_count() == 0
    qids = q["qid"].to_numpy()
    assert np.all(np.diff(qids.astype(float)) > 0)
    idx = np.searchsorted(qids, finite["qid"].to_numpy())
    values = np.column_stack([(finite[c] - finite[c + "_t"]).to_numpy().astype(float) for c in FEATURES])
    diagnostics = {
        "input_rows": pairs.height,
        "excluded_nonfinite": pairs.height - finite.height - duplicate,
        "duplicate_rows": duplicate,
        "input_queries": pairs["qid"].n_unique(),
        "queries": len(q),
    }
    return values, idx, q, diagnostics


def loss_grad(params, x, idx, n):
    scores = x @ params
    peak = np.zeros(n)
    np.maximum.at(peak, idx, scores)
    p = np.exp(scores - peak[idx])
    z = np.bincount(idx, weights=p, minlength=n) + np.exp(-peak)
    return (np.log(z) + peak).mean(), x.T @ (p / z[idx]) / n


def fit(x, idx, train, design):
    mask = train[idx]
    _, local = np.unique(idx[mask], return_inverse=True)
    a = x[mask] @ design
    result = minimize(
        loss_grad,
        np.full(design.shape[1], 0.1),
        args=(a, local, int(train.sum())),
        method="L-BFGS-B",
        jac=True,
        bounds=[(0, None)] * design.shape[1],
        options={"ftol": 1e-12, "gtol": 1e-8},
    )
    if not result.success:
        raise ValueError(result.message)
    return design @ result.x


def read(x, idx, weights, n):
    scores = x @ weights
    peak = np.zeros(n)
    np.maximum.at(peak, idx, scores)
    z = np.bincount(idx, weights=np.exp(scores - peak[idx]), minlength=n) + np.exp(-peak)
    above = np.bincount(idx, weights=scores > 0, minlength=n).astype(int)
    tied = np.bincount(idx, weights=scores == 0, minlength=n).astype(int)
    return np.column_stack([np.log(z) + peak, expected_rr(above, tied), 1 / z, (above == 0) / (1 + tied)])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    with Scope(whole=True) as scope:
        x, idx, q, coverage = margins(args.data)
        n = len(q)
        units, prior = np.ones(3), np.array([1.0, 0.3, 0.3])
        cases = {
            "unit": units,
            "empirical": prior,
            "unit_temperature": units[:, None],
            "empirical_temperature": prior[:, None],
            "free": np.eye(3),
        }
        metrics = {name: np.zeros((n, 4)) for name in cases}
        fitted = {name: [] for name in cases}
        for train, test in GroupKFold(5).split(q, groups=q["formula"].to_numpy()):
            use = np.zeros(n, dtype=bool)
            use[train] = True
            for name, design in cases.items():
                weights = design if design.ndim == 1 else fit(x, idx, use, design)
                fitted[name].append(weights.tolist())
                metrics[name][test] = read(x, idx, weights, n)[test]
        summary = {
            name: dict(zip(["nll", "rr", "top_confidence", "top_accuracy"], rows.mean(axis=0), strict=True))
            for name, rows in metrics.items()
        }
        for a, b in [("unit", "unit_temperature"), ("empirical", "empirical_temperature")]:
            np.testing.assert_array_equal(metrics[a][:, 1], metrics[b][:, 1])
        report = {"coverage": coverage, "coefficients": fitted, "heldout": summary}
    report.update(scope=scope.report(), process=process())
    (args.out / "calibration.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
