"""Fit and qualify the compact live C3 coefficients on sealed historical runtime features."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize

from casmi import receipt, usage
from casmi.aligned.c3_placement import (
    ACTIONS,
    CAP,
    FEATURES,
    FORMAT,
    SLOTS,
    Placement,
    conditional_p,
    feature_arrays,
    risk_basis,
    standardize,
    standardizer,
)
from scripts.editsearch.c3_w1_oof_placement import exact_geometry, placements, summarize, value
from scripts.editsearch.c3_w1_writer_issue import baseline, read, signed, sources

ROOT = Path("data/tmp/c3_open_20261126")
OUT = Path("data/tmp/kaggle_c3_live_20261126/placement")
L2_RISK = .02
L2_KEY = .01


def fit(cx, qx, owners, hits, loss, train) -> dict:
    candidate_fit = train[owners]
    cmean, cscale = standardizer(cx[candidate_fit])
    design = np.column_stack((np.ones(candidate_fit.sum()), standardize(cx[candidate_fit], cmean, cscale)))
    target = design[hits[candidate_fit]].sum(0)
    member = owners[candidate_fit]
    scale = int(train.sum())
    penalty = np.r_[0., np.full(design.shape[1] - 1, L2_KEY)]

    def objective(w):
        p, log_z = conditional_p(design @ w, member, len(train))
        nll = (log_z[train].sum() - target @ w) / scale + .5 * np.dot(penalty, w**2)
        derivative = (design.T @ p - target) / scale + penalty * w
        return nll, derivative

    learned = minimize(objective, np.zeros(design.shape[1]), jac=True, method="L-BFGS-B")
    if not learned.success:
        raise ValueError(f"candidate posterior failed: {learned.message}")
    qmean, qscale = standardizer(qx[train])
    basis = risk_basis(standardize(qx[train], qmean, qscale))
    l2 = np.diag(np.r_[0., np.full(basis.shape[1] - 1, L2_RISK * scale)])
    w = np.linalg.solve(basis.T @ basis + l2, basis.T @ loss[train])
    return {
        "format": FORMAT, "features": FEATURES, "candidate_mean": cmean.tolist(), "candidate_scale": cscale.tolist(),
        "candidate_w": learned.x.tolist(), "query_mean": qmean.tolist(), "query_scale": qscale.tolist(),
        "query_w": w.tolist(),
    }


def bound(path: Path, manifest: str) -> Path:
    return signed(path, read(path.with_name(manifest))["outputs"][path.name])


def qualify(out: Path, root: Path = ROOT) -> None:
    out.mkdir(parents=True)
    d = root.parent
    labels = d / "lead_ideas_20261126/frontier_w1_bags.parquet"
    fee = root / "oof_features"
    candidates = bound(fee / "candidates.parquet", "features.json")
    req = bound(fee / "requests.parquet", "features.json")
    extra = bound(root / "oof_q/read/scores.parquet", "scores.json")
    guard = bound(root / "oof_h1/w1-acquisition.parquet", "guard.json")
    legacy = root / "issuance/full-read"
    before = legacy / "blind-per-query.parquet"
    paths, _ = sources(d.parent)
    with usage.Scope() as scope:
        keys = pl.read_parquet(candidates).join(
            pl.read_parquet(extra, columns=["qid", "smiles", "writer_pmi", "writer_canon_gap"]),
            on=["qid", "smiles"], validate="1:1",
        ).sort("qid", "key")
        q = (pl.read_parquet(labels).filter("guarded")
             .join(pl.read_parquet(before, columns=["qid", "legacy_2q", "slot_5", "requested", "parent_hit"]),
                   on="qid", validate="1:1").sort("qid"))
        requests = (pl.read_parquet(req).join(q.select("qid", "fold_family", "family"), on="qid", validate="1:1")
                    .join(pl.read_parquet(guard).select("qid", "admit"), on="qid", validate="1:1").sort("qid"))
        geometry = exact_geometry(baseline(paths, q).join(requests.select("qid"), on="qid", how="semi"), requests)
        requests = requests.join(geometry.select("qid", *(f"gap_{s}" for s in SLOTS)), on="qid", validate="1:1",
                                 maintain_order="left")
        keys = keys.join(requests.select("qid"), on="qid", how="semi")
        owner = np.searchsorted(requests["qid"].to_numpy(), keys["qid"].to_numpy())
        ix = np.searchsorted(q["qid"].to_numpy(), requests["qid"].to_numpy())
        base = q["legacy_2q"].to_numpy()
        targets = q["truth_key"].to_numpy()[ix]
        ranks, damages = placements(
            requests.select(*(f"gap_{s}" for s in SLOTS)).to_numpy(),
            geometry["truth_level"].fill_null(0).to_numpy(), geometry["truth_width"].to_numpy(), base[ix],
        )
        cx, qx = feature_arrays(keys, requests)
        hits = keys["key"].to_numpy() == targets[owner]
        fold = requests["fold_family"].to_numpy()
        result = []
        for f in np.unique(fold):
            train = fold != f
            fit_params = fit(cx, qx, owner, hits, damages, train)
            held = requests.filter(pl.col("fold_family") == f)
            result.append(Placement(fit_params).plan(keys.join(held.select("qid"), on="qid", how="semi"), held))
        decisions = pl.concat(result).sort("qid")
        decisions.write_parquet(out / "oof_actions.parquet")
        n = len(requests)
        act = np.asarray([ACTIONS.index(tuple(s)) for s in decisions["slots"]])
        observed = base.copy()
        chosen = np.zeros(len(q), dtype=np.int64)
        issued = [[] for _ in range(len(q))]
        for i, j in enumerate(ix):
            issued[j] = decisions["keys"][i].to_list()
            chosen[j] = len(issued[j])
        correct = np.asarray([[k == t for k in [*issued[j], *([None] * (CAP - len(issued[j])))]] for j, t in
                              zip(ix, targets, strict=True)], dtype=float)
        observed[ix] += value(correct, ranks[np.arange(n), act][:, None])[:, 0] - damages[np.arange(n), act]
        fixed = q["slot_5"].to_numpy().copy()
        fixed[ix[~requests["admit"].to_numpy()]] = base[ix[~requests["admit"].to_numpy()]]
        outcomes = summarize(q, observed, fixed, issued, chosen)
        config = fit(cx, qx, owner, hits, damages, np.ones(len(requests), dtype=bool))
        receipt.write(out / "placement.json", config)
    meta = receipt.receipt({
        "candidates": candidates, "requests": req, "writer": extra, "guard": guard, "base": before,
        "labels": labels, "fit_code": Path(__file__), "model": out / "placement.json",
        "actions": out / "oof_actions.parquet",
    }, {"scope": scope.report(), "ridge": L2_RISK, "penalty": L2_KEY, "train_folds": "family"})
    meta["measurements"] = outcomes
    receipt.write(out / "qualify.json", meta)
    print({k: v["mrr"] for k, v in outcomes.items()}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--root", type=Path, default=ROOT)
    a = p.parse_args()
    qualify(a.out, a.root)
