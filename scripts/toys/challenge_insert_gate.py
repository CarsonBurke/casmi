"""Can a held-out query predict the gain from admitting the release's written candidates?"""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

from casmi.usage import Scope, process

FUSED = "fused 2"
INSERT = "insert 2 bias -0.5"


def arm(placed, name, label):
    return placed.filter(pl.col("system") == name).select(
        "qid",
        pl.col("rr").alias(label),
        pl.col("first_new").alias(label + "_first_new"),
        pl.col("n_new").alias(label + "_n_new"),
    )


def data_table(data):
    archives = data / "tmp/aligned_20261116/submit"
    placed = pl.read_parquet(archives / "i_w1_0/placed.parquet")
    rewards = arm(placed, FUSED, "fused").join(arm(placed, INSERT, "insert"), on="qid", validate="1:1")
    release = pl.read_parquet(data / "tmp/insert_20261119/release_rr.parquet").select("qid", release="rr")
    labels = (
        pl.read_parquet(data / "splits/queries.parquet", columns=["formula", "pool", "cls"])
        .with_row_index("qid")
        .join(rewards, on="qid", validate="1:1")
        .join(release, on="qid", validate="1:1")
        .sort("qid")
    )
    assert labels.height == 2750 and labels["formula"].null_count() == 0
    features = []
    for part in (0, 1):
        path = archives / f"i_w1_{part}"
        writes = pl.scan_parquet(path / "written.parquet")
        stats = [
            pl.len().alias("draw_keys"),
            pl.col("listed").mean().alias("listed_frac"),
            pl.col("row").mean().alias("stored_frac"),
        ]
        for tag, allowed in [("listed", pl.col("listed")), ("new", ~pl.col("listed"))]:
            for col in ["writer", "sampled", "prior"]:
                score = pl.col(col).filter(allowed)
                stats.append(score.max().alias(f"{tag}_{col}"))
            stats.append(pl.col("place").filter(allowed).min().alias(tag + "_first_draw"))
        row_scores = (
            pl.scan_parquet(path / "rows.parquet")
            .group_by("qid")
            .agg(
                base_max=pl.col("writer").max(),
                base_mean=pl.col("writer").mean(),
                base_spread=pl.col("writer").std(),
            )
        )
        stats = writes.group_by("qid").agg(stats).join(row_scores, on="qid", how="full", coalesce=True)
        features.append(stats.collect())
    x = pl.concat(features).with_columns(
        writer_margin=pl.col("new_writer") - pl.col("listed_writer"),
        sample_margin=pl.col("new_sampled") - pl.col("listed_sampled"),
    )
    feature_names = x.drop("qid").columns + ["insert_first_new", "insert_n_new"]
    return labels.join(x, on="qid", how="left", validate="1:1"), feature_names


def gate(x, delta, fit, test):
    model = HistGradientBoostingRegressor(
        max_iter=60,
        max_depth=2,
        learning_rate=0.08,
        min_samples_leaf=35,
        early_stopping=False,
        random_state=0,
    )
    model.fit(x[fit], delta[fit])
    return model.predict(x[test]), float(delta[fit].mean()) > 0


def evaluate(t, names):
    x = t.select(names).to_numpy().astype(float)
    x[~np.isfinite(x)] = np.nan
    delta = (t["insert"] - t["fused"]).to_numpy()
    groups, pools = t["formula"].to_numpy(), t["pool"].to_numpy()
    held = np.empty(len(t))
    fixed = np.empty(len(t), dtype=bool)
    for fit, test in GroupKFold(5).split(x, groups=groups):
        held[test], fixed[test] = gate(x, delta, fit, test)
    transferred = np.empty(len(t))
    source_fixed = np.empty(len(t), dtype=bool)
    training_counts = {}
    for p in sorted(set(pools)):
        test = pools == p
        fit = ~np.isin(groups, groups[test])
        assert not np.any(test & fit)
        transferred[test], source_fixed[test] = gate(x, delta, fit, test)
        training_counts[p] = int(fit.sum())
    t = t.select("qid", "formula", "pool", "cls", "insert", "fused", "release").with_columns(
        delta=pl.Series(delta),
        estimate=pl.Series(held),
        transport_estimate=pl.Series(transferred),
        fit_fixed=pl.Series(fixed),
        source_fixed=pl.Series(source_fixed),
    )
    return t, training_counts


def report(t):
    a = t["fused"].to_numpy()
    d = t["delta"].to_numpy()
    decisions = {
        "gate": t["estimate"].to_numpy() > 0,
        "transport": t["transport_estimate"].to_numpy() > 0,
        "fit_fixed": t["fit_fixed"].to_numpy(),
        "source_fixed": t["source_fixed"].to_numpy(),
    }
    out = {
        "n": len(d),
        "formulas": t["formula"].n_unique(),
        "fused": a.mean(),
        "insert": (a + d).mean(),
        "benefits": int((d > 0).sum()),
        "harms": int((d < 0).sum()),
        "gain_mass": np.maximum(d, 0).mean(),
        "loss_mass": -np.minimum(d, 0).mean(),
        "oracle": (a + np.maximum(d, 0)).mean(),
    }
    for key, use in decisions.items():
        out[key] = (a + use * d).mean()
        out[key + "_inserts"] = float(use.mean())
    # Resample entire formulas; conditional on these out-of-fit predictions, not on refitting.
    rng = np.random.default_rng(731)
    _, ix = np.unique(t["formula"].to_numpy(), return_inverse=True)
    counts = np.bincount(ix)
    agg = np.stack(
        [np.bincount(ix, weights=v) for v in [d, decisions["gate"] * d, decisions["transport"] * d]]
    )
    choices = rng.integers(len(counts), size=(1000, len(counts)))
    scores = agg[:, choices].sum(axis=2) / counts[choices].sum(axis=1)
    for i, key in enumerate(("gate", "transport"), 1):
        paired = scores[i] - np.maximum(0, scores[0])
        out[key + "_over_best_fixed_ci"] = np.quantile(paired, [0.025, 0.975]).tolist()
    return out


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    with Scope(whole=True) as scope:
        t, names = data_table(args.data)
        predictions, sizes = evaluate(t, names)
        diff = (predictions["release"] - predictions["insert"]).to_numpy()
        results = {
            "release_disagreements": int((np.abs(diff) > 1e-7).sum()),
            "release_minus_archived_mean": diff.mean(),
            "features": names,
            "transport_training_queries": sizes,
            "all": report(predictions),
            "sources": {},
            "cells": {},
        }
        for (pool,), subset in predictions.partition_by("pool", as_dict=True).items():
            results["sources"][pool] = report(subset)
        for (pool, cls), subset in predictions.partition_by("pool", "cls", as_dict=True).items():
            results["cells"][f"{pool}/{cls}"] = report(subset)
        args.out.mkdir(exist_ok=True, parents=True)
        predictions.write_parquet(args.out / "gate_queries.parquet")
    results["usage"] = {"scope": scope.report(), "process": process()}
    (args.out / "gate.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
