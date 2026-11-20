"""Read conditional evidence, source/abundance transport, and paired changes in incumbent ranks."""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.usage import Scope, process

BASE = Path("data/tmp/toys_20261119/astra/challenge")


def boot(groups, vals):
    _, idx = np.unique(groups, return_inverse=True)
    n = np.bincount(idx)
    s = np.bincount(idx, weights=vals)
    if len(s) == 1:
        return [None, None]
    rng = np.random.default_rng(91307)
    draws = rng.integers(0, len(s), size=(1000, len(s)), dtype=np.int32)
    means = s[draws].sum(1) / n[draws].sum(1)
    return np.quantile(means, [0.025, 0.975]).tolist()


def standardize(ns, v):
    bins = np.digitize(ns, [1.5, 5.5, 20.5])
    bins = np.where(ns == 0, 4, bins)
    numerator = np.array([124, 38, 8, 0, 0]) / 170
    counts = np.bincount(bins, minlength=5)
    w = numerator[bins] / counts[bins]
    if w.sum() == 0:
        return dict(mass=0.0, n=0, ess=0.0, value=None, counts=counts.tolist())
    return dict(
        mass=float(w.sum()),
        n=int((w > 0).sum()),
        ess=float(w.sum() ** 2 / (w @ w)),
        value=float(v @ w / w.sum()),
        counts=counts.tolist(),
    )


def paired(df, metric):
    broad = df.pivot(on="arm", index="i", values=metric)
    meta = df.unique("i").drop("arm", metric)
    return broad.join(meta, on="i", validate="1:1")


def subsets(p):
    for (panel,), group in p.group_by("panel"):
        yield panel, group
        if panel == "M":
            external = group.filter(pl.col("source") != "enveda-180")
            if len(external):
                yield panel + "/other_source", external
        for col, prefix in [("source", "source"), ("pool", "pool"), ("cls", "cls")]:
            for (val,), sub in group.group_by(col):
                if val is not None:
                    yield f"{panel}/{prefix}={val}", sub
        for label, expr in [
            ("literature<=10", pl.col("lit").is_between(0, 10)),
            ("exotic", pl.col("exotic")),
            ("protonation_only", ~pl.col("exotic")),
            ("same_formula_swap", pl.col("strict")),
            ("different_swap", pl.col("different")),
            ("same_formula_different_swap", pl.col("strict") & pl.col("different")),
        ]:
            sub = group.filter(expr)
            if len(sub):
                yield f"{panel}/{label}", sub


def read(out):
    cases = pl.read_parquet(out / "rank_cases.parquet")
    # Match the fit's one intercept-only pseudo-observation for mathematically defined test loss
    # when an entire adduct type has zero Enveda-180 training support.
    fit = json.loads((out / "rank_run.json").read_text())
    mean = np.array(fit["training_mean"])
    n_fit = fit["fits"][-1]["n"]
    prob = (n_fit * mean + 1 / len(mean)) / (n_fit + 1)
    code = {name: i for i, name in enumerate(fit["adducts"])}
    inds = [[code[v] for v in bag.split()] for bag in cases["adducts"]]
    cases = cases.with_columns(
        marginal_nll=pl.Series([-np.log(prob[ix]).mean() for ix in inds]),
        unsupported=pl.Series([bool(np.any(mean[ix] == 0)) for ix in inds]),
    )

    cls = (
        pl.read_parquet("data/splits/queries.parquet", columns=["cls"])
        .with_row_index("qid")
        .with_columns(panel=pl.lit("X"))
    )
    cases = cases.join(cls, on=["panel", "qid"], how="left", validate="m:1")
    cols = cases.columns
    pairs = pl.read_parquet(out / "rank_pairs.parquet")
    front = pl.read_parquet(out / "rank_frontier.parquet")
    meta = cases.select("i", *[c for c in ["cls", "strict", "different"]])
    p = pairs.filter(fraction=1.0).join(meta, on="i")
    a = (
        paired(p, "auc")
        .drop("win", "won")
        .join(p.filter(arm="bag").select("i", "win", "won"), on="i", validate="1:1")
    )
    ps = {}
    for label, group in subsets(a):
        x = group["bag"].to_numpy()
        f = group["group"].to_numpy()
        w = group["mass"].to_numpy()
        d = dict(
            n=len(group),
            formulas=group["group"].n_unique(),
            pairs=int(group["n"].sum()),
            pair_auc=group["win"].sum() / group["n"].sum(),
            weighted_auc=float(np.mean(group["won"].to_numpy()[w > 0] / w[w > 0])) if (w > 0).any() else None,
            auc=x.mean(),
            ci=boot(f, x),
            low_pop=standardize(group["ns"].to_numpy(), x),
            curves={},
        )
        for arm in ["swap", "blank", "static_D5", "polarity", "within_pol"]:
            y = group[arm].to_numpy()
            d[arm] = y.mean()
            d[f"vs_{arm}"] = dict(d=float((x - y).mean()), ci=boot(f, x - y))
        reach = (
            pairs.filter((pl.col("arm") == "bag") & pl.col("i").is_in(group["i"].implode()))
            .group_by("fraction")
            .agg(pl.col("auc").mean())
        )
        d["curves"] = dict(reach.sort("fraction").iter_rows())
        ps[label] = d

    fs = {}
    for (inc,), group in front.group_by("incumbent"):
        t = group.select("i", "arm", "rr").pivot(on="arm", index="i", values="rr")
        g = cases.filter(pl.col("panel").is_in(["N", "X"])).select(cols).join(t, on="i", how="left")
        counts = g.filter(pl.col("none").is_null()).group_by("panel").len()
        assert counts.height == 0, counts
        for name, sub in subsets(g):
            f = sub["group"].to_numpy()
            d = dict(n=len(sub), listed_top25=int((sub["none"] > 0).sum()), baseline=sub["none"].mean())
            for arm in ["own25", "own100", "swap25", "pol25"]:
                x = (sub[arm] - sub["none"]).to_numpy()
                d[arm] = dict(
                    delta=float(x.mean()), ci=boot(f, x), gain=int((x > 0).sum()), loss=int((x < 0).sum())
                )
            d["own_minus_swap"] = float((sub["own25"] - sub["swap25"]).mean())
            d["abundance_matched_gain"] = standardize(
                sub["ns"].to_numpy(), (sub["own25"] - sub["none"]).to_numpy()
            )
            fs[f"{name}/{inc}"] = d
    control = (
        cases.group_by("panel", "source")
        .agg(
            pl.len().alias("n"),
            pl.col("adduct_nll", "marginal_nll", "swap_nll").mean(),
            pl.col("unsupported").sum(),
        )
        .to_dicts()
    )
    return dict(cases=control, pairs=ps, frontier=fs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=BASE)
    out = p.parse_args().out
    with Scope(whole=True) as scope:
        res = read(out)
    res.update(scope=scope.report(), process=process())
    (out / "rank_summary.json").write_text(json.dumps(res, indent=2))
