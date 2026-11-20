"""Dependence and direct paired-error checks for the published NP-example observability model."""

import argparse
import json
from functools import cache
from pathlib import Path

import numpy as np
import polars as pl

from casmi.metric import MAX_RANK, expected_rr
from casmi.usage import Scope, process


def rr_count(k):
    return np.where(k < MAX_RANK, 1 / (1.0 + k), 0.0)


def independent(p):
    p = np.asarray(p, dtype=float)
    p = p[p > 0]
    count = np.zeros(min(MAX_RANK, len(p) + 1))
    count[0] = 1
    for x in p:
        count[1:] = count[1:] * (1 - x) + count[:-1] * x
        count[0] *= 1 - x
    return float(count @ (1 / np.arange(1, len(count) + 1)))


def couplings(p):
    p = np.asarray(p, dtype=float)
    assert np.all((p >= 0) & (p <= 1))
    p = np.sort(p[p > 0])[::-1]
    mu = p.sum()
    n = int(mu)
    balanced = (1 - mu + n) * rr_count(n) + (mu - n) * rr_count(n + 1)
    # For shared U the rival count changes only at the ordered marginal probabilities.
    mass = -np.diff(np.r_[1.0, p, 0.0])
    nested = mass @ rr_count(np.arange(len(mass)))
    return float(balanced), independent(p), float(nested)


@cache
def tie_quadrature(n):
    u, w = np.polynomial.legendre.leggauss((n + 2) // 2)
    return (u + 1) / 2, w / 2


def shuffled(better, tied):
    p, t = np.array(better), np.array(tied)
    if not np.any(t):
        return independent(p)
    # The truth's uniform tie-breaking priority is shared by all tied rivals. Given it,
    # outranking events are independent. The integrand is a polynomial of degree count(t>0).
    u, w = tie_quadrature(int(np.count_nonzero(t)))
    return float(sum(a * independent(p + v * t) for v, a in zip(u, w, strict=True)))


def rank(better, tied):
    return expected_rr(np.array(better, dtype=int), np.array(tied, dtype=int))


def recurrence(m, group):
    group = [*group, "band"]
    pair = m.group_by(*group, "tkey").agg(k=pl.col("bad").sum().cast(pl.Int64))
    same = pair.group_by(group).agg(same=(pl.col("k") * (pl.col("k") - 1)).sum(), rivals=pl.len())
    scan = m.group_by(*group, "q").agg(k=pl.col("bad").sum().cast(pl.Int64))
    trial = (
        scan.group_by(group)
        .agg(
            cross=pl.col("k").sum() ** 2 - (pl.col("k") ** 2).sum(), denom=pl.col("k").sum() * (pl.len() - 1)
        )
        .join(same, on=group)
        .filter((pl.col("rivals") >= 2) & (pl.col("denom") > 0))
        .with_columns(other=(pl.col("cross") - pl.col("same")) / (pl.col("rivals") - 1))
    )
    # For each (starting strict loss, different scan), weight the alternative rivals equally.
    return (
        trial.group_by("lg")
        .agg(
            cells=pl.len(),
            formulas=pl.col("formula").n_unique(),
            episodes=pl.col("denom").sum(),
            repeat_same=pl.col("same").sum() / pl.col("denom").sum(),
            repeat_other=pl.col("other").sum() / pl.col("denom").sum(),
        )
        .sort("lg")
        .to_dicts()
    )


def repeated(obs):
    cols = ["q", "cond", "formula", "fold", "qkey", "tkey", "lg", "pairwise", "band"]
    m = (
        pl.scan_parquet(obs / "measured.parquet")
        .select(cols)
        .filter(pl.col("lg").is_in(["e180 timsTOF", "pluskal Orbitrap"]))
        .join(pl.scan_parquet(obs / "near_copy.parquet").select("q"), on="q", how="anti")
        .collect()
    )
    group = ["lg", "formula", "qkey", "cond", "fold"]
    assert m.unique(["q", "tkey"]).height == m.height
    m = m.with_columns(nq=pl.col("q").n_unique().over(group)).filter(pl.col("nq") >= 2)
    m = m.filter(pl.len().over([*group, "tkey"]) == pl.col("nq"))
    m = m.filter(pl.col("tkey").n_unique().over(group) >= 2).with_columns(
        bad=(pl.col("pairwise") < 0), tie=(pl.col("pairwise") == 0)
    )
    pairs = m.group_by(*group, "tkey").agg(p=pl.col("bad").mean(), t=pl.col("tie").mean())
    cells = pairs.group_by(group).agg(
        pl.col("p", "t"),
        mu=pl.col("p").sum(),
        shuffled_copairs=((pl.col("p").sum() ** 2 - (pl.col("p") ** 2).sum()) / 2),
    )
    aq = m.group_by(*group, "q").agg(better=pl.col("bad").sum(), tied=pl.col("tie").sum())
    aq = aq.with_columns(rr=pl.Series(rank(aq["better"], aq["tied"])), b=pl.col("better").cast(pl.Int32))
    joint = aq.group_by(group).agg(
        joint_rr=pl.col("rr").mean(),
        scans=pl.len(),
        joint_copairs=(pl.col("b") * (pl.col("b") - 1) / 2).mean(),
    )
    cells = (
        cells.with_columns(
            shuffle_rr=pl.Series([shuffled(p, t) for p, t in cells.select("p", "t").iter_rows()]),
            rivals=pl.col("p").list.len(),
        )
        .drop("p", "t")
        .join(joint, on=group, validate="1:1")
    )
    return cells, recurrence(m, group)


def cluster_summary(group):
    # Point estimate weights each assay cell equally. Resample formulas as whole clusters.
    g = group.group_by("formula").agg(n=pl.len(), diff=(pl.col("joint_rr") - pl.col("shuffle_rr")).sum())
    n, d = g["n"].to_numpy(), g["diff"].to_numpy()
    if not len(g):
        return {"cells": 0}
    rng = np.random.default_rng(19)
    boot = []
    for _ in range(10):
        draw = rng.integers(len(n), size=(200, len(n)))
        boot.extend((d[draw].sum(1) / n[draw].sum(1)).tolist())
    return dict(
        cells=len(group),
        formulas=len(n),
        folds=group["fold"].n_unique(),
        scans=int(group["scans"].sum()),
        truths=group["qkey"].n_unique(),
        mean_rivals=group["rivals"].mean(),
        mu=group["mu"].mean(),
        rr=group["joint_rr"].mean(),
        shuffled=group["shuffle_rr"].mean(),
        delta=d.sum() / n.sum(),
        ci=np.quantile(boot, [0.025, 0.975]).tolist(),
        copairs=group["joint_copairs"].mean(),
        shuffled_copairs=group["shuffled_copairs"].mean(),
    )


def score_rows(data, runs, obs):
    riv = pl.read_parquet(obs / "npex_rival_p.parquet", columns=["qid", "ik14", "p", "has_spec"])
    keys = ["qid", "ik14"]
    w = pl.read_parquet(obs / "npex_windows.parquet", columns=[*keys, "is_true"])
    assert riv.unique(keys).height == len(riv) and w.unique(keys).height == len(w)
    for name, path in [
        ("c2", runs / "aligned/c2/bucket/scores/writer_canon.parquet"),
        ("F", data / "tmp/basin_20261119/f_ll_npex.parquet"),
    ]:
        scores = pl.read_parquet(path, columns=[*keys, "score"]).rename({"score": name})
        w = w.join(scores, on=keys, how="left", validate="1:1")
    baseline = w.filter("is_true").group_by("qid").agg(pl.col("c2", "F").max().name.suffix("_truth"))
    w = riv.join(w.select(*keys, "c2", "F"), on=keys, validate="1:1").join(baseline, on="qid", validate="m:1")
    assert len(w) == len(riv)
    for name in ("c2", "F"):
        x, y = pl.col(name), pl.col(name + "_truth")
        # Preserve the source comparison's convention for unscored keys and missing truth scores.
        w = w.with_columns(
            (y - x).sign().fill_null(0).cast(pl.Int8).alias(name + "_margin"),
            (x.is_null() | y.is_null()).alias(name + "_missing"),
        )
    return w


def score_laws(w, mode):
    rows = []
    for (qid,), g in w.partition_by("qid", as_dict=True).items():
        for label in ("all", "c2", "F"):
            if label == "all":
                s = g
                rr = None
            else:
                m = g[label + "_margin"].to_numpy()
                rr = float(rank(sum(m < 0), sum(m == 0)))
                s = g.filter(pl.col(label + "_margin") < 0)
            b, i, n = couplings(s["p"])
            rows.append(
                dict(
                    qid=qid,
                    subset=mode,
                    which=label,
                    rivals=len(s),
                    library=int(s["has_spec"].sum()),
                    mu=s["p"].sum(),
                    balanced=b,
                    ind=i,
                    nested=n,
                    model_rr=rr,
                )
            )
    return pl.DataFrame(rows, infer_schema_length=None)


def cross_reference(obs, w):
    x = pl.read_parquet(obs / "npex_cross.parquet").rename({"tkey": "ik14"})
    bag = (
        pl.read_parquet(obs / "npex_queries.parquet", columns=["qid", "spec_id"])
        .explode("spec_id", empty_as_null=False)
        .rename({"spec_id": "q"})
    )
    assert x.unique(["q", "qid", "ik14"]).height == len(x)
    in_bag = x.join(bag, on=["qid", "q"], how="semi")
    pairs = in_bag.group_by("qid", "ik14").agg(
        energy=pl.col("me").sum(), scans=pl.len(), ncondition=pl.col("nrc").mean()
    )
    c = pairs.join(w, on=["qid", "ik14"], validate="1:1").with_columns(
        ent=pl.col("energy").sign().cast(pl.Int8)
    )
    nr = len(c)
    coverage = dict(
        raw_scan_pairs=len(x),
        in_bag_scan_pairs=len(in_bag),
        measured_identity_pairs=len(pairs),
        db_identity_pairs=nr,
        db_scan_pairs=int(c["scans"].sum()),
        raw_truths=x["qid"].n_unique(),
        truths=c["qid"].n_unique(),
        multi_scan_pairs=int((c["scans"] >= 2).sum()),
    )
    rows = []
    for (qid,), g in c.partition_by("qid", as_dict=True).items():
        ent = g["ent"].to_numpy()
        spectral_rr = float(rank(sum(ent < 0), sum(ent == 0)))
        for name in ("c2", "F"):
            m = g[name + "_margin"].to_numpy()
            oracle = np.maximum(m, ent)
            block = ent[m < 0]
            rows.append(
                dict(
                    qid=qid,
                    model=name,
                    n=len(g),
                    spectrum_rr=spectral_rr,
                    model_rr=float(rank(sum(m < 0), sum(m == 0))),
                    oracle_rr=float(rank(sum(oracle < 0), sum(oracle == 0))),
                    both_rr=float(rank(sum(block < 0), sum(block == 0))),
                    blockers=int(sum(m < 0)),
                    errors_in_both=int(sum(block < 0)),
                    spectral_errors=int(sum(ent < 0)),
                    model_ties=int(sum(m == 0)),
                    spectral_ties=int(sum(ent == 0)),
                    missing=int(g[name + "_missing"].sum()),
                    independent=independent(g["p"]),
                    expected_both_rr=independent(g["p"].to_numpy()[m < 0]),
                )
            )
    return pl.DataFrame(rows), coverage


def run(data, runs, out):
    obs = data / "tmp/toys_20261119/observe"
    w = score_rows(data, runs, obs)
    laws = score_laws(w, "DB")
    cross, coverage = cross_reference(obs, w)
    source = pl.read_parquet(
        obs / "npex_vs_models.parquet", columns=["qid", "scorer", "rr", "rr_obs"]
    ).rename({"scorer": "which", "rr": "old_rr", "rr_obs": "old_ind"})
    lawcheck = laws.filter(pl.col("which") != "all").join(source, on=["qid", "which"], validate="1:1")
    assert np.allclose(lawcheck["model_rr"], lawcheck["old_rr"])
    ceilings = pl.read_parquet(obs / "npex_ceiling.parquet", columns=["qid", "rr_ind", "rr_frail"])
    good = 1 - 74 / 5197  # Exact e180 observed bad/query ratio, ceiling.log.
    check = laws.filter(pl.col("which") == "all").join(ceilings, on="qid", validate="1:1")
    cells, recurring = repeated(obs)
    lig = {}
    for (lg,), group in cells.partition_by("lg", as_dict=True).items():
        for cut in (0, 0.5):
            lig[f"{lg}, mu >= {cut}"] = cluster_summary(group.filter(pl.col("mu") >= cut))
    summary = {}
    for (name,), g in laws.partition_by("which", as_dict=True).items():
        factor = good if name == "all" else 1.0
        summary[name] = dict(
            q=len(g),
            rivals=int(g["rivals"].sum()),
            has_spec=int(g["library"].sum()),
            mu=g["mu"].mean(),
            model_rr=g["model_rr"].mean(),
            **{v: g[v].mean() * factor for v in ("balanced", "ind", "nested")},
        )
    for (name,), g in cross.partition_by("model", as_dict=True).items():
        coverage[name] = dict(
            q=len(g),
            **{
                v: g[v].mean()
                for v in [
                    "spectrum_rr",
                    "model_rr",
                    "oracle_rr",
                    "both_rr",
                    "independent",
                    "expected_both_rr",
                ]
            },
            **{
                v: int(g[v].sum())
                for v in [
                    "blockers",
                    "errors_in_both",
                    "spectral_errors",
                    "model_ties",
                    "spectral_ties",
                    "missing",
                ]
            },
        )
    out.mkdir(exist_ok=True, parents=True)
    laws.write_parquet(out / "observe_db.parquet")
    cross.write_parquet(out / "observe_cross.parquet")
    cells.write_parquet(out / "observe_repeated.parquet")
    return dict(
        laws=summary,
        transfer=coverage,
        repeated=lig,
        recurrence=recurring,
        old_ind=check["rr_ind"].mean(),
        old_frail=check["rr_frail"].mean(),
        good=good,
        full_max_metric_delta=float(
            np.abs(check["rr_ind"].to_numpy() - good * check["ind"].to_numpy()).max()
        ),
        unscored={s: int(w[s + "_missing"].sum()) for s in ["c2", "F"]},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--runs", type=Path, default=Path("../../runs"))
    p.add_argument("--out", type=Path, default=Path("data/tmp/toys_20261119/astra/challenge"))
    a = p.parse_args()
    with Scope(whole=True) as scope:
        result = run(a.data, a.runs, a.out)
    result.update(scope=scope.report(), main=process())
    (a.out / "observe_result.json").write_text(json.dumps(result, indent=2) + "\n")
