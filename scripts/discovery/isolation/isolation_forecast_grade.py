"""Recurrent publication forecasts with missed reports retained at zero credit."""

import json

import numpy as np
import polars as pl

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import isolation_forecast as issue
from scripts.discovery.refit_model_data import digest, require

ROOT, C, ARMS = issue.ROOT, issue.C, issue.ARMS
PIN = "6db4134db173dd24b6ddd2294b065c7d4f9e64b085f90e231ff4581f17a82c50"


def release(cut):
    doc = json.loads(checked(ROOT / "issue.json", PIN).read_bytes())
    require(
        doc["events"] == issue.EVENTS
        # 42078 and the equivalent positional-before-keyword spelling (identical AST).
        and doc["program"] == "29031c794fe368a3052b797e8607ef2965255435afdc3a7ebf5257af94259237"
        and digest(issue.__file__) == "ffad0402e6b1bff8d550f81df0086edd6661ac5486e5c10a97a74d4271624caf"
        and not doc["promotion"]
        and tuple(doc["arms"]) == ARMS,
        "changed future rate release",
    )
    data = pl.read_parquet(checked(ROOT / f"{cut}.parquet", doc["reports"][str(cut)]["payload"]))
    require(
        data["key"].is_unique().all() and np.isfinite(data.select(ARMS).to_numpy()).all(),
        "bad chemistry projection",
    )
    return data, doc["block"]


def rewards(frame, arms):
    harmonic = np.r_[0, np.cumsum(1.0 / np.arange(1, 26))]
    out = {}
    for k in arms:
        score = C(k)
        rank, n, loss = (
            frame.select(
                score.rank("min", descending=True).over("formula").alias("start"),
                pl.len().over("formula", k).alias("width"),
                (score.exp().sum().over("formula").log() - score).alias("loss"),
            )
            .to_numpy()
            .T
        )
        a = rank.astype(int) - 1
        b = a + n.astype(int)
        out[k] = np.stack(
            ((harmonic[b.clip(max=25)] - harmonic[a.clip(max=25)]) / n, (a == 0) / n, loss), axis=1
        )
    return np.stack(list(out.values()), axis=1)


def paired(frame, rr, arms):
    from scripts.discovery import round_grade

    ids = frame["formula"].rank("dense").to_numpy()
    j = arms.index("mixture")
    names = tuple(k for k in arms if k != "mixture")
    effects = np.stack([rr[:, j] - rr[:, arms.index(k)] for k in names], axis=1)
    _, band = round_grade.intervals(ids, effects[:, :, None])
    return dict(
        n=len(frame),
        formulas=len(np.unique(ids)),
        mean=dict(zip(arms, rr.mean(0).tolist(), strict=True)),
        contrasts={k: [float(effects[:, i].mean()), *band[i, 0].tolist()] for i, k in enumerate(names)},
    )


def assess(frame, cut, start, end):
    old, block = release(cut)
    x = old.drop_nulls("formula").with_row_index("idx").with_columns(rivals=pl.len().over("formula") - 1)
    unknown = (
        frame.filter(C("lotus") & C("year").is_null() & C("doi").is_not_null())
        .group_by("key")
        .agg(extra=pl.len())
    )
    x = x.join(unknown, on="key", how="left", validate="1:1", maintain_order="left").with_columns(
        optimistic=(C("n") + C("extra").fill_null(0)).log()
    )
    arms = (*ARMS, "optimistic")
    values = rewards(x, arms)
    target = (
        frame.filter(C("year").is_between(start, end) & C("lotus"))
        .select("key", "formula", "doi", "genera")
        .with_columns(w=1.0 / pl.len().over("doi"))
    )
    matched = target.join(
        x.select("key", "formula", "genera", "idx", "rivals"),
        on=["key", "formula"],
        how="inner",
        validate="m:1",
        suffix="_old",
    )
    require(np.isclose(target["w"].sum(), target["doi"].n_unique()), "article weights")
    stats = dict(
        articles=target["doi"].n_unique(),
        events=len(target),
        available=len(matched),
        weight_available=matched["w"].sum() / target["w"].sum(),
        calendar=block,
    )
    idx = matched["idx"].to_numpy()
    means = np.einsum("i,ijk->jk", matched["w"].to_numpy(), values[idx])
    means[:, :2] /= target["w"].sum()
    means[:, 2] /= matched["w"].sum()
    stats["weighted"] = dict(zip(arms, means.tolist(), strict=True))
    for k, flag in {
        "all": pl.lit(True),
        "new_genus": (C("genera_old").list.len() > 0)
        & (C("genera").list.set_difference("genera_old").list.len() > 0),
    }.items():
        distinct = matched.filter((C("rivals") > 0) & flag).unique("key").sort("key")
        rr = values[distinct["idx"].to_numpy(), :, 0]
        stats[k] = paired(distinct, rr, arms)
    print(
        cut,
        stats["articles"],
        stats["available"],
        stats["all"]["n"],
        stats["all"]["mean"],
        stats["all"]["contrasts"]["count"],
        flush=True,
    )
    return stats


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits

    with usage.Scope() as scope, threadpool_limits(limits=1):
        frame, block = issue.read()
        scores = {cut: assess(frame, cut, start, end) for cut, start, end in issue.dates.PERIODS}
        require(all(s["calendar"] == block for s in scores.values()), "different mask")
        issue.io.publish(ROOT / "chronology.json", scope, issue=PIN, program=digest(__file__), scores=scores)
