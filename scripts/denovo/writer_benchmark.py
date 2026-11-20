"""Score any frozen writer overlay against the exact full .510 issuance."""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.usage import Scope, process
from scripts.denovo.td_decode import digest

ROOT = Path("tmp/toys_20261119/astra")
PANEL = ROOT / "challenge_native_sim/binding/joint_incumbents_2750/queried.parquet"
ORDER = ROOT / "challenge_f0_placement/policy/release_order.parquet"
TRUTH = Path("eval_lists/v1/queries.parquet")
MIX = ROOT / "challenge_f0_placement/mix24/witnesses.parquet"


def rr(rank):
    return pl.when(rank.is_between(1, 25)).then(1. / rank).otherwise(0.)


def bind(data):
    archive = pl.read_parquet(data / PANEL)
    truth = pl.read_parquet(data / TRUTH, columns=["qid", "key", "formula"])
    q = archive.join(truth, on="qid", validate="1:1")
    keyed = q.select("qid", metric_key="key")
    ranks = (
        pl.scan_parquet(data / ORDER).select("qid", "metric_key", "old_rank")
        .join(keyed.lazy(), on=["qid", "metric_key"], how="semi").collect(engine="streaming")
    )
    q = q.join(ranks.select("qid", baseline_rank="old_rank"), on="qid", how="left", validate="1:1").with_columns(
        baseline_rr=rr(pl.col("baseline_rank")),
        stock_present=pl.col("baseline_rank").is_not_null(),
        headline=(pl.col("cls") == "C3") & (pl.col("nn_lib") < .7),
    )
    if len(q) != 2750 or q["headline"].sum() != 524:
        raise ValueError("The signed baseline 2,750/524 panel counts changed")
    if (q["judge_weight"].sum() - 1) ** 2 > 1e-12:
        raise ValueError("The judge manifest has invalid mass")
    if q.filter((pl.col("rr510") - pl.col("baseline_rr")).abs() > 1e-9).height:
        raise ValueError("The full metric-key replay disagrees with Astra's exact .510 score")
    return q.select(
        "qid", "key", "formula", "judge_weight", "pool", "cls", "headline", "query_exposure", "stock_present",
        "baseline_rank", "baseline_rr", "rr_w1", "nn_lib",
    ).sort("qid")


def score(q, issued):
    if issued.height != len(q) or issued["qid"].n_unique() != len(q):
        raise ValueError("Every frozen query needs one issued list, including empty lists")
    lists = q.join(issued, on="qid", validate="1:1")
    if len(lists) != len(q):
        raise ValueError("Writer results do not match the frozen query roster")
    if lists.filter(pl.col("keys").is_null() | pl.col("keys").list.eval(pl.element().is_null()).list.any()
                    | (pl.col("keys").list.n_unique() != pl.col("keys").list.len())).height:
        raise ValueError("Expected each issued order to have distinct competition keys")
    ranks = (
        lists.select("qid", "key", "keys").explode("keys", empty_as_null=True)
        .with_columns(issued_rank=pl.int_range(1, pl.len() + 1).over("qid"))
        .filter(pl.col("keys") == pl.col("key")).select("qid", "issued_rank")
    )
    with_rr = lists.drop("keys").join(ranks, on="qid", how="left", validate="1:1").with_columns(
        new_rr=rr(pl.col("issued_rank")),
    ).with_columns(
        delta=pl.col("new_rr") - pl.col("baseline_rr"),
    )
    return with_rr.with_columns(
        absent_credit=pl.when(~pl.col("stock_present")).then(pl.col("new_rr")).otherwise(0.),
        listed_gain=pl.when(pl.col("stock_present")).then(pl.col("delta").clip(lower_bound=0.)).otherwise(0.),
        listed_loss=pl.when(pl.col("stock_present")).then((-pl.col("delta")).clip(lower_bound=0.)).otherwise(0.),
    )


def metrics(q):
    present = q["stock_present"]
    arms = ["baseline_rr", "rr_w1", *[c for c in ("new_rr", "absent_credit", "listed_gain", "listed_loss", "delta")
                                   if c in q.columns]]
    w = q["judge_weight"]
    mass = w.sum()
    return {"n": len(q), "native_judge_mass": mass, "stock_absent": len(q) - present.sum(),
            "stock_absent_native_mass": q.filter(~pl.col("stock_present"))["judge_weight"].sum(),
            "uniform": {c: q[c].mean() for c in arms},
            "native_judge_conditional": {c: (q[c] * w).sum() / mass if mass else None for c in arms},
            "native_judge_full_contribution": {c: (q[c] * w).sum() for c in arms}}


def intervals(rows):
    terms = rows.group_by("formula").agg(
        weighted=(pl.col("delta") * pl.col("judge_weight")).sum(), mass=pl.col("judge_weight").sum(),
        uniform=pl.col("delta").sum(), count=pl.len(),
    ).sort("formula")
    rng = np.random.default_rng(20261120)
    samples = rng.integers(len(terms), size=(2000, len(terms)), dtype=np.int32)
    estimates = {}
    for name, value, mass in (("native", "weighted", "mass"), ("uniform", "uniform", "count")):
        numer = terms[value].to_numpy()[samples].sum(1)
        denom = terms[mass].to_numpy()[samples].sum(1)
        included = denom > 0
        estimates[name] = np.quantile(numer[included] / denom[included], [.025, .975]).tolist() if included.any() else None
    return estimates


def mix_scenarios(data, rows):
    witnesses = pl.read_parquet(data / MIX)
    names = [c for c in witnesses.columns if c.startswith(("24_4_", "24_8_"))]
    q = rows.select("qid", "delta", "absent_credit", "listed_gain", "listed_loss").with_columns(
        pl.col("qid").cast(pl.Int64),
    ).join(witnesses.select("qid", *names), on="qid", validate="1:1")
    if len(q) != len(rows):
        raise ValueError("The transport witnesses are incomplete for the stated query roster")
    return {col: {term: (q[col] * q[term]).sum() for term in ("delta", "absent_credit", "listed_gain", "listed_loss")}
            for col in names}


def summarize(rows):
    top = rows.filter("headline")
    outcome = {"all": metrics(rows), "headline": metrics(top),
               "headline_by_pool": {name[0]: metrics(t) for name, t in top.partition_by("pool", as_dict=True).items()},
               "headline_by_exposure": {name[0]: metrics(t)
                                        for name, t in top.partition_by("query_exposure", as_dict=True).items()}}
    if "delta" in rows.columns:
        outcome["paired_formula_intervals"] = {"all": intervals(rows), "headline": intervals(top)}
    return outcome


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--issued", type=Path)
    args = parser.parse_args()
    with Scope(.05, whole=True) as scope:
        rows = bind(args.data)
        name = "baseline"
        if args.issued is not None:
            rows = score(rows, pl.read_parquet(args.issued, columns=["qid", "keys"]))
            name = "evaluation"
        rows.write_parquet(args.out / f"{name}.parquet")
        result = summarize(rows)
        if args.issued is not None:
            result["mix24_scenarios"] = mix_scenarios(args.data, rows)
    result.update(scope=scope.report(), process=process(), gpu_s=0,
                  bindings={str(p): digest(args.data / p) for p in (PANEL, ORDER, TRUTH)})
    (args.out / f"{name}.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
