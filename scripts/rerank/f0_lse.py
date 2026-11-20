"""Compare arithmetic and log-mean-exp f0 offsets on complete cached placebo bags."""

import argparse
import json
from pathlib import Path

import polars as pl

from casmi import usage
from scripts.rerank.f0_centre import (
    feature_rows,
    fit_centres,
    formula_family,
    logmeanexp,
    verified_background,
)
from scripts.rerank.f0_centre_read import read as slot_read
from scripts.rerank.f0_centre_read import uncertainty
from scripts.rerank.placebo import FKEY

OUT = Path("data/tmp/cached_rerank_20261120")
LEDGER = Path("data/tmp/rerank_20261119/listed_placebo")
BETAS = (0., .25, .5, 1., 2., 4., 8.)


def read():
    saved = (pl.read_parquet(LEDGER / "paired_margins.parquet")
             .filter(pl.col("feature") == "f0", pl.col("assay") == "exact"))
    edge = (pl.read_parquet(LEDGER / "edges.parquet", columns=["edge_id", "rival_scored_sid", "truth_scored_sid",
                                                                "rival_origin", "truth_origin"])
            .join(saved.select("edge_id"), on="edge_id", how="semi"))
    bags = (pl.read_parquet(LEDGER / "bags.parquet", columns=["edge_id", "slot", "spectra", "tier", "donor_mol_id"])
            .filter(pl.col("tier") == "exact").join(edge, on="edge_id", validate="m:1")
            .explode("spectra", empty_as_null=False).rename({"spectra": "spectrum_row"}))
    req = pl.read_parquet(LEDGER / "f_requests.parquet")
    new = pl.read_parquet(LEDGER / "scoring/f_results.parquet")
    scores = req.join(new, on=FKEY, how="left", validate="1:1").select(
        *FKEY, score=pl.coalesce("f0_ll", "new_f").cast(pl.Float64))
    for leg in ("truth", "rival"):
        bags = bags.join(scores.rename({"sid": f"{leg}_scored_sid", "score": leg}),
                         on=[f"{leg}_scored_sid", "spectrum_row"], how="left", validate="m:1")
    complete = (bags.group_by("edge_id", "slot", "donor_mol_id")
                .agg(pl.col("truth", "rival").mean(),
                     valid=(pl.col("truth").is_finite().fill_null(False) &
                            pl.col("rival").is_finite().fill_null(False)).all())
                .filter("valid").group_by("edge_id", "donor_mol_id").agg(pl.col("truth", "rival").mean()))
    out = complete.group_by("edge_id").agg(*[
        (logmeanexp("rival", beta) - logmeanexp("truth", beta)).alias(f"offset_{beta}") for beta in BETAS
    ]).join(saved, on="edge_id", validate="1:1").join(
        edge.select("edge_id", same_origin=pl.col("rival_origin") == pl.col("truth_origin")), on="edge_id", validate="1:1")
    if len(out) != len(saved) or out.select((pl.col("placebo") - pl.col("offset_0.0")).abs().max()).item() > 1e-10:
        raise ValueError("matched donor arithmetic reconstruction differs from the frozen ledger")
    return out.with_columns(family=pl.col("formula").map_elements(formula_family, return_dtype=pl.String))


def summarise(out):
    cells = [
        ("all", out), ("far", out.filter(pl.col("band") == "<.5")),
        ("same-origin far", out.filter(pl.col("band") == "<.5", "same_origin")),
        ("cross-origin far", out.filter(pl.col("band") == "<.5", ~pl.col("same_origin"))),
    ]
    result = []
    for cell, data in cells:
        for label, weight in (("judge", "judge_loss"), ("uniform", "query_credit")):
            data = data.with_columns(weight=pl.col(weight))
            for beta in BETAS:
                d = data.with_columns(margin=pl.col("native") - pl.col(f"offset_{beta}"))
                d = d.with_columns(change=pl.col("margin") - pl.col("residual"),
                                   flip=((pl.col("margin") <= 0).cast(pl.Int8) -
                                         (pl.col("residual") <= 0).cast(pl.Int8)))
                offset, margin, change, flip, abschange = d.select(*[
                    (pl.col(c) * pl.col("weight")).sum() / pl.col("weight").sum()
                    for c in (f"offset_{beta}", "margin", "change", "flip")
                ], abschange=(pl.col("change").abs() * pl.col("weight")).sum() / pl.col("weight").sum()).row(0)
                result.append(dict(cell=cell, weight=label, beta=beta, pairs=len(d),
                                   queries=d["qid"].n_unique(), offset=offset, margin=margin,
                                   margin_delta=change, absolute_change=abschange, win_delta=flip,
                                   cluster90=uncertainty(d, "flip") if beta and label == "judge" else None))
    return result


def fixed(ledger: Path) -> None:
    with usage.Scope() as scope:
        group, scores = verified_background(ledger)
        results = {}
        for name, beta in (("arithmetic", 0.), ("lse", 1.)):
            f = feature_rows(ledger, fit_centres(group, scores, beta=beta))
            results[name] = slot_read(ledger, features=f, result_file=OUT / f"fixed_{name}_rr.parquet")
        cols = ["qid", "w1", "raw", "complete", "centred"]
        arith = pl.read_parquet(OUT / "fixed_arithmetic_rr.parquet")
        other = pl.read_parquet(OUT / "fixed_lse_rr.parquet", columns=cols)
        if not arith.select(cols[:-1]).equals(other.select(cols[:-1])):
            raise ValueError("arithmetic and LSE used different raw controls or eligibility")
        paired = arith.with_columns(delta=other["centred"] - arith["centred"])
        for name, w in (("uniform", pl.lit(1.)), ("judge", pl.col("judge_weight").fill_null(0))):
            q = paired.with_columns(weight=w)
            gain = (q["delta"] * q["weight"]).sum() / q["weight"].sum()
            results[f"delta_{name}"] = dict(gain=gain, cluster90=uncertainty(q, "delta"))
    results["scope"] = scope.report()
    (OUT / "fixed_lse.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps({k: v for k, v in results.items() if k.startswith("delta") or k == "scope"}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixed", type=Path)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.fixed:
        fixed(args.fixed)
        return
    with usage.Scope() as scope:
        edge = read()
        results = summarise(edge)
        edge.write_parquet(OUT / "lse_edges.parquet")
    report = {"results": results, "scope": scope.report()}
    (OUT / "lse.json").write_text(json.dumps(report, indent=2) + "\n")
    for row in results:
        if row["weight"] == "judge" and row["beta"] in (0., 1., 4.):
            print(row)


if __name__ == "__main__":
    main()
