"""Separate same-provenance listed comparisons from Astra's insertion crossings."""

import argparse
import json
from pathlib import Path

import polars as pl

from casmi import usage
from scripts.rerank.allocate import MANIFEST
from scripts.rerank.placebo import ASTRA, paired_read, uncertainty

KEY = ["spectra", "formula", "drawing_id"]
QUERY_COUNT = 2750


def pair_identity(edges, from_astra=False, drawings=False):
    keys = ["qid"]
    cast = []
    for side in ("truth", "rival"):
        native = f"{side}_{'key' if from_astra else 'metric_key'}"
        keys.append(native)
        cast.append(f"{side}_key")
    if drawings:
        keys += ["truth_drawing_id", "rival_drawing_id", "truth_scored_sid", "rival_scored_sid"]
    return edges.select(keys).rename({a: b for a, b in zip(keys[1:3], cast, strict=True) if a != b})


def listed_writer(edges, bags, astra):
    endpoints = pl.concat([
        edges.select("edge_id", "qid", side=pl.lit(side), formula=f"{side}_formula",
                     drawing_id=f"{side}_drawing_id", compatible=f"{side}_q_drawing_matches_key")
        for side in ("truth", "rival")
    ]).filter("compatible").drop("compatible")
    slots = pl.concat([
        bags.select("edge_id", "slot", "spectra"),
        edges.select("edge_id", pl.lit(-1, pl.Int64).alias("slot"), "spectra"),
    ])
    requests = slots.join(endpoints, on="edge_id")
    wanted = requests.select(KEY).unique().lazy()
    new = (pl.read_parquet(astra / "scoring/q_results.parquet").filter(~pl.col("control"))
           .select(*KEY, q=pl.coalesce("q_cond", "new_q")).filter(pl.col("q").is_finite())
           .lazy().join(wanted, on=KEY, how="semi").collect())
    qbags = pl.scan_parquet(MANIFEST / "queries.parquet").select("qid", spectra="q_spectra")
    archived = (
        pl.scan_parquet(MANIFEST / "rows.parquet")
        .filter(pl.col("q_drawing_matches_key") & pl.col("q_cond").is_finite())
        .select("qid", "formula", "drawing_id", q="q_cond")
        .join(wanted.select("drawing_id").unique(), on="drawing_id", how="semi").join(qbags, on="qid")
        .join(wanted, on=KEY, how="semi").select(*KEY, "q").collect()
    )
    # Prefer the exact native published values where both archives cover a physical request.
    matched = (pl.concat([archived, new]).group_by(KEY).agg(q=pl.col("q").first(),
                                                          spread=pl.col("q").max() - pl.col("q").min()))
    if len(matched) and matched["spread"].max() >= .1:
        raise ValueError(f"Conflicting archived c2 likelihoods on exact input: {matched['spread'].max()}")
    values = requests.join(matched.drop("spread"), on=KEY, validate="m:1")
    rival = values.filter(pl.col("side") == "rival").select("edge_id", "slot", rival="q")
    truth = values.filter(pl.col("side") == "truth").select("edge_id", "slot", truth="q")
    pairs = rival.join(truth, on=["edge_id", "slot"], validate="1:1").with_columns(diff=pl.col("rival") - pl.col("truth"))
    native = pairs.filter(pl.col("slot") == -1).select("edge_id", native="diff")
    donor = pairs.filter(pl.col("slot") >= 0).select("edge_id", "slot", donor="diff")
    return (paired_read(edges, bags, native, donor, "listed_q"),
            {"listed_q_matched_from_insertion": len(new), "listed_q_matched_from_native": len(archived),
             "listed_q_paired_donor_bags": len(donor), "listed_q_comparisons": len(native)})


def insertion_read(edges, astra):
    donors = pl.read_parquet(astra / "scoring/donor_margins.parquet").with_columns(pl.col("edge_id").cast(pl.UInt32))
    bags = pl.read_parquet(astra / "bags.parquet").with_columns(
        pl.col("edge_id").cast(pl.UInt32),
        equal_annotated_ce=pl.col("equal_annotated_ce") & pl.col("all_numeric_ce"),
    )
    excluded = (pl.scan_parquet(astra / "scoring/edge_decomposition.parquet")
                .filter(pl.col("peer_recovered") | pl.col("own_recovered")).select("edge_id").unique().collect())
    meta = edges.select("edge_id", "qid", "cls", "pool", "band", formula="target_formula",
                        judge_loss="allocated_judge_loss", query_credit=pl.col("allocated_loss") / QUERY_COUNT,
                        tier=pl.lit("insertion"), n=pl.col("spectra").list.len())
    # Compare F on nats per view and q on nats per complete bag, as on the listed ledger.
    marg = []
    for field, unit in (("F", pl.col("n")), ("q", pl.lit(1))):
        n = edges.select("edge_id", native=pl.col(f"native_{field}")).join(meta.select("edge_id", "n"), on="edge_id")
        native = n.select("edge_id", native=pl.col("native") / unit)
        if field == "F":
            native = native.join(excluded, on="edge_id", how="anti")
        d = donors.join(meta.select("edge_id", "n"), on="edge_id", validate="m:1")
        donor = d.select("edge_id", "slot", donor=pl.col(field) / unit)
        marg.append(paired_read(meta, bags, native, donor, f"insertion_{field}"))
    return pl.concat(marg)


def aggregate(data, split):
    data = data.join(split, on="edge_id", validate="m:1")
    results = []
    for cell, keys in [("all", []), ("panel_class", ["pool", "cls"])]:
        for weight in ("judge_loss", "query_credit"):
            w, n, p, r = (pl.col(k) for k in (weight, "native", "placebo", "residual"))
            results.append(data.group_by("population", "relation", "feature", "assay", *keys).agg(
                credit=w.sum(), pairs=pl.len(), formulas=pl.col("formula").filter(w > 0).n_unique(),
                native=(w * n).sum() / w.sum(), donor=(w * p).sum() / w.sum(), residual=(w * r).sum() / w.sum(),
                wins=w.filter(n > 0).sum(), retained=w.filter((n > 0) & (p > 0)).sum(),
                donor_dominates=w.filter((n > 0) & (p > 0) & (p >= r)).sum(),
            ).with_columns(cell=pl.lit(cell), weight=pl.lit(weight)))
    intervals = uncertainty(data.with_columns(feature=pl.concat_str("relation", "feature", separator="/")))
    return pl.concat(results, how="diagonal_relaxed"), intervals


def run(out):
    listed, astra = out / "listed_placebo", ASTRA / "placebo"
    edges = pl.read_parquet(listed / "edges.parquet")
    crossed = pl.read_parquet(astra / "edges.parquet")
    overlap = pair_identity(edges).join(pair_identity(crossed, from_astra=True),
                                        on=["qid", "truth_key", "rival_key"], how="semi").height
    names = ["qid", "truth_key", "rival_key", "truth_drawing_id", "rival_drawing_id",
             "truth_scored_sid", "rival_scored_sid"]
    exact_overlap = pair_identity(edges, drawings=True).join(pair_identity(crossed, from_astra=True, drawings=True),
                                                             on=names, how="semi").height
    edges = edges.filter(pl.col("same_formula") & (pl.col("band") == "<.5")).with_columns(
        query_credit=pl.col("loss") / ((pl.col("truth_rank") - 1) * QUERY_COUNT),
        relation=pl.when(pl.col("truth_origin") == pl.col("rival_origin")).then(pl.lit("within"))
        .otherwise(pl.lit("cross")), population=pl.lit("listed"),
    )
    crossed = crossed.filter((pl.col("band") == "<.5") & (pl.col("formula_relation") == "same")).with_columns(
        relation=pl.when(pl.col("truth_source") == pl.col("rival_source")).then(pl.lit("within"))
        .otherwise(pl.lit("cross")), population=pl.lit("insertion"),
    )
    tags = ["edge_id", "population", "relation"]
    q, receipt = listed_writer(edges, pl.read_parquet(listed / "bags.parquet"), astra)
    f = pl.read_parquet(listed / "paired_margins.parquet").filter((pl.col("feature") == "f0") & (pl.col("band") == "<.5"))
    f = f.join(edges.select("edge_id"), on="edge_id", how="semi").with_columns(feature=pl.lit("listed_f0"))
    left, lci = aggregate(pl.concat([f, q]), edges.select(tags))
    right, rci = aggregate(insertion_read(crossed, astra), crossed.select(tags))
    pl.concat([left, right]).write_csv(out / "within_origin_placebo.csv")
    pl.concat([lci, rci]).write_csv(out / "within_origin_placebo_ci.csv")
    cover = pl.concat([
        edges.select("population", "relation", "pool", "cls", "judge_loss"),
        crossed.select("population", "relation", "pool", "cls", judge_loss="allocated_judge_loss"),
    ])
    cover.group_by("population", "relation", "pool", "cls").agg(
        edges=pl.len(), debit=pl.col("judge_loss").sum()
    ).write_csv(out / "within_origin_placebo_coverage.csv")
    return receipt | {"metric_pairs_in_both": overlap, "exact_pairs_in_both": exact_overlap}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    with usage.Scope() as scope:
        result = run(args.out)
    result.update(scope=scope.report(), process=usage.process())
    (args.out / "within_origin_placebo_usage.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
