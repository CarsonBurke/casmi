"""Attribute the ranking loss on the frozen lists, with an exact top-key and blocker ledger."""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import usage
from casmi.chem import morgan_cache, pack_morgan
from casmi.metric import MAX_RANK

MANIFEST = Path("data/eval_lists/v1")
ISSUED = Path("data/tmp/toys_20261119/astra/challenge_f0_placement/displacement/chem/native_issued25.parquet")
GRAPH = Path("data/cache")
ISOMERS = Path("data/e2s/isomers")
PUBLIC = ISSUED.parents[2] / "public510/frozen_weights.parquet"
REFERENCE = ISSUED.parents[2] / "evaluation/query_features.parquet"


def provenance():
    """Assign one mutually exclusive provenance, with documented priority."""
    return (
        pl.when(pl.col("source") == "written").then(pl.lit("written"))
        .when("in_library").then(pl.lit("reference"))
        .when(pl.col("in_coconut") | pl.col("in_lotus")).then(pl.lit("natural_product_db"))
        .when("in_pubchem").then(pl.lit("pubchem"))
        .when(pl.col("generated") | pl.col("guided")).then(pl.lit("generated"))
        .otherwise(pl.lit("other"))
    )


def stock():
    return (
        pl.scan_parquet(MANIFEST / "rows.parquet")
        .filter(pl.col("metric_key").is_not_null())
        .select("qid", "source", "metric_key", "ik14", "issued_sid", "formula", "is_true",
                "w1_raw_rank", "incumbent_rank", origin=provenance())
    )


def fingerprint_bands(blockers, queries):
    """Read registered DB, anchor and cache fingerprints for selected edges only."""
    db_meta = json.loads((ISOMERS / "meta.json").read_text())
    db_path, = GRAPH.glob("rdkit-*/graph_drawn_a9_b3_387346d8e26b/database.json")
    graph_meta = json.loads(db_path.read_text())
    if graph_meta["store_build"] != db_meta["build"]:
        raise ValueError("Graph SIDs and DB fingerprint rows have different bindings")
    anchor_meta = json.loads((ISOMERS / "anchors/manifest.json").read_text())
    if anchor_meta["build"] != db_meta["build"]:
        raise ValueError("Anchor fingerprints are for another isomer store build")
    db = np.load(ISOMERS / "fp.npy", mmap_mode="r")
    if len(db) != graph_meta["rows"]:
        raise ValueError("Unexpected DB fingerprint row count")
    anchors = np.load(ISOMERS / "anchors/fp.npy", mmap_mode="r")
    status = np.load(ISOMERS / "anchors/status.npy", mmap_mode="r")
    corpus = pl.scan_parquet("data/corpus/structures.parquet").select("mol_id", "smiles")
    target = queries.select("qid", "mol_id", "smiles").join(
        corpus.collect().rename({"smiles": "corpus_smiles"}), on="mol_id", how="left", validate="m:1"
    ).sort("qid")
    trow = target["mol_id"].to_numpy()
    truth_ok = (target["smiles"] == target["corpus_smiles"]).fill_null(False).to_numpy() & (status[trow] == 0)

    # The archived query IDs are dense. Reuse results between orders, which share the same blockers.
    edges = (blockers.select("qid", "metric_key", "issued_sid").unique()
             .sort("issued_sid", "qid").with_row_index("edge"))
    # Only non-DB SIDs warrant decoding spellings. All drawings of one registered SID have the same string.
    needed = edges.filter(~pl.col("issued_sid").is_between(0, len(db) - 1).fill_null(False))
    spellings = (pl.scan_parquet(MANIFEST / "rows.parquet")
                 .select("qid", "metric_key", "issued_sid", "issued_smiles")
                 .join(needed.lazy().select("qid", "metric_key", "issued_sid"),
                       on=["qid", "metric_key", "issued_sid"], how="semi", nulls_equal=True)
                 .unique(["qid", "metric_key", "issued_sid"]).collect(engine="streaming"))
    needed = needed.join(spellings, on=["qid", "metric_key", "issued_sid"], how="left",
                         validate="1:1", nulls_equal=True)
    sid = edges["issued_sid"].fill_null(-1).to_numpy()
    need = (sid < 0) | (sid >= len(db))
    cache = morgan_cache()
    found = cache.found(needed["issued_smiles"].drop_nulls())
    hits = needed.join(found.rename({"smiles": "issued_smiles"}), on="issued_smiles", validate="m:1")
    lookup = np.full(len(edges), -1, dtype=np.int64)
    lookup[hits["edge"].to_numpy()] = hits["row"].to_numpy()
    arrays = cache.columns()
    similarity = np.full(len(edges), np.nan)
    for lo in range(0, len(edges), 4096):
        sl = slice(lo, lo + 4096)
        novel = need[sl]
        found_local = novel & (lookup[sl] >= 0)
        fp = np.zeros((len(novel), 32), dtype=np.uint64)
        fp[~novel] = db[sid[sl][~novel]]
        fp[found_local] = pack_morgan(arrays["idx"], arrays["off"], lookup[sl][found_local])
        qid = edges["qid"].to_numpy()[sl]
        tfp = anchors[trow[qid]]
        intersection = np.bitwise_count(tfp & fp).sum(axis=1)
        union = np.bitwise_count(tfp | fp).sum(axis=1)
        ok = truth_ok[qid] & (~novel | found_local) & fp.any(axis=1) & (union > 0)
        np.divide(intersection, union, out=similarity[sl], where=ok)
    return edges.select("qid", "metric_key", "issued_sid").with_columns(
        pl.Series("tanimoto", similarity, nan_to_null=True)
    ).with_columns(
        band=pl.when(pl.col("tanimoto").is_null()).then(pl.lit("unknown"))
        .when(pl.col("tanimoto") < .5).then(pl.lit("<.5"))
        .when(pl.col("tanimoto") < .7).then(pl.lit(".5–.7"))
        .otherwise(pl.lit(">=.7"))
    )


def allocate(order, queries, arm):
    truth = order.filter("is_true").select("qid", truth_rank="rank", truth_origin="origin", listed_formula="formula")
    q = queries.join(truth, on="qid", how="left", validate="1:1").with_columns(
        arm=pl.lit(arm),
        rr=pl.when(pl.col("truth_rank") <= MAX_RANK).then(1 / pl.col("truth_rank")).otherwise(0.0),
        tier=pl.when(pl.col("truth_rank").is_null()).then(pl.lit("outside issued 25" if arm == "shipped25" else "absent"))
        .when(pl.col("truth_rank") == 1).then(pl.lit("1"))
        .when(pl.col("truth_rank") <= MAX_RANK).then(pl.lit("2–25"))
        .otherwise(pl.lit("26–500")),
    )
    best = (order.join(truth.select("qid", "listed_formula"), on="qid")
            .filter(pl.col("formula") == pl.col("listed_formula"))
            .group_by("qid").agg(formula_first=pl.col("rank").min()))
    q = q.join(best, on="qid", how="left", validate="1:1").with_columns(
        formula_oracle_rr=pl.when(pl.col("formula_first") <= MAX_RANK)
        .then(1 / pl.col("formula_first")).otherwise(0.0),
        top_blocker_oracle_rr=pl.when(pl.col("truth_rank").is_between(2, MAX_RANK + 1))
        .then(1 / (pl.col("truth_rank") - 1)).otherwise("rr"),
    )
    q = q.with_columns(loss=pl.when(pl.col("truth_rank") > 1).then(1 - pl.col("rr")).otherwise(0.0))
    above = (order.join(truth.filter(pl.col("truth_rank") > 1).select("qid", "truth_rank"), on="qid")
             .filter(pl.col("rank") < pl.col("truth_rank")).drop("truth_rank")
             .join(q.drop("smiles", "mol_id"), on="qid", validate="m:1", suffix="_truth"))
    above = above.with_columns(
        same_formula=pl.col("formula") == pl.col("listed_formula"),
        share=pl.col("loss") / (pl.col("truth_rank") - 1),
    )
    return q, above


def read(out):
    q = pl.read_parquet(MANIFEST / "queries.parquet").sort("qid")
    if q["qid"].to_list() != list(range(len(q))):
        raise ValueError("Expected dense archived query IDs")
    rows = stock()
    columns = ["qid", "metric_key", "issued_sid", "formula", "origin", "is_true", "rank"]
    keys = pl.read_parquet(ISSUED).select("qid", "metric_key", "ik14", "source",
                                        rank=pl.col("issued_rank").cast(pl.UInt32))
    refs = pl.read_parquet(REFERENCE, columns=["qid", "reference_baseline_rr", "release",
                                             "independent_C1_reference"])
    w1_ref = (
        pl.scan_parquet(ISSUED.parents[3] / "challenge_c2_witness/per_query.parquet")
        .filter(pl.col("system") == "W1").select("qid", w1_reference="rr").collect()
    )
    public = pl.read_parquet(PUBLIC, columns=["qid", "central"])
    q = (q.select("qid", "pool", "cls", "formula", "judge_weight", "mol_id", "smiles")
         .join(refs, on="qid", validate="1:1").join(w1_ref, on="qid", validate="1:1")
         .join(public, on="qid", how="left", validate="1:1"))
    w1 = (rows.filter(pl.col("source") == "listed").sort("qid", "w1_raw_rank", "ik14")
          .unique(["qid", "metric_key"], keep="first", maintain_order=True)
          .with_columns(rank=pl.col("qid").cum_count().over("qid")).select(columns))
    inc = (rows.filter(pl.col("incumbent_rank").is_not_null()).with_columns(rank="incumbent_rank")
           .select(columns))
    ship = rows.join(keys.lazy(), on=["qid", "metric_key", "ik14", "source"], how="inner").select(columns)
    results = []
    for arm, plan, reference in (
        ("w1", w1, "w1_reference"), ("weight2", inc, "reference_baseline_rr"), ("shipped25", ship, "release"),
    ):
        order = plan.collect(engine="streaming")
        counts = order.group_by("qid").agg(pl.len().alias("n"), pl.col("rank").min().alias("lo"),
                                          pl.col("rank").max().alias("hi"),
                                          pl.col("rank").n_unique().alias("ranks"),
                                          pl.col("metric_key").n_unique().alias("keys"))
        if not counts.filter((pl.col("lo") != 1) | (pl.col("hi") != pl.col("n"))
                             | (pl.col("ranks") != pl.col("n")) | (pl.col("keys") != pl.col("n"))).is_empty():
            raise ValueError(f"Non-dense or duplicate key order for {arm}")
        if arm == "shipped25" and len(order) != len(keys):
            raise ValueError("A shipped slot could not be resolved in the manifest")
        per_arm, edges = allocate(order, q, arm)
        del order
        if reference and not per_arm.filter((pl.col(reference) - pl.col("rr")).abs() > 1e-12).is_empty():
            raise ValueError(f"{arm} RR failed per-query archive parity")
        credited = edges.group_by("qid").agg(pl.col("share").sum())
        if not per_arm.join(credited, on="qid", how="left").filter(
            (pl.col("loss") - pl.col("share").fill_null(0)).abs() > 1e-12
        ).is_empty():
            raise ValueError(f"{arm} rival credits failed per-query conservation")
        results.append((per_arm, edges))
    per_query = pl.concat([x[0] for x in results])
    blockers = pl.concat([x[1] for x in results])
    bands = fingerprint_bands(blockers, q)
    blockers = blockers.join(bands, on=["qid", "metric_key", "issued_sid"], how="left",
                             validate="m:1", nulls_equal=True)
    loss = per_query.group_by("arm", "pool", "cls", "tier").agg(
        n=pl.len(), rr=pl.col("rr").sum(), judge_rr=(pl.col("rr") * pl.col("judge_weight")).sum(),
        loss=pl.col("loss").sum(), judge_loss=(pl.col("loss") * pl.col("judge_weight")).sum(),
        central_loss=(pl.col("loss") * pl.col("central")).sum(),
        judge_formula_oracle=((pl.col("formula_oracle_rr") - pl.col("rr")) * pl.col("judge_weight")).sum(),
        judge_top_blocker_oracle=((pl.col("top_blocker_oracle_rr") - pl.col("rr")) * pl.col("judge_weight")).sum(),
    )
    credit = (blockers.with_columns(winner_share=pl.when(pl.col("rank") == 1).then("loss").otherwise(0.0))
              .group_by("arm", "pool", "cls", "tier", "same_formula", "origin", "band").agg(
                  edges=pl.len(), top=pl.col("winner_share").gt(0).sum(), share=pl.col("share").sum(),
                  winner=pl.col("winner_share").sum(),
                  judge_share=(pl.col("share") * pl.col("judge_weight")).sum(),
                  judge_winner=(pl.col("winner_share") * pl.col("judge_weight")).sum(),
                  central_share=(pl.col("share") * pl.col("central")).sum()))
    for field, target in (("share", "loss"), ("winner", "loss"), ("judge_share", "judge_loss"),
                          ("judge_winner", "judge_loss")):
        if not np.isclose(credit[field].sum(), loss[target].sum()):
            raise ValueError(f"{field} does not balance {target}")
    out.mkdir(parents=True, exist_ok=True)
    loss.sort("arm", "pool", "cls", "tier").write_csv(out / "allocation.csv")
    credit.sort("arm", "pool", "cls", "tier", "same_formula", "origin", "band").write_csv(out / "rivals.csv")
    winners = blockers.filter(pl.col("rank") == 1).select(
        "arm", "qid", winner_key="metric_key", winner_origin="origin", winner_band="band",
        winner_same_formula="same_formula", winner_tanimoto="tanimoto",
    )
    (per_query.drop("mol_id", "smiles").join(winners, on=["arm", "qid"], how="left", validate="1:1")
     .sort("arm", "qid").write_parquet(out / "allocation_queries.parquet"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    with usage.Scope() as scope:
        read(args.out)
    (args.out / "allocation_usage.json").write_text(json.dumps({"scope": scope.report(), "process": usage.process()},
                                                              indent=2) + "\n")


if __name__ == "__main__":
    main()
