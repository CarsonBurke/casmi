"""Join native fragment support and exact-donor F evidence on the two frozen placebo ledgers."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import polars as pl

from casmi import usage
from casmi.receipt import file_digest
from scripts.physics.placement_support import PLACEMENT, QUERIES, read_support, summarize
from scripts.rerank.allocate import provenance

ROOT = Path(__file__).resolve().parents[2]
ROWS = ROOT / "data/eval_lists/v1/rows.parquet"
INSERT = ROOT / PLACEMENT / "displacement/placebo"
ARCHIVED_SUPPORT = ROOT / "data/tmp/physics_20261119/placement_support/crossings.parquet"
KEYS = ["qid", "truth_key", "rival_key"]


def origin(column):
    return (pl.when(column == "generated").then(pl.lit("generated"))
            .when(column.is_in(["reference", "natural_product_db", "pubchem"])).then(pl.lit("catalogue"))
            .when(column == "written").then(pl.lit("c2-written"))
            .otherwise(pl.lit("unresolved")).alias("origin"))


def listed_endpoints(edges):
    sides = ("truth", "rival")
    requests = pl.concat([edges.select("qid", ik14=f"{side}_ik14") for side in sides]).unique()
    rows = (pl.scan_parquet(ROWS).filter(pl.col("source") == "listed")
            .join(requests.lazy(), on=["qid", "ik14"], how="semi")
            .select("qid", "ik14", "metric_key", "issued_sid", "issued_smiles").collect(engine="streaming"))
    for side, name in zip(sides, ("target_smiles", "rival_smiles"), strict=True):
        ids = ["qid", f"{side}_ik14", f"{side}_key", f"{side}_issued_sid"]
        drawings = rows.rename(dict(zip(rows.columns, [*ids, name], strict=True)))
        edges = edges.join(drawings, on=ids, how="left", validate="m:1")
        if edges[name].null_count():
            raise ValueError(f"Unbound issued W1 drawing on {side}")
    return edges


def listed_read(ledger):
    path = ledger / "edges.parquet"
    margin_path = ledger / "paired_margins.parquet"
    edges = pl.read_parquet(path, columns=[
        "edge_id", "qid", "pool", "cls", "same_formula", "band", "judge_loss", "rival_origin",
        "truth_metric_key", "rival_metric_key", "truth_ik14", "rival_ik14", "truth_issued_sid", "rival_issued_sid",
    ]).rename({"truth_metric_key": "truth_key", "rival_metric_key": "rival_key", "judge_loss": "allocated_judge_loss"})
    same = edges.filter("same_formula").with_columns(origin(pl.col("rival_origin")),
                                                     pl.col("band").replace({".5–.7": ".5 to <.7", "unknown": "unresolved"}))
    if same.select(KEYS).is_duplicated().any():
        raise ValueError("Listed ledger repeats a competition key")
    physics, info = read_support(listed_endpoints(same))
    margins = (pl.scan_parquet(margin_path).filter((pl.col("feature") == "f0") & (pl.col("assay") == "exact"))
               .select("edge_id", f_native="native", f_donor="placebo", f_residual="residual").collect())
    return (physics.join(margins, on="edge_id", how="left", validate="1:1").with_columns(ledger=pl.lit("W1 listed")),
            {"pairs": edges.height, "debit": edges["allocated_judge_loss"].sum(), "reader": info})


def insert_read():
    edges = pl.read_parquet(INSERT / "edges.parquet", columns=[
        "edge_id", *KEYS, "rival_source", "rival_ik14", "formula_relation", "allocated_judge_loss",
    ])
    need = edges.filter(pl.col("rival_source") == "listed").select("qid", ik14="rival_ik14").unique()
    origins = (pl.scan_parquet(ROWS).filter(pl.col("source") == "listed").join(need.lazy(), on=["qid", "ik14"], how="semi")
               .select("qid", rival_ik14="ik14", raw_origin=provenance()).collect(engine="streaming"))
    edges = edges.join(origins, on=["qid", "rival_ik14"], how="left", validate="m:1").with_columns(
        origin(pl.when(pl.col("rival_source") == "written").then(pl.lit("written")).otherwise("raw_origin")))
    pick = edges.filter(pl.col("formula_relation") == "same").select("edge_id", *KEYS, "origin", witness="allocated_judge_loss")
    archived = pl.read_parquet(ARCHIVED_SUPPORT)
    physics = archived.join(pick, on=KEYS, validate="1:1")
    if physics.height != archived.height or physics.height != pick.height or not physics["allocated_judge_loss"].equals(physics["witness"]):
        raise ValueError("Astra chemistry and donor ledgers disagree on the frozen same-formula crossings")
    margins = (pl.scan_parquet(INSERT / "scoring/edge_decomposition.parquet")
               .filter((pl.col("reader") == "F") & (pl.col("tier") == "exact") & pl.col("baseline").is_finite())
               .select("edge_id", f_native=pl.col("native") / pl.col("n_views"), f_donor=pl.col("baseline") / pl.col("n_views"),
                       f_residual=pl.col("residual") / pl.col("n_views")).collect())
    return (physics.drop("witness").join(margins, on="edge_id", how="left", validate="1:1").with_columns(ledger=pl.lit(".510 insertion")),
            {"pairs": edges.height, "debit": edges["allocated_judge_loss"].sum()})


def summarize_placebo(frame, groups):
    w = pl.col("allocated_judge_loss")
    complete = pl.col("full_truth_only").is_not_null() & pl.all_horizontal(
        pl.col("f_native", "f_donor", "f_residual").is_finite()
    )
    x = frame.filter(complete)
    return x.group_by(groups).agg(
        common_pairs=pl.len(), common_debit=w.sum(),
        differing_debit=w.filter((pl.col("full_truth_only") + pl.col("full_rival_only")) > .01).sum(),
        truth_only_debit=w.filter(pl.col("full_truth_only") > .01).sum(),
        native_ahead_debit=w.filter(pl.col("f_native") > 0).sum(),
        donor_persistent_debit=w.filter((pl.col("f_native") > 0) & (pl.col("f_donor") > 0)).sum(),
        **{name: pl.when(w.sum() > 0).then((pl.col(name) * w).sum() / w.sum())
           for name in ("f_native", "f_donor", "f_residual")},
    ).sort(*groups)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    listed = Path(os.environ.get("CASMI_PLACEBO_LEDGER_DIR", ROOT / "data/tmp/rerank_20261119/listed_placebo"))
    if not listed.is_absolute():
        raise ValueError("CASMI_PLACEBO_LEDGER_DIR must be absolute")
    args.out.mkdir(parents=True, exist_ok=True)
    with usage.Scope() as scope:
        w1, w1_info = listed_read(listed)
        astra, astra_info = insert_read()
        cols = ["ledger", "edge_id", *KEYS, "pool", "cls", "band", "origin", "allocated_judge_loss",
                "support_state", "formula_count_margin", "f_native", "f_donor", "f_residual"]
        cols += [x for x in astra.columns if x.endswith(("_truth_only", "_rival_only", "_shared", "_neither"))]
        both = pl.concat([w1.select(cols), astra.select(cols)], how="vertical_relaxed").sort("ledger", "edge_id")
        groups = ["ledger", "band", "origin"]
        both.write_parquet(args.out / "edges.parquet")
        summarize(both, groups).write_csv(args.out / "support.tsv", separator="\t")
        summarize(both, [*groups, "pool"]).write_csv(args.out / "support_by_source.tsv", separator="\t")
        summarize_placebo(both, groups).write_csv(args.out / "exact_donor.tsv", separator="\t")
        paths = [ROOT / QUERIES, ROWS, listed / "edges.parquet", listed / "paired_margins.parquet",
                 INSERT / "edges.parquet", INSERT / "scoring/edge_decomposition.parquet", ARCHIVED_SUPPORT]
        files = {str(p): file_digest(p) for p in paths}
    report = {"listed": w1_info, "insertion": astra_info, "inputs": files, "scope": scope.report(), "main": usage.process()}
    (args.out / "usage.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
