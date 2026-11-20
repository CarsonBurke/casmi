"""Split archived C3 observations by competition-key membership of the full indexed catalogue."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import usage
from casmi.structure.skeleton import check_skeleton
from scripts.rerank.reader import MANIFEST
from scripts.rerank.requirement_curve import panel_weights
from scripts.toys.peptide_absence import canonical_keys, target_skeletons

DATA = Path("data")
ISO = DATA / "e2s/isomers"


def memberships(q):
    meta = json.loads((ISO / "meta.json").read_text())
    anchors = json.loads((ISO / "anchors/manifest.json").read_text())
    if anchors["build"] != meta["build"]:
        raise ValueError("Anchor map is not bound to the catalogue")
    check_skeleton(meta["skeleton"], ISO)
    corpus_path = DATA / "corpus/structures.parquet"
    with corpus_path.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != anchors["corpus"]["sha256"]:
            raise ValueError("Anchor map is not bound to the current corpus")
    corpus = pl.scan_parquet(corpus_path).select(
        pl.col("mol_id").cast(pl.Int64), "key", "smiles"
    ).join(q.select("mol_id", "key", "smiles").lazy(), on=["mol_id", "key", "smiles"], how="semi").collect()
    if len(corpus) != len(q):
        raise ValueError("Archived qid → corpus molecule mapping changed")
    own = np.load(ISO / "anchors/own.npy", mmap_mode="r")[q["mol_id"].to_numpy()]
    remaining = q.filter(pl.Series(own < 0))
    target = target_skeletons(DATA, remaining, meta["build"])
    wanted = np.asarray(sorted(set(target.values()) - {0}), dtype=np.uint64)
    skel = np.load(ISO / "skel.npy", mmap_mode="r")
    if len(skel) != meta["rows"]:
        raise ValueError("Catalogue length mismatch")
    low = np.zeros(1 << 16, bool)
    low[wanted & 65535] = True
    chunks = []
    uncertified = 0
    for lo in range(0, len(skel), 1 << 19):
        block = skel[lo : lo + (1 << 19)]
        uncertified += np.count_nonzero(block == 0)
        possible = np.flatnonzero(low[block & 65535])
        hit = np.isin(block[possible], wanted)
        chunks.append(possible[hit] + lo)
    rows = np.concatenate(chunks)
    checked = canonical_keys(rows, ISO)
    hits, unknown = {}, set()
    for row in rows:
        skeleton = int(skel[row])
        key = checked[int(row)]
        if key:
            hits.setdefault((skeleton, key), int(row))
        else:
            unknown.add(skeleton)
    result = []
    for r, old in zip(q.iter_rows(named=True), own, strict=True):
        if old >= 0:
            found, verdict, proof = int(old), "present", "canonical_anchor"
        else:
            s = int(target.get(r["smiles"], 0))
            found = hits.get((s, r["key"]))
            if found is not None:
                verdict, proof = "present", "all_formula_metric_match"
            elif not s or s in unknown or uncertified:
                verdict, proof = "unresolved", "missing_digest_or_key"
            else:
                verdict, proof = "absent", "all_formula_skeleton_scan"
        result.append((r["qid"], verdict, proof, found))
    return pl.DataFrame(result, schema=["qid", "catalogue", "verification", "match_row"], orient="row").cast(
        {"qid": pl.UInt32}
    ), {"store_build": meta["build"], "catalogue_rows": len(skel), "anchor_positive": int((own >= 0).sum()),
        "certificate_candidates_checked": len(rows), "uncertified_catalogue_rows": int(uncertified)}


def rankings(out, q):
    h = pl.read_parquet(out / "hierarchical_queries.parquet").sort("qid")
    p = pl.read_parquet(out / "source_probe_queries.parquet")
    a = pl.read_parquet(out / "allocation_queries.parquet").filter(pl.col("arm") == "w1")
    baseline = h["w1"].to_numpy()
    panels, _ = panel_weights(h)
    order = q.select("qid", "catalogue").join(
        h.select("qid", "pool", "w1", "formula_truth_origin_oracle",
                 "source_formula_truth_origin_oracle", "source_formula_evidence_origin"), on="qid", validate="1:1"
    ).join(p.select("qid", "formula_combined", "source_formula_evidence", "source_formula_combined"),
           on="qid", validate="1:1").join(a.select("qid", "truth_rank", "tier", "loss"), on="qid", validate="1:1")
    arms = [x for x in order.columns if "formula_" in x]
    rows = []
    for (pool, catalogue), e in order.group_by("pool", "catalogue"):
        ids = e["qid"].to_numpy()
        for panel, weights in panels.items():
            w = weights[ids]
            total = w.sum()
            if not total:
                continue
            for arm in arms:
                loss2 = w @ np.where(e["tier"].to_numpy() == "2–25", e["loss"].to_numpy(), 0)
                loss26 = w @ np.where(e["tier"].to_numpy() == "26–500", e["loss"].to_numpy(), 0)
                delta = w @ (e[arm].to_numpy() - baseline[ids])
                rows.append((pool, catalogue, panel, arm, len(e), total, int(e["truth_rank"].is_not_null().sum()),
                             w @ baseline[ids] / total, delta / total, delta, loss2, loss26))
    return pl.DataFrame(rows, schema=["pool", "catalogue", "panel", "arm", "queries", "weight_mass", "listed",
                                      "w1", "delta_within_cell", "delta_whole_panel", "loss_2_25", "loss_26_500"],
                        orient="row")


def placebo(out, q):
    f = pl.read_parquet(out / "listed_placebo/paired_margins.parquet")
    x = f.join(q.select("qid", "catalogue"), on="qid", validate="m:1")
    edges = pl.read_parquet(out / "listed_placebo/edges.parquet", columns=["edge_id", "truth_origin", "rival_origin"])
    x = x.join(edges, on="edge_id", validate="m:1").with_columns(
        relation=pl.when(pl.col("truth_origin") == pl.col("rival_origin")).then(pl.lit("within"))
        .otherwise(pl.lit("cross"))
    )
    x = pl.concat([x, x.with_columns(relation=pl.lit("all"))])
    w = pl.col("judge_loss")
    return x.group_by("pool", "catalogue", "band", "feature", "assay", "relation").agg(
        *[pl.when(w.sum() > 0).then((pl.col(k) * w).sum() / w.sum()).alias(k)
          for k in ("native", "placebo", "residual")],
        credit=w.sum(), weighted_formulas=pl.col("formula").filter(w > 0).n_unique(),
    )


def run(out):
    q = pl.read_parquet(MANIFEST / "queries.parquet").filter(pl.col("cls") == "C3")
    q = q.select("qid", "mol_id", "key", "smiles", "pool", "formula", "judge_weight")
    verdict, receipt = memberships(q)
    q = q.drop("smiles").join(verdict, on="qid", validate="1:1")
    astra = DATA / "tmp/toys_20261119/astra/challenge_f0_placement/displacement/placebo_simulated"
    controls = pl.read_parquet(astra / "edges.parquet", columns=["edge_id", "qid", "cls", "truth_key"]).filter(
        pl.col("cls") == "C3"
    )
    truth = controls.join(q.select("qid", "key", "catalogue"), on="qid", how="left", validate="m:1")
    if not truth["truth_key"].equals(truth["key"]) or (truth["catalogue"] != "present").any():
        raise ValueError("Astra's C3-positive control disagrees with the present-day key audit")
    receipt.update(astra_control_edges=len(truth), astra_control_queries=truth["qid"].n_unique())
    q.sort("qid").write_parquet(out / "catalogue_c3.parquet")
    rankings(out, q).sort("pool", "catalogue", "panel", "arm").write_csv(out / "catalogue_c3_ranks.csv")
    placebo(out, q).sort("pool", "catalogue", "band", "feature", "assay", "relation").write_csv(out / "catalogue_c3_placebo.csv")
    return receipt | {"class": "static_C3", "rows": len(q)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    with usage.Scope() as scope:
        receipt = run(args.out)
    receipt.update(scope=scope.report(), process=usage.process())
    (args.out / "catalogue_c3_usage.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
