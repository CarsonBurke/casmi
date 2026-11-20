"""Compare shipped inverse joint and archived F0 on the bounded far-C3 dev edit slate."""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.usage import Scope, process
from scripts.denovo.judge_search import drawing_id, file_hash
from scripts.denovo.writer_benchmark import ORDER

D24 = Path("tmp/denovo_edit_miss_20261120")
D25 = Path("tmp/denovo_edit_net_20261120")
NATIVE = Path("eval_lists/v1/rows.parquet")
KEY = ["qid", "metric_key"]


def bind(data):
    root = data / D24
    receipt = json.loads((root / "result.json").read_text())
    for name in ("edits.parquet", "readout.parquet"):
        if file_hash(root / name) != receipt["outputs"][name]:
            raise ValueError("The sealed dev proposals or readout changed")
    far = pl.read_parquet(root / "readout.parquet").filter("headline")
    target = far.filter(pl.col("edit_rank") <= 128).select("qid", metric_key="key")
    if (len(far), len(target)) != (96, 21):
        raise ValueError("Unexpected bounded dev cohort")
    proposals = pl.read_parquet(root / "edits.parquet").filter(pl.col("edit_rank") <= 128).join(
        target.select("qid"), on="qid", how="semi",
    ).select(*KEY, "smiles", "formula", "drawing").with_columns(role=pl.lit("edit"))
    idcols = [*KEY, "source", "ik14"]
    anchors = pl.scan_parquet(data / ORDER).filter(pl.col("old_rank") <= 25).join(
        target.lazy().select("qid"), on="qid", how="semi",
    ).join(
        pl.scan_parquet(data / NATIVE).select(*idcols, smiles="issued_smiles", formula="formula"),
        on=idcols, validate="1:1",
    ).select(*KEY, "smiles", "formula").collect().with_columns(
        role=pl.lit("incumbent"), drawing=pl.lit(None, pl.String),
    )
    rows = pl.concat([proposals, anchors.select(proposals.columns)]).sort(KEY)
    if rows.select(KEY).n_unique() != len(rows) or rows["smiles"].null_count() or rows["formula"].null_count():
        raise ValueError("The physical candidate slate is incomplete")
    queries = pl.read_parquet(root / "queries.parquet", columns=["qid", "spectra"]).join(
        target.select("qid"), on="qid", how="semi",
    ).sort("qid")
    return rows, queries, far


def cached_f(data, rows):
    root = data / D25
    r = json.loads((root / "gather_f.json").read_text())
    if not r["fresh_only"] or r["control_abs_max"] > .01:
        raise ValueError("Expected the same-runtime F0 scores")
    for name, field in (("f0.parquet", "f0_scores_sha256"), ("incumbent_f0.parquet", "incumbent_f0_sha256")):
        if file_hash(root / name) != r[field]:
            raise ValueError("Cached F0 view changed")
    edited = rows.filter(pl.col("role") == "edit").select(*KEY, "drawing").join(
        pl.read_parquet(root / "f0.parquet"), on=[*KEY, "drawing"], how="left", validate="1:1",
    ).drop("drawing")
    anchor_rows = rows.filter(pl.col("role") == "incumbent").select(
        *KEY, drawing=pl.col("smiles").map_elements(drawing_id, return_dtype=pl.String),
    )
    plan = json.loads((root / "plan_f.json").read_text())
    signed = root / "fread/anchors.parquet"
    if file_hash(signed) != plan["files"]["anchors.parquet"] or anchor_rows.join(
        pl.read_parquet(signed, columns=[*KEY, "drawing"]), on=[*KEY, "drawing"], how="anti",
    ).height:
        raise ValueError("The F0 incumbent refers to a different physical drawing")
    anchor = anchor_rows.select(KEY).join(
        pl.read_parquet(root / "incumbent_f0.parquet"), on=KEY, how="left", validate="1:1",
    )
    return pl.concat([edited, anchor])


def report(rows, far, field, tolerance):
    target = far.select("qid", metric_key="key")
    own = rows.join(target, on=KEY, how="semi").select("qid", truth=pl.col(field))
    valid = own.filter(pl.col("truth").is_finite())
    opponents = rows.join(target, on=KEY, how="anti").join(valid, on="qid", validate="m:1")
    gap = pl.col(field) - pl.col("truth")
    ahead = (gap >= tolerance) if tolerance else (gap > 0)
    tied = (gap.abs() < tolerance) if tolerance else (gap == 0)
    finite = pl.col(field).is_finite().fill_null(False)
    ranks = opponents.group_by("qid").agg(
        rank_best=(finite & ahead.fill_null(False)).sum() + 1,
        extra=((finite & tied.fill_null(False)) | ~finite).sum(),
    ).with_columns(rank_worst=pl.col("rank_best") + pl.col("extra"))
    return {"truths_scored": len(valid), **{
        f"top{cap}_{side}": ranks.filter(pl.col(f"rank_{side}") <= cap).height
        for cap in (5, 25) for side in ("best", "worst")
    }}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, default=Path("runs/inverse/v3_frag/best.pt"))
    a = p.parse_args()

    import torch

    from casmi.inverse.score import load_inverse, score_joint
    from casmi.spectra import SpectrumStore

    torch.set_num_threads(6)
    device = torch.device("cpu")
    with Scope() as scope:
        rows, queries, far = bind(a.data)
        store = SpectrumStore()
        if any(store.adduct_id[np.asarray(scans)].min() < 0 for scans in queries["spectra"]):
            raise ValueError("The native dev bags contain an unsupported adduct")
        model, cfg = load_inverse(a.checkpoint, device)
        with torch.compiler.set_stance("force_eager"):
            scores = score_joint(model, cfg, rows.select("qid", ik14="metric_key", smiles="smiles", formula="formula"),
                                 queries, store, device, workers=0).rename({"ik14": "metric_key"})
        result = rows.join(scores, on=KEY, validate="1:1").join(
            cached_f(a.data, rows), on=KEY, how="left", validate="1:1",
        )
        result.write_parquet(a.out / "scores.parquet")
        doc = {"dev_queries": len(far), "scored_bags": len(queries), "candidates": len(rows),
               "joint": report(result, far, "joint_mean", 0.), "f0": report(result, far, "f0", .006),
               "checkpoint_sha256": file_hash(a.checkpoint), "precision": "CPU FP32", "gpu_s": 0}
    doc.update(scope=scope.report(), main=process())
    (a.out / "result.json").write_text(json.dumps(doc, indent=2) + "\n")
    print(json.dumps(doc), flush=True)


if __name__ == "__main__":
    main()
