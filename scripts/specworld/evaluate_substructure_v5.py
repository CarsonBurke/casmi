"""Read the native spectrum-only swaps and separately fit source offsets for v5."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import polars as pl

from casmi.specworld.data import check_unsealed
from scripts.frag_physics.roster import Inputs
from scripts.path_ion_fit.report import PHYSICAL, score_k64
from scripts.specworld.evaluate_stage1 import ACQUISITIONS, DATA
from scripts.specworld.evaluate_substructure_families import encode, fixed
from scripts.specworld.evaluate_substructure_v2 import lookup_queries
from scripts.specworld.substructure_source import evaluate as source_evaluate


def direct_k64(out, alpha):
    """Score a source-free additive analog law using the archived acquisition-specific direct tape."""
    original = DATA / "tmp/specworld_substructure_v5_20261127/direct"
    result, tapes = {}, {}
    inputs = Inputs()
    for lane in (*ACQUISITIONS, "np500-perm-on-right"):
        name = f"{lane}-k64.parquet"
        native = pl.read_parquet(out / name).select(*PHYSICAL, "expanded")
        direct = pl.read_parquet(inputs.bind(original / name)).select(*PHYSICAL, "direct")
        scores = native.join(direct, on=list(PHYSICAL), validate="1:1")
        if len(scores) != len(native) or len(native) != len(direct):
            raise ValueError("native and direct score tapes address different frozen candidate rows")
        scores = scores.with_columns(score=pl.col("expanded") + alpha * pl.col("direct"))
        tapes[lane] = scores.select(*PHYSICAL, "score")
        panel = ACQUISITIONS[0] if lane == "np500-perm-on-right" else lane
        mrr, _ = score_k64(DATA, panel, tapes[lane].with_columns(ll=pl.col("score")), inputs)
        result[lane] = mrr["mrr_at_25"]["pathion"]
    paired = tapes[ACQUISITIONS[0]].join(tapes["np500-perm-on-right"], on=list(PHYSICAL),
                                       suffix="_swap", validate="1:1")
    rho = paired.group_by("qid").agg(r=pl.corr("score", "score_swap", method="spearman"))
    valid = rho.filter(pl.col("r").is_finite())["r"]
    report = {"direct_coef": alpha, "mrr": result, "rho": valid.median(), "rho_queries": len(valid),
              "inputs": inputs.digests}
    (out / "direct-fixed.json").write_text(json.dumps(report, indent=2) + "\n")


def score(prep, encoded, calibration, laws, out, *, max_perm=.095, include_direct=True):
    out.mkdir(parents=True, exist_ok=True)
    inputs = Inputs()
    logged = json.loads(inputs.bind(encoded / "encode.json").read_text())
    inputs.bind(prep / "spectral-inputs.npz", logged["spectra"])
    inputs.bind(encoded / "query-weights.npy", logged["weights"])
    _, index, weights = lookup_queries(prep, encoded)
    candidate_l2 = logged.get("candidate_l2", False)
    report = fixed(prep, weights, index, out, candidate_l2=candidate_l2)
    if candidate_l2:
        report["candidate_l2"] = True
    rho = report["rho"]["expanded"]
    perm = report["mrr"][ACQUISITIONS[1]]["expanded"]
    report["pure_gate"] = perm <= max_perm and rho is not None and rho <= .12
    report["gate_thresholds"] = {"archive_perm_mrr": max_perm, "matched_rho": .12}
    (out / "fixed.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"spectrum_only": {k: report[k] for k in ("mrr", "rho", "pure_gate")}}), flush=True)
    result = source_evaluate(calibration, laws, prep, encoded, out, include_direct=include_direct)
    if "direct_coef" in result:
        direct_k64(out, result["direct_coef"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("encode", "score"))
    parser.add_argument("--max-perm", type=float, default=.095)
    parser.add_argument("--source-only", action="store_true", help="omit the optional additive analog channel")
    for k in ("prep", "calibration", "checkpoint", "out"):
        parser.add_argument("--" + k, required=k != "checkpoint", type=lambda s: check_unsealed(Path(s)))
    args = parser.parse_args()
    if args.stage == "encode":
        import torch

        from casmi.cuda_graph import use_blocking_sync, use_expandable_segments

        use_expandable_segments()
        use_blocking_sync()
        if not os.getenv("MLQ_JOB_ID") or not torch.cuda.is_bf16_supported(including_emulation=False):
            parser.error("requires native BF16 GPU admission")
        encode(args.prep, args.checkpoint, args.out / "encoded")
        encode(args.calibration, args.checkpoint, args.out / "laws")
    else:
        score(args.prep, args.out / "encoded", args.calibration, args.out / "laws", args.out / "eval",
              max_perm=args.max_perm, include_direct=not args.source_only)
