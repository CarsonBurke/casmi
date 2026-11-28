"""Read the native spectrum-only swaps and separately fit source offsets for v5."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from casmi.specworld.data import check_unsealed
from scripts.specworld.evaluate_stage1 import ACQUISITIONS
from scripts.specworld.evaluate_substructure_families import encode, fixed
from scripts.specworld.evaluate_substructure_v2 import lookup_queries
from scripts.specworld.substructure_source import evaluate as source_evaluate


def score(prep, encoded, calibration, laws, out):
    out.mkdir(parents=True, exist_ok=True)
    _, index, weights = lookup_queries(prep, encoded)
    report = fixed(prep, weights, index, out)
    rho = report["rho"]["expanded"]
    perm = report["mrr"][ACQUISITIONS[1]]["expanded"]
    report["pure_gate"] = perm <= .095 and rho is not None and rho <= .12
    (out / "fixed.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"spectrum_only": {k: report[k] for k in ("mrr", "rho", "pure_gate")}}), flush=True)
    source_evaluate(calibration, laws, prep, encoded, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("encode", "score"))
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
        score(args.prep, args.out / "encoded", args.calibration, args.out / "laws", args.out / "eval")
