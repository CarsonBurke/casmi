"""Replay the frozen D10 writer condition on the native CUDA read path."""

import argparse
import json
import subprocess
from pathlib import Path
from time import perf_counter

import numpy as np
import polars as pl

from casmi.usage import Scope, process
from scripts.denovo.crossed_bags_score import reduce, writer
from scripts.denovo.decoder_law import ALIGNED_REVISION
from scripts.denovo.td_decode import digest


def run(data, checkpoint, frozen, out):
    from casmi.aligned import score

    source = Path(score.__file__).resolve().parent
    rev = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    if rev != ALIGNED_REVISION:
        raise ValueError("D12 requires the D10 archived aligned implementation")
    plan = json.loads((frozen / "plan.json").read_text())
    for name, expected in plan["inputs"].items():
        if digest(frozen / name) != expected:
            raise ValueError(f"Changed frozen acquisition input {name}")
    pairs, drawings, physical = (
        pl.read_parquet(frozen / f"{name}.parquet") for name in ("pairs", "drawings", "f_views")
    )
    started = perf_counter()
    costs = {}
    teacher = writer(data, checkpoint, drawings, pairs, device_name="cuda", report=costs)
    costs["writer_wall_s"] = perf_counter() - started
    scores, queries, summary = reduce(physical, teacher, drawings, pairs)
    cpu = pl.read_parquet(frozen / "scores.parquet").select(*teacher.columns)
    diffs = teacher.join(cpu, on=["qid", "ik14"], validate="1:1", suffix="_cpu")
    if len(diffs) != 660:
        raise ValueError("CPU and CUDA rows do not completely overlap")
    parity = {}
    for k in ("a_own", "a_donor", "masked_own", "masked_donor"):
        delta = (diffs[k] - diffs[f"{k}_cpu"]).to_numpy()
        if not np.isfinite(delta).all():
            raise ValueError(f"Nonfinite paired CUDA score in {k}")
        parity[k] = {
            "median_signed": float(np.median(delta)), "median_abs": float(np.median(abs(delta))),
            "p99_abs": float(np.quantile(abs(delta), .99)), "max_abs": float(abs(delta).max()),
        }
    for name, table in (("teacher", teacher), ("scores", scores), ("queries", queries)):
        table.write_parquet(out / f"{name}.parquet")
    return {"summary": summary, "parity": parity, "aligned_revision": rev,
            "frozen_inputs": plan["inputs"], "active_positions": 2 * plan["active_path_positions_per_view"], **costs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("data", "checkpoint", "frozen", "out"):
        parser.add_argument(f"--{flag}", required=True, type=Path)
    args = parser.parse_args()
    with Scope(.05, whole=True) as scope:
        result = run(args.data, args.checkpoint, args.frozen, args.out)
    result.update(scope=scope.report(), process=process())
    (args.out / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
