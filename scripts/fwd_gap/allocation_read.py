"""Compare guarded fit arms on the frozen W1 NP tight shared product support."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl
import torch

from casmi import receipt, usage
from casmi.compile_cache import grant
from casmi.forward.model import ForwardConfig, ForwardModel
from scripts.forward_v3.report import Inputs, read
from scripts.forward_v3.score import checked_endpoint as checked_parent
from scripts.fwd_gap.analyze import contrast, wins
from scripts.fwd_gap.common_kernel import (
    CHECKPOINT,
    PAIR,
    SCRATCH,
    compare,
    replay_v2,
    replay_v31,
    retile,
    selected_pairs,
)
from scripts.iso_unified.evaluate import paired

ARMS = {(draw, weight) for draw in ("native", "original") for weight in ("scan", "owner")}
COORDS = (*PAIR, "family_component")


def load_model(saved):
    net = ForwardModel(ForwardConfig(**saved["config"]["model"])).eval()
    net.load_state_dict(saved["weights"], strict=True)
    return net


def effects(frame):
    columns = {key: "_".join(key) for key in ARMS}
    common = frame.filter(pl.all_horizontal(pl.col(c).is_finite() for c in columns.values()))
    if common.height != 141:
        raise ValueError("a fit changes the informative original W1 NP pair denominator")
    x = {k: wins(common[c].to_numpy()) for k, c in columns.items()}
    families = common["family_component"].to_numpy()
    drawing_scan = x["original", "scan"] - x["native", "scan"]
    drawing_owner = x["original", "owner"] - x["native", "owner"]
    weight_native = x["native", "owner"] - x["native", "scan"]
    weight_original = x["original", "owner"] - x["original", "scan"]
    values = {
        "drawing_main": .5 * (drawing_scan + drawing_owner),
        "weighting_main": .5 * (weight_native + weight_original),
        "interaction": weight_original - weight_native,
        "drawing_at_scan": drawing_scan, "drawing_at_owner": drawing_owner,
        "weighting_at_native": weight_native, "weighting_at_original": weight_original,
    }
    return {name: paired(value, families) for name, value in values.items()}


@torch.inference_mode()
def analyze(data, runs, out):
    from scripts.fwd_gap.fit import checked_endpoint

    torch.set_num_threads(grant())
    torch.set_num_interop_threads(1)
    inputs = Inputs()
    with usage.Scope() as scope:
        fixed = selected_pairs(data, inputs)
        audit = inputs.bind(data / "tmp/path_ion_full_20261126/audit.json")
        original = data / SCRATCH / "np-kernel-exact"
        archived = read(inputs.bind(original / "report.json"))
        before = pl.read_parquet(inputs.bind(original / "pairs.parquet", archived["outputs"]["pairs.parquet"]))
        result = before.select(*COORDS, pl.col("common_v31_flat").alias("parent"),
                               pl.col("common_v2_flat").alias("legacy"))
        baseline, parent = checked_parent(Path("runs/forward/v31-peak-long"), audit)
        if parent["checkpoint"]["sha256"] != CHECKPOINT or archived["fit"] != parent["checkpoint"]:
            raise ValueError("archived flat read and fit initializer differ")
        net = load_model(baseline)
        legacy, old_peaks, old_scans, _, edges = replay_v2(data, fixed, inputs, net)
        del net, baseline
        seen, proof = set(), {}
        design = None
        out.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".fwd-gap-allocation-", dir=out.parent) as temp:
            stage, sidecar = retile(data, inputs, fixed, parent, Path(temp) / "w1")
            for run in runs:
                saved, fit = checked_endpoint(run, audit)
                conf = saved["config"]
                arm = conf["axis"]["drawing"], conf["axis"]["weighting"]
                registered = {key: conf[key] for key in ("comparison", "shared", "frozen", "initializer", "guard",
                                                          "epochs", "seed", "lr", "ce_missing")}
                if design is None:
                    design = registered
                elif registered != design:
                    raise ValueError("allocation replay mixes runs from different fit designs")
                if arm not in ARMS or arm in seen:
                    raise ValueError(f"{run}: unexpected or repeated arm {arm}")
                seen.add(arm)
                name = "_".join(arm)
                net = load_model(saved)
                new_peaks, residuals, new_edges = replay_v31(stage, sidecar, net, legacy)
                scores, readout = compare(fixed, old_peaks, old_scans, new_peaks, residuals)
                if (edges != new_edges or readout["coverage"] != archived["results"]["coverage"]
                        or readout["common"] != readout["identical"]):
                    raise ValueError(f"{name}: held tight support changed")
                scores = scores.select(*COORDS, pl.col("common_v31_flat").alias(name))
                result = result.join(scores, on=COORDS, how="inner", validate="1:1")
                if result.height != 143:
                    raise ValueError("a fit changes signed W1 NP endpoints or families")
                inputs.bind(run / "result.json")
                proof[name] = {"fit": fit["checkpoint"],
                               "readout": readout["common"]["flat"]}
                print(json.dumps({name: proof[name]["readout"]}), flush=True)
                del net, saved, new_peaks, residuals
        if seen != ARMS:
            raise ValueError("all four guarded arms are required")
        main = effects(result)
        by_arm = {name: contrast(result, name, "parent") for name in proof}
        out.mkdir(exist_ok=False)
        result.write_parquet(out / "pairs.parquet")
    receipt.write(out / "report.json", {"arms": proof, "vs_parent": by_arm, "factorial": main,
                                       "coverage": archived["results"]["coverage"], "inputs": inputs.digests,
                                       "usage": scope.report(),
                                       "outputs": {"pairs.parquet": receipt.file_digest(out / "pairs.parquet")}})
    print(json.dumps(main), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--runs", type=Path, nargs=4, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    analyze(args.data, args.runs, args.out)


if __name__ == "__main__":
    main()
