"""Read held native-LL and shared-failure ranks for the signed yield treatment."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from scripts.forward_v3 import report as native
from scripts.iso_unified.evaluate import paired
from scripts.shared_yield.diagnose import score_wins

KEY = ("bag_id", "qid", "row", "ik14")


def severe_pairs(stage, scores, baseline, run, audit, endpoints, stages):
    inputs = native.Inputs()
    admission = json.loads(inputs.bind(stage / "receipt.json").read_text())
    source = inputs.bind(stage / "pairs.parquet", admission["pairs"])
    current, _, _ = native.open_scores(scores, stages, run, audit, endpoints, native.PANELS, inputs)
    raw = json.loads(inputs.bind(baseline / "scores.json").read_text())
    if raw["binding"]["checkpoint"] != admission["checkpoint"] or raw["binding"]["matching_law"] != "monoisotopic":
        raise ValueError("shared-failure baseline differs from signed frozen stage")
    frames = []
    for panel, cases in pl.read_parquet(source).partition_by("panel", as_dict=True).items():
        panel, = panel
        record = json.loads(inputs.bind(baseline / f"{panel}.json", raw["panels"][panel]).read_text())
        original = pl.read_parquet(inputs.bind(baseline / f"{panel}.parquet", record["output"]))
        for name, frame in (("original", original), ("yield", current[panel])):
            for role in ("truth", "rival"):
                field = f"{name}_{role}"
                keys = ["bag_id", "qid", f"{role}_row", f"{role}_ik14"]
                endpoint = frame.select(*KEY, native.LL).rename(
                    {"row": f"{role}_row", "ik14": f"{role}_ik14", native.LL: field},
                ).cast({key: cases.schema[key] for key in keys})
                cases = cases.join(endpoint, on=keys, how="left", validate="m:1")
                if not cases[field].is_finite().fill_null(False).all():
                    raise ValueError(f"{panel}: shared failure lacks held {field} score")
        frames.append(cases.with_columns(
            (pl.col(f"{name}_truth") - pl.col(f"{name}_rival")).alias(f"{name}_margin")
            for name in ("original", "yield")
        ))
    cases = pl.concat(frames)
    groups = {}
    for key, frame in cases.partition_by("cohort", "panel", as_dict=True).items():
        same = frame.filter("same_formula")
        groups["/".join(key)] = {}
        for name, scope in (
            ("full", frame), ("same_formula", same),
            ("tight_shared_only", same.filter(pl.col("tight_peak_class") == "shared_only")),
            ("close_tight_shared_only", same.filter(pl.col("close_isomer") & (pl.col("tight_peak_class") == "shared_only"))),
            ("both_endpoints_unseen", same.filter(pl.col("both_endpoint_clean"))),
        ):
            if not len(scope):
                continue
            old, new = [score_wins(scope[f"{role}_margin"].to_numpy()) for role in ("original", "yield")]
            delta = new - old
            groups["/".join(key)][name] = {
                "n": len(scope), "original": float(old.mean()), "yield": float(new.mean()),
                "delta": paired(delta, scope["family_component"].to_numpy()),
                "rescues": int(np.sum(delta > 0)), "losses": int(np.sum(delta < 0)),
            }
    return cases, groups, inputs.digests


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", type=Path, required=True)
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--scores", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--audit", type=Path, required=True)
    p.add_argument("--endpoints", type=Path, required=True)
    p.add_argument("--stages", type=Path, nargs="+", required=True)
    args = p.parse_args()
    with usage.Scope() as scope:
        native_result = native.run(Path("data"), args.run, args.audit, args.endpoints, args.scores,
                                   tuple(args.stages), args.out, spearman_max=.25)
        cases, groups, sources = severe_pairs(args.stage, args.scores, args.baseline, args.run,
                                              args.audit, args.endpoints, tuple(args.stages))
        cases.write_parquet(args.out / "shared-failure-pairs.parquet")
        native_result["shared_failure_pairs"] = {
            "groups": groups, "inputs": sources,
            "output": receipt.file_digest(args.out / "shared-failure-pairs.parquet"),
        }
    native_result["usage"] = scope.report()
    receipt.write(args.out / "report.json", native_result)
    print(json.dumps({"gates": native_result["gates"], "shared_failure": groups}), flush=True)


if __name__ == "__main__":
    main()
