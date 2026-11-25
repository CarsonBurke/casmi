"""Count registered reader recipients surviving the outer metric-key guard."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.cache import write_durable
from casmi.receipt import file_digest


def census(data: Path) -> dict:
    tmp = data / "tmp"
    recipients = tmp / "bench_20261120/oof-recipients"
    guard = tmp / "simdata_20261124/guard-v2"
    inputs = {
        "corrected_keys": tmp / "inverse_architecture_packed_v1/audit/corrected_corpus_metric_keys.parquet",
        "outer_keys": guard / "outer-keys.parquet",
        "scan_owners": data / "corpus/spectra_store/meta.parquet",
        "fit_scans": guard / "fit-scans.npy",
        "selection_scans": guard / "selection-scans.npy",
        "registered_20k": recipients / "bags-20000.parquet",
        "registered_40k": recipients / "bags-40000.parquet",
        "kgroups5k": data / "aligned/c2tables/v1/kgroups5k/bags.parquet",
    }
    keys = pl.read_parquet(inputs["corrected_keys"], columns=["mol_id", "metric_key"])
    outer = pl.read_parquet(inputs["outer_keys"], columns=["metric_key"])
    scan_owners = pl.read_parquet(inputs["scan_owners"], columns=["mol_id"])["mol_id"].to_numpy()
    active = np.union1d(*(scan_owners[np.load(inputs[role], mmap_mode="r")] for role in ("fit_scans", "selection_scans")))
    report = {}
    for name in ("registered_20k", "registered_40k", "kgroups5k"):
        bags = pl.read_parquet(inputs[name]).cast({"mol_id": keys.schema["mol_id"]})
        candidates = bags.join(keys, on="mol_id", how="left", validate="m:1")
        if candidates["metric_key"].null_count() or (candidates["metric_key"] == "").any():
            raise ValueError(f"{name} contains a bag without a corrected metric key")
        safe = candidates.join(outer, on="metric_key", how="anti")
        exposed = np.intersect1d(safe["mol_id"].to_numpy(), active)
        report[name] = {
            "bags": len(candidates),
            "outer_key_overlaps": len(candidates) - len(safe),
            "bags_after_outer_keys": len(safe),
            "keys_after_outer_keys": safe["metric_key"].n_unique(),
            "owners_after_outer_keys": safe["mol_id"].n_unique(),
            "guard_v2_forward_fit_or_selection_owners": len(exposed),
        }
        if "f_reps" in safe:
            report[name]["keys_by_formula_support"] = {
                str(n): safe.filter(pl.col("f_reps") >= n)["metric_key"].n_unique() for n in (2, 64)
            }
        if "lib" in safe:
            report[name]["bags_by_library"] = dict(safe.group_by("lib").len().sort("lib").iter_rows())
    return {"cohorts": report, "inputs": {name: file_digest(path) for name, path in inputs.items()}}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    report = census(args.data)
    write_durable(json.dumps(report, indent=2) + "\n", args.out)
    print(json.dumps(report["cohorts"], indent=2), flush=True)


if __name__ == "__main__":
    main()
