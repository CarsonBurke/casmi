"""Seal one compact training tape from the four full V4 near-first routes."""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
import torch

from casmi import receipt, usage
from casmi.specworld.analog_delta_training import AnalogBatch, CompactAnalogBatch
from casmi.specworld.data import check_unsealed
from casmi.specworld.training import V4_EPOCH_OWNERS
from scripts.frag_physics.roster import Inputs, read
from scripts.specworld.analog_delta_coverage import ROUTE
from scripts.specworld.profile_analog_delta import FULL_NEAR_FORMAT, ROOT

FORMAT = "casmi-analog-v4-compact-tape-v1"
COUNTS = ("owners", "live_candidates", "live_donors", "live_peaks", "live_births")


def fold_inventory(parts):
    if sorted({part["fold"] for part in parts}) != list(range(4)):
        raise ValueError("the compact tape requires all four signed folds")
    fitted, withheld = set(), set()
    offsets = [0] * 4
    for part in parts:
        fold, first, stop = part["fold"], part["first"], part["stop"]
        if (part["format"] != FULL_NEAR_FORMAT or first != offsets[fold] or stop <= first or not part["near_roster"]
                or part["shape"] != parts[0]["shape"] or part["fit"] != parts[0]["fit"]
                or part["near_validation"] != parts[0]["near_validation"]
                or part["forbidden_components"] != parts[0]["forbidden_components"]
                or part["roster"] != parts[0]["roster"]
                or set(part["pools"]) != {"catalogue", "writer", "edits"}):
            raise ValueError("fold geometry disagrees on its fitted role, shape, roster or held veto")
        owners, omitted = set(part["owners"]), set(part["withheld"])
        if len(owners | omitted) != stop - first or len(owners) + len(omitted) != stop - first:
            raise ValueError("each route must account for every owner exactly once")
        if owners & omitted or (owners | omitted) & (fitted | withheld):
            raise ValueError("owner isolation differs from the signed family/copy routes")
        if len(owners) != len(part["owners"]) or len(omitted) != len(part["withheld"]):
            raise ValueError("the fold owner or holdout inventory contains duplicates")
        fitted.update(owners)
        withheld.update(omitted)
        offsets[fold] = stop
    if len(fitted | withheld) != V4_EPOCH_OWNERS:
        raise ValueError("the four routed inventories must account for every signed V4 owner")
    return sorted(fitted), sorted(withheld)


def build(folds, out):
    inputs = Inputs()
    ordered = [(read(inputs.bind(root / "manifest.json")), root) for root in folds]
    ordered.sort(key=lambda entry: (entry[0]["fold"], entry[0]["first"]))
    parts = [part for part, _ in ordered]
    fitted, withheld = fold_inventory(parts)
    routes = ROOT / "family-routes"
    proof = read(inputs.bind(routes / "manifest.json", ROUTE))
    owners = (pl.read_parquet(inputs.bind(routes / "keys.parquet", proof["outputs"]["keys.parquet"]),
                             columns=["qid", "fold", "component_key"])
              .with_columns(component=pl.col("component_key").rank("dense").cast(pl.Int32)))
    source_owners = dict.fromkeys(("catalogue", "writer", "edits"), 0)
    fold_stages = {fold: {"fold": fold, "owners": 0, "phases": {}, "shards": []} for fold in range(4)}
    for part in parts:
        signed = owners.filter(pl.col("fold") == part["fold"]).sort("qid").slice(
            part["first"], part["stop"] - part["first"],
        )
        excluded = signed.filter(pl.col("component").is_in(part["forbidden_components"]))
        if set(part["withheld"]) != set(excluded["qid"]) or set(part["owners"]) != set(signed["qid"]) - set(excluded["qid"]):
            raise ValueError("fit and validation owners differ from the signed route and component veto")
        for name in source_owners:
            source_owners[name] += part["near_source_owners"][name]
        stage = fold_stages[part["fold"]]
        stage["owners"] += len(part["owners"])
        stage["shards"].append({"first": part["first"], "stop": part["stop"], "attempt": part["prepare_attempt_wall_s"]})
        for name, seconds in part["staging_wall_s"].items():
            stage["phases"][name] = stage["phases"].get(name, 0.) + seconds
    if not all(source_owners.values()):
        raise ValueError("full near-first fitting requires admitted negatives from all three sources")
    files = [(root, item) for part, root in ordered for item in part["files"]]
    shape = AnalogBatch(**parts[0]["shape"])
    compact = CompactAnalogBatch(shape, max(item["live_donors"] for _, item in files))
    _, dense_bytes = shape.layout()
    _, compact_bytes = compact.layout()
    path = out / "tiles.npy"
    counts = dict.fromkeys(COUNTS, 0)
    with path.open("wb") as tape:
        np.lib.format.write_array_header_2_0(tape, {"descr": np.dtype(np.uint8).str, "fortran_order": False,
                                                     "shape": (len(files), compact_bytes)})
        for root, item in files:
            ref = inputs.bind(root / item["name"], {key: item[key] for key in ("bytes", "sha256")})
            array = np.load(ref, allow_pickle=False)
            if array.dtype != np.uint8 or array.shape != (dense_bytes,):
                raise ValueError("dense geometry differs from its signed batch layout")
            buf = torch.from_numpy(array)
            values = shape.views(buf)
            eligible = values["eligible"].any(-1)
            if int(eligible.sum()) != item["owners"] or not torch.equal(values["positive"].sum(-1), eligible.long()):
                raise ValueError("a batch lost an owner or its single exact-key truth")
            tape.write(memoryview(compact.pack(buf, item["live_donors"]).numpy()))
            for key in COUNTS:
                counts[key] += item[key]
    if counts["owners"] != len(fitted):
        raise ValueError("packed updates differ from the complete fitted owner inventory")
    return {"format": FORMAT, "folds": [0, 1, 2, 3], "owners": fitted, "withheld": withheld,
            "routed_owners": V4_EPOCH_OWNERS, "counts": counts, "steps": len(files),
            "shape": parts[0]["shape"], "lane_capacity": compact.capacity, "tiles": receipt.file_digest(path),
            "near_roster": [part["near_roster"] for part in parts], "near_validation": parts[0]["near_validation"],
            "forbidden_components": parts[0]["forbidden_components"], "near_source_owners": source_owners,
            "fold_stage_wall_s": list(fold_stages.values()),
            "withheld_swap_recipients": sum(part["withheld_swap_recipients"] for part in parts), "inputs": inputs.digests}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("folds", type=Path, nargs="+")
    args = parser.parse_args()
    out = check_unsealed(args.out)
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as scratch, usage.Scope() as scope:
        root = Path(scratch) / "compact"
        root.mkdir()
        report = build([check_unsealed(path) for path in args.folds], root)
        receipt.write(root / "manifest.json", report | {"usage": scope.report()})
        root.rename(out)


if __name__ == "__main__":
    main()
