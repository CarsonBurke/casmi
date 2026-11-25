"""Audit the association shuffle and make a fixed-formula peak mass control."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
import torch

from casmi import receipt, usage
from casmi.compile_cache import grant
from casmi.spec2fp.model import Evidence
from casmi.spectra import SpectrumStore
from scripts.analog_ctx.coverage import checked, panel_inputs
from scripts.spec2fp.eval_pack import EVIDENCE_KEYS, bags
from scripts.spec2fp.score import shuffled


def association_audit(arrays: dict[str, np.ndarray], scans: list[int]) -> dict:
    total = np.zeros(4, dtype=np.int64)
    for lo in range(0, len(scans), 128):
        hi = min(lo + 128, len(scans))
        inputs = {name: torch.from_numpy(x[lo:hi].copy()) for name, x in arrays.items()}
        flags = inputs.pop("flags")
        right = Evidence(**inputs, valid=flags > 0, annotated=flags == 2)
        changed = shuffled(right, torch.arange(lo, hi), torch.tensor(scans[lo:hi]))
        use = right.valid
        any_annotation = use & (right.annotated | changed.annotated)
        formula_change = (right.fragment != changed.fragment).any(-1) | (right.annotated != changed.annotated)
        total += [use.sum().item(), (use & (right.weight != changed.weight)).sum().item(),
                  any_annotation.sum().item(), (any_annotation & formula_change).sum().item()]
    return dict(zip(("peaks", "changed_weight", "either_annotated", "changed_annotation"), total.tolist(), strict=True))


def build(pack: Path, lanes: Path, data: Path, out: Path, workers: int) -> dict:
    metadata = json.loads((pack / "pack.json").read_text())
    binding = receipt.file_digest(pack / "pack.json")
    lane_map = json.loads(lanes.read_text())
    if metadata["name"] != "np500" or lane_map["pack"] != binding:
        raise ValueError("control requires the same signed np500 acquisitions")
    keys = ("formula", "flags", "mz", "precursor", "weight", "ce", "adduct", "fragment")
    arrays = {key: np.load(checked(pack / "right" / f"{key}.npy", metadata["outputs"][f"right/{key}.npy"]),
                           mmap_mode="r", allow_pickle=False) for key in keys}
    audit = association_audit(arrays, lane_map["block_scan_counts"])
    inputs = {}
    queries, store_path = panel_inputs(data, "np500", inputs)
    roster = pl.read_parquet(checked(pack / "rows.parquet", metadata["outputs"]["rows.parquet"]))
    groups = (roster.select("qid", "formula", "hyp").unique().sort("hyp")
              .join(queries.select("qid", "spectra"), on="qid", how="left", validate="1:1", maintain_order="left"))
    target = out / "mass"
    target.mkdir()
    adducts = (data / "corpus/spectra_store/adducts.txt").read_text().split("\n")
    stats = bags(SpectrumStore(store_path), adducts, groups, target, workers, scramble_mass=True)
    for key in ("block_start", "formula", "weight", "ce", "adduct", "precursor"):
        x = checked(pack / "right" / f"{key}.npy", metadata["outputs"][f"right/{key}.npy"])
        if not np.array_equal(np.load(x), np.load(target / f"{key}.npy")):
            raise ValueError(f"mass shuffle changed frozen {key}")
    right_valid = arrays["flags"] > 0
    new_mz = np.load(target / "mz.npy")
    if not np.array_equal(np.load(target / "flags.npy") > 0, right_valid):
        raise ValueError("mass shuffle changed real peak support")
    mz = arrays["mz"][right_valid]
    new = new_mz[right_valid]
    if not np.array_equal(np.floor(mz / 25), np.floor(new / 25)):
        raise ValueError("mass shuffle changed the frozen coarse mass histogram")
    return {"pack": binding, "lanes": receipt.file_digest(lanes), "association": audit,
            "mass": stats | {"changed_mz": int(np.count_nonzero(abs(mz - new) > .02)),
                              "median_abs_delta_da": float(np.median(abs(mz - new)))},
            "outputs": {key: receipt.file_digest(target / f"{key}.npy") for key in EVIDENCE_KEYS}}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--pack", type=Path, required=True)
    p.add_argument("--lanes", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    with TemporaryDirectory(dir=args.out.parent, prefix=".v2-controls-") as tmp:
        stage = Path(tmp) / "controls"
        stage.mkdir()
        with usage.Scope() as scope:
            report = build(args.pack, args.lanes, args.data, stage, grant())
        report["usage"] = scope.report()
        receipt.write(stage / "controls.json", report)
        stage.rename(args.out)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
