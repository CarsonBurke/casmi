"""Seal pool-independent V4 native donor peaks for reusable analog geometry."""

from __future__ import annotations

import argparse
import inspect
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.analog_ctx.alignment import FragmentIndex
from casmi.analogs import _clean
from casmi.e2s.kpack import PackedStore
from casmi.specworld.data import check_unsealed
from scripts.diffspec_align.peaks import ALTERNATIVES, PEAKS, PeakStore, reference_peaks
from scripts.frag_physics.roster import Inputs, read
from scripts.specworld.analog_delta_coverage import donor_bank
from scripts.specworld.physics_data import open_signed_fit

FORMAT = "casmi-specworld-analog-native-donor-peaks-v1"
DATA = Path("data")
RECORD = np.dtype([("drawing", "<i8"), ("compatible", "?"), ("mz", "<f8", (PEAKS,)), ("weight", "<f4", (PEAKS,)),
                   ("low", "<u8", (PEAKS, ALTERNATIVES)), ("high", "<u8", (PEAKS, ALTERNATIVES))])


def reference_recipe():
    operations = (_clean, FragmentIndex, reference_peaks)
    return {"code": {op.__module__: receipt.file_digest(Path(inspect.getsourcefile(op))) for op in operations},
            "versions": receipt.versions(("numpy", "numba", "ms_entropy"))}


def scan_inventory(source, inputs):
    _, owners, signed, _ = donor_bank(DATA, inputs)
    members = source.members.select("row", "key", qid="mol_id").join(
        owners.select("qid", "owner", key="metric_key"), on=["qid", "key"], validate="1:1",
    )
    coordinate = signed.select("scan", "owner").join(members.select("owner", "row"), on="owner", validate="m:1")
    if len(coordinate) != len(signed) or coordinate["scan"].is_duplicated().any():
        raise ValueError("native donor cache differs from the signed V4 acquisition roster")
    return coordinate.select("row", "scan").sort("row", "scan")


def write_references(source, coordinates: pl.DataFrame, out):
    store = PackedStore(source.packed)
    peaks = PeakStore(source.raw)
    scans = coordinates["scan"].to_numpy()
    drawings = coordinates["row"].to_numpy()
    if not len(scans):
        raise ValueError("a native donor reference tape requires measured scans")
    started = time.perf_counter()
    # Row-major by drawing lets all its collision energies share a fragment index.
    records = np.lib.format.open_memmap(out / "references.npy", mode="w+", dtype=RECORD, shape=(len(scans),))
    destination_mz, destination_weight = records["mz"], records["weight"]
    destination_low, destination_high = records["low"], records["high"]
    destination_draw, destination_compatibility = records["drawing"], records["compatible"]
    cuts = np.r_[0, np.flatnonzero(drawings[1:] != drawings[:-1]) + 1, len(drawings)]
    supported = 0
    for begin, end in zip(cuts[:-1], cuts[1:], strict=True):
        drawing = int(drawings[begin])
        bounds = store.atom_off[drawing:drawing + 2]
        atoms = int(bounds[1] - bounds[0])
        index = FragmentIndex.from_store(store, drawing)
        destination_draw[begin:end] = drawing
        for i in range(begin, end):
            measured = peaks.read(int(scans[i]))
            if not measured.polarity:
                continue
            destination_compatibility[i] = True
            ref = reference_peaks(measured, index, atoms)
            destination_mz[i], destination_weight[i] = ref.mz, ref.weight
            destination_low[i], destination_high[i] = ref.low, ref.high
            supported += ref.supported > 0
    records.flush()
    del records, destination_mz, destination_weight, destination_low, destination_high, destination_draw, destination_compatibility
    order = np.argsort(scans)
    np.save(out / "scans.npy", np.column_stack((scans[order], order)), allow_pickle=False)
    return {"references": len(scans), "nonempty_references": int(supported), "drawings": len(cuts) - 1,
            "projection_wall_s": time.perf_counter() - started}


class DonorReferenceTape:
    """Lookup complete blocks of native donor references by physical scan ordinal."""

    def __init__(self, root, source, inputs):
        spec = read(inputs.bind(root / "manifest.json"))
        if spec["format"] != FORMAT or spec["fit"] != source.binding or spec["recipe"] != reference_recipe():
            raise ValueError("native reference tape belongs to another signed V4 input or peak recipe")
        def mapped(name):
            path = (root / name).resolve()
            expected = spec["outputs"][name]
            if receipt.matches_file_identity(path, spec["file_identities"][name]):
                inputs.digests[str(path)] = expected
            else:
                inputs.bind(path, expected)
            return np.load(path, mmap_mode="r", allow_pickle=False)

        self.index = mapped("scans.npy")
        self.records = mapped("references.npy")
        if (self.index.shape != (len(self.records), 2) or self.index.dtype != np.int64 or self.records.dtype != RECORD
                or np.any(self.index[1:, 0] <= self.index[:-1, 0])):
            raise ValueError("native reference tape has invalid scan order or geometry layout")

    def gather(self, drawings, scans):
        index = np.searchsorted(self.index[:, 0], scans)
        if np.any(index >= len(self.index)) or not np.array_equal(self.index[index, 0], scans):
            raise ValueError("a donor scan is missing from the signed native reference tape")
        records = self.records[self.index[index, 1]]
        if not np.array_equal(records["drawing"], drawings) or not records["compatible"].all():
            raise ValueError("a donor scan has a substituted drawing or an unsupported carrier")
        return tuple(records[field] for field in ("mz", "weight", "low", "high"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    out = check_unsealed(args.out)
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as work, usage.Scope() as scope:
        started = time.perf_counter()
        stage = Path(work) / "native-donors"
        stage.mkdir()
        source = open_signed_fit(read_peak_features=False)
        inputs = Inputs()
        coordinates = scan_inventory(source, inputs)
        intake = time.perf_counter() - started
        report = write_references(source, coordinates, stage)
        outputs = {path.name: receipt.file_digest(path) for path in stage.glob("*.npy")}
        identities = {name: receipt.file_identity(stage / name) for name in outputs}
        receipt.write(stage / "manifest.json", {"format": FORMAT, "fit": source.binding, "intake_wall_s": intake,
                                                "wall_s": time.perf_counter() - started, **report, "outputs": outputs,
                                                "file_identities": identities, "recipe": reference_recipe(),
                                                "inputs": inputs.digests, "code": receipt.source_digests(),
                                                "usage": scope.report()})
        stage.rename(out)


if __name__ == "__main__":
    main()
