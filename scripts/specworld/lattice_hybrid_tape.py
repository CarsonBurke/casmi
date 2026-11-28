"""Join the frozen v5 emission and coverage companion to exact lattice tiles."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from casmi import receipt
from casmi.specworld.data import check_unsealed
from scripts.specworld.lattice_reach_tape import ReachShape, ReachTape

V5_SHA = "65f47471d8d5d43e6cdb8dc760d1455f8094bf80c6fcdebf10cd768b360b08dd"
FORMAT = "casmi-lattice-v5-companion-v1"
FIELDS = {
    "v5_ll": (np.float32, "instances"),
    "residual_tic": (np.float32, "instances"),
    "residual_peak": (np.bool_, "observations"),
}


@dataclass(frozen=True)
class HybridShape(ReachShape):
    def fields(self):
        return super().fields() | {k: (dtype, (getattr(self, axis),)) for k, (dtype, axis) in FIELDS.items()}


class HybridTape(ReachTape):
    def __init__(self, base, cut, native):
        super().__init__(base, cut)
        path = check_unsealed(Path(native) / "manifest.json")
        seal = json.loads(path.read_text())
        if (seal["format"] != FORMAT or seal["base"] != base.digest or seal["tiles"] != len(base)
                or seal["checkpoint"]["sha256"] != V5_SHA
                or (base.binding["role"] == "held" and seal.get("parity") is None)
                or set(seal["files"]) != {name + ".npy" for name in FIELDS}):
            raise ValueError("native companion does not bind the exact v5 endpoint and lattice tiles")
        self.native_digest = receipt.file_digest(path)
        self.shapes = tuple(HybridShape(**asdict(cap)) for cap in self.shapes)
        self.native_arrays = {}
        self.native_offsets = {
            axis: np.r_[0, np.cumsum([getattr(cap, axis) for cap in self.actual])]
            for _, axis in FIELDS.values()
        }
        for name, (dtype, axis) in FIELDS.items():
            filename = name + ".npy"
            artifact = check_unsealed(path.parent / filename)
            if receipt.file_identity(artifact) != seal["files"][filename]:
                raise ValueError("frozen emission companion changed after scoring")
            arr = np.load(artifact, allow_pickle=False, mmap_mode="r")
            if arr.dtype != dtype or arr.shape != (self.native_offsets[axis][-1],):
                raise ValueError("frozen emission companion has a different physical shape")
            self.native_arrays[name] = arr

    def load(self, index, *, epoch=None, pin=False):
        step, bucket, buf = super().load(index, epoch=epoch, pin=pin)
        view = self.shapes[bucket].views(buf.numpy())
        for name, (_, axis) in FIELDS.items():
            lo, hi = self.native_offsets[axis][step:step + 2]
            row = self.native_arrays[name][lo:hi]
            view[name][:len(row)] = row
        return step, bucket, buf
