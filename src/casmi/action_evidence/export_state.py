"""Model-free, source-bound durable rows for interrupted frozen-state exports."""

from __future__ import annotations

import hashlib
import json
import mmap
import os
import tempfile
from pathlib import Path

import numpy as np

from casmi.action_evidence.data import sha256, write_json


class ExportJournal:
    def __init__(self, destination: Path, plan: dict):
        self.destination = destination
        destination.mkdir(exist_ok=True)
        plan_path = destination / "plan.json"
        if plan_path.exists():
            if json.loads(plan_path.read_text()) != plan:
                raise ValueError("incomplete export belongs to another immutable source plan")
        else:
            if any(destination.iterdir()):
                raise ValueError("unbound partial export; preserve it and choose a fresh destination")
            write_json(plan_path, plan)
        self.plan_sha = sha256(plan_path)
        self.receipts = destination / "journal"
        self.receipts.mkdir(exist_ok=True)
        n, f, d = plan["molecules"], plan["fragments"], plan["dimension"]
        layout = {"frozen": (np.float16, (n, f, d)), "lo": (np.uint64, (n, f)),
                  "hi": (np.uint64, (n, f)), "formulas": (np.int16, (n, f, 16)),
                  "masses": (np.float64, (n, f)), "fragment_ids": (np.int32, (n, f)),
                  "counts": (np.int32, (n,)), "status": (np.int8, (n,)), "completed": (bool, (n,))}
        receipts = sorted(self.receipts.glob("*.json"))
        completed_path = destination / "completed.npy"
        has_completed = completed_path.exists() and np.load(completed_path, mmap_mode="r").any()
        if receipts or has_completed:
            missing = [name for name in layout if not (destination / f"{name}.npy").exists()]
            if missing:
                raise ValueError(f"completed export payload is missing: {missing}")
        self.arrays = {}
        for name, (dtype, shape) in layout.items():
            path = destination / f"{name}.npy"
            if path.exists():
                array = np.load(path, mmap_mode="r+")
                if array.shape != shape or array.dtype != np.dtype(dtype):
                    raise ValueError(f"partial frozen array schema mismatch: {name}")
            else:
                with tempfile.NamedTemporaryFile(dir=destination, suffix=".npy", delete=False) as temp:
                    temporary = Path(temp.name)
                array = np.lib.format.open_memmap(temporary, mode="w+", dtype=dtype, shape=shape)
                array.flush()
                os.replace(temporary, path)
            self.arrays[name] = array
        verified = np.zeros(n, bool)
        for receipt_path in receipts:
            receipt = json.loads(receipt_path.read_text())
            rows = np.asarray(receipt["rows"], np.int64)
            if (receipt["plan_sha256"] != self.plan_sha or not len(rows) or np.any(rows < 0)
                    or np.any(rows >= n) or len(np.unique(rows)) != len(rows) or verified[rows].any()):
                raise ValueError("invalid or overlapping export journal receipt")
            for name, digest in receipt["hashes"].items():
                if name not in layout or name == "completed" or self.row_hash(name, rows) != digest:
                    raise ValueError(f"completed export rows changed: {name}")
            if set(receipt["hashes"]) != set(layout) - {"completed"}:
                raise ValueError("export journal does not bind every row payload")
            self.validate_rows(rows)
            verified[rows] = True
        if np.any(self.arrays["completed"] & ~verified):
            raise ValueError("completed flags lack immutable row receipts")
        # Recover a process interruption after durable receipt but before flags.
        self.arrays["completed"][:] = verified
        self.arrays["completed"].flush()

    def row_hash(self, name, rows):
        value = np.ascontiguousarray(self.arrays[name][rows])
        h = hashlib.sha256()
        h.update(str(value.dtype).encode())
        h.update(str(value.shape).encode())
        h.update(value.tobytes())
        return h.hexdigest()

    def validate_rows(self, rows):
        counts = self.arrays["counts"][rows]
        f = self.arrays["frozen"].shape[1]
        if np.any(counts < 1) or np.any(counts > f):
            raise ValueError("invalid completed export fragment counts")
        for row, count in zip(rows, counts, strict=True):
            if not np.isfinite(self.arrays["frozen"][row, :count]).all():
                raise ValueError("nonfinite completed frozen states")

    @staticmethod
    def flush_rows(value, rows):
        # Flushing a 20+GB mmap in full after every 256 molecules can dominate
        # export. Only the touched contiguous row span must precede its receipt.
        start = value.offset + int(np.min(rows)) * value.strides[0]
        end = value.offset + (int(np.max(rows)) + 1) * value.strides[0]
        aligned = start // mmap.ALLOCATIONGRANULARITY * mmap.ALLOCATIONGRANULARITY
        value._mmap.flush(aligned, end - aligned)

    def commit(self, rows):
        rows = np.asarray(rows, np.int64)
        if not len(rows) or self.arrays["completed"][rows].any():
            raise ValueError("cannot rewrite completed export rows")
        self.validate_rows(rows)
        hashes = {}
        for name, value in self.arrays.items():
            if name != "completed":
                self.flush_rows(value, rows)
                hashes[name] = self.row_hash(name, rows)
        receipt = self.receipts / f"batch-{int(rows.min()):09d}.json"
        if receipt.exists():
            raise ValueError("immutable export batch receipt already exists")
        write_json(receipt, {"plan_sha256": self.plan_sha, "rows": rows.tolist(), "hashes": hashes})
        self.arrays["completed"][rows] = True
        self.arrays["completed"].flush()
