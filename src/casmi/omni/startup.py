"""CPU-staged training plans and native Omni warmup batches."""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, fields
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from casmi import receipt
from casmi.cache import locked
from casmi.e2s import ktrain
from casmi.omni import data as odata
from casmi.omni.contracts import OmniShape
from casmi.spectra import CORPUS


def file_identity(path: Path) -> list[int]:
    st = path.stat()
    return [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns]


def file_tree(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    seen, files = set(), []
    for root, dirs, names in os.walk(path, followlinks=True):
        resolved = Path(root).resolve()
        if resolved in seen:
            dirs[:] = []
            continue
        seen.add(resolved)
        dirs.sort()
        files.extend(Path(root) / name for name in sorted(names))
    return files


def binding(cfg) -> dict:
    package = Path(__file__).resolve().parents[1]
    source = {p.relative_to(package).as_posix(): receipt.file_digest(p)
              for p in sorted(package.rglob("*.py"))}
    # Model and data files are immutable input snapshots. Inode and ctime also detect a replacement
    # or rewrite with matching size and mtime, without scanning multi-GB inputs inside a lease.
    paths = [Path(cfg.groups), Path(cfg.sel), cfg.edges_path(), Path(cfg.fwd), *cfg.read_edges()]
    if cfg.mined:
        paths.append(Path(cfg.mined))
    if cfg.pin_shapes:
        paths.append(Path(cfg.pin_shapes))
    if names := getattr(cfg, "exclude", ""):
        from casmi.data import held_panels

        paths += [held_panels.CORPUS / "spectra_store/meta.parquet", held_panels.CORPUS / "structures.parquet"]
        for name in filter(None, names.split(",")):
            held = held_panels.PANELS[name]
            for field in ("corpus", "scans", "keys", "scaffolds", "identity_formulas"):
                paths += [table for table, _ in getattr(held, field)]
            if held.manifest:
                paths.append(held.manifest[0])
            if held.scaffolds:
                paths.append(held_panels.SCAFFOLDS[0])
    if cfg.lattice:
        paths += [*cfg.lattice_paths(), Path(cfg.lattice_dir) / "edges.json"]
    elif cfg.emission == "kinetics":
        paths += [Path(cfg.edges_dir) / "count.json", CORPUS / "spectra_store/adducts.txt"]
    else:
        paths.append(Path(cfg.base_dir) / "prepare.json")
    peak_off = CORPUS / "spectra_store/peak_off.npy"
    if peak_off.exists():
        paths.append(peak_off)
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(f"missing bound Omni startup input: {path}")
    data = {str(path.resolve()): file_identity(path) for root in paths for path in file_tree(root)}
    config = asdict(cfg)
    for key in ("resume", "stop_after", "run_dir", "workers", "checkpoint_every"):
        config.pop(key, None)
    return json.loads(json.dumps({"format": 1, "config": config, "data": data, "source": source,
                                  "versions": {name: version(name) for name in ("numpy", "polars", "torch", "numba")}},
                                 sort_keys=True))


class Cache:
    def __init__(self, root: Path, cfg):
        self.binding = binding(cfg)
        key = hashlib.sha256(json.dumps(self.binding, sort_keys=True).encode()).hexdigest()
        self.path = root / key

    def load_plan(self) -> odata.OmniPlan:
        meta = json.loads((self.path / "manifest.json").read_text())
        if meta["binding"] != self.binding:
            raise ValueError("Omni startup plan has a different recipe, source or input snapshot")
        path = self.path / "plan.npz"
        if receipt.file_digest(path) != meta["plan"]:
            raise ValueError("Omni startup plan payload changed")
        record = meta["record"]
        kind = {"Stream": ktrain.Stream, "UnitStream": odata.UnitStream}
        with np.load(path, allow_pickle=False) as arrays:
            def stream(name):
                tag = record[name]
                if tag is None:
                    return None
                stream_type = kind[tag]
                return stream_type(**{f.name: arrays[f"{name}.{f.name}"] for f in fields(stream_type)})

            return odata.OmniPlan(
                nll=stream("nll"), rank=stream("rank"),
                nll_shape=OmniShape(**record["nll_shape"]) if record["nll_shape"] else None,
                comb_shapes=tuple(OmniShape(**shape) for shape in record["comb_shapes"]),
                comb_bucket=arrays.get("comb_bucket"),
                negatives=arrays.get("negatives"),
                **{name: record[name] for name in ("steps_per_epoch", "nll_per_batch", "units_per_batch", "info", "units")},
            )

    def ensure_plan(self, cfg, build) -> odata.OmniPlan:
        with locked(self.path.with_suffix(".lock")):
            if self.path.exists():
                return self.load_plan()
            plan = build()
            arrays, record = {}, {}
            for name in ("nll", "rank"):
                stream = getattr(plan, name)
                record[name] = type(stream).__name__ if stream is not None else None
                if stream is not None:
                    arrays.update({f"{name}.{f.name}": getattr(stream, f.name) for f in fields(stream)})
            for name in ("comb_bucket", "negatives"):
                if (array := getattr(plan, name)) is not None:
                    arrays[name] = array
            record.update(nll_shape=asdict(plan.nll_shape) if plan.nll_shape is not None else None,
                          comb_shapes=[asdict(shape) for shape in plan.comb_shapes])
            record.update({name: getattr(plan, name)
                           for name in ("steps_per_epoch", "nll_per_batch", "units_per_batch", "info", "units")})
            with TemporaryDirectory(prefix=".plan-", dir=self.path.parent) as temp:
                stage = Path(temp)
                np.savez(stage / "plan.npz", **arrays)
                if binding(cfg) != self.binding:
                    raise ValueError("Omni startup inputs changed while fitting the plan")
                receipt.write(stage / "manifest.json", {"binding": self.binding, "record": record,
                                                        "plan": receipt.file_digest(stage / "plan.npz")})
                stage.rename(self.path)
            return plan

    def save_batches(self, group: str, make_batches, cfg) -> None:
        path = self.path / group
        with locked(path.with_suffix(".lock")):
            if path.exists():
                self.open_batches(group)
                return
            with TemporaryDirectory(prefix=".warm-", dir=self.path) as temp:
                stage = Path(temp)
                records = {}
                for name, buf in make_batches():
                    file = stage / f"{name}.npy"
                    np.save(file, buf.numpy(), allow_pickle=False)
                    records[name] = {"digest": receipt.file_digest(file), "identity": file_identity(file)}
                if binding(cfg) != self.binding:
                    raise ValueError("Omni startup inputs changed while packing warmup batches")
                receipt.write(stage / "manifest.json", {"plan_key": self.path.name, "group": group, "batches": records})
                stage.rename(path)

    def open_batches(self, group: str) -> Warmup:
        path = self.path / group
        try:
            meta = json.loads((path / "manifest.json").read_text())
        except FileNotFoundError as exc:
            raise FileNotFoundError(f"missing Omni startup group {path}; run prepare-startup for this cursor") from exc
        if meta["plan_key"] != self.path.name or meta["group"] != group:
            raise ValueError("Omni warmup cache belongs to a different plan, graph group or resume cursor")
        warmup = Warmup(path, meta["batches"])
        for name in warmup.records:
            warmup.check_file(name)
        return warmup


class Warmup:
    def __init__(self, path: Path, records: dict):
        self.path, self.records = path, records

    def check_file(self, name: str) -> Path:
        file = self.path / f"{name}.npy"
        if file_identity(file) != self.records[name]["identity"]:
            raise ValueError(f"Omni warmup batch changed: {file}")
        return file

    def load(self, name: str, nbytes: int) -> torch.Tensor:
        file = self.check_file(name)
        data = np.load(file, mmap_mode="c", allow_pickle=False)
        if data.shape != (nbytes,) or data.dtype != np.uint8:
            raise ValueError(f"Omni warmup batch has the wrong static buffer: {file}")
        return torch.from_numpy(data)


def phases(cfg, cursor: int = 0):
    return [("A", max(0, cursor), cfg.boundary, cfg.arm == "full"),
            ("B", max(cfg.boundary, cursor), cfg.steps, False)]


def checkpoint_cursor(path: Path) -> int:
    """Read the cursor on the host without paging in the weight and optimizer tensors."""
    return int(torch.load(path, weights_only=False, map_location="cpu", mmap=True)["state"]["step"])


def warm_steps(plan, start, stop, with_rank):
    buckets = plan.comb_bucket[start:stop] if with_rank else np.zeros(stop - start, np.int64)
    for bucket in np.unique(buckets).tolist():
        yield bucket, start + int(np.flatnonzero(buckets == bucket)[0])


def train_key(with_rank, step):
    return f"train-{int(with_rank)}-{step}"


def read_key(fp32, bucket):
    return f"reader-{int(fp32)}-{bucket}"
