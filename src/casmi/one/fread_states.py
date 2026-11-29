"""Persistent, unconditioned F0 fragment states for a fixed set of MolStore rows."""

from __future__ import annotations

import hashlib
import importlib
import json
import os
from collections.abc import Callable, Iterable
from contextlib import nullcontext
from dataclasses import astuple
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import triton

from casmi import f0_runtime, receipt
from casmi.cache import _fsync_dir, locked
from casmi.one import fdata

DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
FILES = ("rows.npy", "offsets.npy", "states.npy")
FORMAT = 1


def runtime_binding(checkpoint: Path, store_generation: str, device: torch.device, *,
                    precision: str, encoder: str) -> dict:
    """Describe the model, record generation, batch ABI and numeric runtime."""
    sources = (*f0_runtime.MODEL_MODULES, "casmi.cuda_graph", "casmi.device",
               "casmi.e2s.kpack", "casmi.one.fread", "casmi.one.fread_runtime", "casmi.one.fserve")
    props = torch.cuda.get_device_properties(device) if device.type == "cuda" else None
    return {
        "checkpoint": receipt.file_digest(checkpoint), "molstore_generation": store_generation,
        "sources": {name: receipt.file_digest(Path(importlib.import_module(name).__file__))["sha256"]
                    for name in sources},
        "encoder": encoder, "shapes": [list(astuple(shape)) for shape in fdata.SHAPES],
        "torch": str(torch.__version__), "torch_git": torch.version.git_version,
        "cuda": torch.version.cuda, "triton": triton.__version__, "precision": precision,
        "device": [props.name, props.major, props.minor] if props else [device.type],
        "fp32_matmul": torch.get_float32_matmul_precision(),
        "deterministic": torch.are_deterministic_algorithms_enabled(),
        "bf16_reduction": torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
        "fp16_reduction": torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,
    }


def _panel_binding(work: Path, checkpoint: Path, generation: str, device: torch.device,
                   dtype: torch.dtype) -> dict:
    # The encoder is drawing-only, but its arithmetic depends on native packing.
    return runtime_binding(checkpoint, generation, device, precision=str(dtype).removeprefix("torch."),
                           encoder=receipt.file_digest(Path(__file__))["sha256"]) | {
        "instances": receipt.file_digest(work / "instances.npz"),
        "spectra": {path.name: receipt.file_digest(path) for path in (work / "spectra").glob("*.npy")},
    }


def _drawings(host: dict, instances: np.ndarray, rows: int) -> np.ndarray:
    live = host["slot"] >= 0
    drawings = np.full(rows, -1, dtype=np.int64)
    drawings[host["spec_row"][live]] = instances[host["slot"][live]]
    return drawings


def _spec(binding: dict, rows: np.ndarray, counts: np.ndarray, width: int, precision: str) -> dict:
    digest = hashlib.sha256()
    for column in (rows, counts):
        digest.update(column.astype("<i8", copy=False).tobytes())
    return {
        "format": FORMAT, "binding": binding, "drawings": len(rows), "fragments": int(counts.sum()),
        "width": width, "precision": precision, "rows_sha256": digest.hexdigest(),
    }


def _id(spec: dict) -> str:
    raw = json.dumps(spec, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


class StateStore:
    """Compact mmap with one state row for every retained fragment of each drawing.

    The caller binds the checkpoint, MolStore generation, encoder runtime,
    atom bucket policy, and precision. The store uses those identities and the
    drawing IDs and fragment counts to address a complete publication.
    """

    def __init__(self, path: Path, binding: dict):
        self.path = path
        meta = json.loads((path / "manifest.json").read_text())
        spec = meta["spec"]
        self.files = meta["files"]
        if spec["format"] != FORMAT or _id(spec) != path.name or _id(spec["binding"]) != _id(binding):
            raise ValueError("F0 state store binding differs")
        for name in FILES:
            if receipt.raw_file_identity(path / name) != meta["files"][name]["identity"]:
                raise ValueError(f"F0 state store file changed: {name}")
        self.rows = np.load(path / "rows.npy", mmap_mode="r")
        self.offsets = np.load(path / "offsets.npy", mmap_mode="r")
        self.bits = np.load(path / "states.npy", mmap_mode="r")
        self.dtype = DTYPES[spec["precision"]]
        if (self.rows.shape != (spec["drawings"],) or self.offsets.shape != (len(self.rows) + 1,)
                or self.rows.dtype != np.int64 or self.offsets.dtype != np.int64):
            raise ValueError("F0 state store row metadata differs")
        counts = np.diff(self.offsets)
        if (self.offsets[0] != 0 or (counts < 1).any() or self.offsets[-1] != spec["fragments"]
                or self.rows[0] < 0 or (np.diff(self.rows) <= 0).any()
                or _id(_spec(binding, self.rows, counts, spec["width"], spec["precision"])) != _id(spec)):
            raise ValueError("F0 state store row identity differs")
        expected_bits = np.uint32 if self.dtype == torch.float32 else np.uint16
        if self.bits.shape != (spec["fragments"], spec["width"]) or self.bits.dtype != expected_bits:
            raise ValueError("F0 state store values metadata differs")

    def verify(self) -> None:
        """Check the published content digests, including all state bytes."""
        for name, proof in self.files.items():
            if receipt.file_digest(self.path / name) != {k: proof[k] for k in ("bytes", "sha256")}:
                raise ValueError(f"F0 state store content differs: {name}")

    def positions(self, drawings: np.ndarray) -> np.ndarray:
        pos = np.searchsorted(self.rows, drawings)
        if (pos >= len(self.rows)).any() or not np.array_equal(self.rows[pos], drawings):
            raise KeyError("a drawing is absent from the F0 state store")
        return pos

    def descriptor(self, drawings: np.ndarray, fragments: int, device: torch.device, *,
                   counts: np.ndarray | None = None) -> torch.Tensor:
        """Validate drawing IDs and fragment widths before a resident gather."""
        if (drawings < -1).any():
            raise ValueError("F0 drawing IDs must be nonnegative or -1 padding")
        live = np.flatnonzero(drawings >= 0)
        pos = self.positions(drawings[live])
        starts, stops = self.offsets[pos], self.offsets[pos + 1]
        if counts is not None and (counts.shape != drawings.shape or not np.array_equal(stops - starts, counts[live])):
            raise ValueError("F0 state store fragment counts differ from the batch")
        if ((stops - starts) > fragments).any():
            raise ValueError("F0 state store exceeds the requested fragment width")
        indices = np.full(len(drawings), -1, dtype=np.int64)
        indices[live] = pos
        return torch.from_numpy(indices).to(device)

    def gather(self, drawings: np.ndarray, fragments: int, device: torch.device, *,
               counts: np.ndarray | None = None) -> torch.Tensor:
        """Restore a padded encoder output for the original F0 likelihood."""
        descriptor = self.descriptor(drawings, fragments, torch.device("cpu"), counts=counts).numpy()
        live = np.flatnonzero(descriptor >= 0)
        pos = descriptor[live]
        starts, stops = self.offsets[pos], self.offsets[pos + 1]
        out = np.zeros((len(drawings), fragments, self.bits.shape[1]), dtype=self.bits.dtype)
        for i, lo, hi in zip(live, starts, stops, strict=True):
            out[i, :hi-lo] = self.bits[lo:hi]
        return torch.from_numpy(out).view(self.dtype).to(device)

    def stage(self, device: torch.device) -> ResidentStates:
        """Stage a store sized to fit the device and gather from it across reads."""
        # Copy in bounded stripes so the hot table has only one device copy.
        values = torch.empty((len(self.bits) + 1, self.bits.shape[1]), dtype=self.dtype, device=device)
        values[0].zero_()
        for start in range(0, len(self.bits), 1 << 16):
            block = torch.from_numpy(self.bits[start:start + (1 << 16)].copy()).view(self.dtype)
            values[start + 1:start + 1 + len(block)].copy_(block)
        return ResidentStates(torch.from_numpy(self.offsets.copy()).to(device), values)


class ResidentStates:
    """A compact device table, indexed by StateStore positions."""

    def __init__(self, offsets: torch.Tensor, values: torch.Tensor):
        self.offsets, self.values = offsets, values

    def gather(self, positions: torch.Tensor, fragments: int) -> torch.Tensor:
        # Positions and fragment widths were checked by StateStore.descriptor.
        live = positions >= 0
        row = positions.clamp_min(0)
        start, stop = self.offsets[row], self.offsets[row + 1]
        idx = start[:, None] + torch.arange(fragments, device=row.device)
        valid = (idx < stop[:, None]) & live[:, None]
        return self.values[torch.where(valid, idx + 1, 0)]


def prepare(root: Path, binding: dict, rows: np.ndarray, counts: np.ndarray, width: int, precision: str,
            batches: Callable[[], Iterable[tuple[np.ndarray, torch.Tensor]]]) -> StateStore:
    """Publish a fixed-panel cache atomically. Invoke the encoder only if it is absent."""
    rows, counts = np.asarray(rows, dtype=np.int64), np.asarray(counts, dtype=np.int64)
    if rows.ndim != 1 or counts.shape != rows.shape or not len(rows) or width < 1:
        raise ValueError("F0 state store needs drawing IDs and one fragment count per drawing")
    if rows[0] < 0 or (np.diff(rows) <= 0).any() or (counts < 1).any():
        raise ValueError("F0 state store needs sorted unique drawing IDs with positive fragment counts")
    if binding.get("precision", precision) != precision:
        raise ValueError("F0 state storage precision differs from the runtime")
    dtype = DTYPES[precision]
    spec = _spec(binding, rows, counts, width, precision)
    path = root / _id(spec)
    root.mkdir(parents=True, exist_ok=True)
    with locked(root / f"{path.name}.lock"):
        if path.exists():
            return StateStore(path, binding)
        with TemporaryDirectory(dir=root, prefix=".f0-states-") as tmp:
            stage = Path(tmp) / "store"
            stage.mkdir()
            offsets = np.r_[0, np.cumsum(counts)]
            np.save(stage / FILES[0], rows, allow_pickle=False)
            np.save(stage / FILES[1], offsets, allow_pickle=False)
            bits = torch.uint32 if dtype == torch.float32 else torch.uint16
            target = np.lib.format.open_memmap(stage / FILES[2], mode="w+",
                                               dtype=np.uint32 if bits == torch.uint32 else np.uint16,
                                               shape=(int(offsets[-1]), width))
            done = np.zeros(len(rows), dtype=np.bool_)
            for ids, states in batches():
                if (ids < -1).any() or states.ndim != 3 or states.shape[0] != len(ids) or states.shape[2] != width or states.dtype != dtype:
                    raise ValueError("F0 encoder output does not match the state store")
                live = np.flatnonzero(ids >= 0)
                pos = np.searchsorted(rows, ids[live])
                if (pos >= len(rows)).any() or not np.array_equal(rows[pos], ids[live]):
                    raise ValueError("F0 encoder output contains unplanned drawing IDs")
                if done[pos].any() or np.unique(pos).size != pos.size or (counts[pos] > states.shape[1]).any():
                    raise ValueError("F0 encoder output repeats a drawing or is missing fragments")
                values = states.detach().contiguous().view(bits).cpu().numpy()
                for i, p in zip(live, pos, strict=True):
                    target[offsets[p]:offsets[p + 1]] = values[i, :counts[p]]
                done[pos] = True
            if not done.all():
                raise ValueError("F0 encoder left some drawings unencoded")
            target.flush()
            del target
            files = {name: receipt.file_digest(stage / name) | {"identity": receipt.raw_file_identity(stage / name)}
                     for name in FILES}
            receipt.write(stage / "manifest.json", {"spec": spec, "files": files})
            for name in (*FILES, "manifest.json"):
                with (stage / name).open("rb") as handle:
                    os.fsync(handle.fileno())
            _fsync_dir(stage)
            stage.rename(path)
            _fsync_dir(root)
    return StateStore(path, binding)


@torch.no_grad()
def build_panel(work: Path, checkpoint: Path, device: torch.device, *, root: Path | None = None) -> StateStore:
    """Encode an fserve panel using its native wire batches, once per drawing."""
    from casmi.cache import generation_of
    from casmi.cuda_graph import compiled
    from casmi.device import amp_dtype
    from casmi.molstore import MolStore, mol_cache
    from casmi.one import fread, fserve
    from casmi.one.forward import ForwardConfig
    from casmi.one.fread_runtime import instance_arrays

    torch.set_float32_matmul_precision("high")
    store = MolStore(mol_cache())
    generation = generation_of(store.root)
    if generation is None:
        raise ValueError("F0 state encoding needs a committed MolStore")
    (instances,) = instance_arrays(work / "instances.npz", "row")
    rows = np.unique(instances)
    if not len(rows):
        raise ValueError("F0 panel has no supported drawings")
    jobs = fread.chunks(instances, store.atom_off)
    if sum(len(idx) for _, idx in jobs) != len(instances):
        raise ValueError("F0 panel has a drawing outside the native atom buckets")
    counts = np.empty(len(rows), dtype=np.int64)
    for bucket, ix in jobs:
        selected = np.unique(instances[ix])
        counts[np.searchsorted(rows, selected)] = np.minimum(
            store.frag_off[selected + 1] - store.frag_off[selected], fdata.SHAPES[bucket].frags)
    with torch.cuda.device(device) if device.type == "cuda" else nullcontext():
        dtype = amp_dtype(device)
    if device.type == "cuda" and dtype != torch.bfloat16:
        raise ValueError("F0 state caching requires the native BF16 wire reader")
    precision = str(dtype).removeprefix("torch.")
    binding = _panel_binding(work, checkpoint, generation, device, dtype)
    saved = torch.load(checkpoint, mmap=True, map_location="cpu", weights_only=True)
    width = ForwardConfig(**saved["recipe"]["forward"]).d_emit
    del saved

    def batches():
        model, _ = fserve.load(checkpoint, device)
        functions = {k: compiled(model.states, variants=1, fullgraph=True) for k in {k for k, _ in jobs}}
        stream = fread.Stream(work, jobs, wire=True)
        stream.molstore_rows = True
        for batch in stream:
            bucket = int(batch["bucket"])
            shape = fdata.SHAPES[bucket]
            wire = fdata.wire_of(shape)
            host = wire.views(batch["buf"])
            ids = _drawings(host, instances, shape.rows)
            live = ids >= 0
            if not np.array_equal(host["frag_valid"][live].sum(-1), counts[np.searchsorted(rows, ids[live])]):
                raise ValueError("F0 drawing projection differs from the state plan")
            buf = torch.from_numpy(batch["buf"]).to(device)
            packed = fdata.on_device(wire.views(buf))
            with torch.autocast(device.type, dtype=dtype, cache_enabled=False):
                states = functions[bucket](packed)
            yield ids, states
        if generation_of(store.root) != generation:
            raise ValueError("the MolStore generation changed during F0 encoding")

    cache_root = root if root is not None else store.root.parent / "f0_fragment_states"
    return prepare(cache_root, binding, rows, counts, width, precision, batches)


@torch.no_grad()
def read_panel(work: Path, checkpoint: Path, state_path: Path, device: torch.device, workers: int, *,
               resident: bool = True) -> dict:
    """Read a prepared panel on CUDA with cached states and the native F0 likelihood."""
    from casmi.cache import generation_of
    from casmi.cuda_graph import compiled
    from casmi.device import amp_dtype
    from casmi.molstore import MolStore, mol_cache
    from casmi.one import fread, fserve
    from casmi.one.fread_runtime import batch_loader, instance_arrays

    if device.type != "cuda":
        raise ValueError("the cached F0 wire reader needs a CUDA device")
    torch.set_float32_matmul_precision("high")
    mols = MolStore(mol_cache())
    generation = generation_of(mols.root)
    with torch.cuda.device(device):
        dtype = amp_dtype(device)
    if dtype != torch.bfloat16:
        raise ValueError("F0 state caching requires the native BF16 wire reader")
    if generation is None:
        raise ValueError("F0 state reading needs a committed MolStore")
    binding = _panel_binding(work, checkpoint, generation, device, dtype)
    store = StateStore(state_path, binding)
    states = store.stage(device) if resident else None
    (rows,) = instance_arrays(work / "instances.npz", "row")
    store.positions(np.unique(rows))
    jobs = fread.chunks(rows, mols.atom_off)
    model, _ = fserve.load(checkpoint, device)
    stream = fread.Stream(work, jobs, wire=True)
    stream.molstore_rows = True

    def read(wire, cached):
        batch = fdata.on_device(wire)
        values = states.gather(cached, batch["frag_valid"].shape[1]) if states is not None else cached
        return model.f.spectrum_ll(values, batch)

    functions = {k: compiled(read, variants=1, fullgraph=True) for k in {k for k, _ in jobs}}

    def read_batch(k, batch):
        shape = fdata.SHAPES[k]
        wire = fdata.wire_of(shape)
        buf = batch["buf"]
        host = wire.views(buf.numpy())
        drawings = _drawings(host, rows, shape.rows)
        counts = host["frag_valid"].sum(-1)
        if states is not None:
            cached = store.descriptor(drawings, shape.frags, device, counts=counts)
        else:
            cached = store.gather(drawings, shape.frags, device, counts=counts)
        device_wire = wire.views(buf.to(device, non_blocking=True))
        with torch.autocast(device.type, dtype=dtype, cache_enabled=False):
            return functions[k](device_wire, cached), device_wire["slot"]

    loader = batch_loader(stream, workers, optimized=True)
    with torch.cuda.device(device):
        return fread.score_batches(loader, len(rows), device, plain=read_batch)
