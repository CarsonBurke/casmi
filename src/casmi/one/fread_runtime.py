"""Wire batch execution shared by frozen F readers."""

from __future__ import annotations

import hashlib
import inspect
import math
import multiprocessing as mp
import os
import pickle
import struct
import zipfile
from copy import deepcopy
from functools import partial
from itertools import groupby
from pathlib import Path

import numpy as np
import torch

from casmi.cuda_graph import GraphedForward, StaticBatch
from casmi.cuda_graph import compiled as compile_fn
from casmi.one import fdata

EXACT_READ_ATOMS = (24, 40)


def instance_arrays(path: Path, *names: str) -> tuple[np.ndarray, ...]:
    """Map the uncompressed .npy members written by np.savez so workers share the prepared input pages."""
    mmap_members = []
    local_header = struct.Struct("<4s22xHH")
    with path.open("rb") as file, zipfile.ZipFile(file) as archive:
        for name in names:
            member = archive.getinfo(f"{name}.npy")
            if member.compress_type != zipfile.ZIP_STORED or member.flag_bits & 1:
                break
            file.seek(member.header_offset)
            signature, name_size, extra_size = local_header.unpack(file.read(local_header.size))
            if signature != b"PK\x03\x04":
                raise zipfile.BadZipFile(f"{path}: malformed local header for {member.filename}")
            file.seek(name_size + extra_size, os.SEEK_CUR)
            member_start = file.tell()
            version = np.lib.format.read_magic(file)
            if version == (1, 0):
                shape, order, dtype = np.lib.format.read_array_header_1_0(file)
            elif version == (2, 0):
                shape, order, dtype = np.lib.format.read_array_header_2_0(file)
            else:
                break
            if dtype.hasobject:
                break
            offset = file.tell()
            if offset + math.prod(shape) * dtype.itemsize != member_start + member.file_size:
                raise zipfile.BadZipFile(f"{path}: invalid array size for {member.filename}")
            mmap_members.append(
                np.memmap(
                    file, dtype=dtype, mode="r", offset=offset, shape=shape, order="F" if order else "C"
                )
            )
        else:
            return tuple(mmap_members)
        file.seek(0)
        with np.load(file) as data:
            return tuple(data[name] for name in names)


def coalesce_jobs(jobs, workers):
    """Pack adjacent same-shape jobs from a row-ordered instance plan."""
    out = []
    for bucket, group in groupby(jobs, key=lambda job: job[0]):
        indices = [selected for _, selected in group]
        span = min(4, max(1, len(indices) // max(1, 2 * workers)))
        for start in range(0, len(indices), span):
            part = indices[start : start + span]
            out.append((bucket, np.concatenate(part) if len(part) > 1 else part[0]))
    return out


def batch_loader(stream, workers, *, optimized, pin_memory=True, coalesce=False):
    """Keep a small queue of pinned batches and assign the next chunk to the next free worker."""
    if coalesce:
        stream.jobs = coalesce_jobs(stream.jobs, workers)
    options = {}
    if workers:
        context = mp.get_context("forkserver")
        if optimized:
            context.set_forkserver_preload(["torch", "numba", "polars", "casmi.molstore", "casmi.one.fdata"])
            stream.cursor = context.Value("q", 0)
            if workers > 1 and stream.jobs:
                stream.jobs = SharedJobs(stream.jobs)
        options.update(
            multiprocessing_context=context, prefetch_factor=2 if optimized else 4, in_order=not optimized
        )
    return torch.utils.data.DataLoader(
        stream, batch_size=None, num_workers=workers, pin_memory=pin_memory, **options
    )


class SortedRecords:
    """Shared fragment columns in the exact stable mass order of the original packed reader."""

    def __init__(self, store):
        self.store = store
        self.status = store.status
        self.atoms = store.atoms
        self.bond_arrays = store.bond_arrays
        self.cached_row = -1

    def sort_table(self, row):
        if row != self.cached_row:
            formulas, mass = self.store.formula_table(row)
            order = np.argsort(mass, kind="stable")
            rank = np.empty(len(order), np.int32)
            rank[order] = np.arange(len(order))
            self.rank = rank
            self.formulas, self.mass = formulas[order], mass[order]
            self.cached_row = row

    def formula_table(self, row):
        self.sort_table(row)
        return self.formulas, self.mass

    def fragments(self, row):
        self.sort_table(row)
        lo, hi, cuts, bonds, formula = self.store.fragments(row)
        return lo, hi, cuts, bonds, self.rank[formula]


class SharedJobs:
    """One instance-index allocation for forkserver workers that can claim any chunk."""

    def __init__(self, jobs):
        self.buckets = tuple(k for k, _ in jobs)
        sizes = [len(inst) for _, inst in jobs]
        self.offsets = np.r_[0, np.cumsum(sizes)]
        dtype = torch.from_numpy(jobs[0][1]).dtype
        self.indices = torch.empty(int(self.offsets[-1]), dtype=dtype).share_memory_()
        values = self.indices.numpy()
        for (_, inst), start, end in zip(jobs, self.offsets[:-1], self.offsets[1:], strict=True):
            values[start:end] = inst

    def __len__(self):
        return len(self.buckets)

    def __getitem__(self, job):
        start, end = self.offsets[job : job + 2]
        return self.buckets[job], self.indices[start:end].numpy()


def assigned_jobs(jobs, cursor, worker, workers):
    if cursor is None:
        yield from jobs[worker::workers]
        return
    while True:
        with cursor.get_lock():
            index = cursor.value
            if index == len(jobs):
                return
            cursor.value += 1
        yield jobs[index]


def wire_graphs(functions, device, *, shapes=fdata.SHAPES):
    """Capture each used bucket lazily. Replays can share the same pool on one stream."""
    pool = torch.cuda.graph_pool_handle()
    return {
        k: GraphedForward(
            model, fn, StaticBatch(fdata.wire_of(shapes[k]), device), torch.bfloat16, pool=lambda: pool
        )
        for k, (model, fn) in functions.items()
    }


def raw_package_path(root, shape, cond_dim, device):
    from casmi.f0_runtime import package_path

    binding = package_path(root, shape, cond_dim, device=device)
    if shape.atoms in EXACT_READ_ATOMS:
        key = hashlib.sha256(inspect.getsource(build_exact_package).encode()).hexdigest()[:16]
        return binding.with_name(f"{binding.stem}-raw-direct-{key}.ptd")
    source = inspect.getsource(raw_forward) + inspect.getsource(build_raw_package)
    key = hashlib.sha256(source.encode()).hexdigest()[:16]
    return binding.with_name(f"{binding.stem}-raw-{key}.ptd")


def raw_forward(model):
    # Keep the acquisition and noise modules inside the same traced call as spectrum_ll.
    def forward(batch):
        return model(batch)

    return forward


def raw_on_wire(fn, wire):
    return fn(fdata.on_device(wire))


def load_wire_archive(path, namespace, external_data):
    """Restore bundled Triton kernels locally, without starting a compiler pool."""
    from torch._inductor import config

    with config.patch(compile_threads=1), path.open("rb") as package:
        return torch.compiler.load_compiled_function(
            package, f_globals=namespace, external_data=external_data
        )


@torch.no_grad()
def build_raw_package(path, model, shape, device):
    """Build the raw spectrum forward for one static shape. The verifier publishes it."""
    wire = fdata.wire_of(shape)
    example = fdata.on_device(wire.views(torch.zeros(wire.nbytes, dtype=torch.uint8, device=device)))
    with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        compiled = torch.compile(raw_forward(model), dynamic=False, fullgraph=True).aot_compile(
            ((example,), {})
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    compiled.save_compiled_function(str(path), external_data={"model": model})


@torch.no_grad()
def build_exact_package(path, model, shape, device):
    """Preserve the original callable and parameter flags for the smaller buckets."""
    from casmi.one.ftrain import read_fn

    wire = fdata.wire_of(shape)
    batch = fdata.on_device(wire.views(torch.zeros(wire.nbytes, dtype=torch.uint8, device=device)))
    model.requires_grad_(True)
    with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        compiled = torch.compile(read_fn, dynamic=False, fullgraph=True).aot_compile(((model, batch), {}))
    path.parent.mkdir(parents=True, exist_ok=True)
    compiled.save_compiled_function(str(path), external_data={"model": model})


def guarded_raw(compiled, make_fallback, packaged, bucket, args=()):
    checked = False

    def forward(batch):
        nonlocal checked, compiled, args
        if not checked:
            checked = True
            if not compiled.guard_check(*args, batch):
                print(f"bucket {bucket}: executable guards changed, using torch.compile", flush=True)
                packaged.pop(bucket)
                compiled = make_fallback()
                args = ()
        return compiled(*args, batch)

    return forward


def shared_model(model, *, requires_grad):
    """Separate model bindings backed by the same parameter and buffer storage."""
    shared = {id(p): torch.nn.Parameter(p.detach(), requires_grad=requires_grad) for p in model.parameters()}
    shared.update({id(b): b for b in model.buffers()})
    return deepcopy(model, shared)


def raw_functions(model, buckets, device, package_root=None):
    """Fall back to the original static Dynamo forward for buckets with no verified executable."""
    from casmi.one import ftrain

    functions, packaged = {}, {}
    package_model = None
    compiled_fallback = None

    def fallback():
        nonlocal compiled_fallback
        if compiled_fallback is None:
            compiled_fallback = partial(compile_fn(ftrain.read_fn, variants=2 * len(buckets)), model)  # any bucket
        return compiled_fallback

    for k in sorted(buckets):
        fn = None
        shape = fdata.SHAPES[k]
        path = (
            None
            if package_root is None
            else raw_package_path(package_root, shape, model.f.config.d_cond, device)
        )
        if path is not None and path.is_file():
            if shape.atoms in EXACT_READ_ATOMS:
                bound, namespace, args = model, vars(ftrain), (model,)
            else:
                if package_model is None:
                    package_model = shared_model(model, requires_grad=False)
                bound, namespace, args = package_model, globals(), ()
            try:
                compiled = load_wire_archive(path, namespace, {"model": bound})
            except (OSError, RuntimeError, ValueError, pickle.UnpicklingError, EOFError) as error:
                print(f"bucket {k}: cannot load {path.name}, using torch.compile ({error})", flush=True)
            else:
                packaged[k] = path.name
                fn = guarded_raw(compiled, fallback, packaged, k, args)
        functions[k] = model, partial(raw_on_wire, fn if fn is not None else fallback())
    return functions, packaged


def lookup_functions(model, buckets, paths, slot, cond, noise, *, aot=False, lookup_padding=0):
    """Read a wire batch using cached acquisition and noise values indexed by instance slot."""
    from casmi import f0_runtime

    functions = {}
    legacy = buckets - paths.keys()
    if paths and not aot:
        package_model = model
        if legacy:
            package_model = shared_model(model, requires_grad=False)
        package_model.f.acquisition = f0_runtime.Precomputed()
        package_model.f.noise = f0_runtime.Precomputed()
        package_slot, package_cond, package_noise = slot, cond, noise
        if lookup_padding:
            package_slot = torch.cat((slot, slot.new_zeros(lookup_padding)))
        tail = max(lookup_padding, 2 - len(cond))
        if tail:
            package_cond = torch.cat((cond, cond.new_zeros((tail, cond.shape[1]))))
            package_noise = torch.cat((noise, noise.new_zeros((tail, noise.shape[1]))))
        # Match the serialized guard's metadata on detached, no-grad inputs.
        package_cond = package_cond.detach().requires_grad_()
        package_noise = package_noise.detach().requires_grad_()
        for k, path in paths.items():
            fn = f0_runtime.load_dynamo(path, package_model, package_slot, package_cond, package_noise)
            functions[k] = package_model, fn
    elif paths:
        if (
            cond.shape[1] != model.f.config.d_cond
            or cond.dtype != torch.float32
            or noise.dtype != torch.float32
        ):
            raise ValueError("cached acquisition or noise tensors disagree with the f0 executable signature")

        def acquisition(wire):
            ids = slot[wire["slot"]]
            return cond[ids], noise[ids]

        for k, path in paths.items():
            functions[k] = model, f0_runtime.load_package(path, model, acquisition, cond.device)

    if legacy:
        model.f.acquisition, model.f.noise = Values(cond), Values(noise)

        def forward(batch):
            ids = slot[batch["slot"]]
            batch["lib"], batch["peak_feat"] = ids, ids
            return model(batch)

        for k in legacy:
            functions[k] = model, partial(raw_on_wire, compile_fn(forward, variants=2))  # this bucket's region
    return functions


class Values(torch.nn.Module):
    """A cached model input, looked up by acquisition ID."""

    def __init__(self, values):
        super().__init__()
        self.register_buffer("values", values, persistent=False)

    def forward(self, ids, *unused):
        return self.values[ids]
