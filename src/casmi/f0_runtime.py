"""Static ahead-of-time executables for the frozen forward scorer.

The executables take per-batch acquisition/noise values and checkpoint tensors as
inputs. One executable per wire shape serves all panels, with one copy of the
weights on the device. The caller owns lookup tables and CUDA graph capture.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import platform
import sys
from dataclasses import astuple
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch import nn

F0_STEP = 4737
F0_SHA256 = "ade3f2e6a8b3c2e3d7491496bea0b04353027cc58c554c66e313a7c55a7dfb35"
MODEL_MODULES = (
    "casmi.aligned.annotate",
    "casmi.aligned.writer",
    "casmi.batchbuf",
    "casmi.chem",
    "casmi.denovo.model",
    "casmi.denovo.tokens",
    "casmi.forward.data",
    "casmi.inverse.annotate",
    "casmi.molstore",
    "casmi.one.fdata",
    "casmi.one.forward",
    "casmi.one.ftrain",
    "casmi.one.graphs",
    "casmi.one.trunk",
    "casmi.spectra",
    "casmi.transformer",
)


def load_ema(run, device):
    """Load the frozen EMA directly, without bringing optimiser state into RAM."""
    from casmi.one.forward import ForwardConfig
    from casmi.one.ftrain import FModel
    from casmi.one.trunk import TrunkConfig

    saved = torch.load(run / "last.pt", mmap=True, map_location="cpu", weights_only=True)
    if saved["step"] != F0_STEP:
        raise ValueError(f"expected f0 step {F0_STEP}, got {saved['step']}")
    recipe = saved["recipe"]
    model = FModel(TrunkConfig(**recipe["model"]), ForwardConfig(**recipe["forward"]))
    names_by_id = {id(param): name for name, param in model.named_parameters()}
    names = [names_by_id[id(param)] for param in model.trained()]
    values = saved["model"] | dict(zip(names, saved["ema"]["avg"], strict=True))
    model.load_state_dict(values, assign=True)
    return model.requires_grad_(False).eval().to(device)


class Precomputed(nn.Module):
    def forward(self, value, *unused):
        return value


class Core(nn.Module):
    """Export the native cached-acquisition path with one fixed-size input per field."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, wire, cond, noise, state):
        from casmi.one import fdata

        batch = fdata.on_device(wire)
        batch["lib"], batch["peak_feat"] = cond, noise
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            return torch.func.functional_call(self.model, state, (batch,))


def core_state(model):
    excluded = ("f.acquisition.", "f.noise.")
    return {
        name: value.detach()
        for name, value in (*model.named_parameters(), *model.named_buffers())
        if not name.startswith(excluded)
    }


def input_fields(wire):
    return {k: v for k, v in wire.items() if k != "slot"}


def package_path(root, shape, cond_dim, *, device):
    """Bind the executable to the model implementation, layout, checkpoint and runtime ABI."""
    import triton

    wire = importlib.import_module("casmi.one.fdata").wire_of(shape)
    sources = [Path(__file__), *(Path(importlib.import_module(k).__file__) for k in MODEL_MODULES)]
    properties = torch.cuda.get_device_properties(device)
    metadata = (
        F0_SHA256,
        torch.__version__,
        torch.version.git_version,
        triton.__version__,
        sys.implementation.cache_tag,
        platform.machine(),
        (properties.name, properties.major, properties.minor),
        astuple(shape),
        [(k, dt.str, dims, offset) for k, (dt, dims, offset) in wire.lay.items()],
        cond_dim,
        torch.get_float32_matmul_precision(),
        [hashlib.sha256(path.read_bytes()).hexdigest() for path in sources],
    )
    key = hashlib.sha256(json.dumps(metadata).encode()).hexdigest()[:24]
    return root / f"a{shape.atoms}-{key}.pt2"


@torch.no_grad()
def build_package(path, model, shape, cond_dim, device):
    """Build one static bucket and publish only a complete package."""
    from torch._inductor import aoti_compile_and_package

    from casmi.one import fdata

    state = core_state(model)
    wire = fdata.wire_of(shape)
    buf = torch.zeros(wire.nbytes, dtype=torch.uint8, device=device)
    cond = torch.zeros((shape.spectra, cond_dim), device=device)
    noise = torch.zeros((shape.spectra, shape.peaks), device=device)
    original = model.f.acquisition, model.f.noise
    model.f.acquisition = Precomputed()
    model.f.noise = Precomputed()
    try:
        program = torch.export.export(Core(model), (input_fields(wire.views(buf)), cond, noise, state))
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".build-", dir=path.parent) as directory:
            temporary = Path(directory) / path.name
            aoti_compile_and_package(program, package_path=str(temporary))
            temporary.replace(path)
    finally:
        model.f.acquisition, model.f.noise = original


def load_package(path, model, acquisition, device):
    from torch._inductor import aoti_load_package

    index = device.index if device.index is not None else torch.cuda.current_device()
    package = aoti_load_package(path, run_single_threaded=True, device_index=index)
    state = core_state(model)

    def forward(wire):
        cond, noise = acquisition(wire)
        return package(input_fields(wire), cond, noise, state)

    return forward


def lookup_forward(model):
    """Keep table gathers in the legacy Dynamo graph and wire conversion outside it."""
    def forward(batch, slot, cond, noise):
        ids = slot[batch["slot"]]
        batch["lib"], batch["peak_feat"] = cond[ids], noise[ids]
        return model(batch)

    return forward


@torch.no_grad()
def build_dynamo(path, model, shape, slot, cond, noise, device):
    from casmi.one import fdata

    wire = fdata.wire_of(shape)
    buf = torch.zeros(wire.nbytes, dtype=torch.uint8, device=device)
    batch = fdata.on_device(wire.views(buf))
    model.f.acquisition = Precomputed()
    model.f.noise = Precomputed()
    for table in (slot, cond, noise):
        torch._dynamo.mark_dynamic(table, 0)
    args = (batch, slot, cond, noise)
    with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        compiled = torch.compile(lookup_forward(model), fullgraph=True).aot_compile((args, {}))
    path.parent.mkdir(parents=True, exist_ok=True)
    compiled.save_compiled_function(str(path), external_data={"model": model})


def load_dynamo(path, model, slot, cond, noise):
    from casmi.one import fdata

    with path.open("rb") as package:
        compiled = torch.compiler.load_compiled_function(package, f_globals=globals(), external_data={"model": model})

    def forward(wire):
        return compiled(fdata.on_device(wire), slot, cond, noise)

    return forward
