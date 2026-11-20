"""Fixed-capacity lookup archives for the frozen step-4737 spectrum reader."""

import hashlib
import inspect
import pickle
from functools import cache, partial

import torch

from casmi.f0_runtime import package_path
from casmi.one import fdata
from casmi.one.fread_runtime import Values, guarded_raw, raw_on_wire

MAX_VIEWS = 4_684_030
MAX_ACQUISITIONS = 16_384
THREADS = 2


def lookup(model, slot):
    def forward(batch):
        ids = slot[batch["slot"]]
        batch["lib"], batch["peak_feat"] = ids, ids
        return model(batch)

    return forward


def bind(model, slot, cond, noise):
    if len(slot) > MAX_VIEWS + 1 or len(cond) > MAX_ACQUISITIONS:
        raise ValueError("request or acquisition table exceeds the frozen lookup archive capacity")
    if not len(slot) or not len(cond) or len(cond) != len(noise):
        raise ValueError("invalid frozen lookup tables")

    def pad(table, length):
        if len(table) == length:
            return table
        return torch.cat((table, table.new_zeros((length - len(table), *table.shape[1:]))))

    slot = pad(slot, MAX_VIEWS + 1)
    model.f.acquisition = Values(pad(cond.detach(), MAX_ACQUISITIONS))
    model.f.noise = Values(pad(noise.detach(), MAX_ACQUISITIONS))
    return slot


def archive_path(root, shape, dim, device):
    base = package_path(root, shape, dim, device=device)
    metadata = (MAX_VIEWS, MAX_ACQUISITIONS, THREADS, inspect.getsource(lookup),
                inspect.getsource(bind), inspect.getsource(build), inspect.getsource(Values))
    key = hashlib.sha256(repr(metadata).encode()).hexdigest()[:16]
    return base.with_name(f"{base.stem}-fixed-lookup-{key}.ptd")


def build(path, model, slot, shape):
    """Compile one bucket with the ordinary lookup modules and their padded tensor shapes."""
    wire = fdata.wire_of(shape)
    buf = torch.zeros(wire.nbytes, dtype=torch.uint8, device=slot.device)
    example = fdata.on_device(wire.views(buf))
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        candidate = torch.compile(lookup(model, slot), dynamic=False, fullgraph=True).aot_compile(
            ((example,), {})
        )
    candidate.save_compiled_function(str(path), external_data={"model": model, "slot": slot})


def functions(model, buckets, root, slot, cond, noise, *, required=True):
    torch.set_num_threads(THREADS)
    dim = model.f.config.d_cond
    slot = bind(model, slot, cond, noise)
    bound, paths = {}, {}

    @cache
    def fallback():
        return torch.compile(lookup(model, slot), dynamic=False)

    for k in sorted(buckets):
        path = archive_path(root, fdata.SHAPES[k], dim, slot.device)
        try:
            with path.open("rb") as data:
                compiled = torch.compiler.load_compiled_function(
                    data, f_globals=globals(), external_data={"model": model, "slot": slot}
                )
        except (OSError, RuntimeError, ValueError, pickle.UnpicklingError, EOFError) as error:
            if required:
                raise
            print(f"bucket {k}: cannot load {path.name}, using torch.compile ({error})", flush=True)
            compiled = fallback()
        else:
            paths[k] = path.name
            if not required:
                compiled = guarded_raw(compiled, fallback, paths, k)
        bound[k] = model, partial(raw_on_wire, compiled)
    return bound, paths
