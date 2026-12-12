"""One physical pass. Keep absolute responses separate until every offer is restored."""

from __future__ import annotations

from dataclasses import dataclass
from types import MethodType

import numpy as np
import torch

from casmi.inverse import (
    cleavage_pack,
    cleavage_two_pack,
    cross_formula,
    path_fast,
    path_marginal,
    selection_density,
    yield_reader,
)
from scripts.discovery import cleavage_fit, observed_cross, observed_path_runtime, path_reader_fit
from scripts.discovery.observed_bundle import require

MODES = ("nominal", "integrated", "hierarchy")
DENSITIES = ("none", "fixed", "early")


@dataclass(frozen=True, slots=True)
class Contract:
    arm: str
    mode: str
    density: str

    def __post_init__(self):
        require(self.arm in ("repeat", *cross_formula.ARMS), "unknown physical reader")
        require(self.mode in MODES, "unknown emission rule")
        require(self.density in DENSITIES, "unknown prior placement")


def shift(values, groups, density):
    """One FP64 update, either on unpruned formula routes or on restored slots."""
    if density is None:
        return values
    require(
        values.shape == groups.shape and values.dtype.kind == "f" and np.isfinite(values).all(),
        "wrong price dimensions",
    )
    return values + selection_density.project(density, groups)


def prices(groups, base, absolute, mode):
    """Consume two FP32 absolute channels. Preserve the original FP64 price baseline."""
    require(
        mode in MODES
        and groups.ndim == 2
        and groups.shape == base.shape
        and groups.dtype.kind == "i"
        and (groups >= -1).all()
        and base.dtype == np.float64
        and absolute.shape == (2, *groups.shape)
        and absolute.dtype == np.float32
        and np.isfinite(base).all()
        and np.isfinite(absolute).all()
        and not base[groups < 0].any()
        and not absolute[:, groups < 0].any(),
        "changed response representation",
    )
    if mode == "hierarchy":
        return observed_cross.hierarchy(groups, base, *absolute)
    return base + absolute[MODES.index(mode)]


def network(state, arm):
    require(arm in ("repeat", *cross_formula.ARMS), "unknown state")
    net = yield_reader.Reader("repeat") if arm == "repeat" else cross_formula.Reader(arm)
    net.load_state_dict(state, strict=True)
    return net.eval()


def emission(reader, packed, neighbors):
    """Only this adapter depends on the particular reader's sufficient statistics."""
    if isinstance(reader, cross_formula.Reader):
        nominal, difference = reader.response(*packed, neighbors).unbind(0)
    else:
        mass, integral = reader.rates(*packed)
        weight = reader.reliability(packed[1], neighbors)
        nominal, difference = path_marginal.activity(mass, integral, weight, packed[0][3]).unbind(0)
    return torch.stack((nominal, nominal + difference))


@torch.no_grad()
def read(exposure, reader, *, native_bf16=None):
    """The two output channels carry one physical model on each virtual carrier."""
    from scripts.discovery.observed_physical_runtime import _portable

    virtual, two = exposure
    require(path_reader_fit.BATCH == 128 and not reader.training, "unexpected exposure geometry")
    if not len(virtual.index):
        return np.zeros((2, *virtual.source.index.shape), np.float32)
    native = torch.cuda.get_device_capability()[0] >= 8 if native_bf16 is None else native_bf16
    first = cleavage_pack.Store(virtual, virtual.sites, "cuda")
    extra = cleavage_two_pack.Store(first, virtual, two, virtual.sites)
    sites = torch.as_tensor(virtual.sites, device="cuda")
    peaks = torch.as_tensor(virtual.values, device="cuda")
    neighbors = yield_reader.cache(peaks)
    if not native:
        reader = _portable(reader)
        # The original endpoint-pair kernel emits native BF16 instructions.
        # Use its two-index tensor equivalent on Turing.
        reader.secondary_events = MethodType(path_fast.Reader.secondary_events, reader)
    cost, sentinel, (c, h, r, e) = path_reader_fit.budget(first.cost, extra.cost, 1)
    rows, valid, cap = cleavage_fit.schedule(cost, 1, path_reader_fit.BATCH)
    require(cap == sentinel, "mismatched event schedule")
    order = torch.as_tensor(rows[0], device="cuda")
    good = torch.as_tensor(valid[0], device="cuda")
    bad = torch.zeros((), dtype=torch.bool, device="cuda")
    result = []
    for ids in order:
        primary = first.batch(ids, c, h)
        secondary = extra.batch(ids, c, r, e)
        bad.logical_or_(primary.overflow | secondary.overflow)
        args = observed_path_runtime.arguments(
            primary, secondary, peaks[ids], sites, first.index[ids], first.width, native
        )
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=native):
            result.append(emission(reader, args, neighbors[ids]))
    live = torch.stack(result, 1)[:, good][:, order[good].argsort()]
    restored = virtual.restore(live).cpu().numpy()
    require(
        not bad.item()
        and restored.dtype == np.float32
        and np.isfinite(restored).all()
        and not restored[:, virtual.source.index == 0].any(),
        "invalid restored path response",
    )
    return restored
