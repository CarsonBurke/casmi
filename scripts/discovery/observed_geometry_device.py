"""One shared physical pack for scans, directed neutral moments and complete native topology."""

from __future__ import annotations

from dataclasses import dataclass
from types import MethodType

import numpy as np
import torch

from casmi.inverse import (
    cleavage_pack,
    cleavage_two_pack,
    internal_loss,
    path_fast,
    trajectory_site_pack,
    yield_reader,
)
from scripts.discovery import (
    cleavage_fit,
    observed_path_runtime,
    observed_physical_runtime,
    path_ladder_table,
    path_ladder_virtual,
    path_reader_fit,
)
from scripts.discovery.observed_bundle import require


def _tensor(x, device="cuda"):
    # Read-only mapped evaluation tables never participate in writes or host copies.
    import warnings

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The given NumPy array is not writable")
        return torch.as_tensor(x, device=device)


@dataclass(frozen=True, slots=True, eq=False)
class Batch:
    physical: tuple
    neighbors: torch.Tensor
    scan: torch.Tensor
    marks: torch.Tensor
    exposure: torch.Tensor
    multiplicity: torch.Tensor
    graph: object

    def arguments(self, mode):
        shared = (*self.physical, self.neighbors)
        if mode == "geodesic":
            return (*shared, self.graph)
        if mode == "scan":
            return (*shared, self.scan)
        full = (*shared, self.scan, self.marks, self.exposure, self.multiplicity)
        if mode == "factor":
            return full
        if mode == "combined":
            return (*full, self.graph)
        raise ValueError("unexpected physical interface")


def portable(reader):
    result = observed_physical_runtime._portable(reader)
    # Keep the same reductions as deterministic inference, using torch.index_select
    # at both endpoints rather than compiling any native BF16 gather on Turing.
    result.primary = MethodType(path_fast.Reader.primary, result)
    result.secondary_events = MethodType(path_fast.Reader.secondary_events, result)
    return result


class Pack:
    """All tensors reside on the device once, using the exact 128-profile issue schedule."""

    def __init__(self, virtual, paired, scan, transitions, graph):
        self.virtual = virtual
        first = self.first = cleavage_pack.Store(virtual, virtual.sites, "cuda")
        second = self.second = cleavage_two_pack.Store(first, virtual, paired, virtual.sites)
        self.sites = _tensor(virtual.sites)
        self.peaks = _tensor(virtual.values)
        require(
            path_reader_fit.BATCH == 128
            and scan.dtype == np.uint16
            and scan.shape == (len(virtual.source.values), 96, 48),
            "wrong scan geometry",
        )
        self.neighbors = yield_reader.cache(self.peaks)
        self.exposure = internal_loss.cache(self.peaks)
        self.scan = _tensor(scan.view("<i2")).view(torch.bfloat16).index_select(0, _tensor(virtual.owner))
        self.primary = path_ladder_virtual.Primary(first, _tensor(transitions.count))
        self.ladder = path_ladder_table.Ladder(
            first, _tensor(transitions.alias), _tensor(transitions.moments)
        )
        cost, sentinel, self.cap = path_reader_fit.budget(first.cost, second.cost, 1)
        rows, mask, cap = cleavage_fit.schedule(cost, 1, path_reader_fit.BATCH)
        require(cap == sentinel, "different physical schedule")
        self.rows, self.active = _tensor(rows[0]), _tensor(mask[0])
        self.inverse = self.rows[self.active].argsort()
        self.context = trajectory_site_pack.Store(
            _tensor(graph.index),
            _tensor(graph.words.view(np.int64).reshape(-1)),
            _tensor(graph.span.view(np.int16)),
            max(1, graph.degree),
            first.raw_off,
            second.raw,
            first.index,
            rows,
        )

    def batch(self, ids, native):
        c, h, r, e = self.cap
        primary = self.first.batch(ids, c, h)
        secondary = self.second.batch(ids, c, r, e)
        drawings = self.first.index[ids]
        base = observed_path_runtime.arguments(
            primary, secondary, self.peaks[ids], self.sites, drawings, self.first.width, native
        )
        graph = self.context.batch(drawings, c, r, secondary)
        args = Batch(
            base,
            self.neighbors[ids],
            self.scan[ids],
            self.ladder(ids, primary),
            self.exposure[ids],
            self.primary(ids, primary),
            graph,
        )
        return args, primary.overflow | secondary.overflow | graph.error

    @torch.no_grad()
    def evaluate(self, call, *, native_bf16=None):
        """Each callback receives one materialized batch. Restore all outputs before pricing."""
        native = torch.cuda.get_device_capability()[0] >= 8 if native_bf16 is None else native_bf16
        bad = torch.zeros((), dtype=torch.bool, device="cuda")
        values = []
        for ids in self.rows:
            args, overflow = self.batch(ids, native)
            bad.logical_or_(overflow)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=native):
                values.append(call(args))
        require(not bad.item(), "activation, assignment or graph scatter overflow")
        complete = torch.stack(values, -3)
        rows = complete[..., self.active, :].index_select(-2, self.inverse)
        restored = self.virtual.restore(rows).cpu().numpy()
        require(
            restored.dtype == np.float32
            and np.isfinite(restored).all()
            and not restored[..., self.virtual.source.index == 0].any(),
            "invalid restored energy",
        )
        return restored

    def read(self, network, mode, *, native_bf16=None):
        native = torch.cuda.get_device_capability()[0] >= 8 if native_bf16 is None else native_bf16
        require(not network.training, "unexpected training call")
        model = network if native else portable(network)
        return self.evaluate(lambda batch: model(*batch.arguments(mode)), native_bf16=native)
