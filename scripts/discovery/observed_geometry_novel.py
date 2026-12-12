"""Bridge native generated drawings to the exact same physical reader as catalogue offers.

Drawing codes are local to this call. Neither structure prices nor database identifiers
are inputs. The caller supplies arbitration only after this module restores all slots.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from scripts.discovery import observed_geometry as geometry
from scripts.discovery import observed_two_portable as physical
from scripts.discovery.observed_bundle import require


def _check(columns, index, values):
    n = len(columns["status"])
    require(
        index.ndim == 2
        and 0 < index.size < 2**31
        and index.dtype == np.int32
        and 0 <= index.min() <= index.max() <= n
        and values.shape == (len(index), 96, 16)
        and values.dtype == np.float32
        and not columns["status"].any(),
        "invalid generated drawing axis",
    )
    used = np.bincount(index.ravel(), minlength=n + 1)
    require((used[1:] > 0).all(), "unreferenced generated drawing")
    for name in ("atom", "bond"):
        off = columns[name + "_off"]
        require(
            off.shape == (n + 1,)
            and off.dtype == np.int64
            and off[0] == 0
            and (off[1:] >= off[:-1]).all()
            and off[-1] == len(columns[name]) < 2**31,
            "inconsistent native " + name + " addresses",
        )
    return n


def _pad(values):
    out = np.zeros((1 + len(values), *values.shape[1:]), values.dtype)
    out[1:] = values
    return out


def prepare(columns, index, values):
    """Unpadded native CSR and [N,K] 1-based local indices, zero only for vacant positions."""
    n = _check(columns, index, values)
    sid = np.arange(n + 1, dtype=np.int32)
    sid[0] = -1
    index = np.ascontiguousarray(index)
    layout = geometry.Geometry(n + 1)
    if n:
        # Match the sealed native signature (read-only C-contiguous views) without
        # changing caller-owned flags or recompiling mutable variants in production.
        columns = {key: np.ascontiguousarray(columns[key]).view() for key in ("status", *physical.codec.ARGS)}
        for x in columns.values():
            x.setflags(write=False)
        _, sites, first, second = physical._tile(slice(0, n), columns)
        layout.add(1, n + 1, geometry.topology(columns, first, second))
    else:
        sites = np.zeros((0, 48, 8), np.uint8)
        first = physical.bridge.graph.Inventory(
            np.zeros((0, 24), np.uint8),
            np.zeros(1, np.int32),
            np.zeros((0, 24), np.uint8),
            np.zeros((0, 2), np.uint64),
        )
        second = physical.k2.Inventory(
            np.zeros(1, np.int32),
            np.zeros((0, 24), np.uint8),
            np.zeros(0, np.uint8),
            np.zeros((0, 2), np.int32),
        )
    raw = physical.bridge.Inputs(
        sid,
        _pad(sites),
        values,
        _pad(first.whole),
        _pad(first.cut_off),
        first.cuts,
        first.mask,
        index,
        None,
        None,
        policy="generated",
    )
    pairs = physical.k2.Inventory(_pad(second.ring_off), second.ring, second.group, _pad(second.exposure))
    graph = layout.finish(raw.cut_off, pairs.ring_off)
    virtual = physical.modal.condition(raw)
    return virtual, physical.secondary.assign(virtual, pairs), graph


def infer(inputs, network, mode, scan, *, native_bf16=None, pool=None):
    """Return the physical log increment only. Reuse the same scan words for all generated menus."""
    from scripts.discovery.observed_geometry_device import Pack

    v, second, graph = inputs
    if not v.source.index.any():
        return np.zeros_like(v.source.index, dtype=np.float32)
    # A CUDA word reinterpretation of NumPy's zero-strided empty allocations is invalid.
    if not len(v.hits):
        v = replace(v, hits=np.empty((1, 8), np.uint8)[:0])
    directed = geometry.transitions(v, pool=pool)
    pack = Pack(v, second, scan, directed, graph)
    return pack.read(network, mode, native_bf16=native_bf16)
