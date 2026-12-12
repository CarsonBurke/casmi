"""Portable one-model scorer for simultaneous first and second boundary paths."""

from types import SimpleNamespace

import numpy as np
import torch

from casmi.inverse import cleavage_pack, cleavage_two_features, cleavage_two_pack, path_reader
from scripts.discovery import cleavage_fit, observed_two_portable, path_reader_fit
from scripts.discovery.observed_bundle import require


def physical(root, pins, sid, values):
    return observed_two_portable.build(root / "graph", sid, pins["graph"], values)


def reader(state, arm):
    require(arm == "independent", "unexpected path reader")
    net = path_reader.Reader(arm)
    net.load_state_dict(state, strict=True)
    return net.eval().cuda()


def arguments(primary, second, peaks, sites, index, width, use_bf16):
    """Both packers use the same owner, drawing and first-boundary axes."""
    from scripts.discovery.observed_physical_runtime import features, neighborhood

    one_sides, one_marks = features(primary, peaks, width, use_bf16)
    one = (primary, one_sides, one_marks, peaks[:, 0, 9], width, peaks.size(1))
    bonds = SimpleNamespace(cut=second.ring, candidate=second.ring_candidate, cut_live=second.ring_live)
    environment = neighborhood(sites, index, primary, use_bf16)
    ring = neighborhood(sites, index, bonds, use_bf16)
    if use_bf16:
        roots = cleavage_two_features.roots(second)
        sides = cleavage_two_features.sides(primary, second)
        marks = cleavage_two_features.marks(second, peaks, width)
    else:
        roots = cleavage_two_features.roots_reference(second).bfloat16()
        sides = cleavage_two_features.sides_reference(primary, second).bfloat16()
        marks = cleavage_two_features.marks_reference(second, peaks, width).bfloat16()
    return one, peaks, environment, path_reader.Second(second, roots, ring, sides, marks)


@torch.no_grad()
def read(exposure, network, *, native_bf16=None):
    from scripts.discovery.observed_physical_runtime import _portable

    virtual, two = exposure
    if not len(virtual.index):
        return np.zeros_like(virtual.source.index, dtype=np.float32)
    use_bf16 = torch.cuda.get_device_capability()[0] >= 8 if native_bf16 is None else native_bf16
    first = cleavage_pack.Store(virtual, virtual.sites, "cuda")
    extra = cleavage_two_pack.Store(first, virtual, two, virtual.sites)
    sites = torch.as_tensor(virtual.sites, device="cuda")
    peaks = torch.as_tensor(virtual.values, device="cuda")
    if not use_bf16:
        network = _portable(network)
    cost, sentinel, (c, h, r, e) = path_reader_fit.budget(first.cost, extra.cost, 1)
    rows, valid, cap = cleavage_fit.schedule(cost, 1, path_reader_fit.BATCH)
    require(cap == sentinel, "mismatched event schedule")
    order = torch.as_tensor(rows[0], device="cuda")
    good = torch.as_tensor(valid[0], device="cuda")
    bad = torch.zeros((), dtype=torch.bool, device="cuda")
    out = []
    for ids in order:
        primary = first.batch(ids, c, h)
        secondary = extra.batch(ids, c, r, e)
        bad.logical_or_(primary.overflow | secondary.overflow)
        args = arguments(primary, secondary, peaks[ids], sites, first.index[ids], first.width, use_bf16)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            out.append(network(*args))
    z = torch.stack(out)[good][order[good].argsort()].cpu().numpy()
    require(
        not bad.item() and np.isfinite(z).all() and not z[virtual.index == 0].any(),
        "invalid path response",
    )
    return virtual.restore(z)
