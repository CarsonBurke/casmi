"""Production product-ion likelihood for the physical catalogue ranking.

Call adjustment(table.search, grid, weights(path)). Apply the returned increment
once to every route's physical score, before top-k selection.
"""

from __future__ import annotations

import hashlib
import io
from pathlib import Path

import numpy as np
import torch

from casmi import chem
from casmi.inverse import observed_search as search
from casmi.inverse import observed_search_lattice as lattice
from casmi.inverse import observed_search_model as model

SHA256 = "d29373cc4eed68bb8168355e6795d97c0c677d9a84e1b8934fb55ebfa441c8b8"


def weights(path):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("other composition likelihood")
    return np.load(io.BytesIO(raw), allow_pickle=False)


def prepare(panel, grid):
    """All measured peaks. The product head reads only the first four context fields."""
    routes = panel.routes
    context = np.zeros((len(panel.ids), 10), np.float32)
    if not len(routes.owner):
        return context, np.empty((0, lattice.WIDTH), np.float32)
    active = np.flatnonzero(panel.observed)
    batch = panel.batch
    if not np.array_equal(np.diff(batch.owner_offsets), panel.observed[active]):
        raise ValueError("misaligned charged peaks")
    owner = np.searchsorted(active, routes.owner)
    if not np.array_equal(active[owner], routes.owner):
        raise ValueError("formula without a supported observation")
    q, ad, _ = search.measurements(batch)
    positive = np.array([chem.parse_adduct(k).charge > 0 for k in batch._vocab])
    count = np.bincount(q, minlength=len(active))
    context[active, 0] = panel.observed[active]
    context[active, 1] = count
    context[active, 2] = np.diff(batch.peak_off[batch.owner_offsets])
    context[active, 3] = np.bincount(q, weights=positive[ad], minlength=len(active)) / count
    response, _ = lattice.project(batch, grid, owner, routes.group)
    return context, response.astype(np.float32)


@torch.inference_mode()
def apply(routes, grid, context, response, coefficients, *, device="cuda"):
    if (
        context.shape != (len(routes.unknown), 10)
        or response.shape != (len(routes.group), lattice.WIDTH)
        or coefficients.shape != (len(model.PHYSICS),)
    ):
        raise ValueError("mismatched product evidence axes")
    if not len(routes.owner):
        return np.empty(0, np.float32)
    values = torch.empty((len(routes.owner), len(model.COLUMNS)), device=device)
    w = torch.as_tensor(coefficients, device=device, dtype=torch.float32)
    for start in range(0, len(values), 262144):
        sub = slice(start, start + 262144)
        values[sub] = model.build(
            torch.as_tensor(grid.formula[routes.group[sub]], device=device, dtype=torch.float32),
            torch.as_tensor(routes.visible[sub], device=device, dtype=torch.float32),
            torch.as_tensor(context[routes.owner[sub]], device=device, dtype=torch.float32),
            torch.as_tensor(response[sub], device=device, dtype=torch.float32),
        )
    out = model.arm_view(values, "products").mv(w).cpu().numpy()
    if not np.isfinite(out).all():
        raise ValueError("nonfinite product evidence")
    return out


def adjustment(panel, grid, coefficients, *, device="cuda"):
    return apply(panel.routes, grid, *prepare(panel, grid), coefficients, device=device)
