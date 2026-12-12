"""Authenticated composition probabilities on the physically issued raw inventories."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from casmi.inverse import observed_search_model as model
from scripts.discovery import observed_search as obs
from scripts.discovery import observed_search_chemistry as chemistry
from scripts.discovery import observed_search_data as issued
from scripts.discovery import observed_search_fit as fit
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

HEAD = "251fe2a6b07508ac676f324c3134fcd6b7c32e94bd17f7092bce3b8623b13d77"
PIN = "19c038b4f9caaf2689a381355bf1c1d00dc115b5ef38b37c9f6a07f4ea1c911f"
ARMS = model.ARMS


def adjustments(role, routes, *, scope="monomer"):
    """Branch-aligned log evidence increments. Apply once to fixed mass+count logits."""
    require(role in chemistry.PINS and scope in chemistry.ARMS, "unknown raw acquisition arm")
    root = fit.ROOT / "issue"
    doc = fit.read(root / "receipt.json", PIN)["model"]
    require(doc["fit"] == HEAD, "different composition fit")
    key = f"{role}-{scope}"
    desc = doc["scores"][key]
    blob = root / (key + ".npy")
    require(
        desc["input"] == issued.PINS[role]
        and desc["n"] == len(routes.unknown)
        and desc["rows"] == len(routes.group)
        and desc["groups"] == data.sha(routes.group)
        and not blob.is_symlink()
        and data.digest(blob) == desc["sha256"],
        "wrong observation scope or route order",
    )
    values = np.load(blob, allow_pickle=False)
    require(
        values.dtype == np.float32
        and values.shape == (len(routes.owner), len(ARMS))
        and np.isfinite(values).all(),
        "incorrect evidence",
    )
    values.flags.writeable = False
    return {name: values[:, j] for j, name in enumerate(ARMS)}


def adjustment(role, arm="joint"):
    panel = obs.load(role, chemistry.PINS[role])
    return adjustments(role, panel.routes)[arm]


def update(routes, increment):
    """Preserve the physical axes and keep unavailable outcomes in the denominator."""
    require(
        increment.shape == routes.owner.shape and np.isfinite(increment).all(),
        "misaligned composition likelihood",
    )
    n = len(routes.unknown)
    live = routes.active
    q = routes.owner[live]
    score = np.log(routes.probability[live]) + increment[live]
    maximum = np.full(n, -np.inf)
    np.maximum.at(maximum, q, score)
    value = np.exp(score - maximum[q])
    denominator = np.bincount(q, weights=value, minlength=n)
    probability = np.zeros_like(routes.probability)
    probability[live] = value / denominator[q]
    revised = replace(routes, probability=probability)
    revised.check(n)
    return revised


def load(role, arm="joint"):
    """Original structural population and signed position order, revised probabilities."""
    panel = obs.load(role, chemistry.PINS[role])
    inc = adjustments(role, panel.routes)[arm]
    return replace(panel, routes=update(panel.routes, inc))


def serve(panel, grid, arm="joint"):
    """Live production path from an observed_search.from_parquet projection. Requires CUDA."""
    import torch

    from scripts.discovery import observed_search_features as features

    batch = panel.batch
    r = panel.routes
    if not len(r.owner):
        return panel
    active = np.flatnonzero(panel.observed)
    require(np.array_equal(np.diff(batch.owner_offsets), panel.observed[active]), "wrong raw observations")
    local = np.searchsorted(active, r.owner)
    projected, _ = features.project(batch, grid, local, r.group)
    context = np.zeros((len(panel), features.WIDTH), np.float32)
    context[active] = projected.context
    matrix = issued.Matrix(
        features.Scores(projected.values, context), np.diff(r.offsets), r.group, r.visible, r.evidence
    )
    with torch.inference_mode():
        inc = fit.prices(matrix, grid, fit.coefficients(HEAD))[:, ARMS.index(arm)]
    return replace(panel, routes=update(r, inc))
