"""Frozen ResponseReader interventions. Forward passes receive only one scan per batch row."""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import torch
from torch.nn.functional import linear

from casmi.eval.replay import require

# Ordered as in fit_response. Last two physical inputs are ll_obs, ll_fwd.
GROUPS = {
    "paths": tuple(range(78)),
    "links": tuple(range(60, 78)),
    "edit": tuple(range(94, 126)),
    "physics": tuple(range(78, 94)),
    "globals": (92, 93),
    "intensity": (82, 83, 87),
}
GROUPS["nonphysical"] = GROUPS["paths"] + GROUPS["edit"]


def odd_weights(layer, indices):
    """Map (x−y)/2 to the part of a branch's preactivation that changes under reversal."""
    n = (layer.in_features - 8) // 2
    ids = list(indices)
    return layer.weight[:, ids] + 2 * layer.weight[:, [n + j for j in ids]]


def _shared_residual(_module, _args, output):
    """Both orientations receive their mean update within the same observation."""
    z = output.unflatten(0, (-1, 2))
    return z.mean(1, keepdim=True).expand_as(z).flatten(0, 1)


def ablate(reader, channels, fraction=1.0):
    """Attenuate a selected input direction while preserving both candidate means."""
    model = deepcopy(reader)
    first = model.embed[0]
    n = (first.in_features - 8) // 2
    ids = [n + j for j in channels]
    with torch.no_grad():
        first.weight[:, ids] -= (fraction / 2) * odd_weights(first, channels)
    return model


def interventions(reader):
    models = {k: ablate(reader, v) for k, v in GROUPS.items()}
    models["half_nonphysical"] = ablate(reader, GROUPS["nonphysical"], 0.5)
    for name, module in (("attention", "project"), ("ffn", "update")):
        model = deepcopy(reader)
        for block in model.exchange:
            getattr(block, module).register_forward_hook(_shared_residual)
        models[name] = model
    return models


def trace(reader, x, q, valid):
    """Extract pooled hidden difference before the last learned linear functional."""
    saved = []

    def tap(_module, args, out):
        saved.append((args[0], out))

    read = reader.read[-1]
    hook = read.register_forward_hook(tap)
    try:
        result = reader(x, q, valid)
    finally:
        hook.remove()
    hidden, totals = saved[0]
    h = hidden.unflatten(0, (-1, 2))
    gate = totals[:, :, 3].unflatten(0, (-1, 2)).mean(1).sigmoid()
    mask = valid.float() / valid.sum(1, keepdim=True).clamp_min(1).sqrt()
    z = (h[:, 0] - h[:, 1]) * mask[..., None]
    pooled = (z * gate[..., None]).sum(1)
    neutral = 0.5 * z.sum(1) @ read.weight[0]
    err = (pooled @ read.weight[0] - result.margin).abs().max().item()
    return result.margin, pooled, neutral, err


def energies(reader, x, valid):
    """Squared directional activation magnitudes. Different channels may interfere."""
    dx = (x[:, :, 0] - x[:, :, 1])[valid] * 0.5
    first = reader.embed[0]
    groups = {**GROUPS, "total": tuple(range(dx.shape[-1]))}
    return {
        k: float(linear(dx[:, list(cols)], odd_weights(first, cols)).square().sum())
        for k, cols in groups.items()
    }


def project(train, weight):
    """Build fixed heads using only unlabelled paired fit activations.

    If v are columns of generalized eigenvectors with v.T T v = I,
    T^(-1) C w = v diag(lambda) v.T T w. The two continuous heads
    below partition the original linear score exactly.
    """
    x = np.asarray(train, dtype=np.float64)
    w = np.asarray(weight, dtype=np.float64)
    require(x.shape == (len(x), 2, len(w)) and len(x), "expected paired fit responses")
    common = (x[:, 0] + x[:, 1]) / 2
    response = (x[:, 0] - x[:, 1]) / 2
    c = common.T @ common / len(x)
    r = response.T @ response / len(x)
    ridge = 1e-5 * np.trace(c + r) / len(w)
    require(ridge > 0, "no fit variation")
    t = c + r + ridge * np.eye(len(w))
    val, e = np.linalg.eigh(t)
    whitener = e / np.sqrt(val)
    lam, basis = np.linalg.eigh(whitener.T @ c @ whitener)
    axes = whitener @ basis
    weights = axes.T @ t @ w
    remove = lam > 0.5
    hard = axes[:, remove] @ weights[remove]
    offset = axes @ (lam * weights)
    np.testing.assert_allclose(offset, np.linalg.solve(t, c @ w), atol=1e-9, rtol=1e-8)
    denom = max(float(weights @ weights), 1e-20)
    share = weights**2 / denom
    return (
        {"hard": w - hard, "smooth": w - offset, "offset_only": offset},
        dict(
            fit_pairs=len(train),
            dimensions=len(w),
            ridge=float(ridge),
            above_half=int(remove.sum()),
            fraction_above_half=float(share[remove].sum()),
            fraction_common=float(share @ lam),
            original_common_rms=float(np.sqrt(w @ c @ w)),
            original_response_rms=float(np.sqrt(w @ r @ w)),
            eigenvalues=lam.tolist(),
            contribution=share.tolist(),
        ),
    )
