"""Additive, candidate-local mass consistency increments for the observed score."""

from __future__ import annotations

import torch

from casmi.inverse import observed_calibration as physical

CHANNELS = physical.CHANNELS + (
    "sqrt_unbounded_direct",
    "sqrt_unbounded_loss",
    "sqrt_direct",
    "sqrt_loss",
    "sqrt_closure",
    "loss_over_exposure",
    "closure_over_exposure",
    "direct_over_exposure",
    "both_sides",
)
CLEAN = (0, 1, 2)
DRIFT = (*CLEAN, 5, 6, 7, 8)
FREE = (*DRIFT, 9, 10, 17, 18)
BOUNDED = (*FREE, 11, 12, 14, 15, 19, 20, 22, 24, 25)
HEADS = dict(
    precision=CLEAN,
    chno=(*CLEAN, 3, 4),
    drift=DRIFT,
    unbounded=FREE,
    bounded=BOUNDED,
    closure=(*BOUNDED, 13, 16, 21, 23),
)
ARMS = (*HEADS, "reverse")


def matrix(values):
    """Scale log-likelihood and power fractions separately before the unit prior."""
    if values.ndim != 2 or values.shape[1] != physical.WIDTH:
        raise ValueError("other calibration measurements")
    product, loss, pair, np_, nl, nb = values[:, 11:].unbind(1)
    both = (product * loss).sqrt()
    return torch.cat(
        (
            values[:, :3] * 0.4,
            values[:, 3:9] * 0.8,
            values[:, 9:] * 6,
            values[:, 9:14].sqrt() * 3,
            torch.stack((loss * (1.0 - nl), pair * (1.0 - nb), product * (1.0 - np_), both), 1) * 4,
        ),
        1,
    )


def columns(arm):
    return HEADS["closure" if arm == "reverse" else arm]


def select(x, arm):
    if x.size(1) != len(CHANNELS):
        raise ValueError("invalid calibrated design")
    return x.index_select(1, torch.tensor(columns(arm), dtype=torch.int64, device=x.device))


def prices(response, coefficients):
    """Return one increment per measured root. No prior or product term is included."""
    if response.ndim != 3 or response.shape[1:] != (2, physical.WIDTH):
        raise ValueError("wrong correction axes")
    out = []
    positive = matrix(response[:, 0])
    for arm in ARMS:
        reverse = arm == "reverse"
        x = select(positive if not reverse else matrix(response[:, 1]), arm)
        coefficient = coefficients["closure" if reverse else arm]
        out.append(x.mv(coefficient.to(x)))
    return torch.stack(out, 1)
