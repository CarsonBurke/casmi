"""One ex-ante decision rule on restored physical measurements and admitted proposals."""

from __future__ import annotations

import numpy as np

from casmi.inverse import conditional_innovation_price, conditional_native
from scripts.discovery.observed_bundle import require


def checked(rule):
    require(type(rule) is dict and set(rule) == {"model", "settings"}, "incomplete price policy")
    model, settings = rule["model"], rule["settings"]
    if model == "native":
        conditional_native.checked(settings)
    elif model == "innovation":
        require(
            isinstance(settings, list)
            and len(settings) == 3
            and all(
                type(x) in (int, float) and np.isfinite(x) and 0 <= x <= cap
                for x, cap in zip(settings, (1, 1, 21), strict=True)
            ),
            "invalid physical calibration",
        )
    else:
        raise ValueError("unregistered measurement correction")
    return rule


def price(groups, native, base, absolute, rule):
    """Keep the FP64 prior, including post-admission shifts, and apply the native scale once."""
    settings = checked(rule)["settings"]
    require(
        groups.ndim == 2
        and groups.shape == native.shape == base.shape == absolute.shape
        and groups.dtype.kind == "i"
        and np.all(groups >= -1)
        and native.dtype == absolute.dtype == np.float32
        and base.dtype == np.float64
        and all(np.isfinite(x).all() and not x[groups < 0].any() for x in (native, base, absolute)),
        "expected aligned and restored physical offers",
    )
    if rule["model"] == "native":
        return conditional_native.price(groups, native, base, absolute, settings)
    weighted = native.astype(np.float64) * conditional_native.NATIVE
    return conditional_innovation_price.price(groups, weighted, base, absolute, settings)
