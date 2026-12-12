"""Direct training-state witness on signed visible placements, including the scalar normalizers."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from casmi import usage
from casmi.inverse import conditional_innovation_price
from scripts.discovery import (
    conditional_innovation_fit,
    event_fit,
    event_issue,
    observed_product_inputs,
    observed_product_mount,
    observed_reprice_visible,
    refit_model,
)
from scripts.discovery import observed_product_physical as original
from scripts.discovery.observed_bundle import require, verified
from scripts.discovery.refit_model_data import digest

ROOT = Path("data/tmp/discovery_observed_scalar_20261212")
FIT = "cb9f84e3708cc219166b1ba6387a7250511814202dea540fab22794f2322687a"
ARM = "scalar"
PARAMETERS = [0.5563292503356934, 0.38753631711006165, 0.0]


def state():
    doc = event_fit.verify(conditional_innovation_fit, FIT)
    raw = verified(Path(doc["parent"]["artifact"]), doc["weights"])
    weights = torch.load(io.BytesIO(raw), weights_only=True, map_location="cpu")
    settings = doc["reports"][ARM]["calibration"]
    require(
        tuple(weights) == conditional_innovation_fit.ARMS and settings == PARAMETERS,
        "unexpected fitted state or calibration",
    )
    net = conditional_innovation_fit.make(ARM)
    net.load_state_dict(weights[ARM], strict=True)
    require(np.allclose(net.calibration(), settings, rtol=0, atol=6e-8), "calibration mismatch")
    return net.eval(), settings


def check_formula(menu, energy, weighted, settings):
    """Independent FP64 reconstruction in original offer order, without a sorted reduceat."""
    g = menu["groups"]
    require(np.all(g >= 0) and g.shape == (400, 128), "unexpected support")
    a, b, sigma = settings
    require(sigma == 0, "incorrect response")
    within = energy - a * weighted
    shifted = energy - b * weighted
    out = np.empty_like(within)
    for i, labels in enumerate(g):
        _, group = np.unique(labels, return_inverse=True)

        def normalizer(row, group=group):
            m = np.full(group.max() + 1, -np.inf)
            np.maximum.at(m, group, row)
            return (m + np.log(np.bincount(group, np.exp(row - m[group]))))[group]

        out[i] = within[i] + (normalizer(shifted[i]) - normalizer(within[i]))
    return out


def top(sid, price):
    order = np.argsort(-price, axis=1, kind="stable")[:, :25]
    return np.take_along_axis(sid, order, axis=1)


def difference(x, y):
    return dict(
        firsts=int((x[:, 0] != y[:, 0]).sum()),
        positions=int((x != y).sum()),
        replacements=int((x[:, :, None] != y[:, None, :]).all(-1).sum()),
    )


def reference(scope):
    ROOT.mkdir(exist_ok=True)
    path = ROOT / "reference.npz"
    require(not path.exists() and os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8", "rerun")
    refit_model.configure()
    torch.use_deterministic_algorithms(True)
    net, settings = state()
    support = observed_product_inputs.receipt(original.PIN)
    menu = observed_product_inputs.arrays(support, "prices.npz")
    physical = observed_product_inputs.arrays(support, "geometry.npz")
    gate = json.loads(verified(observed_product_mount.ROOT / "gate.json", observed_reprice_visible.GATE))
    require(gate["source"] == original.PIN and gate["measured"]["unadjusted_gap"] == 0, "unverified gate")
    native = menu["native"].astype(np.float64) * gate["measured"]["coefficient"]
    v, current = original.table(physical, menu)
    trial = SimpleNamespace(TRAIN=conditional_innovation_fit, ARMS=(ARM,), corrections=original.correction)
    net.cuda()
    require(net.calibration() == settings, "different learned parameters")
    measured = event_issue.increments(trial, net, current)
    absolute = v.restore(measured[0]).cpu().numpy()
    price = conditional_innovation_price.price(menu["groups"], native, menu["base"], absolute, settings)
    undamped = menu["base"] + absolute
    independent = check_formula(menu, undamped, native, settings)
    selected = top(menu["sid"], price)
    error = float(np.abs(independent - price).max())
    require(error < 1e-11 and np.array_equal(top(menu["sid"], independent), selected), "pricing mismatch")
    with path.open("xb") as f:
        np.savez(f, absolute=absolute, prices=price, selected=selected)
    result = dict(
        fit=FIT,
        source=original.PIN,
        gate=observed_reprice_visible.GATE,
        settings=settings,
        reader=digest(__file__),
        witness=digest(path),
        error=error,
        moved_from_40378=difference(selected, top(menu["sid"], menu["prices"])),
        scalar_vs_same_state_no_correction=difference(selected, top(menu["sid"], undamped)),
        slots=price.size,
        profiles=len(v.owner),
        reserved=torch.cuda.max_memory_reserved() / 2**30,
        usage=usage.process(),
        scope=scope.report(),
    )
    report = ROOT / "reference.json"
    with report.open("x") as f:
        json.dump(result, f, indent=2)
    print(digest(report), result)


if __name__ == "__main__":
    with usage.Scope() as account:
        reference(account)
