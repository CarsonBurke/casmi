"""Input directions available to the signed lineage response, without labels."""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import torch

from casmi import usage
from casmi.inverse.fragment_lineage_features import FIELDS
from scripts.discovery import event_fit, fragment_lineage_fit
from scripts.discovery.observed_bundle import verified
from scripts.discovery.refit_model_data import require


def audit(pin):
    doc = event_fit.verify(fragment_lineage_fit, pin)
    payload = verified(Path(doc["parent"]["artifact"]), doc["weights"])
    weights = torch.load(io.BytesIO(payload), weights_only=True, map_location="cpu")["lineage"]
    direction = weights["effect.weight"].double().flatten()
    intercept = weights["effect.bias"].double().squeeze()
    slope = torch.minimum(intercept, torch.zeros_like(intercept)).exp()
    # When all SiLU preactivations vanish their outputs do as well. The
    # readout still has an intercept and ELU is nonlinear below zero.
    local = 0.5 * slope * direction
    features = weights["reaction.weight"].double()
    nominal = local @ features
    limit = 1.10 * (direction.abs() @ features.abs())
    require(len(nominal) == len(set(FIELDS)) and torch.all(nominal.abs() <= limit), "invalid sensitivity")
    response = sorted(
        zip(FIELDS, nominal.tolist(), limit.tolist(), strict=True),
        key=lambda x: -abs(x[1]),
    )
    independent = {}
    for name in ("direct", "central"):
        parent, child = weights[f"{name}.weight"].double().chunk(2, 0)
        x, y = local @ parent, local @ child
        independent[name] = dict(
            parent=float(x.norm()),
            child=float(y.norm()),
            cosine=float(x @ y / (x.norm() * y.norm())),
        )
    return dict(
        response=response,
        intercept=float(intercept),
        outer_slope=float(slope),
        new_bond=float((local @ weights["new_bond.weight"].double()).norm()),
        assignments=independent,
        signed_fit=pin,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fit")
    with usage.Scope() as scope:
        result = audit(parser.parse_args().fit)
        print(json.dumps(result, allow_nan=False))
    print(usage.process(), scope.report())
