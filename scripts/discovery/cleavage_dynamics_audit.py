"""Audit the optimizer's displacement, with the initialization and decay accounted for."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from casmi import usage
from scripts.discovery import conditional_cleavage_fit as trial
from scripts.discovery import event_fit, refit_model
from scripts.discovery.refit_model_data import digest, require

PARENT = "e26ff494cc581d145b9c49cca6fcf9d608655fc7a374b18f9646a71efad4495d"


def directions(delta):
    """Use squared singular values to measure concentration of the learned change."""
    energy = torch.linalg.svdvals(delta.double()).square()
    share = energy / energy.sum().clamp_min(1e-30)
    return dict(
        rms=float(delta.square().mean().sqrt()),
        top=float(share[0]),
        top4=float(share[:4].sum()),
        stable_rank=float(1 / share[0]) if share[0] else None,
        zero_cols=int((delta == 0).all(0).sum()),
    )


def audit():
    doc = event_fit.verify(trial, PARENT)
    path = Path(doc["parent"]["artifact"])
    weights = torch.load(path, weights_only=True, map_location="cpu")["factor"]
    require(digest(path) == doc["weights"], "changed fit")
    torch.manual_seed(37883)
    init = trial.make("factor").state_dict()
    require(list(init) == list(weights), "changed initial model")
    steps = doc["reports"]["factor"]["steps"]
    rates = refit_model.learning_rates(steps).astype(float)
    factor = np.prod(1.0 - rates * 0.025)
    matrices = {}
    for name, x in init.items():
        if x.ndim == 2 and min(x.shape) >= 2:
            delta = weights[name].double() - x.double() * factor
            matrices[name] = dict(shape=list(x.shape), **directions(delta))
    return dict(
        fit=PARENT,
        steps=steps,
        integrated=float(rates.sum()),
        pass_shares=(rates.reshape(4, -1).sum(1) / rates.sum()).tolist(),
        retention=factor,
        matrices=matrices,
        concentrated=sum(info["top"] > 0.65 for info in matrices.values()),
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        report = audit()
    print(json.dumps(dict(report, process=usage.process(), scope=scope.report()), allow_nan=False))
