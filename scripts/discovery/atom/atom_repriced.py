"""Train the mixed-slate spectral update against a conditional frozen incumbent."""

import torch

from scripts.discovery import atom_intervene as mixed
from scripts.discovery import rival_offset as offset
from scripts.discovery.refit_model_data import sha

NAME = "repriced"
PIN = "4247cfd5f0a608d999c9a49ffedd1e488a6cb5494f460b315272993084838218"
MODULES = (mixed, *mixed.MODULES, offset)
EPOCHS = mixed.EPOCHS
CHECKS = mixed.CHECKS
model = mixed.model


def reprice(fit, pin):
    price = offset.load(
        pin,
        fit.strata,
        fit.measurements.owners.cpu().numpy(),
        fit.target.cpu().numpy(),
        fit.graph.position.view_as(fit.price).cpu().numpy(),
        fit.price.cpu().numpy(),
    )
    fit.price.copy_(torch.from_numpy(price))
    if fit.price.data_ptr() != fit.graph.price.data_ptr():
        raise ValueError("external price copy detached from graph")
    fit.axis.update(offset=pin, conditional=sha(price))
    return fit


def make(pin):
    return reprice(mixed.make(pin), PIN)
