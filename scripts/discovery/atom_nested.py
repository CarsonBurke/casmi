"""Shared K2 acquisition reader trained on two nested fields of observations."""

import json
from time import perf_counter
from typing import NamedTuple

import torch

from casmi import usage
from casmi.inverse import ion_acquisition as acquisition
from casmi.inverse import ion_nested as nested
from scripts.discovery import atom_repriced as priced

mixed = priced.mixed
endpoint = mixed.events.reader
NAME = "nested"
MODULES = (acquisition, nested, priced, *priced.MODULES)
EPOCHS = 16
CHECKS = tuple(range(1, EPOCHS + 1))


class Pair(NamedTuple):
    vector: torch.Tensor
    probe: torch.Tensor
    influence: torch.Tensor
    query: torch.Tensor
    major: torch.Tensor
    keys: torch.Tensor
    weights: torch.Tensor
    keep: torch.Tensor


def reveal(pair):
    full = endpoint.Spectrum(*pair[:4])
    gated = pair.query.masked_fill(~pair.keep[..., None], 0)
    strong = endpoint.Spectrum(*pair[4:7], gated)
    return full, strong


class Reader(mixed.Reader):
    def measurements(self, p, pooled_only=False):
        keep = nested.visible(p.context)
        strong = acquisition.features_for(p, keep)
        full = nested.encode(self.core, p, p.features, p.scan, torch.ones_like(keep), pooled_only)
        major = nested.encode(self.core, p, strong, p.scan, keep, pooled_only)
        query = torch.stack((p.mz, p.loss, self.carrier[p.adduct], p.context[..., 5] * 2), -1)
        return Pair(*full, query, *major, keep)

    def scores(self, z, s, controls=False):
        full, strong = reveal(s)
        _, ion, total = super().scores(z, full)
        _, _, coarse = super().scores(z, strong)
        values = (ion, coarse, total)
        if not controls:
            return values
        # Remove matches alone, holding all contextual states and softmax weights fixed.
        erased = super().scores(z, full._replace(query=strong.query))[2]
        return *values, erased


def model():
    return Reader(nested.Network(acquisition.FEATURES))


def make(pin):
    fit = priced.make(pin)
    fit.measurements.raw = acquisition.Crop(fit.measurements.raw.original)
    net = model().cuda()
    net.background.copy_(fit.net.background)
    fit.net = net
    fit.optimizer = torch.optim.AdamW(
        net.parameters(), lr=fit.rate, betas=(0.9, 0.95), weight_decay=0.025, fused=True, capturable=True
    )
    fit.weights = torch.tensor([0.25, 0.8, 1.0, 0.5, 1.0], device="cuda")
    fit.axis.update(acquisition=acquisition.FEATURES, parameters=sum(p.numel() for p in net.parameters()))
    return fit


if __name__ == "__main__":
    mixed.contest.base.refit_model.configure()
    torch.manual_seed(37883)
    with usage.Scope() as scope:
        start = perf_counter()
        fit = make(None)
        r = fit.epoch(96)
        r["val"] = fit.validate(64)
    print(
        json.dumps(
            dict(
                result=r,
                axis=fit.axis,
                elapsed=perf_counter() - start,
                scope=scope.report(),
                process=usage.process(),
                reserved=torch.cuda.max_memory_reserved() / 2**30,
            )
        )
    )
