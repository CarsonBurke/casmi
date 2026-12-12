"""Fit local ratios of product mass density with symmetric chemical translations."""

import json
import math
import sys
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

from casmi import usage
from scripts.discovery import atom_amplitude as amp
from scripts.discovery.refit_model_data import require

NAME = "neighbor"
MODULES = (amp, *amp.MODULES)
EPOCHS = amp.EPOCHS
CHECKS = amp.CHECKS
# H2, CH2, O, H2O, CO, CH4O, C2H4 - CO, N2 - CO
MASS = (2.01565006, 14.01565006, 15.99491462, 18.01056468, 27.99491462, 32.02621475, 0.03638551, 0.01123339)


def translate(p, shift):
    mz, loss, adduct, c = (x[:, : amp.PAIRS] for x in p)
    alt = mz + shift
    other = loss - shift
    valid = (mz >= 30) & (alt >= 30) & (loss >= 1) & (other >= 1) & (c[..., 5].abs() == 0.5)
    alt = torch.where(valid, alt, mz)
    other = torch.where(valid, other, loss)
    v = c.clone()
    v[..., 2] = alt / 500
    v[..., 3] = other / 500
    v[..., 6] = alt / (500 * c[..., 4]).clamp_min(1.0)
    v[..., 11] = alt - alt.round()
    v[..., 12] = other - other.round()
    return type(p)(
        torch.cat((mz, alt), 1),
        torch.cat((loss, other), 1),
        torch.cat((adduct, adduct), 1),
        torch.cat((c, v), 1),
    ), valid


class Reader(amp.Reader):
    def __init__(self):
        super().__init__()
        self.yield_head[-1] = nn.Linear(64, 1, bias=False)
        self.strength = nn.Linear(5, 128, bias=False)
        shifts = torch.tensor(MASS)
        self.register_buffer("shifts", torch.cat((shifts, -shifts)).repeat(4)[None])

    def measurements(self, p):
        pair, valid = translate(p, self.shifts)
        s = super().measurements(pair)
        probe = s.probe + self.strength(s.influence).view_as(s.probe)
        return s._replace(vector=valid, probe=probe)

    def ratio(self, z, s):
        return amp.difference(self.coefficients(z, s)).squeeze(-1)

    def scores(self, z, s, controls=False):
        prior = z.prior.view(len(s.vector), -1)
        ll = self.ratio(z, s)

        def reduce(x, select):
            vote = (F.logsigmoid(x) + math.log(2.0)).masked_fill(~select[:, None], 0.0)
            return 32 * vote.sum(-1) / s.vector.sum(1, keepdim=True).clamp_min(1)

        main = reduce(ll, s.vector)
        if not controls:
            return prior, prior, prior + main
        q = s.query.clone()
        q[..., 3] = 0.0
        null = reduce(self.ratio(z, s._replace(query=q)), s.vector)
        faint = s.influence[:, : amp.PAIRS, 0] < math.log(0.01) / 4
        weak = reduce(ll, s.vector & faint)
        return (
            prior + null,
            prior + reduce(-ll, s.vector),
            prior + main,
            prior + main - null,
            prior + main - weak,
            prior + weak,
        )


def model():
    return Reader()


class Fit(amp.Fit):
    network = staticmethod(model)

    def compute(self, ids, width, draw):
        p = amp.base.quadrature.select(self.x, amp.sample(self.x, ids, draw))
        g = self.graph.gather(self.address[ids], width)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = self.net.molecules((g, torch.zeros(len(ids), device=ids.device)))
            s = self.net.measurements(p)
            ll = self.net.ratio(z, s).squeeze(1)
        valid = s.vector
        loss = -F.logsigmoid(ll).masked_fill(~valid, 0.0).sum()
        right = (((ll > 0).float() + 0.5 * (ll == 0)) * valid).sum()
        return torch.stack((valid.float().sum(), right, loss))


def make(pin):
    require(pin is None, "no warm start")
    return Fit()


if __name__ == "__main__":
    amp.base.refit_model.configure()
    if len(sys.argv) == 2:
        with usage.Scope() as scope:
            amp.emit(sys.argv[1], scope, NAME)
    else:
        torch.manual_seed(37883)
        with usage.Scope() as scope:
            start = perf_counter()
            fit = make(None)
            result = fit.epoch(96)
            result["val"] = fit.validate()
        print(
            json.dumps(
                result
                | dict(
                    elapsed=perf_counter() - start,
                    scope=scope.report(),
                    process=usage.process(),
                    reserved=torch.cuda.max_memory_reserved() / 2**30,
                )
            )
        )
