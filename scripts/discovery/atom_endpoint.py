"""Reader whose ion queries address feasible directed cleavage endpoints."""

import json
from time import perf_counter
from typing import NamedTuple

import torch
from torch import nn

from casmi import usage
from casmi.inverse import atom_endpoint as physics
from casmi.inverse import atom_ion as base
from scripts.discovery import atom_bridge_store as bridges
from scripts.discovery import atom_strict, ion_bridge_match
from scripts.discovery.refit_model_data import require

NAME = "endpoint"
MODULES = (bridges, physics, atom_strict, *atom_strict.MODULES, ion_bridge_match)


class Inputs:
    def __init__(self, table, physical):
        require(len(physical.offsets) == len(table.atom_off), "different bridge graph axis")
        self.table = table
        self.physical = physical

    def lengths(self, positions):
        return self.table.lengths(positions)

    def gather(self, positions, length):
        return self.table.gather(positions, length), self.table._ids(positions), self.physical


class Spectrum(NamedTuple):
    vector: torch.Tensor
    probe: torch.Tensor
    influence: torch.Tensor
    query: torch.Tensor


class Molecule(NamedTuple):
    vector: torch.Tensor
    prior: torch.Tensor
    sites: torch.Tensor
    valid: torch.Tensor
    ids: torch.Tensor
    table: object


class Reader(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.core = net
        self.d = net.d
        carrier = ion_bridge_match.carriers()[:, :16] @ ion_bridge_match.MASSES
        self.register_buffer(
            "carrier", torch.as_tensor(carrier, dtype=torch.float32, device=net.background.device)
        )

    @property
    def start(self):
        return self.core.start

    @property
    def decode(self):
        return self.core.decode

    @property
    def background(self):
        return self.core.background

    def molecules(self, g):
        raw, ids, table = g
        return Molecule(*self.core.molecules(raw), ids, table)

    def measurements(self, p):
        query = torch.stack((p.mz, p.loss, self.carrier[p.adduct], p.context[..., 5] * 2), -1)
        return Spectrum(*self.core.measurements(p), query)

    def scores(self, z, s, controls=False):
        b, p, h, d = s.probe.shape
        k = len(z.vector) // b
        n = z.valid.shape[1]
        keys = z.sites.view(b, k * n, h, d).permute(0, 2, 3, 1)
        dots = (s.probe.transpose(1, 2) @ keys).view(b, h, p, k, n)
        atom = z.prior.view(b, -1)
        ion = atom + 32 * (s.vector[:, None] * z.vector.view(b, k, -1)).sum(-1)

        def partition(x):
            return base.atom_reduce.evidence(x, z.valid, s.influence, scale=d**-0.5)

        def read(evidence):
            return ion + self.core.response(evidence).squeeze(-1).float() * 8

        support = physics.marks(z.table, z.ids, s.query, n)
        joint = read(partition(physics.Bias.apply(dots, support, d**0.5)))
        if controls:
            # Log expected partition under a uniform permutation of atom identity.
            plain = partition(dots)
            count = partition(physics.Bias.apply(torch.zeros_like(dots), support, d**0.5))
            swapped = physics.marks(z.table, z.ids, s.query, n, True)
            reverse = read(partition(physics.Bias.apply(dots, swapped, d**0.5)))
            return atom, ion, joint, read(plain), reverse, read(plain + count)
        return atom, ion, joint


def model():
    return Reader(base.AtomIon())


def make(pin):
    require(pin is None, "no pretrained state")
    fit = atom_strict.make(None)
    fit.net = Reader(fit.net)
    fit.graph = Inputs(fit.graph, bridges.load("fit", bridges.PINS["fit"]))
    return fit


if __name__ == "__main__":
    from scripts.discovery import atom_ion_train as trainer

    trainer.refit_model.configure()
    torch.manual_seed(37883)
    with usage.Scope() as scope:
        start = perf_counter()
        fit = make(None)
        result = fit.epoch(64)
        result["val"] = fit.validate(64)
    result.update(
        elapsed=perf_counter() - start,
        scope=scope.report(),
        process=usage.process(),
        reserved=torch.cuda.max_memory_reserved() / 2**30,
    )
    print(json.dumps(result))
