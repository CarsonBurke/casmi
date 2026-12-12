"""Localize observed ions at boundaries of connected one- and two-cut fragments."""

import json
from time import perf_counter

import torch

from casmi import usage
from casmi.inverse import atom_segment as paired
from scripts.discovery import atom_endpoint as reader
from scripts.discovery import atom_two_store as two
from scripts.discovery.refit_model_data import require

NAME = "segment"
MODULES = (reader, *reader.MODULES, two, paired)


class Inputs(reader.Inputs):
    def __init__(self, table, physical, extra):
        super().__init__(table, physical)
        self.physical = physical, extra.check(physical), paired.triangle(physical.u.device)


def inputs(table, role):
    return Inputs(
        table,
        reader.bridges.load(role, reader.bridges.PINS[role]),
        two.load(role, two.PINS[role], device="cuda"),
    )


class Reader(reader.Reader):
    def scores(self, z, s, controls=False):
        b, p, h, d = s.probe.shape
        k = len(z.vector) // b
        n = z.valid.shape[1]
        keys = z.sites.view(b, k * n, h, d).permute(0, 2, 3, 1)
        dots = (s.probe.transpose(1, 2) @ keys).view(b, h, p, k, n)
        atom = z.prior.view(b, -1)
        ion = atom + 32 * (s.vector[:, None] * z.vector.view(b, k, -1)).sum(-1)

        def partition(x):
            return reader.base.atom_reduce.evidence(x, z.valid, s.influence, scale=d**-0.5)

        def read(evidence):
            return ion + self.core.response(evidence).squeeze(-1).float() * 8

        one, extra, tri = z.table
        support = reader.physics.marks(one, z.ids, s.query, n)

        def biased(mask):
            return read(partition(paired.Bias.apply(dots, mask, d**0.5)))

        if controls:
            # Keep common K1 bits in both masks. Union is exactly the training mask.
            only = biased(support)
            rings = paired.extend(support.clone(), one, extra, tri, z.ids, s.query, True)
            chains = paired.extend(support, one, extra, tri, z.ids, s.query, False)
            return atom, ion, biased(rings | chains), only, biased(rings), biased(chains)
        return atom, ion, biased(paired.extend(support, one, extra, tri, z.ids, s.query))


def model():
    return Reader(reader.base.AtomIon())


def make(pin):
    require(pin is None, "no pretrained state")
    fit = reader.atom_strict.make(None)
    fit.net = Reader(fit.net)
    fit.graph = inputs(fit.graph, "fit")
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
