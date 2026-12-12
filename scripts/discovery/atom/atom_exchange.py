"""Candidate-specific recurrent peak-to-site assignments."""

import json
from time import perf_counter

import torch

from casmi import usage
from casmi.inverse import atom_assignment
from scripts.discovery import atom_endpoint as reader
from scripts.discovery import atom_recurrence as prior
from scripts.discovery import atom_segment as segment
from scripts.discovery.refit_model_data import require

NAME = "exchange"
MODULES = (prior, *prior.MODULES, segment, *segment.MODULES)
CONTROLS = dict(atom="removed", ion="other", joint="own")
inputs = segment.inputs


class Reader(prior.Reader):
    def scores(self, z, s, controls=False):
        b, p, h, d = s.probe.shape
        k = len(z.vector) // b
        n = z.valid.shape[1]
        probes = s.probe.transpose(1, 2)
        sites = z.sites.reshape(b * k, n, h * d)
        one, extra, tri = z.table
        support = reader.physics.marks(one, z.ids, s.query, n)
        segment.paired.extend(support, one, extra, tri, z.ids, s.query)

        def logits(keys):
            x = keys.view(b, k * n, h, d).permute(0, 2, 3, 1)
            dots = (probes @ x).view(b, h, p, k, n)
            return segment.paired.Bias.apply(dots, support, d**0.5)

        atom = z.prior.view(b, k)
        ion = atom + 32 * (s.vector[:, None] * z.vector.view(b, k, -1)).sum(-1)

        def read(dots):
            evidence = reader.base.atom_reduce.evidence(dots, z.valid, s.influence, scale=d**-0.5)
            return ion + self.core.response(evidence).squeeze(-1).float() * 8

        original = logits(sites)
        assignment = atom_assignment.Assignment.apply(original, z.valid, d**-0.5)
        values = self.update.project(s.probe.flatten(2)).view(b, p, h, d)
        values = (values * (s.influence[..., None] * 32).to(values.dtype)).transpose(1, 2)
        delivered = assignment.flatten(3).transpose(2, 3) @ values
        messages = delivered.transpose(1, 2).reshape(b * k, n, h * d)

        def revise(msg):
            return read(logits(sites + self.update(sites, msg)))

        full = revise(messages)
        if controls:
            # Exact half-split by interleaved quadrature position. At fixed encoding
            # this changes only the messages entering the key update.
            even = torch.arange(p, device=values.device) % 2 == 0
            half = assignment.flatten(3).transpose(2, 3) @ (values * even[None, None, :, None])
            left = half.transpose(1, 2).reshape_as(messages)
            right = messages - left
            a = logits(sites + self.update(sites, 2 * left))
            bside = logits(sites + self.update(sites, 2 * right))
            choose = even[None, None, :, None, None]
            return (
                atom,
                ion,
                full,
                read(original),
                read(torch.where(choose, bside, a)),
                read(torch.where(choose, a, bside)),
            )
        return atom, ion, full


def model():
    return Reader(reader.base.AtomIon())


def make(pin):
    require(pin is None, "no pretrained state")
    fit = reader.atom_strict.make(None)
    fit.net = Reader(fit.net)
    fit.optimizer.add_param_group(dict(params=fit.net.update.parameters()))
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
