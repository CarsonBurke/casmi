"""Shared K2 acquisition reader trained on two nested fields of observations."""

import json
from time import perf_counter
from typing import NamedTuple

import torch

from casmi import usage
from casmi.inverse import ion_acquisition as acquisition
from casmi.inverse import ion_nested as nested
from scripts.discovery import atom_repriced as priced
from scripts.discovery.refit_model_data import require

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


class Fit(mixed.Fit):
    def step(self, length):
        # Preserve the number of optimizer updates. Backpropagate each physical
        # sub-batch before constructing the next two fields of observations.
        self.optimizer.zero_grad(set_to_none=True)
        n = 64 if length <= 32 else 32 if length == 48 else 16 if length == 64 else 8
        factor = n / mixed.BATCH
        for ids, slots in zip(self.ids.split(n), self.slots.split(n), strict=True):
            view = torch.randint(acquisition.q.VIEWS, (n,), device="cuda")
            x = self.measurements.get(ids, view)
            target = self.target[ids]
            g = self.graph.gather(slots.flatten(), length)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z = self.net.molecules(g)
                s = self.net.measurements(x)
                score = torch.stack(self.net.scores(z, s))
                labels = target[None, :, None].expand(3, -1, 1)
                ce = (score.logsumexp(-1) - score.gather(2, labels).squeeze(2)).mean(1)
                true = z.vector[torch.arange(n, device="cuda") * self.width + target]
                sim = (s.vector @ true.T).float() * 32
                align = ((sim.logsumexp(0) + sim.logsumexp(1)) * 0.5 - sim.diagonal()).mean()
                index = self.fine[0][ids].long()
                w = self.fine[1][ids].float().masked_fill(index >= 49152, 0.0)
                w = w / w.sum(1, keepdim=True).clamp_min(1e-12)
                decoded = self.net.decode(50 * true).float() + self.net.background
                fine = -(decoded.log_softmax(1).gather(1, index.clamp_max(49151)) * w).sum(1).mean()
                losses = torch.cat((ce, torch.stack((align, fine))))
            ((losses * self.weights).sum() * factor).backward()
            self.totals[:5].add_(losses.detach(), alpha=factor)
            self.totals[6].add_((score[-1].detach().argmax(1) == target).float().mean(), alpha=factor)
        norm = torch.nn.utils.clip_grad_norm_(self.net.parameters(), 2.0, foreach=True)
        self.optimizer.step()
        self.totals[5].add_(norm)


def make(pin):
    require(pin is None, "independent fit")
    fit = priced.reprice(Fit(), priced.PIN)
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


UPDATES = (
    "full",
    "strong",
    "full_minus_strong",
    "match_only",
    "no_local_attention",
    "context_only",
    "blind_increment",
)


def observe(net, p):
    return net.measurements(p), net.measurements(p, pooled_only=True)


def updates(net, raw, z, view, ids, price):
    observed, pooled = (Pair(*(x.index_select(0, ids) for x in version)) for version in view)
    _, coarse, full, restricted = net.scores(z, observed, controls=True)
    _, a, b = net.scores(z, pooled)
    _, c, d = net.scores(raw, observed)
    return torch.stack(
        (full - price, coarse - price, full - coarse, full - restricted, b - a, restricted - coarse, d - c)
    ).float()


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
