"""Estimate molecular density ratios from one observed ion at a time."""

import json
from time import perf_counter

import torch
from torch import nn

from casmi import usage
from casmi.inverse import atom_events, atom_ion, atom_partition
from scripts.discovery import atom_contest as contest
from scripts.discovery import atom_endpoint as reader
from scripts.discovery import atom_events as events
from scripts.discovery import atom_reciprocal as blocks
from scripts.discovery import atom_segment as segment
from scripts.discovery.refit_model_data import require

NAME = "origin"
MODULES = (blocks, *blocks.MODULES)
CHALLENGE_CONTROLS = ("count",)
EPOCHS = contest.EPOCHS
CHECKS = contest.CHECKS
BATCH = contest.BATCH


def source_nll(points, labels):
    true = points.gather(1, labels[:, None, None].expand(-1, 1, points.size(2)))
    return (points.logsumexp(1) - true.squeeze(1)).mean()


class Salience(nn.Linear):
    def forward(self, x):
        return super().forward(x.detach())


class Reader(reader.Reader):
    def __init__(self, net):
        super().__init__(net)
        net.spectral = nn.Sequential(*(atom_ion.Residual(net.d) for _ in range(4)), atom_ion.Norm(net.d))
        net.graph_score = nn.Linear(net.d, 1, bias=False)
        nn.init.zeros_(net.graph_score.weight)
        net.graph_score.requires_grad_(False)
        del net.response
        net.activity = Salience(net.d, 4, bias=False)
        self.cues = nn.Linear(128, 16, bias=False)
        self.rate = nn.Sequential(
            nn.Linear(32, 96), nn.SiLU(), nn.Linear(96, 64), nn.SiLU(), nn.Linear(64, 1)
        )
        self.vote = nn.Sequential(nn.Linear(20, 32), nn.SiLU(), nn.Linear(32, 4))
        self.to(net.background.device)

    def molecules(self, g):
        graph, prior = g
        return contest.add_prior(super().molecules(graph), prior)

    def point(self, z, s, control):
        b, p, h, d = s.probe.shape
        k = len(z.vector) // b
        n = z.valid.size(1)
        one, two, tri = z.table
        mask = reader.physics.marks(one, z.ids, s.query, n)
        segment.paired.extend(mask, one, two, tri, z.ids, s.query)
        keys = z.sites.reshape(b, k * n, h, d).permute(0, 2, 3, 1)
        dots = (s.probe.transpose(1, 2) @ keys).view(b, h, p, k, n)
        biased = segment.paired.Bias.apply(dots, mask, d**0.5)
        local = atom_partition.Partition.apply(biased, z.valid, d**-0.5)
        pot = 2 * torch.sigmoid(dots * d**-0.5)
        paths = events.features(atom_events.Events.apply(pot, z.ids, s.query, z.table), control)
        cues = self.cues(s.probe.flatten(2))
        field = torch.cat((local, paths, cues[:, None].expand(-1, k, -1, -1)), dim=-1)
        # Local scoring has neither a view of the other peaks nor a list-dependent normalization.
        point = self.rate(field).squeeze(-1).float()
        live = z.valid.view(b, k, n).any(-1)
        return point.masked_fill(~live[..., None], -1e6), live, cues

    def parts(self, z, s, controls=False, control="joint"):
        point, live, cues = self.point(z, s, control)
        b, k, p = point.shape
        prior = z.prior.view(b, k).masked_fill(~live, -1.0e6)
        sim = 32 * (s.vector[:, None] * z.vector.view(b, k, -1)).sum(-1)
        fixed = point.detach().masked_fill(~live[..., None], 0.0)
        mean = fixed.mean(-1) * 8
        rival = point.detach().amax(1, keepdim=True)
        count = live.sum(1, keepdim=True).clamp_min(1)
        broad = fixed.sum(1, keepdim=True) / count[..., None]
        post = (prior + mean).softmax(1)
        expected = post[:, None] @ fixed

        def read(peak, avg, ctx):
            diffs = torch.stack((fixed, fixed - peak, fixed - avg, fixed - ctx), dim=-1)
            feat = torch.cat((diffs, cues.detach()[:, None].expand(-1, k, -1, -1)), -1)
            return prior + 8 * (self.vote(feat) * s.influence[:, None]).sum((2, 3))

        vote = read(rival, broad, expected)
        primary = (prior, prior + sim, vote)
        if controls:
            primary += (prior + mean, read(rival, broad, broad), read(fixed, fixed, fixed))
        return primary, point

    def scores(self, z, s, controls=False, control="joint"):
        return self.parts(z, s, controls, control)[0]


def model():
    return Reader(atom_ion.AtomIon())


class Fit(blocks.Fit):
    def __init__(self):
        super().__init__()
        self.net = Reader(self.net.core)
        self.optimizer = torch.optim.AdamW(
            [p for p in self.net.parameters() if p.requires_grad],
            lr=self.rate,
            betas=(0.9, 0.95),
            weight_decay=0.025,
            fused=True,
            capturable=True,
        )
        self.weights = torch.tensor([4.0, 0.25, 1.0, 0.5, 1.0], device="cuda")

    def step(self, length):
        self.optimizer.zero_grad(set_to_none=True)
        v = torch.randint(contest.base.quadrature.VIEWS, (BATCH,), device="cuda")
        x = self.measurements.get(self.ids, v)
        g = self.graph.gather(self.slots.flatten(), length)
        target = self.target[self.ids]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = self.net.molecules(g)
            s = self.net.measurements(x)
            raw, points = self.net.parts(z, s)
            score = torch.stack(raw)
            choices = (
                score[1:].logsumexp(-1)
                - score[1:].gather(2, target[None, :, None].expand(2, -1, 1)).squeeze(2)
            ).mean(1)
            choices = torch.cat((source_nll(points, target)[None], choices))
            true = z.vector[torch.arange(BATCH, device="cuda") * self.width + target]
            sim = (s.vector @ true.T).float() * 32
            pair = ((sim.logsumexp(0) + sim.logsumexp(1)) * 0.5 - sim.diagonal()).mean()
            index = self.fine[0][self.ids].long()
            w = self.fine[1][self.ids].float().masked_fill(index >= 49152, 0.0)
            w = w / w.sum(1, keepdim=True).clamp_min(1e-12)
            decoded = self.net.decode(50 * true).float() + self.net.background
            fine = -(decoded.log_softmax(1).gather(1, index.clamp_max(49151)) * w).sum(1).mean()
            losses = torch.cat((choices, torch.stack((pair, fine))))
        (losses * self.weights).sum().backward()
        norm = torch.nn.utils.clip_grad_norm_(self.net.parameters(), 2.0, foreach=True)
        self.optimizer.step()
        self.totals[:5].add_(losses.detach())
        self.totals[5].add_(norm)
        self.totals[6].add_((score[-1].detach().argmax(1) == target).float().mean())


def make(pin):
    require(pin is None, "no initialization")
    return Fit()


if __name__ == "__main__":
    contest.base.refit_model.configure()
    torch.manual_seed(37883)
    with usage.Scope() as scope:
        start = perf_counter()
        fit = make(None)
        result = fit.epoch(96)
        result["val"] = fit.validate(64)
    print(
        json.dumps(
            result
            | dict(
                axis=fit.axis,
                elapsed=perf_counter() - start,
                scope=scope.report(),
                process=usage.process(),
                reserved=torch.cuda.max_memory_reserved() / 2**30,
            )
        )
    )
