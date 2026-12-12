"""Estimate molecular density ratios from one observed ion at a time."""

import json
import sys
from time import perf_counter

import numpy as np
import torch
from torch import nn

from casmi import usage
from casmi.inverse import atom_events, atom_ion, atom_partition, atom_triad
from scripts.discovery import atom_challenge_issue as issue
from scripts.discovery import atom_contest as contest
from scripts.discovery import atom_endpoint as reader
from scripts.discovery import atom_events as events
from scripts.discovery import atom_origin as origin
from scripts.discovery import atom_segment as segment
from scripts.discovery import atom_three_store as store
from scripts.discovery import atom_triad as triad
from scripts.discovery.refit_model_data import digest, require
from scripts.discovery.rotation_grade_issue import read_receipt

NAME = "contrast"
MODULES = (origin, *origin.MODULES, triad, *triad.MODULES)
CHALLENGE_CONTROLS = ("count", "omit")
EPOCHS = contest.EPOCHS
CHECKS = contest.CHECKS
BATCH = contest.BATCH


def source_nll(points, labels):
    true = points.gather(1, labels[:, None, None].expand(-1, 1, points.size(2)))
    return (points.logsumexp(1) - true.squeeze(1)).mean()


class Reader(origin.Reader):
    def __init__(self, net):
        super().__init__(net)
        net.graph_score.requires_grad_(True)
        self.rate[0] = nn.Linear(44, 96).to(self.background.device)

    def point(self, z, s, control):
        b, p, h, d = s.probe.shape
        k = len(z.vector) // b
        n = z.valid.size(1)
        pair, triple = z.table
        one, two, tri = pair
        mask = reader.physics.marks(one, z.ids, s.query, n)
        segment.paired.extend(mask, one, two, tri, z.ids, s.query)
        keys = z.sites.reshape(b, k * n, h, d).permute(0, 2, 3, 1)
        dots = (s.probe.transpose(1, 2) @ keys).view(b, h, p, k, n)
        biased = segment.paired.Bias.apply(dots, mask, d**0.5)
        local = atom_partition.Partition.apply(biased, z.valid, d**-0.5)
        pot = 2 * torch.sigmoid(dots * d**-0.5)
        paths = events.features(atom_events.Events.apply(pot, z.ids, s.query, pair), "joint")
        extra = (
            torch.zeros_like(paths)
            if control == "omit"
            else events.features(atom_triad.Triad.apply(pot, z.ids, s.query, triple), control)
        )
        cues = self.cues(s.probe.flatten(2))
        field = torch.cat((local, paths, extra, cues[:, None].expand(-1, k, -1, -1)), dim=-1)
        # Local scoring has neither a view of the other peaks nor a list-dependent normalization.
        point = self.rate(field).squeeze(-1).float()
        live = z.valid.view(b, k, n).any(-1)
        return point.masked_fill(~live[..., None], -1e6), live, cues

    def parts(self, z, s, controls=False, control="joint"):
        raw, point = super().parts(z, s, controls, control)
        return raw, point + raw[0].detach()[..., None]


def model():
    return Reader(atom_ion.AtomIon())


class Fit(contest.Fit):
    def __init__(self):
        super().__init__()

        class Axis:
            role = "fit"
            owners = self.target
            valid = self.valid.cpu().numpy()

        triad.attach(self.graph.raw, "fit", store.prefix("fit", Axis))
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
                score.logsumexp(-1) - score.gather(2, target[None, :, None].expand(3, -1, 1)).squeeze(2)
            ).mean(1)
            choices = torch.cat(((source_nll(points, target) + 0.1 * choices[0])[None], choices[1:]))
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


@torch.inference_mode()
def run(pin, scope):
    recipe = issue.recipe(NAME)
    contest.base.refit_model.configure()
    root = issue.directory(recipe)
    spec = issue.binding(recipe, pin)
    fit = read_receipt(root / "fit.json", pin)
    path = root / "model.pt"
    require(fit["binding"] == spec["spec"] and fit["model"] == digest(path), "wrong fit")
    net = recipe.model()
    net.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    net.eval().requires_grad_(False).cuda()
    records, arrays = {}, {}
    for role, menu, views, table, pos, anchor in issue.panels(net):
        require(role in issue.PANELS and role not in records, "unknown or repeated panel")
        records[role] = issue.panel_identity(pos, anchor)
        require(np.array_equal(pos, store.prefix(role, menu)), "K3 positions")
        key = "literal" if role in ("h1", "np500") else role
        triad.attach(table, key, pos)
        arrays[role] = issue.predict(recipe, net, menu, views, table, pos, anchor)
        print(role, records[role], flush=True)
        del table, views
    require(
        set(records) == set(issue.PANELS) and issue.binding(recipe, pin) == spec,
        "incomplete panels or code drift",
    )
    payload = issue.archive.save(root / "prices.npz", **arrays)
    issue.archive.publish(
        root / "issue.json",
        scope,
        binding=spec,
        panels=records,
        sha256=payload,
        reserved=torch.cuda.max_memory_reserved() / 2**30,
        allow_promotion=False,
        allow_evaluation=False,
    )


if __name__ == "__main__":
    if len(sys.argv) == 2:
        with usage.Scope() as scope:
            run(sys.argv[1], scope)
        sys.exit(0)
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
