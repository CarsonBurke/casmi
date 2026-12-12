"""Use only intensity-assignment evidence that reverses sign with the measurement."""

import json
import math
import sys
from time import perf_counter

import torch
from torch.nn import functional as F

from casmi import usage
from scripts.discovery import atom_amplitude as amp
from scripts.discovery import atom_repriced as priced
from scripts.discovery.refit_model_data import digest, require
from scripts.discovery.rotation_grade_issue import read_receipt

NAME = "wager"
START = "6f16fec08984a6797946b521a1d16b37e57ca2bd7da0830e4456c8113174e69e"
MODULES = (amp, *amp.MODULES, priced, *priced.MODULES)
EPOCHS = 12
CHECKS = tuple(range(1, EPOCHS + 1))
BATCH = priced.mixed.BATCH


class Pairs:
    def __init__(self, raw, owners):
        self.x = raw.original.x
        self.owner = owners
        self.draw = amp.fixed("cuda")

    def get(self, ids, view):
        draw = (
            self.draw[:, view]
            if isinstance(view, int)
            else torch.rand(3, len(ids), amp.PAIRS, device=ids.device)
        )
        return amp.base.quadrature.select(self.x, amp.sample(self.x, self.owner[ids], draw))


def signed(ll, mask):
    return 16 * ll.masked_fill(~mask[:, None], 0.0).sum(-1) / mask.sum(-1, keepdim=True).clamp_min(1)


class Reader(amp.Reader):
    def parts(self, z, s):
        ll = amp.odds(self.coefficients(z, s), s.influence)
        mask = amp.difference(s.influence)[..., 0] != 0
        prior = z.prior.view(len(s.vector), -1).masked_fill(~z.valid.any(1).view(len(s.vector), -1), -1.0e6)
        return ll, mask, prior, signed(ll, mask)

    def scores(self, z, s, controls=False):
        ll, mask, prior, update = self.parts(z, s)
        primary = prior, prior - update, prior + update
        if not controls:
            return primary
        a, b = s.influence[..., 0].chunk(2, dim=1)
        weak = torch.minimum(a, b) < math.log(0.01) / 4
        likelihood = signed(2 * (F.logsigmoid(ll) + math.log(2.0)), mask)
        faint = (
            16
            * ll.masked_fill(~(mask & weak)[:, None], 0.0).sum(-1)
            / mask.sum(-1, keepdim=True).clamp_min(1)
        )
        return *primary, prior + likelihood, prior + update - faint, prior + faint


def model():
    return Reader()


class Fit(priced.mixed.Fit):
    def __init__(self):
        super().__init__()
        priced.reprice(self, priced.PIN)
        self.measurements = Pairs(self.measurements.raw, self.measurements.owners)
        del self.fine, self.optimizer, self.net
        self.net = model().cuda()
        root = amp.issue.directory(amp)
        receipt = read_receipt(root / "fit.json", START)
        path = root / "model.pt"
        require(
            receipt["binding"] == amp.issue.atom_lab.binding(amp, None) and digest(path) == receipt["model"],
            "wrong initialization",
        )
        self.net.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        self.axis.update(start=START)
        self.optimizer = torch.optim.AdamW(
            self.net.parameters(),
            lr=self.rate,
            betas=(0.9, 0.95),
            weight_decay=0.025,
            fused=True,
            capturable=True,
        )
        count = EPOCHS * math.ceil(len(self.rows) / BATCH)
        t = torch.arange(1, count + 1, device="cuda") / count
        self.rates = 0.00022 * torch.where(
            t < 0.04, t / 0.04, 0.55 + 0.45 * torch.cos((t - 0.04) * math.pi / 0.96)
        )

    def step(self, length):
        self.optimizer.zero_grad(set_to_none=True)
        y = self.target[self.ids]
        p = self.measurements.get(self.ids, None)
        g = self.graph.gather(self.slots.flatten(), length)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = self.net.molecules(g)
            s = self.net.measurements(p)
            ll, mask, prior, update = self.net.parts(z, s)
            target = ll[torch.arange(BATCH, device=y.device), y]
            n = mask.sum().clamp_min(1)
            binary = -F.logsigmoid(target).masked_fill(~mask, 0.0).sum() / n
            posterior = prior + update
            choice = F.cross_entropy(posterior, y)
            loss = choice + 4 * binary
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(self.net.parameters(), 2.0, foreach=True)
        self.optimizer.step()
        with torch.no_grad():
            self.totals.add_(
                torch.stack(
                    (
                        choice,
                        binary,
                        loss,
                        ((target > 0) & mask).sum() / n,
                        update.abs().mean(),
                        norm,
                        (posterior.argmax(1) == y).float().mean(),
                    )
                )
            )


def make(pin):
    require(pin is None, "fixed warm start")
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
            result["val"] = fit.validate(64)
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
