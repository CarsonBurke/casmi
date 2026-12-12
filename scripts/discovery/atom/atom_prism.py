"""Learn a candidate-independent product/loss emission law from FIT measurements."""

import json
import math
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from casmi.inverse import ion_acquisition as acquisition
from casmi.inverse import ion_prism as prism
from scripts.discovery import atom_amplitude as amp
from scripts.discovery.refit_model_data import require

base = amp.base
NAME = "prism"
MODULES = (prism, acquisition, amp, *amp.MODULES)
EPOCHS = 32
CHECKS = tuple(range(1, EPOCHS + 1))
model = prism.Model
POINTS = 32
UPDATES = ("product", "reflected", "joint", "nominal", "weak", "strong", "equal_gate")


class Fit(amp.Fit):
    epochs = EPOCHS
    network = staticmethod(model)

    def load(self):
        menu, y = base.menus.fit()
        data = base.scans.load("fit")
        require(np.array_equal(menu.owners, data.owners), "owner mismatch")
        self.rows = torch.as_tensor(np.flatnonzero(y.train), device="cuda")
        self.val = torch.as_tensor(np.flatnonzero(y.validation), device="cuda")
        self.grid = base.quadrature.Quadrature(data, "cuda")
        self.graph = base.graphs.load("fit", base.graphs.PINS["fit"], menu)
        self.address = (
            torch.as_tensor(y.target, device="cuda")
            + torch.arange(len(data), device="cuda") * menu.valid.shape[1]
        )
        self.axis = dict(
            menu=menu.identity(), training=len(self.rows), validation=len(self.val), points=POINTS
        )
        self.draw = torch.arange(base.quadrature.POINTS, device="cuda")

    def compute(self, ids, width, draw):
        if draw is None:
            positions = self.grid.table[ids, 0]
        else:
            # Independent uniform draws from each owner's stored equal-scan quadrature.
            bank = self.grid.table.flatten(1, 2)
            positions = bank[ids[:, None], (draw[0, :, :POINTS] * bank.size(1)).long()]
        p = base.quadrature.select(self.grid.x, positions)
        g = self.graph.gather(self.address[ids], width)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = self.net.molecules(((g, None, None), self.rate.expand(len(ids))))
            emission = self.net.emit(z, self.net.observe(p))
        joint = emission.joint()
        branch = emission.coarse + emission.fine
        if draw is None:
            return torch.cat((joint.new_tensor([joint.numel()]), -branch.sum((0, 1)), -joint.sum().view(1)))
        return torch.stack(
            (joint.new_full((), joint.numel()), (branch[..., 0] > branch[..., 1]).sum(), -joint.sum())
        )

    @torch.no_grad()
    def validate(self, limit=None):
        widths = torch.tensor(self.widths, device="cuda")
        bins = torch.bucketize(self.graph.lengths(self.address[self.val]), widths)
        groups = self.val[bins.argsort()].split(bins.bincount(minlength=len(widths)).tolist())
        totals = torch.zeros(4, device="cuda")
        for width, group in zip(self.widths, groups, strict=True):
            for ids in group[:limit].split(amp.BATCH):
                if len(ids):
                    totals += self.compute(ids, width, None)
        n, product, reflected, joint = totals.tolist()
        require(n > 0 and math.isfinite(joint), "invalid NLL")
        return dict(owners=int(n / base.quadrature.POINTS), values=[product / n, reflected / n, joint / n])


def make(pin):
    require(pin is None, "independent")
    return Fit()


def observe(net, p):
    return net.observe(p)


def updates(net, raw, z, view, ids, price):
    frame = prism.Coordinates(*(x.index_select(0, ids) for x in view))
    emission = net.emit(raw, frame)
    joint = emission.joint()
    nominal = (emission.gate + emission.coarse).logsumexp(-1)
    branches = emission.coarse + emission.fine
    weak = frame.weak.repeat_interleave(price.size(1), 0)
    scores = (
        *branches.unbind(-1),
        joint,
        nominal,
        joint * weak,
        joint * ~weak,
        branches.logsumexp(-1) - math.log(2),
    )
    return 8 * torch.stack([x.mean(-1).view_as(price) for x in scores])


if __name__ == "__main__":
    base.refit_model.configure()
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
