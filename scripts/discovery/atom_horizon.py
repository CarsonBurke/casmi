"""Two spectral posterior resolutions across the full deployment-only training roster."""

import json
import sys
from time import perf_counter

import torch

from casmi import usage
from scripts.discovery import atom_challenge_issue as source
from scripts.discovery import atom_nested as twin
from scripts.discovery import atom_supply as supply
from scripts.discovery.refit_model_data import digest, require

NAME = "horizon"
DEPLOYMENT_ONLY = True
MODULES = (twin, *twin.MODULES, supply, *supply.MODULES)
UPDATES = twin.UPDATES
model, acquisition, observe, updates = twin.model, twin.acquisition, twin.observe, twin.updates
base = supply.base


def chunks(length):
    return min(base.BATCH, 1 << (4096 // length).bit_length() - 1)


def conditional_loss(net, z, s, scores, slots, offset, index, weight):
    keep = slots >= 0
    adjustment = offset.view(-1)[slots.clamp_min(0)]
    return base.model.objectives(
        net, z, s, tuple(score + adjustment for score in scores), keep, keep[:, 0], index.long(), weight
    )


class Fit(supply.Supply):
    def __init__(self):
        super().__init__()
        segment = twin.mixed.events.segment
        bridges = segment.reader.bridges
        two = segment.two
        self.graph = segment.Inputs(
            self.graph, bridges.deployment(bridges.DEPLOYMENT), two.deployment(two.DEPLOYMENT)
        )
        self.measurements = acquisition.Crop(self.measurements.original)
        net = model().cuda()
        net.background.copy_(self.net.background)
        self.net = net
        self.optimizer = torch.optim.AdamW(
            net.parameters(), lr=self.rate, betas=(0.9, 0.95), weight_decay=0.025, fused=True, capturable=True
        )
        self.weights = torch.tensor([0.25, 0.8, 1.0, 0.5, 1.0], device="cuda")
        self.rates.mul_(0.75)
        self.axis.update(
            n=len(self.rows),
            bridges=bridges.DEPLOYMENT,
            two=two.DEPLOYMENT,
            parameters=sum(p.numel() for p in net.parameters()),
        )

    def step(self, length):
        n = chunks(length)
        factor = n / base.BATCH
        self.optimizer.zero_grad(set_to_none=True)
        for ids, slots in zip(self.ids.split(n), self.slots.split(n), strict=True):
            view = torch.randint(base.quadrature.VIEWS, (n,), device="cuda")
            x = self.measurements.get(ids, view)
            graph = self.graph.gather(slots.flatten(), length)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z = self.net.molecules((graph, torch.zeros(n * base.K, device="cuda")))
                s = self.net.measurements(x)
                scores = self.net.scores(z, s)
                losses = conditional_loss(
                    self.net, z, s, scores, slots, self.offset, self.fine[0][ids], self.fine[1][ids]
                )
            ((losses * self.weights).sum() * factor).backward()
            self.totals[:5].add_(losses.detach(), alpha=factor)
            self.totals[6].add_((scores[-1].detach().argmax(1) == 0).float().mean(), alpha=factor)
        norm = torch.nn.utils.clip_grad_norm_(self.net.parameters(), 2.0, foreach=True)
        self.optimizer.step()
        self.totals[5].add_(norm)


def run(profile):
    base.refit_model.configure()
    recipe = source.recipe(NAME)
    spec = source.atom_lab.binding(recipe, None)
    root = source.directory(recipe)
    torch.manual_seed(37883)
    if not profile:
        root.mkdir(exist_ok=False)
    with usage.Scope() as scope:
        start = perf_counter()
        fit = Fit()
        stats = dict(
            binding=spec,
            axis=fit.axis,
            epochs=[],
            deployment_only=True,
            allow_promotion=False,
            allow_evaluation=False,
        )
        for _ in range(1 if profile else base.EPOCHS):
            result = fit.epoch(64 if profile else None)
            stats["epochs"].append(result)
            print(json.dumps(result), flush=True)
        require(spec == source.atom_lab.binding(recipe, None), "training drift")
        stats.update(elapsed=perf_counter() - start, reserved=torch.cuda.max_memory_reserved() / 2**30)
    stats.update(scope=scope.report(), process=usage.process())
    if profile:
        print(json.dumps(stats | {"binding": None, "axis": None, "epochs": None}))
        return
    torch.save(fit.net.state_dict(), root / "model.pt")
    stats.update(model=digest(root / "model.pt"), selected=base.EPOCHS)
    with (root / "fit.json").open("x") as f:
        json.dump(stats, f, allow_nan=False, indent=2)
    print(digest(root / "fit.json"), stats["selected"], stats["process"])


if __name__ == "__main__":
    require(sys.argv[1:] in (["profile"], ["train"]), "profile or train")
    run(sys.argv[1] == "profile")
