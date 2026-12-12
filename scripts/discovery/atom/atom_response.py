"""Production-only permutation fit on signed FIT and deployment positive structures."""

import json
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from casmi import usage
from scripts.discovery import atom_amplitude as amp
from scripts.discovery import atom_lab
from scripts.discovery import atom_supply as supply
from scripts.discovery.refit_model_data import digest, require

NAME = "response"
MODULES = (amp, *amp.MODULES, supply, *supply.MODULES)
model = amp.model
base = amp.base
EPOCHS = amp.EPOCHS


def combine(x, y):
    values = {
        key: torch.cat((getattr(x, key), getattr(y, key)))
        for key in ("mz", "intensity", "pmz", "charge", "adduct", "ce")
    }
    for key, count in (("peak_off", len(x.mz)), ("owner_offsets", len(x.pmz))):
        values[key] = torch.cat((getattr(x, key), getattr(y, key)[1:] + count))
    return SimpleNamespace(**values)


class Fit(amp.Fit):
    def load(self):
        menu, y = base.menus.fit()
        extra, z = supply.supplement.load()
        self.axis = dict(fit=menu.identity(), b4=extra.identity(), training=136622, deployment_only=True)
        first = base.scans.load("fit")
        second, decoder = supply.extra.load()
        require(
            np.array_equal(first.owners, menu.owners) and np.array_equal(second.owners, extra.owners),
            "wrong scan order",
        )
        del decoder
        self.x = combine(first.device(), second.device())
        del first, second
        self.rows = torch.as_tensor(
            np.flatnonzero(np.r_[y.train | y.validation, np.ones(len(z.target), bool)]), device="cuda"
        )
        require(len(self.rows) == 136622, "bad role")
        target = torch.as_tensor(np.r_[y.target, z.target], device="cuda", dtype=torch.long)
        self.address = torch.arange(len(target), device="cuda") * 129 + target
        table = supply.supplement.graphs(extra, fit=base.graphs.load("fit", base.graphs.PINS["fit"], menu))
        bridges = amp.endpoint.bridges
        two = amp.segment.two
        self.graph = amp.segment.Inputs(
            table, bridges.deployment(bridges.DEPLOYMENT), two.deployment(two.DEPLOYMENT)
        )

    def validate(self):
        raise RuntimeError("deployment-only training")


def train(profile):
    recipe = amp.issue.recipe(NAME)
    spec = atom_lab.binding(recipe, None)
    root = amp.issue.directory(recipe)
    torch.manual_seed(37883)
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
        for _ in range(1 if profile else EPOCHS):
            result = fit.epoch(96 if profile else None)
            print(json.dumps(result), flush=True)
            stats["epochs"].append(result)
        require(spec == atom_lab.binding(recipe, None), "source drift")
        stats.update(elapsed=perf_counter() - start, reserved=torch.cuda.max_memory_reserved() / 2**30)
    stats.update(process=usage.process(), scope=scope.report())
    if profile:
        print(json.dumps(stats))
        return
    root.mkdir(exist_ok=False)
    torch.save(fit.net.state_dict(), root / "model.pt")
    stats.update(model=digest(root / "model.pt"), selected=EPOCHS)
    with (root / "fit.json").open("x") as f:
        json.dump(stats, f, allow_nan=False, indent=2)
    print(digest(root / "fit.json"), stats["process"])


if __name__ == "__main__":
    base.refit_model.configure()
    require(sys.argv[1:] in (["profile"], ["train"]), "expected profile or train")
    train(sys.argv[1] == "profile")
