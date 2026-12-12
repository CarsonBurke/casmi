"""Supplementary training with physical fragment bias."""

import json
import sys
from pathlib import Path
from time import perf_counter

import torch

from casmi import usage
from scripts.discovery import atom_endpoint as reader
from scripts.discovery import atom_ion_train as base
from scripts.discovery import atom_lab, atom_supply
from scripts.discovery.refit_model_data import digest, require

NAME = "grounded"
MODULES = (reader, *reader.MODULES, atom_supply, *atom_supply.MODULES)
model = reader.model
ROOT = Path("data/tmp/discovery_atom_grounded_20261212")


def make():
    fit = atom_supply.Supply()
    fit.net = reader.Reader(fit.net)
    fit.graph = reader.Inputs(fit.graph, reader.bridges.deployment(reader.bridges.DEPLOYMENT))
    return fit


def run(profile):
    # The regular launcher imports this module by its canonical name for issuance.
    from scripts.discovery import atom_grounded as recipe

    spec = atom_lab.binding(recipe, None)
    base.refit_model.configure()
    torch.manual_seed(37883)
    with usage.Scope() as scope:
        start = perf_counter()
        fit = make()
        torch.cuda.synchronize()
        stats = dict(
            binding=spec,
            axis=fit.axis,
            load_s=perf_counter() - start,
            epochs=[],
            deployment_only=True,
            allow_promotion=False,
            allow_evaluation=False,
        )
        for _ in range(1 if profile else base.EPOCHS):
            result = fit.epoch(64 if profile else None)
            print(json.dumps(result), flush=True)
            stats["epochs"].append(result)
        require(atom_lab.binding(recipe, None) == spec, "source drift")
        stats.update(
            elapsed=perf_counter() - start,
            reserved=torch.cuda.max_memory_reserved() / 2**30,
            allocated=torch.cuda.max_memory_allocated() / 2**30,
        )
    stats.update(process=usage.process(), scope=scope.report())
    if profile:
        print(json.dumps(stats))
    else:
        ROOT.mkdir(parents=True, exist_ok=False)
        torch.save(fit.net.state_dict(), ROOT / "model.pt")
        stats.update(model=digest(ROOT / "model.pt"), selected=base.EPOCHS)
        with (ROOT / "fit.json").open("x") as f:
            json.dump(stats, f, allow_nan=False, indent=2)
        print(digest(ROOT / "fit.json"), stats["process"])


if __name__ == "__main__":
    require(sys.argv[1:] in (["profile"], ["train"]), "expected profile or train")
    run(sys.argv[1] == "profile")
