"""Estimate independent forward reconstruction pressure on different ion measures."""

import sys
from pathlib import Path

import numpy as np
import torch

from casmi.inverse import pair_objective
from scripts.discovery import catalogue_fit
from scripts.discovery import ion_decoder as decoder
from scripts.discovery import refit_model as base
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

POWER = {"native": 1.0, "compressed": 0.5, "power": 2.0}
ARMS = tuple(POWER)
ROOT = Path("data/tmp/discovery_ion_measure_20261212")
DRIVER = Path(__file__).resolve().relative_to(Path.cwd())
MODULE = "scripts.discovery.ion_measure"


def contract():
    parent = decoder.contract()
    return dict(
        parent,
        code={**parent["code"], decoder.__name__: parent["trainer"]},
        arms=list(ARMS),
        trainer=data.digest(DRIVER),
        measure=POWER,
    )


def declaration(root):
    return {**base.declaration(root), "producer": DRIVER}


def make(arm):
    require(arm in POWER, "unknown measure")
    return decoder.make("free")


def upload(original, device):
    require(len(original.owners) == 70902 and original.width == 65536, "changed FIT")
    return {
        arm: torch.as_tensor(
            decoder.marginal(
                original.indptr,
                original.indices,
                np.power(original.values, p) if p != 1 else original.values,
                decoder.FINE,
            ),
            device=device,
        )
        for arm, p in POWER.items()
    }


class Update(decoder.Update):
    def __init__(self, arm, table, extra):
        super().__init__("free", table, extra[arm])
        self.exponent = POWER[arm]

    def __call__(self, width):
        self.optimizer.zero_grad(set_to_none=True)
        table, owners, ids = self.table, self.table.owners, self.ids
        measured = decoder.retrieval_frame.Measured(self.net)
        index, weights = owners.observations(ids)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            losses = pair_objective.objective(
                measured,
                index,
                weights,
                owners.fingerprints(ids),
                owners.groups[ids],
                self.live,
                *table.gather(self.addr[:width]),
                kernel=base.KERNEL,
            )
            target = weights.float().pow(self.exponent) if self.exponent != 1 else weights
            reconstruction = decoder.decoder_loss(
                measured.keys, self.free, self.prior, index, target, self.live
            )
        ((losses[0] + 4 * reconstruction) / self.denom).backward()
        self.optimizer.step()
        self.totals[:5].add_(losses.detach())
        self.totals[5].add_(reconstruction.detach())


if __name__ == "__main__":
    catalogue_fit.main(sys.modules[__name__])
