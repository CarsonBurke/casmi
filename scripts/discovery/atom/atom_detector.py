"""FIT-only learned charged process observed through multiple cyclic detectors."""

import json
from time import perf_counter

import torch

from casmi import usage
from casmi.inverse import detector_consensus as detector
from scripts.discovery import atom_isotope as hydrogen
from scripts.discovery.refit_model_data import require

poly, base = hydrogen.poly, hydrogen.base
NAME = "detector"
MODULES = (detector, hydrogen, *hydrogen.MODULES)
EPOCHS, CHECKS = hydrogen.EPOCHS, hydrogen.CHECKS


def model():
    return detector.Emitter(poly.chemistry.carriers())


class Fit(hydrogen.Fit):
    network = staticmethod(model)

    def measure(self, ids, width, training):
        first = self.scans.offset[ids]
        if training:
            n = self.scans.offset[ids + 1] - first
            scan = first + (n * torch.rand_like(first, dtype=torch.float32)).long()
            tree = torch.randint(4, ids.shape, device="cuda")
        else:
            scan, tree = first, 0
        obs = self.scans.observation(scan)
        pos = self.address[ids]
        g = self.graph.gather(pos, width)
        topo = self.tree.gather(pos, width, tree)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            law = self.net(g, obs, topo)
        losses = -law.gather(2, self.net.bins(obs.mz)).log().mean(2).sum(0)
        return torch.stack((losses[0], losses[1:].mean())) if training else losses[:2]


def make(pin):
    require(pin is None, "fresh fit only")
    return Fit()


if __name__ == "__main__":
    base.refit_model.configure()
    torch.manual_seed(37883)
    with usage.Scope() as scope:
        start = perf_counter()
        fit = make(None)
        r = fit.epoch(32)
        r["val"] = fit.validate(96)
    print(
        json.dumps(
            dict(
                result=r,
                elapsed=perf_counter() - start,
                scope=scope.report(),
                process=usage.process(),
                reserved=torch.cuda.max_memory_reserved() / 2**30,
            )
        )
    )
